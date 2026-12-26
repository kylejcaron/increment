"""How many units an experiment needs when it may stop at any of its looks: `incr.sample_size`,
`incr.power` and `incr.mde` for a spec with `sequential=`.

The looks come after equal numbers of units. From one to the next the estimate moves by independent
Normal steps, so the chance to have crossed the boundary by each look follows from the look before.
Section numbers are those of pilot/features/sequential_sizing/method.md.
"""

import math
from collections.abc import Callable
from dataclasses import replace
from functools import lru_cache, partial
from typing import NamedTuple

import numpy as np
from scipy import special

from incr.cells import Test
from incr.closed_form import Arms, Shift
from incr.errors import refuse
from incr.numerics import LOG_LARGEST
from incr.planning import Plan, Request, answer, model_for
from incr.sequential.boundary import Boundary, least
from incr.sequential.counts import Counts

MOST_LOOKS = 256  # beyond, more looks change a size by about 1%, and take seconds each
MOST_COUNTED = 10**12  # units whose evidence, a difference of far larger sums, has digits left
FAR = 1e9  # standard errors, at which the first look is certain to stop


class Stop(NamedTuple):
    """How a plan of looks ends."""

    chance: float  # to reject at some look
    share: float  # of the planned units, how many have come on average when it stops


class Limits(NamedTuple):
    """The looks that can give a verdict, as shares of the planned units, and at each how far from
    0 the path must be to stop: the standardized estimate times the root of the share.
    """

    shares: tuple[float, ...]
    ends: tuple[float, ...]


def solve(request: Request) -> Plan:
    """The size, the power or the smallest effect of a plan of looks, and the `Sequential` to
    declare for it.
    """
    declared = request.spec.sequential
    if declared.looks > MOST_LOOKS:
        route = f"sequential=incr.Sequential(..., looks={MOST_LOOKS})"
        reason = "more looks change the size by about 1%"
        refuse("out_of_range", field="looks", value=declared.looks, route=route, reason=reason)
    exact = "exact" in (declared.method, request.metric.method)
    stop: Callable[[Arms, Shift], Stop]
    if exact:
        stop = partial(_stop_by_counts, looks=declared.looks, expected=declared.baseline_rate)
    else:
        member = request.metric.role == "secondary"
        stop = partial(_stop_by_estimate, looks=declared.looks, member=member)
    model = replace(
        model_for(request),
        counted=None,  # looks have a test of their own, and withhold no lift for its error
        guarded=False,
        chance=lambda arms, shift: stop(arms, shift).chance,
        fewest=1 if exact else least(request.test.level),
        rising=True,
    )
    plan = answer(request, model)
    arms = Arms(model, plan.n_control, plan.n_treatment)
    if declared.method == "asymptotic":  # the boundary is narrowest at the units planned (§2)
        declared = replace(declared, expected_units=round(sum(arms.analysed)))
    share = stop(arms, model.shift(plan.lift)).share
    return replace(plan, sequential=declared, n_expected=round(share * plan.n_total))


# The two methods: the boundary at each look, and how far the estimate drifts (§2, §3)


def _stop_by_estimate(arms: Arms, shift: Shift, *, looks: int, member: bool) -> Stop:
    """The asymptotic method: a boundary for the estimate over its standard error (§2)."""
    first = math.ceil(least(arms.model.test.level) * looks / min(arms.analysed) - 1e-9)
    if first > looks:
        return Stop(0.0, 1.0)
    test = arms.model.test
    return _stop(_limits(test, looks, first, member=member), _gap(arms, shift), test)


def _gap(arms: Arms, shift: Shift) -> float:
    """How many standard errors from 0 the gap lies that a look tests: treatment less what the null
    makes of control. One test at the end is planned on the log ratio, as it is analysed.
    """
    model, null = arms.model, 1.0 + arms.model.test.null
    varies = 1.0  # treatment's variance, over control's
    if model.rate:
        treated = min(model.average * math.exp(shift.log_ratio), 1.0)
        varies = treated * (1.0 - treated) / (model.average * (1.0 - model.average))
    control, treatment = arms.analysed
    error = math.hypot(math.sqrt(varies / treatment), null / math.sqrt(control))
    scale = math.log(model.average) - math.log(model.variance) / 2.0
    gap = null * math.expm1(min(shift.distance, LOG_LARGEST))
    return gap / error * math.exp(min(scale, LOG_LARGEST))


@lru_cache(maxsize=64)
def _limits(test: Test, looks: int, first: int, *, member: bool) -> Limits:
    """The boundary of a look, tuned to the units at the last one."""
    # A one-sided member of a family is held to both tails, as `Contrast.cut` holds it.
    level = test.level if member else test.spent()
    shares, ends = [], []
    for look in range(max(first, 1), looks + 1):
        square = Boundary.tuned(test.level, looks, look).square(level)
        shares.append(look / looks)
        ends.append(math.sqrt(float(square) * shares[-1]))
    return Limits(tuple(shares), tuple(ends))


def _stop_by_counts(arms: Arms, shift: Shift, *, looks: int, expected: float | None) -> Stop:
    """The exact method, by its evidence at the counts expected at each look (§3).

    Twice the evidence is the square of a nearly standard Normal less what the prior costs, a cost
    that the counts hardly move. So the cost sets the boundary and the square the drift.
    """
    if (units := sum(arms.analysed)) > MOST_COUNTED:
        route = "sequential=incr.Sequential(method='asymptotic')"
        reason = f"the exact method is planned up to {MOST_COUNTED:.0e} units"
        refuse("out_of_range", field="sequential", value=units, route=route, reason=reason)
    test, rate = arms.model.test, arms.model.average
    treated = min(rate * math.exp(shift.log_ratio), 1.0)
    at_truth = Test(test.level, null=treated / rate - 1.0)
    shares = tuple(look / looks for look in range(1, looks + 1))
    ends = []
    for share in shares:
        control, treatment = (share * n for n in arms.analysed)
        counts = Counts((control * rate, control), (treatment * treated, treatment), expected)
        cost = -counts.log_e(at_truth)
        ends.append(math.sqrt(2.0 * share * max(cost - math.log(test.level), 0.0)))
    square = 2.0 * (counts.log_e(replace(test, side="two-sided")) + cost)
    away = math.copysign(math.sqrt(max(square, 0.0)), shift.distance)
    return _stop(Limits(shares, tuple(ends)), away, test)


# The chance to cross (§4)


def _stop(limits: Limits, away: float, test: Test) -> Stop:
    """How looks end when the estimate lies `away` standard errors from the null at the last one."""
    away = min(max(away, -FAR), FAR)
    above = below = spent = then = 0.0
    for (at, mass), share, end in zip(_walk(limits), *limits, strict=True):
        step = share - then
        # The likelihood ratio of a path with this drift to one without rests on its end alone.
        held = mass * np.exp(away * (at - away * then / 2.0))
        moved, root = at + away * step, math.sqrt(step)
        up = float(held @ special.ndtr((moved - end) / root))
        down = float(held @ special.ndtr((-end - moved) / root))
        above, below, spent, then = above + up, below + down, spent + (up + down) * share, share
    chance = {"two-sided": above + below, "greater": above, "less": below}[test.side]
    return Stop(min(chance, 1.0), min(spent + max(1.0 - above - below, 0.0) * then, 1.0))


@lru_cache(maxsize=64)
def _walk(limits: Limits) -> list[tuple[np.ndarray, np.ndarray]]:
    """Before each look, where a path without drift that has not stopped may be, and how likely.

    Armitage, McPherson and Rowe (1969): the density at a look is the one before, spread by a
    Normal step and cut off at the boundary, integrated here by Gauss's rule.
    """
    steps = np.diff(limits.shares, prepend=0.0)
    # Three nodes for each standard deviation of the shortest step leave an error below 1e-11.
    nodes, weights = _gauss(32 * math.ceil((max(limits.ends) / math.sqrt(steps.min()) + 5.0) / 10))
    at, mass = np.zeros(1), np.ones(1)
    found = [(at, mass)]
    for step, end in zip(steps[:-1], limits.ends[:-1], strict=True):
        moved = end * nodes
        away = (moved[:, None] - at) / math.sqrt(step)
        spread = np.exp(-away * away / 2.0) @ mass
        at, mass = moved, end * weights * spread / math.sqrt(2.0 * math.pi * step)
        found.append((at, mass))
    return found


@lru_cache(maxsize=16)
def _gauss(nodes: int) -> tuple[np.ndarray, np.ndarray]:
    return special.roots_legendre(nodes)
