"""How many units an experiment needs when it may stop at any of its looks: `incr.sample_size`,
`incr.power` and `incr.mde` for a spec with `sequential=`.

The looks come after equal numbers of units. From one to the next the estimate moves by independent
Normal steps, so the chance to have crossed the boundary by each look follows from the look before.
Section numbers are those of docs/development/methods/sequential_sizing.md.
"""

import math
from collections.abc import Callable
from dataclasses import replace
from functools import lru_cache, partial
from typing import NamedTuple

import numpy as np
from scipy import special

from increment.cells import Note, Test
from increment.closed_form import PlannedTest, Shift, SizedPlan
from increment.errors import refuse
from increment.numerics import LOG_LARGEST
from increment.planning import Plan, Request, answer, model_for
from increment.sequential.boundary import Boundary, comparable, least
from increment.sequential.counts import SeenCounts

MOST_LOOKS = 256  # beyond, more looks change a size by about 1%, and take seconds each
FAR = 1e9  # standard errors, at which the first look is certain to stop


class Stop(NamedTuple):
    """How a plan of looks ends."""

    chance: float  # to reject at some look
    share: float  # of the planned units, how many have come on average when it stops
    # At each look that can stop: the share of the planned units come, and the chance to stop
    # there. The last also holds the chance that none stops.
    looks: tuple[tuple[float, float], ...]


class Limits(NamedTuple):
    """The looks that can give a verdict, and at each how far from 0 the path must be to stop: the
    standardized estimate times the root of the share.
    """

    shares: tuple[float, ...]  # of what the last look knows, one over the variance of its estimate
    ends: tuple[float, ...]
    came: tuple[float, ...]  # of the planned units, how many have come


def solve(request: Request) -> Plan:
    """The size, the power or the smallest effect of a plan of looks, and the `Sequential` to
    declare for it.
    """
    declared = request.spec.sequential
    if declared.looks > MOST_LOOKS:
        route = f"sequential=incr.Sequential(..., looks={MOST_LOOKS})"
        reason = "more looks change the size by about 1%"
        refuse("out_of_range", field="looks", value=declared.looks, route=route, reason=reason)
    model, stop, exact, skewness = _planned(request)
    plan = answer(request, model)
    arms, shift = SizedPlan(model, plan.n_control, plan.n_treatment), model.shift(plan.lift)
    if declared.method == "asymptotic":  # the boundary is narrowest at the units planned (§2)
        units = arms.analysed if exact else _compared(arms, shift, skewness or 0.0, 1.0)
        declared = replace(declared, expected_units=round(sum(units)))
    notes = plan.notes
    if not (exact or model.rate) and skewness is None and plan.n_control != plan.n_treatment:
        message = (
            "the plan takes the values to be symmetric, as its baseline does not say how skewed "
            "they are. With skewed values and unequal arms a look leaves a part of the larger arm "
            "out, and more units are needed: read the baseline from a table of units, or give it "
            "skewness="
        )
        notes += (Note("skewness_unknown", message, request.metric.name),)
    expected = round(stop(arms, shift).share * plan.n_total)
    return replace(plan, sequential=declared, n_expected=expected, notes=notes)


def stops(request: Request, plan: Plan) -> tuple[tuple[float, float], ...]:
    """At each look of a plan, the share of its units come and the chance to stop there."""
    model, stop, _, _ = _planned(request)
    return stop(SizedPlan(model, plan.n_control, plan.n_treatment), model.shift(plan.lift)).looks


def _planned(
    request: Request,
) -> tuple[PlannedTest, Callable[[SizedPlan, Shift], Stop], bool, float | None]:
    """The model of a plan of looks, how its looks end, whether by counts, and the skewness."""
    declared = request.spec.sequential
    exact = "exact" in (declared.method, request.metric.method)
    skewness = None if exact else request.baseline.skewness
    stop: Callable[[SizedPlan, Shift], Stop]
    if exact:
        stop = partial(_stop_by_counts, looks=declared.looks, expected=declared.baseline_rate)
    else:
        member = request.metric.role == "secondary"
        stop = partial(
            _stop_by_estimate, looks=declared.looks, member=member, skewness=skewness or 0.0
        )
    model = replace(
        model_for(request),
        counted=None,  # looks have a test of their own, and withhold no lift for its error
        guarded=False,
        chance=lambda arms, shift: stop(arms, shift).chance,
        fewest=1 if exact else least(request.test.level),
        rising=True,
    )
    return model, stop, exact, skewness


# The two methods: the boundary at each look, and how far the estimate drifts (§2, §3)


def _stop_by_estimate(
    arms: SizedPlan, shift: Shift, *, looks: int, member: bool, skewness: float
) -> Stop:
    """The asymptotic method: a boundary for the estimate over its standard error (§2)."""
    first = math.ceil(least(arms.model.test.level) * looks / min(arms.analysed) - 1e-9)
    if first > looks:
        return Stop(0.0, 1.0, ((1.0, 1.0),))
    test, came = arms.model.test, [look / looks for look in range(max(first, 1), looks + 1)]
    units = [_compared(arms, shift, skewness, share) for share in came]
    last, error = sum(units[-1]), _error(arms, shift, units[-1])
    if sum(units[0]) == sum(arms.analysed) * came[0]:  # and so has every later look all its units
        shares = compared = came
    else:
        shares = [(error / _error(arms, shift, held)) ** 2 for held in units]
        compared = [sum(held) / last for held in units]
    limits = _limits(test, tuple(shares), tuple(compared), tuple(came), member=member)
    model = arms.model
    scale = math.log(model.average) - math.log(model.variance) / 2.0
    if test.scale == "diff":
        gap = shift.distance
    else:
        gap = (1.0 + test.null) * math.expm1(shift.distance)
    return _stop(limits, gap / error * math.exp(min(scale, LOG_LARGEST)), test)


def _compared(arms: SizedPlan, shift: Shift, skewness: float, share: float) -> tuple[float, float]:
    """The units of control and of treatment that a look compares once this share has come, when the
    values of each arm have the skewness and the spread that are planned.
    """
    control, treatment = arms.analysed
    if control == treatment:
        return control * share, treatment * share
    spread, skewed = _spread(arms, shift), (skewness, skewness)
    if arms.model.rate:
        rates = arms.model.average, _treated(arms, shift)
        skewed = tuple(
            (1.0 - 2.0 * p) / math.sqrt(p * (1.0 - p)) if 0.0 < p < 1.0 else 0.0 for p in rates
        )
    # The skewness of both arms' values together, each around its own mean, as a look measures it.
    total = control + treatment
    third = (control * skewed[0] + treatment * skewed[1] * spread**3) / total
    both = third / ((control + treatment * spread**2) / total) ** 1.5
    most = comparable(both, min(control, treatment) * share)
    return min(control * share, most), min(treatment * share, most)


def _treated(arms: SizedPlan, shift: Shift) -> float:
    return min(arms.model.average * math.exp(shift.log_ratio), 1.0)


def _spread(arms: SizedPlan, shift: Shift) -> float:
    """Treatment's standard deviation over control's: an increase multiplies every value, and a
    decrease takes the same from each, whichever needs more units.
    """
    if not arms.model.rate:
        return math.exp(max(shift.log_ratio, 0.0))
    rate, treated = arms.model.average, _treated(arms, shift)
    return math.sqrt(treated * (1.0 - treated) / (rate * (1.0 - rate)))


def _error(arms: SizedPlan, shift: Shift, units: tuple[float, float]) -> float:
    """The standard error of the gap that a look tests, treatment less what the null makes of
    control, over control's standard deviation. One test at the end is planned on the log ratio, as
    it is analysed.
    """
    test = arms.model.test
    (control, treatment), null = units, 1.0 if test.scale == "diff" else 1.0 + test.null
    return math.hypot(_spread(arms, shift) / math.sqrt(treatment), null / math.sqrt(control))


@lru_cache(maxsize=64)
def _limits(
    test: Test,
    shares: tuple[float, ...],
    compared: tuple[float, ...],
    came: tuple[float, ...],
    *,
    member: bool,
) -> Limits:
    """The boundary of each look, tuned to the units `compared` at the last one, as shares of them."""
    # A one-sided member of a family is held to both tails, as `JointArms.cut` holds it.
    level = test.level if member else test.spent()
    squares = (Boundary.tuned(test.level, 1, part).square(level) for part in compared)
    ends = (math.sqrt(float(one) * share) for one, share in zip(squares, shares, strict=True))
    return Limits(shares, tuple(ends), came)


def _stop_by_counts(arms: SizedPlan, shift: Shift, *, looks: int, expected: float | None) -> Stop:
    """The exact method, by its evidence at the counts expected at each look (§3).

    Twice the evidence is the square of a nearly standard Normal less what the prior costs, a cost
    that the counts hardly move. So the cost sets the boundary and the square the drift.
    """
    test, rate = arms.model.test, arms.model.average
    treated = min(rate * math.exp(shift.log_ratio), 1.0)
    at_truth = Test(test.level, null=treated / rate - 1.0)
    shares = tuple(look / looks for look in range(1, looks + 1))
    ends = []
    for share in shares:
        control, treatment = (share * n for n in arms.analysed)
        counts = SeenCounts((control * rate, control), (treatment * treated, treatment), expected)
        cost = -counts.log_e(at_truth)
        ends.append(math.sqrt(2.0 * share * max(cost - math.log(test.level), 0.0)))
    square = 2.0 * (counts.log_e(replace(test, side="two-sided")) + cost)
    away = math.copysign(math.sqrt(max(square, 0.0)), shift.distance)
    return _stop(Limits(shares, tuple(ends), shares), away, test)


# The chance to cross (§4)


def _stop(limits: Limits, away: float, test: Test) -> Stop:
    """How looks end when the estimate lies `away` standard errors from the null at the last one."""
    away = min(max(away, -FAR), FAR)
    above = below = spent = then = 0.0
    looks = []
    for (at, mass), share, end, came in zip(_walk(limits), *limits, strict=True):
        step = share - then
        # The likelihood ratio of a path with this drift to one without rests on its end alone.
        held = mass * np.exp(away * (at - away * then / 2.0))
        moved, root = at + away * step, math.sqrt(step)
        up = float(held @ special.ndtr((moved - end) / root))
        down = float(held @ special.ndtr((-end - moved) / root))
        above, below, spent, then = above + up, below + down, spent + (up + down) * came, share
        looks.append((came, up + down))
    chance = {"two-sided": above + below, "greater": above, "less": below}[test.side]
    rest = max(1.0 - above - below, 0.0)
    looks[-1] = (came, looks[-1][1] + rest)
    return Stop(min(chance, 1.0), min(spent + rest * came, 1.0), tuple(looks))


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
