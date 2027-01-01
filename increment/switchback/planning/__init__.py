"""Sizing a switchback: the smallest size or effect, and the power.

A baseline (`spread.py`) holds the noise of each arm, and `closed.py` the power that follows.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import timedelta

from increment.cells import NOTES, REASONS, Note, Test
from increment.errors import check_number, refuse
from increment.pilot import raised, refuse_other
from increment.plan import first_test
from increment.planning import Request
from increment.switchback import redraw
from increment.switchback.api import check_judged, check_levels, next_run
from increment.switchback.planning.closed import (
    DRAWS,
    NEARLY_ALL,
    Design,
    Orders,
    Point,
    Sizes,
)
from increment.switchback.planning.plan import SwitchbackPlan
from increment.switchback.planning.spread import Baseline, baseline
from increment.switchback.planning.unusable import (
    MOST,
    check_design,
    check_size,
    least_size,
    unusable_chance,
)
from increment.switchback.row import FEW_EVENTS, FEW_WINDOWS

FEW_REPEATS = 10  # units or cycles of a pilot, below which a plan says how far off it can be
FEW_DRAWS = 8  # of paired orders, up to which the formula was measured well above the test
FEW_UNITS = 6  # of own paired orders, below which the test finds less than the formula says

__all__ = ["Baseline", "SwitchbackPlan", "baseline", "solve", "unusable_chance"]


def solve(request: Request) -> SwitchbackPlan | tuple[SwitchbackPlan, ...]:
    """The answer to one question, or one for each size when a list of them was given."""
    _check_request(request)
    diffs = None if request.question == "effect" else _diffs(request)
    designs = _designs(request)
    plans = [_answered(request, diffs, design) for design in designs]
    several = any(isinstance(one, Sequence) for one in (request.units, request.cycles))
    return tuple(plans) if several else plans[0]


# What was asked


def _check_request(request: Request) -> None:
    """Refuse a question the baseline cannot answer, or a test no switchback has."""
    base, metric, spec = request.baseline, request.metric, request.spec
    if metric is not None:
        _check_metric(request)
    if spec.sequential is not None:
        reason, route = "a switchback is analysed once, as a whole", "without sequential="
        value = repr(spec.sequential)
        refuse("unsupported", field="sequential", value=value, route=route, reason=reason)
    if "design" in spec.declared and spec.design.kind != base.kind:
        reason, route = "the baseline is a switchback's", "spec.replace(design=<the schedule>)"
        value = spec.design.kind
        refuse("conflicting_option", field="design", value=value, route=route, reason=reason)
    # The analysis of the whole spec must run too, not only the metric that is sized.
    arms = len(base.treatments)
    tests = [(one, first_test(one, spec, arms).level) for one in spec.metrics or ()]
    check_levels(spec, base.law, tests or [(metric, request.test.level)])


def _check_metric(request: Request) -> None:
    """Refuse a baseline of another measure than the metric, or a metric with a role or margin."""
    metric, measured = request.metric, request.baseline.metric
    if measured is not None:
        refuse_other(measured, metric, designed=True)
    check_judged(metric)


def _diffs(request: Request) -> dict[str, float]:
    """The effect asked about in every treatment arm."""
    arms = request.baseline.treatments
    if request.lift is not None:  # tested as a difference, of each arm's control average
        levels = {arm: spread.level for arm, spread in request.baseline.spreads.items()}
        if None in levels.values():
            reason = "the baseline has no average of control above 0 that it could be a share of"
            route = "diff=<the effect in the metric's units>, or a baseline with mean_control="
            refuse("unsupported", field="lift", value=request.lift, route=route, reason=reason)
        return {arm: request.lift * level for arm, level in levels.items()}
    given = request.diff
    if not isinstance(given, Mapping):
        given = dict.fromkeys(arms, given)
    if set(given) != set(arms):
        route = f"diff={{{', '.join(f'{arm!r}: <number>' for arm in arms)}}} or diff=<one number>"
        value = ", ".join(map(str, given))
        refuse("invalid_option", field="diff", value=value, route=route)
    return {arm: check_number("diff", given[arm]) for arm in arms}


def _designs(request: Request) -> list[tuple[int | None, int | None]]:
    """The sizes asked about, as units and cycles; in a search for a size, None for the one sought."""
    base, law = request.baseline, request.baseline.law
    given = {
        name: list(value) if isinstance(value, Sequence) else [value]
        for name, value in (("units", request.units), ("cycles", request.cycles))
    }
    if not all(given.values()):
        name = "cycles" if given["units"] else "units"
        refuse("missing_option", field=name, value=None, route=f"{name}=<one number or more>")
    pairs = [(units, cycles) for units in given["units"] for cycles in given["cycles"]]
    if request.question == "size":
        return [_sought(base, units, cycles) for units, cycles in pairs]
    pairs = [check_design(law, units, cycles) for units, cycles in pairs]
    return [(_roster(base, units), _pilot_cycles(base, cycles)) for units, cycles in pairs]


def _sought(base: Baseline, units: object, cycles: object) -> tuple[int | None, int | None]:
    """The one of units and cycles that is given, checked; the other is to be found."""
    if base.law.shared:
        if cycles is not None:
            reason = "units share one schedule, so its cycles are what is sized"
            refuse(
                "conflicting_option",
                field="cycles",
                value=cycles,
                route="without cycles=",
                reason=reason,
            )
        units = None if units is None else check_size(base.law, "units", units)
        return _roster(base, units), None
    if (units is None) == (cycles is None):
        code = "missing_option" if units is None else "conflicting_option"
        route = "cycles=<how many each unit runs> or units=<how many units>, to find the other"
        refuse(code, field="cycles", value=cycles, route=route)
    if units is not None and base.cycles is None:
        return check_size(base.law, "units", units), None
    if units is not None:
        reason = f"how much units differ is known for {base.cycles} cycles each"
        route = f"cycles={base.cycles} without units=, or incr.mde(<the baseline>, "
        route += f"units={units}, cycles={base.cycles}) for the smallest effect found at that size"
        refuse("unsupported", field="units", value=units, route=route, reason=reason)
    return None, _pilot_cycles(base, check_size(base.law, "cycles", cycles))


def _roster(base: Baseline, units: int | None) -> int | None:
    """The units that share a schedule: always the baseline's."""
    if not base.law.shared or base.units is None or units in (None, base.units):
        return base.units if units is None else units
    reason = f"the baseline is of {base.units} units under one schedule"
    route = f"units={base.units} or without units="
    refuse("conflicting_option", field="units", value=units, route=route, reason=reason)


def _pilot_cycles(base: Baseline, cycles: int) -> int:
    """The cycles of a unit, which cannot change where only the units' own spread is known."""
    if base.cycles in (None, cycles):
        return cycles
    reason = f"how much units differ is known for {base.cycles} cycles each"
    route = f"cycles={base.cycles} or a pilot with {cycles} cycles"
    refuse("unsupported", field="cycles", value=cycles, route=route, reason=reason)


def _down(request: Request) -> bool:
    """Whether the smallest effect is looked for below the null."""
    if request.test.side != "two-sided":
        return request.test.side == "less"
    return request.metric is not None and request.metric.better == "lower"


# The answers


def _answered(
    request: Request, diffs: Mapping[str, float] | None, design: tuple[int | None, int | None]
) -> SwitchbackPlan:
    """The answer of every arm, and that of the arm that is hardest to find."""
    solver = {"size": _size, "power": _power, "effect": _effect}[request.question]
    try:
        plans = {
            arm: solver(request, arm, design, None if diffs is None else diffs[arm])
            for arm in request.baseline.treatments
        }
    except (OverflowError, ZeroDivisionError):
        reason = "a number on the way is past what a floating-point number can hold"
        route = "a baseline of the metric in units nearer 1"
        refuse("not_representable", field="baseline", value=None, route=route, reason=reason)

    def hardest(plan: SwitchbackPlan) -> tuple[bool, float]:
        """Largest for the arm the plan is made for; one without an answer comes before all."""
        if plan.reason is not None:
            return True, 0.0
        if request.question == "size":
            return False, (plan.units or 0) + plan.cycles  # one of them is the same in every arm
        if request.question == "power":
            return False, -plan.power
        return False, abs(plan.diff - request.test.null)

    found = max(plans.values(), key=hardest)
    return replace(found, arms=plans) if len(plans) > 1 else found


def _power(request: Request, arm: str, design: tuple, diff: float) -> SwitchbackPlan:
    point = request.baseline.spreads[arm].at_design(Design(*design), diff, request.test)
    return _plan(request, arm, design, diff, point, point.reason)


def _effect(request: Request, arm: str, design: tuple, _: None) -> SwitchbackPlan:
    spread, test = request.baseline.spreads[arm], request.test
    diff, reason = spread.smallest_effect(Design(*design), test, request.power, down=_down(request))
    at = test.null if diff is None else diff
    return _plan(request, arm, design, diff, spread.at_design(Design(*design), at, test), reason)


def _size(request: Request, arm: str, design: tuple, diff: float) -> SwitchbackPlan:
    (units, cycles), law = design, request.baseline.law
    if cycles is None:
        sizes = Sizes(lambda n: Design(units, n), least_size(law, "cycles"), MOST // (units or 1))
    else:
        sizes = Sizes(lambda n: Design(n, cycles), least_size(law, "units"), MOST // cycles)
    check_design(law, *sizes.design(sizes.least))
    spread = request.baseline.spreads[arm]
    found, reason = spread.smallest_size(sizes, diff, request.test, request.power)
    if found is None:
        limit = sizes.most if reason == "search_limit" else None
        return replace(_plan(request, arm, design, diff, Point(), reason), limit=limit)
    design = sizes.design(found)
    return _plan(request, arm, design, diff, spread.at_design(design, diff, request.test), None)


def _plan(
    request: Request, arm: str, design: tuple, diff: float | None, point: Point, reason: str | None
) -> SwitchbackPlan:
    """A plan from the point at the answer; without an effect only the schedule's chance stands."""
    level, test = request.baseline.spreads[arm].level, request.test
    if diff is None:
        point = Point(unusable=point.unusable)
    return SwitchbackPlan(
        units=design[0],
        cycles=design[1],
        diff=diff,
        power=point.power,
        alpha=test.level,
        alternative=test.side,
        arm=arm,
        unusable=point.unusable,
        reason=reason,
        lift=_lift(diff, level),
        se=point.se,
        df=point.df,
        lasts=_time(request.baseline.cycle_length, design[1]),
        pilot_units=request.baseline.pilot_units,
        pilot_cycles=request.baseline.pilot_cycles,
        notes=_notes(request, arm, design, diff, point),
    )


def _notes(
    request: Request, arm: str, design: tuple, diff: float | None, point: Point
) -> tuple[Note, ...]:
    """What the next experiment needs for its test, then cautions about a power that stands: what
    the formula or its baseline leaves out."""
    base, spread = request.baseline, request.baseline.spreads[arm]
    few: tuple[Note, ...] = ()
    unreachable = False
    # A row that keeps Student's t, and a size that no search found, have neither.
    known = design[1] is not None and (base.law.shared or design[0] is not None)
    if isinstance(spread, Orders) and known:
        unreachable = not spread.level_run(Design(*design), request.test)
        few = _few_schedules(spread, Design(*design), request.test, unreachable=unreachable)
    if point.unusable is not None and point.unusable >= NEARLY_ALL:
        message = "nearly every schedule of this size is refused: run more cycles"
        details = {"unusable": point.unusable}
        few += (Note("unsupported_schedule", message, arm=arm, details=details),)
    if point.power is None:
        return few
    if base.law.coin:
        return _few_windows(point.windows)
    off = () if unreachable else _off_test(spread, Design(*design), diff)
    return few + off + _small_pilot(base)


def _few_schedules(
    spread: Orders, design: Design, test: Test, *, unreachable: bool
) -> tuple[Note, ...]:
    """The caution of a size whose schedules can leave a test without an answer: too few to reach
    the level, or two units with orders of their own, which often leave an interval without an end."""
    law, arm = spread.law, spread.arm
    two = not law.shared and design.units == 2
    if redraw.wide(law, arm) or not (unreachable or two):
        return ()
    # Past the draws at which every law that is not extreme reaches its level, more add nothing.
    cycles = min(design.cycles, DRAWS)
    plan = redraw.advice(law, arm, design.units, cycles, test.side, test.level)
    what = next_run(tuple(plan.values()), shared=law.shared, paired=law.paired)
    two_units = "with two units the effects not ruled out often have no end"
    why = REASONS["too_few_schedules"] if unreachable else two_units
    return (Note("too_few_schedules", f"{why}: run {what}", arm=arm, details=plan),)


def _rare(spread: Orders, design: Design, diff: float) -> float | None:
    """Where a conversion's arm and control each expect few windows with an event, or few without
    one, at their rates under the effect planned: the fewest so expected. None otherwise."""
    law, rate = spread.law, -spread.effects[0]
    if not math.isfinite(rate):  # only a rate has bounds on its effect
        return None
    draws = design.units * design.cycles
    held = (1, 1) if law.paired else (law.controls, law.treated_periods[spread.arm])
    expected = [
        draws * periods * min(one, 1.0 - one)
        for periods, one in zip(held, (rate, rate + diff), strict=True)
    ]
    return min(expected) if max(expected) < FEW_EVENTS else None


def _off_test(spread: Orders, design: Design, diff: float) -> tuple[Note, ...]:
    """Where the formula's power was measured more than 0.03 away from the schedule test's."""
    law = spread.law
    if redraw.wide(law, spread.arm):
        return ()
    draws = design.cycles * (1 if law.shared else design.units)
    if law.shared:
        off = law.uneven or design.cycles < 20
    elif law.paired:
        off = law.uneven or draws <= FEW_DRAWS or design.units < FEW_UNITS
    else:  # of several arms each schedule has its own smallest p-value, and the plan a summary
        off = len(law.treatments) > 1 or design.units < 20
    rare = _rare(spread, design, diff)
    if not (off or rare is not None):
        return ()
    details = {"probability": 0.5 if law.uneven else None}
    guide = 'see "A plan promises too much" in the switchbacks guide'
    few = f"at so few draws the test can find far less than this plan says: {guide}"
    # The schedules and Student's t must both reject: with few units they agree less often.
    fewer = f"with fewer than six units the test finds less than this plan says: {guide}"
    message = f"{NOTES['power_off_test']}: {guide}"
    if rare is not None:
        details["events"] = rare
        message = (
            f"with so few expected events the test can find far less than this plan says: {guide}"
        )
    elif law.paired and draws <= FEW_DRAWS:
        message = few
    elif law.paired and not law.shared and design.units < FEW_UNITS:
        message = fewer
    return (Note("power_off_test", message, details=details),)


def _small_pilot(base: Baseline) -> tuple[Note, ...]:
    """How far off the noise of a small pilot can be, which is taken as measured."""
    repeats = base.pilot_cycles or base.pilot_units
    if repeats is None or repeats >= FEW_REPEATS:
        return ()
    factor = raised(1.0, repeats - 1)
    message = (
        f"the pilot had {repeats} {'cycles' if base.law.shared else 'units'}: one such pilot in five shows so little of the noise that the "
        f"size needed is more than {factor:.2g} times what it leads to"
    )
    return (Note("small_pilot", message, details={"repeats": repeats, "factor": factor}),)


def _few_windows(windows: float) -> tuple[Note, ...]:
    """Where the formula was seen to promise more power than an experiment has.

    It puts expected windows in the place of drawn ones. In simulated experiments the gap was clear
    at 6 and 10 windows of the rarer arm, small at 24 and gone from 60.
    """
    if windows >= FEW_WINDOWS:
        return ()
    message = (
        f"{windows:.3g} windows of the rarer arm are expected in a series, fewer than "
        f"{FEW_WINDOWS}: the power can be overstated. With 6 of 20 windows treated, 0.815 was "
        "claimed and 0.754 found in simulated experiments"
    )
    return (Note("few_windows", message, details={"arm": None, "windows": windows}),)


def _time(cycle: timedelta | None, cycles: int | None) -> timedelta | None:
    """How long the cycles take; None too when no calendar holds it."""
    try:
        return None if None in (cycle, cycles) else cycle * cycles
    except OverflowError:
        return None


def _lift(diff: float | None, level: float | None) -> float | None:
    """The effect over control's average; None too when no float holds it."""
    if diff is None or level is None or math.isinf(diff / level):
        return None
    return diff / level
