"""Sizing a switchback: the smallest size or effect, and the power, by formula or by simulation.

A coin per window and the mean of paired orders have a formula (`closed.py`); a fixed count and a
conversion are sized by simulated studies (`search.py`, `grid.py`). A baseline says which.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace

from incr.cells import Note
from incr.errors import check_number
from incr.metrics import written
from incr.planning import Request
from incr.switchback.planning import grid, search
from incr.switchback.planning.closed import Design, Point, Sizes
from incr.switchback.planning.plan import Plan
from incr.switchback.planning.simulate import Simulation
from incr.switchback.planning.spread import Baseline, baseline
from incr.switchback.planning.unusable import (
    MOST,
    check_design,
    check_size,
    least_size,
    unusable_chance,
)
from incr.switchback.row import FEW_WINDOWS
from incr.switchback.types import refuse

__all__ = ["Baseline", "Plan", "Simulation", "baseline", "solve", "unusable_chance"]


def solve(request: Request) -> Plan | tuple[Plan, ...]:
    """The answer to one question, or one for each size when a list of them was given."""
    base = request.baseline
    _check_request(request)
    diffs = None if request.question == "effect" else _diffs(request)
    designs = _designs(request)
    if base.simulated is not None:
        plans = _simulated(request, diffs, designs)
    else:
        plans = [_by_formula(request, diffs, design) for design in designs]
    several = any(isinstance(one, Sequence) for one in (request.units, request.cycles))
    return tuple(plans) if several else plans[0]


# What was asked


def _check_request(request: Request) -> None:
    """Refuse a question the baseline cannot answer, or a test no switchback has."""
    base, metric, spec, simulate = request.baseline, request.metric, request.spec, request.simulate
    if metric is not None:
        _check_metric(request)
    if spec.sequential is not None:
        reason, route = "a switchback is analysed once, as a whole", "without sequential="
        value = spec.sequential.kind
        refuse("unsupported", field="sequential", value=value, route=route, reason=reason)
    if "design" in spec.declared and spec.design.kind != base.kind:
        reason, route = "the baseline is a switchback's", "spec.replace(design=<the schedule>)"
        value = spec.design.kind
        refuse("conflicting_option", field="design", value=value, route=route, reason=reason)
    if simulate is not None and not isinstance(simulate, Simulation):
        route = "simulate=incr.switchback.Simulation()"
        refuse("invalid_option", field="simulate", value=simulate, route=route)
    if base.simulated is not None and simulate is None:
        reason = "a fixed count, or a conversion under paired orders, has no formula for its power"
        route = "simulate=incr.switchback.Simulation()"
        refuse("missing_option", field="simulate", value=None, route=route, reason=reason)
    if base.simulated is None and simulate is not None:
        reason, route = "the power has a formula, so nothing is simulated", "without simulate="
        value = base.law.scheme
        refuse("unsupported", field="simulate", value=value, route=route, reason=reason)


def _check_metric(request: Request) -> None:
    """Refuse a metric other than the pilot's, or one with a role or margin no switchback has."""
    metric, measured = request.metric, request.baseline.metric
    if measured is not None and (metric.name, metric.kind) != (measured.name, measured.kind):
        reason, route = f"the baseline is of {measured.name!r}", f"metric={measured.name!r}"
        refuse("conflicting_option", field="metric", value=metric.name, route=route, reason=reason)
    if metric.role == "secondary":
        reason = "a switchback selects no metrics together"
        route = f"{written(metric)} without role=, or as a primary"
        refuse("unsupported", field="role", value=metric.role, route=route, reason=reason)
    if metric.margin_lift is not None:
        route = written(metric, "margin_diff=<a loss in its units>") + " without margin_lift="
        reason, value = "a switchback is tested on the difference", metric.margin_lift
        refuse("unsupported", field="margin_lift", value=value, route=route, reason=reason)


def _diffs(request: Request) -> dict[str, float]:
    """The effect asked about in every treatment arm."""
    arms = request.baseline.treatments
    if request.lift is not None:
        reason = "a switchback is tested on the difference, in the metric's units"
        levels = [spread.level for spread in request.baseline.spreads.values()]
        route = "diff=<the lift times control's average>"
        if len(levels) == 1 and levels[0] is not None:
            route = f"diff={request.lift * levels[0]:.6g}"
        refuse("unsupported", field="lift", value=request.lift, route=route, reason=reason)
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
        route = f"cycles={base.cycles} without units="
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


# By formula


def _by_formula(
    request: Request, diffs: Mapping[str, float] | None, design: tuple[int | None, int | None]
) -> Plan:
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

    def hardest(plan: Plan) -> tuple[bool, float]:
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


def _power(request: Request, arm: str, design: tuple, diff: float) -> Plan:
    point = request.baseline.spreads[arm].at_design(Design(*design), diff, request.test)
    return _plan(request, arm, design, diff, point, point.reason)


def _effect(request: Request, arm: str, design: tuple, _: None) -> Plan:
    spread, test = request.baseline.spreads[arm], request.test
    diff, reason = spread.smallest_effect(Design(*design), test, request.power, down=_down(request))
    at = test.null if diff is None else diff
    return _plan(request, arm, design, diff, spread.at_design(Design(*design), at, test), reason)


def _size(request: Request, arm: str, design: tuple, diff: float) -> Plan:
    (units, cycles), law = design, request.baseline.law
    if cycles is None:
        sizes = Sizes(lambda n: Design(units, n), least_size(law, "cycles"), MOST)
    else:
        sizes = Sizes(lambda n: Design(n, cycles), least_size(law, "units"), MOST // cycles)
    spread = request.baseline.spreads[arm]
    found, reason = spread.smallest_size(sizes, diff, request.test, request.power)
    if found is None:
        limit = sizes.most if reason == "search_limit" else None
        return replace(_plan(request, arm, design, diff, Point(), reason), limit=limit)
    design = sizes.design(found)
    return _plan(request, arm, design, diff, spread.at_design(design, diff, request.test), None)


def _plan(
    request: Request, arm: str, design: tuple, diff: float | None, point: Point, reason: str | None
) -> Plan:
    """A plan from the point at the answer; without an effect only the schedule's chance stands."""
    level, test = request.baseline.spreads[arm].level, request.test
    if diff is None:
        point = Point(unusable=point.unusable, lift_bounded=point.lift_bounded)
    return Plan(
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
        lift_bounded=point.lift_bounded,
        se=point.se,
        df=point.df,
        notes=_few_windows(point),
    )


def _few_windows(point: Point) -> tuple[Note, ...]:
    """A caution where the formula was seen to promise more power than an experiment has.

    It puts expected windows in the place of drawn ones. In simulated experiments the gap was clear
    at 6 and 10 windows of the rarer arm, small at 24 and gone from 60.
    """
    if point.power is None or point.windows is None or point.windows >= FEW_WINDOWS:
        return ()
    message = (
        f"{point.windows:.3g} windows of the rarer arm are expected in a series, fewer than "
        f"{FEW_WINDOWS}: the power can be overstated. With 6 of 20 windows treated, 0.815 was "
        "claimed and 0.754 found in simulated experiments"
    )
    return (Note("few_windows", message, details={"windows": point.windows}),)


def _lift(diff: float | None, level: float | None) -> float | None:
    """The effect over control's average; None too when no float holds it."""
    if diff is None or level is None or math.isinf(diff / level):
        return None
    return diff / level


# By simulation


def _simulated(
    request: Request, diffs: Mapping[str, float] | None, designs: Sequence[tuple]
) -> list[Plan]:
    pilot, asked = request.baseline.simulated, (request.test, request.simulate)
    if request.question == "power":
        found = grid.power(pilot, asked[0], diffs, designs, asked[1])
        return [_from_studies(request, one) for one in found]
    plans = []
    for units, cycles in designs:
        size = {"units": units, "cycles": cycles}
        if request.question == "size":
            one = search.size(pilot, asked[0], diffs, request.power, asked[1], **size)
            sought = "units" if units is None else "cycles"
        else:
            down = _down(request)
            one = search.effect(pilot, asked[0], request.power, asked[1], **size, down=down)
            sought = "diff"
        plan = _from_studies(request, one)
        if one.reason is not None:  # what was tried last is in `checked`, and is no answer
            missing = {sought: None}
            arms = {arm: replace(each, **missing) for arm, each in plan.arms.items()}
            plan = replace(plan, arms=arms, **missing)
        plans.append(plan)
    return plans


def _from_studies(request: Request, found: grid.Found) -> Plan:
    """The plan of a simulated design: the arm found least often, and every arm's own."""
    arms = request.baseline.treatments
    known = {"units": found.units, "cycles": found.cycles, "unusable": found.unusable}
    known |= {"alpha": request.test.level, "alternative": request.test.side}
    known |= {"reason": found.reason, "limit": found.limit}
    plans = {}
    for arm in arms:
        one = None if found.arms is None else found.arms[arm]
        plans[arm] = Plan(
            diff=None if found.diff is None else found.diff[arm],
            power=None if one is None else one.power,
            power_lower=None if one is None else one.lower,
            power_upper=None if one is None else one.upper,
            arm=arm,
            **known,
        )
    hardest = plans[arms[0]]
    if found.arms is not None:
        hardest = min(plans.values(), key=lambda plan: plan.power)
    checked = tuple(_from_studies(request, one) for one in found.checked)
    return replace(hardest, arms=plans if len(plans) > 1 else {}, checked=checked)
