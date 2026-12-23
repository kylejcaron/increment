"""Search a switchback pilot for the stores, cycles or effect that reach a target power.

Stage 1 places the answer and is never reported: 256 simulated experiments at each rung of a
doubling ladder, from the smallest size the data checks allow up to the search's ceiling,
bracket the target between the last rung below it and the first at or above it; bisection on
integer sizes at 1,024 experiments then narrows the bracket until its top is within ten percent of its bottom
(or one size above it). Stage 2 is reported: 4,096 experiments, on a stream independent of
stage 1, at no more than three sizes, the placed crossing and about five and fifteen percent
above it, so the top one is very likely attained despite placement noise, with Clopper-Pearson
bounds simultaneous over those sizes and the judged arms. The answer is the smallest stage-2 size
every judged arm attains. The smallest detectable effect is placed and reported the same way on
the effect. The ladder and the bisection rely on power rising with size. Its ceilings (1,000 stores; eight times the pilot's cycles or blocks;
the simulator's window budget) bound the search only, not the designs an analysis accepts.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from statistics import NormalDist
from typing import TYPE_CHECKING, Literal

import numpy as np

from increment.estimation.decision_types import exact_fraction
from increment.power._switchback_guards import (
    _check_target,
    _invalid,
    _search_sign,
    planned_treated_count,
)
from increment.power.switchback import SwitchbackPowerResult, UnavailableReason
from increment.power.switchback_profiles import (
    GridPoint,
    SwitchbackConversionBaseline,
    SwitchbackTrajectoryBaseline,
    _all_attain,
    _ArmPoints,
    _assumption,
    _Baseline,
    _bounds,
    _count,
    _grid_status,
    _shifts,
    _simulate_power,
    _size_axis_refusal,
    _tail_allocation,
    _trajectory_table,
    _TrajectoryTable,
    _treatment_arms,
    _window_budget,
    _window_ceiling,
)
from increment.semantics.assignment import FixedCountOrder

if TYPE_CHECKING:
    from increment.estimation.decision_types import ContrastDecisionProcedure

_PLACEMENT_REPETITIONS = 256
_NARROWING_REPETITIONS = 1024
# Bisection stops once the bracket's top is within this ratio of its bottom.
_BRACKET_RATIO = 1.10
# Stage 2 reports the placed crossing and these multiples of it.
_REPORTED_MULTIPLES = (1.05, 1.15)
_REPORTED_REPETITIONS = 4096
_MC_ERROR = 0.05
_SEED = 0
_MAX_STORES = 1000
_CYCLE_MULTIPLE = 8
_EFFECT_DOUBLINGS = 16
_SMALLEST = 2

_Axis = Literal["units", "cycles", "blocks"]
_LimitKind = Literal["search_bound", "window_budget", "effect_domain"]
_Status = Literal["attained", "undecided", "not_attained", "ceiling_reached"]

_MORE_STORES = "Run a longer pilot or plan with more stores"
_ROUTES: dict[_LimitKind, str] = {
    "search_bound": (
        ". The search stops at this size to keep the answer quick; larger designs are not "
        "refused, and switchback_profile_plan can still simulate them."
    ),
    "window_budget": (
        ". A larger design exceeds the windows one simulated experiment can hold, which bounds "
        "the search, not the designs that can run; use an external design simulation beyond it."
    ),
    "effect_domain": (": no conversion difference inside [0, 1] reaches the target at this size."),
}
# On a shared schedule more stores add no independent blocks, so the advice is more blocks;
# beyond the window budget only an external simulation can hold more.
_SHARED_MORE: dict[_LimitKind, str] = {
    "search_bound": "Run a longer pilot, or simulate more blocks with switchback_profile_plan",
    "window_budget": "Run a longer pilot",
    "effect_domain": "Run a longer pilot, or simulate more blocks with switchback_profile_plan",
}


def _route(kind: _LimitKind, *, shared: bool) -> str:
    return (_SHARED_MORE[kind] if shared else _MORE_STORES) + _ROUTES[kind]


@dataclass(slots=True)
class _Context:
    baseline: _Baseline
    rule: ContrastDecisionProcedure
    judged: tuple[str, ...]
    target: float
    table: _TrajectoryTable | None

    def simulate(
        self,
        units: int,
        cycles: int,
        shifts: Mapping[str, float],
        reps: int,
        rng: np.random.Generator,
    ) -> _ArmPoints:
        return _simulate_power(
            self.baseline,
            self.rule,
            units=units,
            cycles=cycles,
            delta=shifts,
            repetitions=reps,
            rng=rng,
            table=self.table,
        )

    def placement_power(
        self,
        units: int,
        cycles: int,
        shifts: Mapping[str, float],
        rng: np.random.Generator,
        reps: int = _PLACEMENT_REPETITIONS,
    ) -> float:
        counts = self.simulate(units, cycles, shifts, reps, rng)
        return min(counts.arms[arm].rejected for arm in self.judged) / counts.attempts


@dataclass(frozen=True, slots=True)
class _Evaluated:
    """One stage-2 design: its reported points per judged arm and their joint verdict."""

    size: int | float
    units: int
    cycles: int
    points: tuple[GridPoint, ...]
    counts: _ArmPoints

    @property
    def status(self) -> Literal["attained", "undecided", "not_attained"]:
        return _all_attain(p.status for p in self.points)

    @property
    def hardest(self) -> GridPoint:
        return min(self.points, key=lambda p: p.power)


def _context(
    baseline: _Baseline,
    rule: ContrastDecisionProcedure,
    arm: str | None,
    target_power: float,
) -> _Context:
    _check_target(target_power)
    arms = _treatment_arms(baseline) or (baseline.treatment_group,)
    if arm is not None and arm not in arms:
        _invalid(
            "arm",
            "This pilot has no treatment arm with that name.",
            field="arm",
            value=arm,
            reason="unknown_arm",
        )
    table = (
        _trajectory_table(baseline) if isinstance(baseline, SwitchbackTrajectoryBaseline) else None
    )
    return _Context(
        baseline,
        rule,
        arms if arm is None else (arm,),
        float(target_power),
        table,
    )


def _points(
    ctx: _Context,
    *,
    size: int,
    units: int,
    cycles: int,
    shifts: Mapping[str, float],
    counts: _ArmPoints,
    tail: float,
) -> tuple[GridPoint, ...]:
    """Each judged arm's point at one simulated design."""
    points = []
    for arm in ctx.judged:
        tally = counts.arms[arm]
        lower, upper = _bounds(tally.rejected, counts.attempts, tail)
        points.append(
            GridPoint(
                arm=arm,
                n=size,
                delta=shifts[arm],
                attempts=counts.attempts,
                admission_failures=counts.admission_failures,
                zero_se=tally.zero_se,
                decision_failures=tally.decision_failures,
                rejected=tally.rejected,
                power=tally.rejected / counts.attempts,
                power_lower=lower,
                power_upper=upper,
                status=_grid_status(lower=lower, upper=upper, target=ctx.target),
                units=units,
                cycles=cycles,
            )
        )
    return tuple(points)


def _stage_two(
    ctx: _Context,
    designs: Sequence[tuple[int | float, int, int, Mapping[str, float], int]],
    rng: np.random.Generator,
) -> list[_Evaluated]:
    """Simulate each design at full precision; bounds are simultaneous over them all.

    ``designs`` holds (size, units, cycles, per-arm effects, reported n) in reporting order.
    """
    tail = _tail_allocation(_MC_ERROR, len(designs) * len(ctx.judged))
    evaluated = []
    for size, units, cycles, shifts, n in designs:
        counts = ctx.simulate(units, cycles, shifts, _REPORTED_REPETITIONS, rng)
        points = _points(
            ctx, size=n, units=units, cycles=cycles, shifts=shifts, counts=counts, tail=tail
        )
        evaluated.append(_Evaluated(size, units, cycles, points, counts))
    return evaluated


def _streams() -> tuple[np.random.Generator, np.random.Generator]:
    placement, reported = np.random.SeedSequence(_SEED).spawn(2)
    return np.random.default_rng(placement), np.random.default_rng(reported)


@dataclass(frozen=True, slots=True)
class _Outcome:
    """What a search found: its verdict, the design it reports, and the points it shows."""

    status: _Status
    reason: UnavailableReason
    reported: _Evaluated | None
    points: Sequence[GridPoint]
    bracket: tuple[int | float | None, int | float] | None
    limit: tuple[int | float, _LimitKind] | None = None


def _result(
    ctx: _Context,
    outcome: _Outcome,
    *,
    n: int | None,
    df: int | None,
    delta: tuple[float | None, UnavailableReason],
    mde: tuple[float | None, UnavailableReason],
    size_axis: _Axis | None,
    cycles: int,
) -> SwitchbackPowerResult:
    reported, reason, limit = outcome.reported, outcome.reason, outcome.limit
    hardest = None if reported is None else reported.hardest
    counts = None if reported is None else reported.counts
    admission = (
        None if counts is None else (counts.attempts - counts.admission_failures) / counts.attempts
    )
    return SwitchbackPowerResult(
        power_kind="model_based_joint_admission_and_rejection",
        baseline=ctx.baseline,
        procedure=ctx.rule,
        n=n,
        df=df,
        delta=delta[0],
        standard_error=None,
        power=None if hardest is None else hardest.power,
        mde_abs=mde[0],
        admission_probability=admission,
        mde_relative=None,
        relative_bounds_probability=None,
        n_unavailable_reason=reason if n is None else None,
        df_unavailable_reason=reason if df is None else None,
        delta_unavailable_reason=delta[1] if delta[0] is None else None,
        standard_error_unavailable_reason="not_requested",
        power_unavailable_reason=reason if hardest is None else None,
        mde_unavailable_reason=mde[1] if mde[0] is None else None,
        admission_probability_unavailable_reason=reason if admission is None else None,
        mde_relative_unavailable_reason="not_requested",
        relative_bounds_probability_unavailable_reason="not_requested",
        status=outcome.status,
        power_lower=None if hardest is None else hardest.power_lower,
        power_upper=None if hardest is None else hardest.power_upper,
        bracket=outcome.bracket,
        points=tuple(outcome.points),
        size_axis=size_axis,
        assumption=_assumption(ctx.baseline, cycles),
        route=(
            None
            if limit is None
            else _route(limit[1], shared=ctx.baseline.planning_grain == "shared_block")
        ),
        limit=None if limit is None else limit[0],
        limit_kind=None if limit is None else limit[1],
    )


def _favorable(rule: ContrastDecisionProcedure, effect: float) -> bool:
    distance = Fraction(effect) - Fraction(rule.null_abs)
    return not (
        distance == 0
        or (rule.alternative == "greater" and distance < 0)
        or (rule.alternative == "less" and distance > 0)
    )


def _size_axis(
    baseline: _Baseline, units: int | None, cycles: int | None
) -> tuple[_Axis, int, int]:
    """The searched axis and the design at size one: (axis, units, cycles)."""
    if baseline.planning_grain == "shared_block":
        if units is not None or cycles is not None:
            _size_axis_refusal(
                "A shared schedule runs its whole roster and is sized in blocks.",
                field="units" if units is not None else "cycles",
                value=units if units is not None else cycles,
                route="Drop units= and cycles=; the answer is the number of blocks.",
            )
        return "blocks", len(baseline.roster), 1
    if units is not None and cycles is not None:
        _size_axis_refusal(
            "Fix stores or cycles, not both: the search answers the other one.",
            field="units/cycles",
            value=(units, cycles),
            route=(
                "Pass units= for the cycles each store needs, or cycles= for the stores needed."
            ),
        )
    if units is not None:
        return "cycles", _count(units, "units", _SMALLEST), 1
    fixed = baseline.cycles_per_unit if cycles is None else _count(cycles, "cycles", 1)
    return "units", 1, fixed


def _design(axis: _Axis, size: int, units: int, cycles: int) -> tuple[int, int]:
    if axis == "cycles":
        return units, size
    if axis == "units":
        return size, cycles
    return units, size


def search_required_size(
    baseline: _Baseline,
    rule: ContrastDecisionProcedure,
    *,
    delta: float | Mapping[str, float],
    target_power: float,
    arm: str | None,
    units: int | None,
    cycles: int | None,
) -> SwitchbackPowerResult:
    """Smallest stores (or cycles per store, or blocks) every judged arm attains at ``delta``.

    ``units`` fixes the stores and answers in cycles per store; ``cycles`` fixes the cycles and
    answers in stores; neither keeps the pilot's cycles. A shared schedule answers in blocks.
    """
    ctx = _context(baseline, rule, arm, target_power)
    axis, fixed_units, fixed_cycles = _size_axis(baseline, units, cycles)
    shifts = _shifts(baseline, delta)
    reported_delta = None if isinstance(delta, Mapping) and arm is None else shifts[ctx.judged[0]]

    def done(outcome: _Outcome, cycles: int, n: int | None = None) -> SwitchbackPowerResult:
        df = None if n is None else (fixed_units - 1 if axis == "cycles" else n - 1)
        return _result(
            ctx,
            outcome,
            n=n,
            df=df,
            delta=(reported_delta, "not_requested"),
            mde=(None, "not_requested"),
            size_axis=axis,
            cycles=cycles,
        )

    if not all(_favorable(rule, shifts[name]) for name in ctx.judged):
        return done(
            _Outcome("not_attained", "non_favorable_effect", None, (), None),
            _design(axis, _SMALLEST, fixed_units, fixed_cycles)[1],
        )
    _window_budget(baseline, *_design(axis, _SMALLEST, fixed_units, fixed_cycles), _SMALLEST)
    bound = _MAX_STORES if axis == "units" else _CYCLE_MULTIPLE * baseline.cycles_per_unit
    window = _window_ceiling(baseline, fixed_units, fixed_cycles, axis)
    ceiling, kind = (window, "window_budget") if window < bound else (bound, "search_bound")
    ceiling = max(ceiling, _SMALLEST)
    placement, reported = _streams()
    low: int | None = None
    high: int | None = None
    size = _SMALLEST
    while True:
        design = _design(axis, size, fixed_units, fixed_cycles)
        if ctx.placement_power(*design, shifts, placement) >= ctx.target:
            high = size
            break
        low = size
        if size >= ceiling:
            break
        size = min(2 * size, ceiling)
    if high is None:
        return done(
            _Outcome("ceiling_reached", "unattained", None, (), None, (ceiling, kind)),
            _design(axis, ceiling, fixed_units, fixed_cycles)[1],
        )

    def attains(size: int) -> bool:
        design = _design(axis, size, fixed_units, fixed_cycles)
        power = ctx.placement_power(*design, shifts, placement, _NARROWING_REPETITIONS)
        return power >= ctx.target

    low, high = _narrow_sizes(low, high, attains=attains)
    sizes = _reported_sizes(high, ceiling)
    evaluated = _stage_two(
        ctx,
        [(s, *_design(axis, s, fixed_units, fixed_cycles), shifts, s) for s in sizes],
        reported,
    )
    points = sorted((p for e in evaluated for p in e.points), key=lambda p: (p.n, p.arm))
    answer = next((e for e in evaluated if e.status == "attained"), None)
    if answer is not None:
        return done(
            _Outcome("attained", "unattained", answer, points, (low, high)),
            answer.cycles,
            int(answer.size),
        )
    best = _best(evaluated)
    return done(_Outcome(best.status, "unattained", best, points, (low, high)), best.cycles)


def _narrow_sizes(
    low: int | None, high: int, *, attains: Callable[[int], bool]
) -> tuple[int | None, int]:
    """Bisect a bracket until its top is at most max(low + 1, ceil(1.1 × low))."""
    while low is not None and high > max(low + 1, math.ceil(_BRACKET_RATIO * low)):
        middle = (low + high) // 2
        if attains(middle):
            high = middle
        else:
            low = middle
    return low, high


def _reported_sizes(high: int, ceiling: int) -> list[int]:
    """The placed crossing and sizes about 5% and 15% above it, each a step apart."""
    sizes = [high]
    for multiple in _REPORTED_MULTIPLES:
        size = max(sizes[-1] + 1, math.ceil(multiple * high))
        if size > ceiling:
            break
        sizes.append(size)
    return sizes


def _best(evaluated: Sequence[_Evaluated]) -> _Evaluated:
    return max(evaluated, key=lambda e: e.hardest.power)


def _placement_step(
    baseline: _Baseline, rule: ContrastDecisionProcedure, units: int, cycles: int, target: float
) -> float:
    """(z(1 - alpha') + z(power)) × sigma × sqrt(2 / windows per arm), from the pilot alone."""
    k = baseline.assignment.periods_per_cycle
    if isinstance(baseline, SwitchbackConversionBaseline):
        p = baseline.untreated_risk
        sigma = math.sqrt(p * (1 - p)) or 0.5
        rows = len(baseline.roster) if baseline.planning_grain == "shared_block" else cycles
    else:
        values = np.array(
            [[[float(v) for v in row] for row in rep] for rep in baseline.profiles], dtype=float
        )
        if baseline.planning_grain == "shared_block":
            values = values.mean(axis=1, keepdims=True)
        centered = values - values.mean(axis=-1, keepdims=True)
        with np.errstate(over="ignore", invalid="ignore"):
            sigma = float(np.sqrt(np.mean(centered**2) * k / max(k - 1, 1)))
        rows = 1 if baseline.planning_grain == "shared_block" else cycles
    replicates = cycles if baseline.planning_grain == "shared_block" else units
    seq = baseline.assignment.sequence
    counts = [1]
    if isinstance(seq, FixedCountOrder):
        treated = seq.treated_periods
        counts = (
            list(treated.values())
            if isinstance(treated, dict)
            else [planned_treated_count(treated)]
        )
    per_arm = min(min(counts), k - sum(counts))
    tail = rule.alpha / 2 if rule.alternative == "two-sided" else rule.alpha
    normal = NormalDist()
    z = normal.inv_cdf(1 - tail) + normal.inv_cdf(target)
    step = z * sigma * math.sqrt(2 / (replicates * rows * max(per_arm, 1)))
    return step if math.isfinite(step) and step > 0 else 1.0


def _effect_cap(baseline: _Baseline, rule: ContrastDecisionProcedure, sign: int) -> float | None:
    """The largest step from the null that keeps a conversion risk inside [0, 1]."""
    if not isinstance(baseline, SwitchbackConversionBaseline):
        return None
    p0, null = exact_fraction(baseline.untreated_risk), exact_fraction(rule.null_abs)
    step = float(1 - p0 - null if sign > 0 else p0 + null)
    while step > 0 and not 0 <= p0 + exact_fraction(rule.null_abs + sign * step) <= 1:
        step = math.nextafter(step, 0.0)
    return step


def search_minimum_detectable_effect(
    baseline: _Baseline,
    rule: ContrastDecisionProcedure,
    *,
    n: int,
    cycles: int | None,
    target_power: float,
    arm: str | None,
) -> SwitchbackPowerResult:
    """Smallest favorable effect every judged arm attains with ``n`` stores (or blocks).

    ``cycles`` fixes each store's cycles (the pilot's by default); a shared schedule refuses it.
    The ladder doubles the effect from a placement value read off the pilot's spread.
    """
    ctx = _context(baseline, rule, arm, target_power)
    n = _count(n, "n", _SMALLEST)
    if baseline.planning_grain == "shared_block":
        if cycles is not None:
            _size_axis_refusal(
                "A shared schedule's size is its blocks; it fixes no cycles per store.",
                field="cycles",
                value=cycles,
                route="Drop cycles= and pass the blocks as n.",
            )
        units, design_cycles = len(baseline.roster), n
    else:
        design_cycles = baseline.cycles_per_unit if cycles is None else _count(cycles, "cycles", 1)
        units = n
    _window_budget(baseline, units, design_cycles, n)
    sign, null = _search_sign(rule), rule.null_abs

    def shifts(step: float) -> dict[str, float]:
        return dict.fromkeys(
            _treatment_arms(baseline) or (baseline.treatment_group,), null + sign * step
        )

    def done(outcome: _Outcome, mde: float | None = None) -> SwitchbackPowerResult:
        return _result(
            ctx,
            outcome,
            n=n,
            df=n - 1,
            delta=(mde, outcome.reason),
            mde=(mde, outcome.reason),
            size_axis=None,
            cycles=design_cycles,
        )

    cap = _effect_cap(baseline, rule, sign)
    if cap is not None and cap <= 0:
        return done(_Outcome("not_attained", "effect_outside_domain", None, (), None))
    placement, reported = _streams()

    def attains(step: float, reps: int = _PLACEMENT_REPETITIONS) -> bool:
        power = ctx.placement_power(units, design_cycles, shifts(step), placement, reps)
        return power >= ctx.target

    step = _placement_step(baseline, rule, units, design_cycles, ctx.target)
    if cap is not None:
        step = min(step, cap)
    low: float | None = None
    high: float | None = None
    if attains(step):
        high = step
        for _ in range(_EFFECT_DOUBLINGS):
            smaller = step / 2
            if smaller <= 0 or not attains(smaller):
                low = smaller if smaller > 0 else None
                break
            high = step = smaller
    else:
        low = step
        for _ in range(_EFFECT_DOUBLINGS):
            larger = 2 * step if cap is None else min(2 * step, cap)
            if larger == step:
                break
            if attains(larger):
                high = larger
                break
            low = step = larger
    if high is None:
        kind: Literal["effect_domain", "search_bound"] = (
            "effect_domain" if cap is not None and step >= cap else "search_bound"
        )
        return done(
            _Outcome("ceiling_reached", "unattained", None, (), None, (null + sign * step, kind))
        )
    while low is not None and high > _BRACKET_RATIO * low:
        middle = (low + high) / 2
        if attains(middle, _NARROWING_REPETITIONS):
            high = middle
        else:
            low = middle
    steps = sorted(
        {high, *(m * high if cap is None else min(m * high, cap) for m in _REPORTED_MULTIPLES)}
    )
    evaluated = _stage_two(ctx, [(s, units, design_cycles, shifts(s), n) for s in steps], reported)
    points = [p for e in evaluated for p in e.points]
    bracket = (None if low is None else null + sign * low, null + sign * high)
    answer = next((e for e in evaluated if e.status == "attained"), None)
    if answer is not None:
        return done(
            _Outcome("attained", "unattained", answer, points, bracket), null + sign * answer.size
        )
    best = _best(evaluated)
    return done(_Outcome(best.status, "unattained", best, points, bracket))


__all__ = ["search_minimum_detectable_effect", "search_required_size"]
