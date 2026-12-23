"""Model-conditioned rejection probabilities for fixed-horizon switchbacks.

With m of K positions treated, a replicate contributes the treated mean minus
control mean, averaged over all its cycles (unit) or roster members (block).
A constant shift adds exactly delta to this contrast. Resample complete
untreated profiles, fitted as Yobs - Z * delta_ref, then redraw the schedule.
A unit planned for a different number of cycles than the pilot ran draws each
cycle whole, with replacement, from its own pilot cycles: this assumes a unit's
cycles are exchangeable and drops serial dependence across cycles.
For conversion instead draw independent retained-window indicators given arm,
with risks p0 and p0 + delta in [0, 1], using the shortest round-trip decimal
representations of the declared risk and effect. Paired laws keep their order weights.
Neither model corrects residual carryover. In particular the Bernoulli model
ignores serial dependence and common shocks: use external design simulation if
these matter. Confidence bounds cover Monte Carlo error conditional on the
model, not pilot fitting error, test size, or a continuous-grid minimum.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence, Sized
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import product
from typing import TYPE_CHECKING, Annotated, Any, Literal, NoReturn, cast

import numpy as np
from numpy.typing import ArrayLike
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from scipy.special import betainccinv, betaincinv
from scipy.stats import binomtest

from increment._literals import Backend, default_frame_backend
from increment._switchback_draw import MAX_ATTEMPTS, draw_arm_labels
from increment._unit_cycle import (
    _fixed_count_moments,
    _fixed_count_t_test,
    _float_outward,
    unit_cycle_admission_outcome,
)
from increment.errors import CodedModel, InvalidRequestError
from increment.estimation._tails import student_t_isf, tail_isf
from increment.estimation.decision_types import ContrastDecisionProcedure, exact_fraction
from increment.power._planning_rule import planning_procedure
from increment.power._switchback_guards import _invalid, planned_treated_count
from increment.power._validation import _as_count
from increment.power.switchback import (
    SwitchbackBaseline,
    SwitchbackPowerResult,
    _window_law_refusal,
)
from increment.semantics.assignment import (
    BernoulliWindowOrder,
    FixedCountOrder,
    SwitchbackAssignment,
)
from increment.semantics.unit_cycle import UnitCycleTApproximation

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame

    from increment._metric_specs import MetricsArg
    from increment.semantics.models import AnalysisPlan, Metric

# Bound simulated window arrays independently of the requested number of draws.
_MAX_WINDOWS = 262_144
_MAX_CELLS = 4096


class _Frozen(CodedModel, BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")


class _ProfileBaseline(_Frozen):
    assignment: SwitchbackAssignment
    metric: str = Field(min_length=1)
    control_group: str = Field(min_length=1)
    treatment_group: str = Field(min_length=1)
    roster: tuple[str, ...] = Field(min_length=1)
    cycles_per_unit: int = Field(ge=1, strict=True)
    delta_ref: float | dict[str, float] = 0.0
    identifying_assumption: Literal["no_residual_carryover_after_discarded_steps"] = (
        "no_residual_carryover_after_discarded_steps"
    )

    @field_validator("assignment", mode="before")
    @classmethod
    def _copy_assignment(cls, value: object) -> object:
        return value.model_dump() if isinstance(value, SwitchbackAssignment) else value

    @field_validator("delta_ref", mode="before")
    @classmethod
    def _finite_shifts(cls, value: object) -> object:
        for shift in value.values() if isinstance(value, Mapping) else (value,):
            _finite(shift, "delta_ref")
        return value

    @model_validator(mode="after")
    def _metadata(self):
        if self.control_group == self.treatment_group:
            _invalid("baseline", "Control and treatment must have distinct names.")
        if any(not key.strip() for key in self.roster) or self.roster != tuple(
            sorted(set(self.roster))
        ):
            _invalid("roster", "List distinct nonempty roster names in sorted order.")
        if isinstance(self.delta_ref, dict):
            _arm_shifts(self.assignment.sequence, self.treatment_group, self.delta_ref)
        return self

    @property
    def planning_grain(self) -> Literal["unit", "shared_block"]:
        return (
            "unit" if self.assignment.sequence.independence_unit == "unit_cycle" else "shared_block"
        )


@dataclass(frozen=True, slots=True)
class _Pilot:
    roster: tuple[str, ...]
    y: np.ndarray
    z: np.ndarray
    arms: dict[str, np.ndarray]


def _total(value: Any) -> Fraction:
    # Fraction's Rational path keeps a NumPy integer's fixed-width numerator.
    # Convert native array scalars before doing any exact arithmetic.
    return Fraction(value.item() if isinstance(value, np.generic) else value)


def _arm_names(sequence: object) -> tuple[str, ...] | None:
    """Sorted treatment arms of a several-arm fixed-count schedule, or None for one group."""
    if (
        isinstance(sequence, FixedCountOrder)
        and isinstance(sequence.treated_periods, dict)
        and len(sequence.treated_periods) > 1
    ):
        return tuple(sorted(sequence.treated_periods))
    return None


def _indicator_arrays(
    treated: ArrayLike | Mapping[str, ArrayLike], arms: tuple[str, ...] | None, treatment_group: str
) -> dict[str, ArrayLike]:
    if arms is None:
        if isinstance(treated, Mapping):
            _invalid(
                "baseline", "Give one indicator array for the treatment group.", field="treated"
            )
        return {treatment_group: treated}
    per_arm = treated if isinstance(treated, Mapping) else None
    if per_arm is None or set(per_arm) != set(arms):
        _invalid("baseline", "Give one indicator array per treatment arm.", field="treated")
    mapping = cast("Mapping[str, ArrayLike]", per_arm)
    return {arm: mapping[arm] for arm in arms}


def _arm_shifts(
    sequence: object, treatment_group: str, delta_ref: float | Mapping[str, float]
) -> dict[str, Fraction]:
    arms = _arm_names(sequence)
    if arms is None:
        if isinstance(delta_ref, Mapping):
            _invalid("delta", "Give one fitted shift for the treatment group.", field="delta_ref")
        return {treatment_group: Fraction(_finite(delta_ref, "delta_ref"))}
    per_arm = delta_ref if isinstance(delta_ref, Mapping) else None
    if per_arm is None or set(per_arm) != set(arms):
        _invalid("delta", "Give one fitted shift per treatment arm.", field="delta_ref")
    mapping = cast("Mapping[str, float]", per_arm)
    return {arm: Fraction(_finite(mapping[arm], "delta_ref")) for arm in arms}


def _pilot(
    assignment: SwitchbackAssignment,
    roster: Sequence[str],
    observed: ArrayLike,
    treated: ArrayLike | Mapping[str, ArrayLike],
    treatment_group: str,
) -> _Pilot:
    if not isinstance(assignment, SwitchbackAssignment):
        _invalid("baseline", "Provide a switchback assignment with its window.")
    assignment = SwitchbackAssignment.model_validate(assignment.model_dump())
    seq = assignment.sequence
    arms = _arm_names(seq)
    indicators = _indicator_arrays(treated, arms, treatment_group)
    if isinstance(seq, FixedCountOrder) and isinstance(seq.treated_periods, dict) and arms:
        counts = {arm: seq.treated_periods[arm] for arm in arms}
    elif isinstance(seq, FixedCountOrder):
        counts = {treatment_group: planned_treated_count(seq.treated_periods)}
    else:
        counts = {treatment_group: 1}
    try:
        # Object dtype preserves integer totals and exact rationals across heterogeneous rows.
        y = np.asarray(observed, dtype=object)
        masks = {name: np.asarray(value) for name, value in indicators.items()}
    except (TypeError, ValueError, OverflowError):
        _invalid("baseline", "Provide complete rectangular unit by cycle by position arrays.")
    if seq.scheme == "bernoulli_window":
        _window_law_refusal()
    if (
        y.ndim != 3
        or min(y.shape) < 1
        or y.shape[2] != assignment.periods_per_cycle
        or any(mask.shape != y.shape for mask in masks.values())
    ):
        _invalid("baseline", "Pilot arrays must match on unit, cycle and every assigned position.")
    if (
        isinstance(roster, str)
        or len(roster) != len(y)
        or any(not isinstance(r, str) for r in roster)
    ):
        _invalid("roster", "Give one unit name per pilot trajectory in the same order.")
    if any(not np.isin(mask, (0, 1)).all() for mask in masks.values()):
        _invalid("baseline", "Pilot assignments must be complete zero/one indicators.")
    masks = {name: mask.astype(bool) for name, mask in masks.items()}
    total = np.sum(list(masks.values()), axis=0, dtype=np.intp)
    if (total > 1).any():
        _invalid("baseline", "Pilot arms must not share a position.")
    z = total.astype(bool)
    if any(not (mask.sum(axis=2) == counts[name]).all() for name, mask in masks.items()):
        _invalid("baseline", "Pilot treatment counts differ from the declared schedule.")
    shared = seq.independence_unit == "shared_block"
    if shared and any(not (mask == mask[0]).all() for mask in masks.values()):
        _invalid("baseline", "All pilot roster members must follow the shared block schedule.")
    if (y.shape[1] if shared else len(y)) < 2:
        _invalid("baseline", "The pilot must contain at least two independent units or blocks.")
    if seq.scheme == "fixed_count":
        # Each arm needs support against control at every position the pair occupies.
        control = ~z
        periods = y.shape[2]
        for mask in masks.values():
            arm_draws = mask[0] if shared else mask.reshape(-1, periods)
            control_draws = control[0] if shared else control.reshape(-1, periods)
            occupied = (arm_draws | control_draws).any(axis=0)
            supported = arm_draws.any(axis=0) & control_draws.any(axis=0)
            if not (supported | ~occupied).all():
                _invalid("baseline", "Pilot assignments must expose each position to both arms.")
    else:
        draws = z[0] if shared else z.reshape(-1, y.shape[2])
        if not _paired_admission(
            np.sum(draws[:, 1]), len(draws), seq.probability_ct, shared=shared
        ):
            _invalid("baseline", "The pilot order split is not admitted by the paired schedule.")
    order = sorted(range(len(roster)), key=roster.__getitem__)
    return _Pilot(
        tuple(roster[i] for i in order),
        y[order],
        z[order],
        {name: mask[order] for name, mask in masks.items()},
    )


class SwitchbackTrajectoryBaseline(_ProfileBaseline):
    """Whole untreated trajectories on a uniform fixed-count schedule.

    Profiles are unit × cycle × position for independent orders, or block ×
    sorted roster × position for shared orders. Rational window totals preserve
    small changes at large offsets in the portable declaration.
    """

    aggregation: Literal["sum"] = "sum"
    estimand: Literal["retained_window_total_difference"] = "retained_window_total_difference"
    effect_model: Literal["constant_additive_whole_profiles"] = "constant_additive_whole_profiles"
    profile_source: Literal["specified", "pilot_estimated"] = "specified"
    profiles: tuple[tuple[tuple[Fraction, ...], ...], ...]

    @model_validator(mode="after")
    def _shape(self):
        if isinstance(self.assignment.sequence, BernoulliWindowOrder):
            _window_law_refusal()
        if self.assignment.sequence.scheme != "fixed_count":
            _invalid("baseline", "Use the paired moment planner for paired mean outcomes.")
        a, b = len(self.roster), self.cycles_per_unit
        if self.planning_grain == "shared_block":
            a, b = b, a
        if len(self.profiles) != a or any(
            len(rep) != b or any(len(row) != self.assignment.periods_per_cycle for row in rep)
            for rep in self.profiles
        ):
            _invalid(
                "baseline", "Complete profiles must match the roster, cycle and position counts."
            )
        return self

    @classmethod
    def from_pilot(
        cls,
        *,
        assignment: SwitchbackAssignment,
        metric: str,
        control_group: str,
        treatment_group: str,
        roster: Sequence[str],
        observed: ArrayLike,
        treated: ArrayLike | Mapping[str, ArrayLike],
        delta_ref: float | Mapping[str, float],
    ) -> SwitchbackTrajectoryBaseline:
        """Remove each treatment arm's fitted shift from its assigned period totals."""
        data = _pilot(assignment, roster, observed, treated, treatment_group)
        shifts = _arm_shifts(assignment.sequence, treatment_group, delta_ref)
        # Each treated position carries its own arm's shift; control positions carry none.
        cells = np.zeros(data.y.shape, dtype=object)
        for name, mask in data.arms.items():
            cells[mask] = shifts[name]
        rows = data.y
        if assignment.sequence.independence_unit == "shared_block":
            rows, cells = rows.swapaxes(0, 1), cells.swapaxes(0, 1)
        try:
            profiles = tuple(
                tuple(
                    tuple(_total(v) - s for v, s in zip(row, shift_row, strict=True))
                    for row, shift_row in zip(rep, shift_rep, strict=True)
                )
                for rep, shift_rep in zip(rows, cells, strict=True)
            )
        except (ValueError, TypeError, OverflowError, ZeroDivisionError):
            _invalid("baseline", "Pilot retained totals must be finite numbers.")
        return cls(
            assignment=assignment,
            metric=metric,
            control_group=control_group,
            treatment_group=treatment_group,
            roster=data.roster,
            cycles_per_unit=data.y.shape[1],
            delta_ref=delta_ref,
            profiles=profiles,
            profile_source="pilot_estimated",
        )


class SwitchbackConversionBaseline(_ProfileBaseline):
    """Bernoulli risk of any event in a retained window (not per observation step)."""

    aggregation: Literal["any"] = "any"
    estimand: Literal["retained_window_conversion_difference"] = (
        "retained_window_conversion_difference"
    )
    effect_model: Literal["bernoulli_retained_window"] = "bernoulli_retained_window"
    dependence: Literal["independent_windows_and_roster_units_given_arm"] = (
        "independent_windows_and_roster_units_given_arm"
    )
    untreated_risk: float = Field(ge=0, le=1, allow_inf_nan=False)
    risk_source: Literal["specified", "pilot_estimated"] = "specified"

    @classmethod
    def from_pilot(
        cls,
        *,
        assignment: SwitchbackAssignment,
        metric: str,
        control_group: str,
        treatment_group: str,
        roster: Sequence[str],
        observed: ArrayLike,
        treated: ArrayLike | Mapping[str, ArrayLike],
        delta_ref: float | Mapping[str, float],
    ) -> SwitchbackConversionBaseline:
        """Estimate p0 as sum(I_control Y / pi_control) / sum(I_control / pi_control)."""
        data = _pilot(assignment, roster, observed, treated, treatment_group)
        # Untreated risk comes from control positions, so the fitted shifts are checked, not removed.
        _arm_shifts(assignment.sequence, treatment_group, delta_ref)
        if not np.isin(data.y, (0, 1)).all():
            _invalid(
                "baseline", "Conversion observations must be retained-window binary indicators."
            )
        hits = data.y.astype(bool) & ~data.z
        seq = assignment.sequence
        if seq.scheme == "bernoulli_window":
            _window_law_refusal()
        if seq.scheme == "fixed_count":
            risk = int(hits.sum()) / int((~data.z).sum())
        else:
            p = Fraction(seq.probability_ct)
            control_counts = (~data.z).sum(axis=(0, 1)).tolist()
            successes = hits.sum(axis=(0, 1)).tolist()
            # The control probabilities at the first and second positions are p and 1-p.
            q = 1 - p
            risk = float(
                (successes[0] * q + successes[1] * p)
                / (control_counts[0] * q + control_counts[1] * p)
            )
        return cls(
            assignment=assignment,
            metric=metric,
            control_group=control_group,
            treatment_group=treatment_group,
            roster=data.roster,
            cycles_per_unit=data.y.shape[1],
            delta_ref=delta_ref,
            untreated_risk=risk,
            risk_source="pilot_estimated",
        )


type _Baseline = Annotated[
    SwitchbackTrajectoryBaseline | SwitchbackConversionBaseline, Field(discriminator="effect_model")
]


def _finite(value: object, field: str) -> float:
    if not isinstance(value, (int, float, np.integer, np.floating)) or isinstance(value, bool):
        _invalid("delta", "Provide a finite numeric value.", field=field, value=value)
    try:
        result = float(value)
    except OverflowError:
        _invalid("delta", "The value is outside binary64 range.", field=field, value=value)
    if not math.isfinite(result):
        _invalid("delta", "Provide a finite numeric value.", field=field, value=value)
    return result


def _count(value: object, field: str, minimum: int) -> int:
    result = _as_count(value)
    if result is None or result < minimum:
        _invalid(
            "n", f"{field} must be an integer of at least {minimum}.", field=field, value=value
        )
    return result


def _check_binding(b: _Baseline, p: ContrastDecisionProcedure) -> None:
    if b.metric != p.metric or p.forecast_column is not None:
        _invalid("plan", "Use the same unadjusted metric as the pilot.")
    if b.planning_grain == "shared_block":
        if p.reference is not None:
            _invalid("plan", "A shared block uses its block-t reference, not a unit reference.")
    elif not isinstance(p.reference, UnitCycleTApproximation):
        _invalid(
            "plan",
            "The plan analyses this metric without the unit-t approximation this model plans "
            "with, as it does for a ratio.",
        )


def _risks(b: SwitchbackConversionBaseline, delta: float) -> tuple[Fraction, Fraction]:
    p0 = exact_fraction(b.untreated_risk)
    p1 = p0 + exact_fraction(delta)
    if not 0 <= p1 <= 1:
        _invalid(
            "delta",
            "The untreated risk plus the proposed risk difference must be in [0, 1].",
            field="untreated_risk/delta",
            value=(b.untreated_risk, delta),
        )
    return p0, p1


@lru_cache(maxsize=2048)
def _paired_count(count: int, draws: int, p: float, *, shared: bool) -> bool:
    if shared:
        if count == 0 or count == draws:
            return False
        p_value = float(binomtest(count, draws, p).pvalue)
        return math.isfinite(p_value) and p_value >= 1e-6
    try:
        return unit_cycle_admission_outcome(draws, p, count)
    except InvalidRequestError as exc:
        if exc.code != "unit_cycle.numerical":
            raise
        return False


def _paired_admission(counts: Any, draws: int, p: float, *, shared: bool) -> np.ndarray:
    values, inverse = np.unique(counts, return_inverse=True)
    admitted = np.array([_paired_count(int(k), draws, p, shared=shared) for k in values])
    return admitted[inverse].reshape(np.shape(counts))


def _admission(b: _Baseline, z: np.ndarray) -> np.ndarray:
    # z is attempts × independent replicates × assignment draws × positions.
    seq = b.assignment.sequence
    if seq.scheme == "bernoulli_window":
        _window_law_refusal()
    if seq.scheme == "fixed_count":
        return np.all(z.any(axis=(1, 2)) & ~z.all(axis=(1, 2)), axis=-1)
    return _paired_admission(
        z[..., 1].sum(axis=(1, 2)),
        z.shape[1] * z.shape[2],
        seq.probability_ct,
        shared=b.planning_grain == "shared_block",
    )


def _bernoulli(rng: np.random.Generator, p: Fraction, size: int) -> np.ndarray:
    """Compare uniform 64-bit limbs to p; refine only an unresolved equal prefix."""
    if p in (0, 1):
        return np.full(size, bool(p))
    numerator, denominator = p.as_integer_ratio()
    threshold, remainder = divmod(numerator << 64, denominator)
    bits = rng.bit_generator.random_raw(size)
    result = bits < np.uint64(threshold)
    if remainder:
        ties = bits == np.uint64(threshold)
        count = int(ties.sum())
        if count:
            result[ties] = _bernoulli(rng, Fraction(remainder, denominator), count)
    return result


def _assignments(b: _Baseline, rng: np.random.Generator, batch: int, n: int, g: int) -> np.ndarray:
    """Treated indicators shaped ``batch × n × g × k``: n replicates of g cycles each."""
    k = b.assignment.periods_per_cycle
    shape = (batch, n, g, k)
    seq = b.assignment.sequence
    if seq.scheme == "bernoulli_window":
        _window_law_refusal()
    if seq.scheme == "fixed_count":
        # Generator.permuted independently shuffles each slice, without floating rank/tie bias.
        m = planned_treated_count(seq.treated_periods)
        return rng.permuted(np.broadcast_to(np.arange(k) < m, shape), axis=-1)
    ct = _bernoulli(rng, Fraction(seq.probability_ct), batch * n * g).reshape(shape[:-1])
    return np.stack((~ct, ct), axis=-1)


_WORD_BLOCK = 4096
# Arrangement tables cover at most this many arrangements; larger designs draw one at a time.
_ARRANGEMENT_TABLE_LIMIT = 4096
# Mirrors the draw space of increment._switchback_draw: rejection-sampled uniform 64-bit words.
_WORD_SCALE = 2**64


def _uniform_words(rng: np.random.Generator) -> Iterator[int]:
    """Uniform 64-bit words from ``rng``, drawn in blocks and consumed one at a time."""
    while True:
        yield from rng.bit_generator.random_raw(_WORD_BLOCK).tolist()


def _arrangement_count(counts: dict[str, int]) -> int:
    """Distinct arrangements of the labels in ``counts`` over ``sum(counts)`` positions."""
    return math.factorial(sum(counts.values())) // math.prod(
        math.factorial(c) for c in counts.values()
    )


@lru_cache(maxsize=64)
def _arrangement_codes(
    counts: tuple[tuple[str, int], ...], control: str, positions: int
) -> np.ndarray:
    """Arm code per position of every arrangement, indexed as ``draw_arm_labels`` indexes them.

    Word ``i`` below the arrangement count selects arrangement ``i``, so each row is read off
    the public sampler rather than a second copy of its ordering.
    """
    code = {arm: i for i, (arm, _) in enumerate(counts)}
    table = np.empty((_arrangement_count(dict(counts)), positions), dtype=np.uint8)
    for index in range(table.shape[0]):
        labels = draw_arm_labels(iter((index,)), dict(counts), control, positions=positions)
        table[index] = [code[label] for label in labels]
    return table


def _uniform_arrangements(rng: np.random.Generator, arrangements: int, cycles: int) -> np.ndarray:
    """Arrangement index per cycle: the first words below the draw limit, in stream order."""
    limit = (_WORD_SCALE // arrangements) * arrangements
    picked: list[np.ndarray] = []
    have = 0
    while have < cycles:
        words = rng.bit_generator.random_raw(cycles - have + 16)
        if limit < _WORD_SCALE:
            words = words[words < np.uint64(limit)]
        picked.append(words)
        have += words.size
    return (np.concatenate(picked)[:cycles] % np.uint64(arrangements)).astype(np.intp)


def _multi_arm_assignments(
    b: _Baseline, rng: np.random.Generator, batch: int, n: int, g: int
) -> dict[str, np.ndarray]:
    """Per treatment arm, a boolean mask shaped ``batch × n × g × k`` under the multi-arm schedule.

    Each unit-cycle (or shared block) takes one arrangement of the per-arm counts, uniform over
    the distinct arrangements, as ``increment.switchback.multi_arm_schedule.v1`` draws it. The
    planner has no unit identity, so cycles read the next words of ``rng`` in order.
    """
    seq = b.assignment.sequence
    if not isinstance(seq, FixedCountOrder) or not isinstance(seq.treated_periods, dict):
        _invalid(
            "baseline",
            "Several-arm profiles need per-arm fixed treated counts.",
            field="assignment",
            reason="per_arm_counts",
        )
    per_arm = dict(sorted(seq.treated_periods.items()))
    control = b.control_group
    k = b.assignment.periods_per_cycle
    counts = dict(sorted({**per_arm, control: k - sum(per_arm.values())}.items()))
    cycles = batch * n * g
    arrangements = _arrangement_count(counts)
    if arrangements <= _ARRANGEMENT_TABLE_LIMIT:
        table = _arrangement_codes(tuple(counts.items()), control, k)
        code = {arm: i for i, arm in enumerate(counts)}
        codes = table[_uniform_arrangements(rng, arrangements, cycles)].reshape(batch, n, g, k)
        return {arm: codes == code[arm] for arm in per_arm}
    words = _uniform_words(rng)
    labels = np.array(
        [draw_arm_labels(words, counts, control, positions=k) for _ in range(cycles)]
    ).reshape(batch, n, g, k)
    return {arm: labels == arm for arm in per_arm}


def _mixed(draws: np.ndarray) -> np.ndarray:
    """Per attempt and position, whether a label appears in some draw and not in every draw."""
    return draws.any(axis=1) & ~draws.all(axis=1)


def _multi_arm_admission(masks: dict[str, np.ndarray]) -> np.ndarray:
    """Per attempt, whether every control-versus-arm pair is supported at every position.

    A pair is supported at a position when both labels appear across the attempt's draws and
    neither fills every draw. Every draw holds some label at each position, so the occupancy
    filter of ``_unsupported_pair_positions`` never exempts a position: a position is supported
    for all pairs exactly when the control and every arm are mixed there. With one arm this is
    the two-arm admission rule.
    """
    batch, _, _, k = next(iter(masks.values())).shape
    draws = [mask.reshape(batch, -1, k) for mask in masks.values()]
    supported = _mixed(~np.logical_or.reduce(draws))
    for draw in draws:
        supported &= _mixed(draw)
    return supported.all(axis=-1)


def _multi_arm_designs(
    draw: Callable[[int], dict[str, np.ndarray]], batch: int
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Per replicate, the first supported schedule among up to ``MAX_ATTEMPTS`` draws.

    Returns the chosen masks and whether each replicate found one. A replicate without a
    supported schedule stays in every arm's denominator as a missing-support outcome.
    """
    chosen: dict[str, np.ndarray] = {}
    found = np.zeros(batch, dtype=bool)
    for _ in range(MAX_ATTEMPTS):
        pending = np.flatnonzero(~found)
        if pending.size == 0:
            break
        fresh = draw(pending.size)
        ok = _multi_arm_admission(fresh)
        if not chosen:
            chosen = {
                arm: np.zeros((batch, *mask.shape[1:]), dtype=bool) for arm, mask in fresh.items()
            }
        take = pending[ok]
        for arm, mask in fresh.items():
            chosen[arm][take] = mask[ok]
        found[take] = True
    return chosen, found


def _pair_contrasts(
    masks: dict[str, np.ndarray], values: np.ndarray, per_arm: dict[str, int]
) -> dict[str, tuple[np.ndarray, int]]:
    """Per arm, the replicate numerators and shared denominator of its pair-only contrast.

    The pair keeps the control positions and the arm's own positions; other arms are dropped.
    Every cycle of the pair has the same size, so one denominator serves all cycles.
    """
    shape = next(iter(masks.values())).shape
    k = shape[3]
    values = np.broadcast_to(values, shape)
    selected = {arm: np.where(mask, values, 0).sum(axis=(2, 3)) for arm, mask in masks.items()}
    everything = values.sum(axis=(2, 3))
    contrasts: dict[str, tuple[np.ndarray, int]] = {}
    for arm, m in per_arm.items():
        others = [other for other in per_arm if other != arm]
        pair_k = k - sum(per_arm[other] for other in others)
        pair_total = everything - sum((selected[other] for other in others), 0)
        # X = delta + [pair_k sum_arm Y0 - m sum_pair Y0] / [g m (pair_k - m)].
        contrasts[arm] = (pair_k * selected[arm] - m * pair_total, shape[2] * m * (pair_k - m))
    return contrasts


@dataclass(frozen=True, slots=True)
class _Draws:
    reason: np.ndarray
    rejected: np.ndarray


@lru_cache(maxsize=128)
def _critical(df: int, tail: float) -> float:
    return tail_isf(student_t_isf, tail, df, what="switchback t reference")


def _fixed_count_draws(
    numerator: np.ndarray,
    denominator: int,
    shift: Fraction,
    admitted: np.ndarray,
    procedure: ContrastDecisionProcedure,
) -> _Draws:
    """Apply the reported fixed-count test to each admitted schedule."""
    batch, n = numerator.shape
    df = n - 1
    root_df, root_n = math.sqrt(df), math.sqrt(n)
    reason = np.full(batch, None, dtype=object)
    reason[~admitted] = "missing_position_support"
    rejected = np.zeros(batch, dtype=bool)
    tail = procedure.alpha / 2 if procedure.alternative == "two-sided" else procedure.alpha
    try:
        critical = _critical(df, tail)
    except InvalidRequestError:
        reason[admitted] = "decision_failure"
        return _Draws(reason, rejected)
    for i in np.flatnonzero(admitted):
        try:
            row = numerator[i]
            # Fixed-width rows become Python integers; object rows already are.
            total, m2 = _fixed_count_moments(
                row if numerator.dtype.kind == "O" else map(int, row), n, denominator
            )
            center = total / n + shift
            if not m2:
                reason[i] = "zero_se" if math.isfinite(_as_float(center)) else "decision_failure"
            else:
                se = math.sqrt(m2) / root_df / root_n
                _, _, p, _ = _fixed_count_t_test(
                    center,
                    se,
                    df,
                    critical,
                    null_abs=procedure.null_abs,
                    alternative=procedure.alternative,
                )
                rejected[i] = p < procedure.alpha
        except (InvalidRequestError, OverflowError, ValueError):
            reason[i] = "decision_failure"
    return _Draws(reason, rejected)


def _paired_decisions(
    x: np.ndarray, admitted: np.ndarray, procedure: ContrastDecisionProcedure
) -> _Draws:
    batch, n = x.shape
    df = n - 1
    point = np.full(batch, np.nan)
    se = np.full(batch, np.nan)
    reason = np.full(batch, None, dtype=object)
    reason[~admitted] = "paired_order_split"
    for i in np.flatnonzero(admitted):
        try:
            reference = float(x[i, 0])
            residual = [float(value) - reference for value in x[i]]
            mean = math.fsum(residual) / n
            m2 = math.fsum((value - mean) ** 2 for value in residual)
            point[i] = math.fsum((reference, mean))
            se[i] = math.sqrt(m2) / math.sqrt(df) / math.sqrt(n)
        except (OverflowError, ValueError):
            reason[i] = "decision_failure"
    tail = procedure.alpha / 2 if procedure.alternative == "two-sided" else procedure.alpha
    try:
        critical = _critical(df, tail)
    except InvalidRequestError:
        reason[admitted] = "decision_failure"
        return _Draws(reason, np.zeros(batch, dtype=bool))
    with np.errstate(over="ignore", invalid="ignore"):
        half = critical * se
        lower, upper = point - half, point + half
    finite = np.isfinite(lower) & np.isfinite(upper)
    reason[admitted & ~finite] = "decision_failure"
    reason[admitted & finite & (se == 0)] = "zero_se"
    reject = np.zeros(batch, dtype=bool)
    if procedure.alternative != "less":
        reject |= lower > procedure.null_abs
    if procedure.alternative != "greater":
        reject |= upper < procedure.null_abs
    return _Draws(reason, reject & admitted & finite & (se > 0))


def _as_float(value: Fraction) -> float:
    try:
        return float(value)
    except OverflowError:
        return math.inf if value > 0 else -math.inf


@dataclass(frozen=True, slots=True)
class _TrajectoryTable:
    """Centered untreated profiles times ``scale``, as exact signed base-``2**bits`` digits.

    ``digits`` is digit × replicate × cycle × position, lowest digit first; no digit exceeds
    2**bits in magnitude, so integer contrasts of one digit stay exact in int64.
    """

    digits: np.ndarray
    scale: int
    bits: int


def _trajectory_table(b: SwitchbackTrajectoryBaseline) -> _TrajectoryTable:
    raw = np.asarray(b.profiles, dtype=object)
    # Only centered positions enter the contrast: subtract the first level exactly.
    raw = raw - raw[..., :1]
    if b.planning_grain == "shared_block":
        raw = raw.sum(axis=1, keepdims=True) / len(b.roster)
    scale = math.lcm(*(value.denominator for value in raw.flat))
    scaled = [value.numerator * (scale // value.denominator) for value in raw.flat]
    # A contrast weighs at most _MAX_WINDOWS positions by at most 2k, so 2k × _MAX_WINDOWS ×
    # 2**bits < 2**62 keeps every one-digit sum inside int64.
    bits = 62 - (2 * b.assignment.periods_per_cycle * _MAX_WINDOWS).bit_length()
    width = max(1, -(-max(abs(v).bit_length() for v in scaled) // bits))
    digits = np.empty((width, len(scaled)), dtype=np.int64)
    for column, value in enumerate(scaled):
        for row in range(width - 1):
            value, digits[row, column] = divmod(value, 1 << bits)
        digits[width - 1, column] = value
    return _TrajectoryTable(digits.reshape(width, *raw.shape), scale, bits)


def _exact_integers(digits: Sequence[np.ndarray], bits: int) -> np.ndarray:
    """``sum_j digits[j] * 2**(bits * j)``: the int64 array for one digit, Python ints otherwise."""
    if len(digits) == 1:
        return digits[0]
    total = digits[-1].astype(object)
    for digit in reversed(digits[:-1]):
        total = (total << bits) + digit.astype(object)
    return total


def _trajectory_draws(
    b: SwitchbackTrajectoryBaseline,
    p: ContrastDecisionProcedure,
    delta: float,
    values: np.ndarray,
    table: _TrajectoryTable,
    z: np.ndarray,
) -> _Draws:
    """Decisions on untreated ``values``, the table's digits drawn for replicates shaped like ``z``."""
    seq = b.assignment.sequence
    assert seq.scheme == "fixed_count"
    k, m = b.assignment.periods_per_cycle, planned_treated_count(seq.treated_periods)
    # X = delta + [K sum_T Y0 - m sum_all Y0] / [g m (K-m)].
    numerator = _exact_integers(
        [
            k * np.where(z, digit, 0).sum(axis=(2, 3)) - m * digit.sum(axis=(2, 3))
            for digit in values
        ],
        table.bits,
    )
    denom = z.shape[2] * m * (k - m) * table.scale
    return _fixed_count_draws(numerator, denom, Fraction(delta), _admission(b, z), p)


def _conversion_draws(
    b: SwitchbackConversionBaseline,
    proc: ContrastDecisionProcedure,
    risks: tuple[Fraction, Fraction],
    z: np.ndarray,
    rng: np.random.Generator,
) -> _Draws:
    shape = (
        (*z.shape[:2], len(b.roster), z.shape[3]) if b.planning_grain == "shared_block" else z.shape
    )
    arm = np.broadcast_to(z, shape)
    nt = int(arm.sum())
    y = np.empty(shape, dtype=bool)
    p0, p1 = risks
    y[arm] = _bernoulli(rng, p1, nt)
    y[~arm] = _bernoulli(rng, p0, arm.size - nt)
    seq = b.assignment.sequence
    g, k = shape[2:]
    if seq.scheme == "fixed_count":
        m = planned_treated_count(seq.treated_periods)
        numerator = k * (arm & y).sum(axis=(2, 3)) - m * y.sum(axis=(2, 3))
        return _fixed_count_draws(numerator, m * (k - m) * g, Fraction(0), _admission(b, z), proc)
    # Exact counts in each branch, then round the weighted replicate only once.
    ct = arm[..., 1]
    diff = y[..., 1].astype(np.int8) - y[..., 0]
    sums = np.stack(((ct * diff).sum(axis=2), ((~ct) * -diff).sum(axis=2)), axis=-1)
    pairs, inverse = np.unique(sums.reshape(-1, 2), axis=0, return_inverse=True)
    if seq.scheme == "bernoulli_window":
        _window_law_refusal()
    prob = Fraction(seq.probability_ct)
    wct, wtc = 1 / (2 * g * prob), 1 / (2 * g * (1 - prob))
    values = np.array([_as_float(int(a) * wct + int(c) * wtc) for a, c in pairs])
    x = values[inverse].reshape(shape[:2])
    # Runtime also requires the realized inverse order weights to be representable.
    for branch, weight in ((ct, wct), (~ct, wtc)):
        if not math.isfinite(_as_float(weight * g)):
            x[branch.any(axis=2)] = np.nan
    return _paired_decisions(x, _admission(b, z), proc)


def _multi_arm_trajectory_draws(
    b: SwitchbackTrajectoryBaseline,
    p: ContrastDecisionProcedure,
    shifts: Mapping[str, float],
    values: np.ndarray,
    table: _TrajectoryTable,
    masks: dict[str, np.ndarray],
    found: np.ndarray,
) -> dict[str, _Draws]:
    """Each arm's decisions on untreated ``values``, the table's digits drawn for replicates
    shaped like the masks, shifted by its effect."""
    per_arm = _arm_sizes(b)
    contrasts = [_pair_contrasts(masks, digit, per_arm) for digit in values]
    draws: dict[str, _Draws] = {}
    for arm in per_arm:
        numerator = _exact_integers([digit[arm][0] for digit in contrasts], table.bits)
        denominator = contrasts[0][arm][1] * table.scale
        draws[arm] = _fixed_count_draws(numerator, denominator, Fraction(shifts[arm]), found, p)
    return draws


def _multi_arm_conversion_draws(
    b: SwitchbackConversionBaseline,
    proc: ContrastDecisionProcedure,
    risks: Mapping[str, tuple[Fraction, Fraction]],
    masks: dict[str, np.ndarray],
    found: np.ndarray,
    rng: np.random.Generator,
) -> dict[str, _Draws]:
    first = next(iter(masks.values())).shape
    shape = (*first[:2], len(b.roster), first[3]) if b.planning_grain == "shared_block" else first
    expanded = {arm: np.broadcast_to(mask, shape) for arm, mask in masks.items()}
    treated = np.logical_or.reduce(list(expanded.values()))
    nt = int(treated.sum())
    y = np.empty(shape, dtype=bool)
    # Arms sharing a treated risk draw together, so one risk for every arm is a single draw.
    for p1 in dict.fromkeys(treated_risk for _, treated_risk in risks.values()):
        group = np.logical_or.reduce([expanded[arm] for arm, r in risks.items() if r[1] == p1])
        y[group] = _bernoulli(rng, p1, int(group.sum()))
    p0 = next(iter(risks.values()))[0]
    y[~treated] = _bernoulli(rng, p0, treated.size - nt)
    per_arm = _arm_sizes(b)
    contrasts = _pair_contrasts(expanded, y, per_arm)
    return {arm: _fixed_count_draws(*contrasts[arm], Fraction(0), found, proc) for arm in per_arm}


def _tail_allocation(mc_error: float, cells: int) -> float:
    tail = _float_outward(Fraction(mc_error) / (2 * cells), upper=False)
    if tail == 0:
        _invalid(
            "result", "Monte Carlo error per grid tail is below binary64 range.", field="mc_error"
        )
    return tail


def _interval_tail(mc_error: float, b: _Baseline, cells: int) -> float:
    """Per-tail Monte Carlo allowance for the reported limits of every arm at every cell."""
    arms = _treatment_arms(b)
    return _tail_allocation(mc_error, cells * (1 if arms is None else len(arms)))


@lru_cache(maxsize=256)
def _bounds(rejected: int, attempts: int, tail: float) -> tuple[float, float]:
    """Clopper-Pearson bounds via the two beta tails, including boundary atoms."""
    hits, misses = rejected, attempts - rejected
    lo = float(betaincinv(hits, misses + 1, tail)) if hits else 0.0
    hi = float(betainccinv(hits + 1, misses, tail)) if misses else 1.0
    if not (0 <= lo <= hits / attempts <= hi <= 1):
        _invalid("result", "Binomial Monte Carlo limits could not be resolved.", field="mc_error")
    return max(0.0, math.nextafter(lo, -math.inf)), min(1.0, math.nextafter(hi, math.inf))


class _Point(_Frozen):
    n: int = Field(ge=2, strict=True)
    delta: float = Field(allow_inf_nan=False)
    attempts: int = Field(ge=1, strict=True)
    admission_failures: int = Field(ge=0, strict=True)
    zero_se: int = Field(ge=0, strict=True)
    decision_failures: int = Field(ge=0, strict=True)
    rejected: int = Field(ge=0, strict=True)
    power: float = Field(ge=0, le=1)
    power_lower: float = Field(ge=0, le=1)
    power_upper: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def _counts(self):
        if (
            self.admission_failures + self.zero_se + self.decision_failures + self.rejected
            > self.attempts
            or self.power != self.rejected / self.attempts
        ):
            _invalid("result", "Counts and rejection probability must use all attempts.")
        return self


class _ArmPoint(_Frozen):
    zero_se: int = Field(ge=0, strict=True)
    decision_failures: int = Field(ge=0, strict=True)
    rejected: int = Field(ge=0, strict=True)
    power: float = Field(ge=0, le=1)
    power_lower: float = Field(ge=0, le=1)
    power_upper: float = Field(ge=0, le=1)


class _MultiArmPoint(_Frozen):
    n: int = Field(ge=2, strict=True)
    delta: float = Field(allow_inf_nan=False)
    attempts: int = Field(ge=1, strict=True)
    admission_failures: int = Field(ge=0, strict=True)
    arms: dict[str, _ArmPoint]

    @model_validator(mode="after")
    def _counts(self):
        for arm in self.arms.values():
            if (
                self.admission_failures + arm.zero_se + arm.decision_failures + arm.rejected
                > self.attempts
                or arm.power != arm.rejected / self.attempts
            ):
                _invalid("result", "Counts and rejection probability must use all attempts.")
        return self


class _Selection(_Frozen):
    status: Literal["attained", "not_attained", "undecided"]
    value: int | float | None


_Status = Literal["attained", "not_attained", "undecided"]


class GridPoint(_Frozen):
    """One simulated design on one treatment arm's grid, with its verdict on the target power.

    ``units`` and ``cycles`` are the design's stores and cycles per store (the roster and its
    blocks on a shared schedule).
    """

    arm: str
    n: int
    delta: float
    attempts: int
    admission_failures: int
    zero_se: int
    decision_failures: int
    rejected: int
    power: float
    power_lower: float
    power_upper: float
    status: _Status
    units: int | None = Field(default=None, exclude_if=lambda value: value is None)
    cycles: int | None = Field(default=None, exclude_if=lambda value: value is None)


def _grid_status(*, lower: float, upper: float, target: float) -> _Status:
    """A simulated design's verdict on the target from its simultaneous bounds."""
    if lower >= target:
        return "attained"
    return "undecided" if upper >= target else "not_attained"


class SwitchbackProfilePlan(_Frozen):
    """Attempt counts and simultaneous power bounds on the declared finite grid only.

    ``procedure`` is the rule the plan compiles for the baseline's metric, its level already
    split across the treatment arms. ``cycles`` is the cycles every store runs, when it differs
    from the pilot's; those cycles are drawn from each store's own pilot cycles.
    """

    power_kind: Literal["model_based_joint_admission_and_rejection"] = (
        "model_based_joint_admission_and_rejection"
    )
    interval_method: Literal["simultaneous_bonferroni_clopper_pearson"] = (
        "simultaneous_bonferroni_clopper_pearson"
    )
    baseline: _Baseline
    procedure: ContrastDecisionProcedure
    reference: Literal["unit_t_approximation", "block_t"]
    sizes: tuple[int, ...] = Field(min_length=1)
    effects: tuple[float, ...] = Field(min_length=1)
    repetitions: int = Field(ge=1, strict=True)
    seed: int = Field(ge=0, strict=True)
    mc_error: float = Field(gt=0, lt=1)
    target_power: float = Field(gt=0, lt=1)
    points: tuple[_Point | _MultiArmPoint, ...]
    cycles: int | None = Field(default=None, ge=1, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _consistent(self):
        _check_binding(self.baseline, self.procedure)
        if self.cycles is not None and self.baseline.planning_grain == "shared_block":
            _invalid("result", "A shared schedule's grid counts blocks; it fixes no cycles.")
        if self.reference != (
            "block_t" if self.baseline.planning_grain == "shared_block" else "unit_t_approximation"
        ):
            _invalid("result", "Reference must match the independent planning grain.")
        cells = len(self.sizes) * len(self.effects)
        if (
            len(self.points) != cells
            or cells * _treatment_arm_count(self.baseline) > _MAX_CELLS
            or self.sizes != tuple(sorted(set(self.sizes)))
            or len(set(self.effects)) != len(self.effects)
        ):
            _invalid("result", "Provide each distinct size and effect pair once.")
        tail = _interval_tail(self.mc_error, self.baseline, cells)
        arms = _treatment_arms(self.baseline) or ()
        arm_sets: dict[float, tuple[str, ...]] = {}
        for row, cell in zip(self.points, product(self.sizes, self.effects), strict=True):
            if isinstance(self.baseline, SwitchbackConversionBaseline):
                _risks(self.baseline, row.delta)
            if isinstance(row, _MultiArmPoint):
                names = tuple(arm for arm in arms if arm in row.arms)
                consistent = (
                    len(names) == len(row.arms) > 0
                    and arm_sets.setdefault(row.delta, names) == names
                )
                tallies = [row.arms[arm] for arm in names]
            else:
                consistent = not arms
                tallies = [row]
            if not consistent or row.attempts != self.repetitions or (row.n, row.delta) != cell:
                _invalid("result", "Power limits must match the counts and the full declared grid.")
            for tally in tallies:
                bounds = _bounds(tally.rejected, row.attempts, tail)
                if (tally.power_lower, tally.power_upper) != bounds:
                    _invalid(
                        "result", "Power limits must match the counts and the full declared grid."
                    )
        return self

    @property
    def arms(self) -> tuple[str, ...]:
        """Treatment arms the plan judges, sorted; a two-arm plan has its one treatment group."""
        return _treatment_arms(self.baseline) or (self.baseline.treatment_group,)

    def grid_points(self, arm: str | None = None) -> tuple[GridPoint, ...]:
        """Every simulated design on one treatment arm's grid, by size then effect."""
        if arm is None:
            if len(self.arms) > 1:
                _invalid(
                    "arm",
                    "Several treatment arms each have a grid; name one with arm=.",
                    field="arm",
                    value=None,
                    route=f"Pass arm= with one of the plan's treatment arms: {', '.join(self.arms)}.",
                    reason="several_arms_need_arm",
                )
            arm = self.arms[0]
        (name,) = self._judged(arm, None)
        return tuple(self._arm_grid(name))

    def _judged(self, arm: str | None, delta: float | None) -> tuple[str, ...]:
        """The arms a selection covers, each checked to carry the requested effect."""
        if arm is None:
            judged = self.arms
        elif arm in self.arms:
            judged = (arm,)
        else:
            _invalid(
                "arm",
                "This plan has no treatment arm with that name.",
                field="arm",
                value=arm,
                reason="unknown_arm",
            )
        if delta is not None:
            for name in judged:
                if delta not in {point.delta for point in self._arm_grid(name)}:
                    _invalid("delta", "Select an effect on the declared grid.", value=delta)
        return judged

    def _arm_grid(self, arm: str) -> list[GridPoint]:
        """Each size and effect the arm is judged on, with its status against the target."""
        grid: list[GridPoint] = []
        for row in self.points:
            if isinstance(row, _MultiArmPoint):
                if arm not in row.arms:
                    continue
                tally = row.arms[arm]
            else:
                tally = row
            status = _grid_status(
                lower=tally.power_lower,
                upper=tally.power_upper,
                target=self.target_power,
            )
            units, cycles = _design(self.baseline, row.n, self.cycles)
            grid.append(
                GridPoint(
                    arm=arm,
                    n=row.n,
                    delta=row.delta,
                    attempts=row.attempts,
                    admission_failures=row.admission_failures,
                    zero_se=tally.zero_se,
                    decision_failures=tally.decision_failures,
                    rejected=tally.rejected,
                    power=tally.power,
                    power_lower=tally.power_lower,
                    power_upper=tally.power_upper,
                    status=status,
                    units=units,
                    cycles=cycles,
                )
            )
        return grid

    def to_frame(self, backend: Backend | None = None) -> IntoDataFrame:
        """One row per treatment arm, stores, cycles and effect, in a native dataframe.

        ``power_lower`` and ``power_upper`` are the simultaneous Monte Carlo bounds.
        """
        import narwhals as nw

        points = [point for arm in self.arms for point in self._arm_grid(arm)]
        data: dict[str, list[Any]] = {
            "arm": [p.arm for p in points],
            "units": [p.units for p in points],
            "cycles": [p.cycles for p in points],
            "effect": [p.delta for p in points],
            "power": [p.power for p in points],
            "power_lower": [p.power_lower for p in points],
            "power_upper": [p.power_upper for p in points],
            "status": [p.status for p in points],
        }
        schema = {
            "arm": nw.String(),
            "units": nw.Int64(),
            "cycles": nw.Int64(),
            "effect": nw.Float64(),
            "power": nw.Float64(),
            "power_lower": nw.Float64(),
            "power_upper": nw.Float64(),
            "status": nw.String(),
        }
        return nw.from_dict(data, schema=schema, backend=default_frame_backend(backend)).to_native()

    def grid_mde(self, n: int, *, arm: str | None = None) -> _Selection:
        """First resolved signed effect on the favorable side, ordered outward from the null.

        Across several arms the value is the arm whose MDE lies farthest from the null on the
        alternative's side: the weakest effect the plan can still resolve for every arm.
        """
        if n not in self.sizes:
            _invalid("n", "Select a sample size on the declared grid.", value=n)
        p = self.procedure
        decreasing = p.alternative == "less" or (
            p.alternative == "two-sided" and p.preferred_direction == "decrease"
        )
        selections: list[_Selection] = []
        for name in self._judged(arm, None):
            rows = [
                r
                for r in self._arm_grid(name)
                if r.n == n and (r.delta <= p.null_abs if decreasing else r.delta >= p.null_abs)
            ]
            ordered = sorted(rows, key=lambda r: r.delta, reverse=decreasing)
            selections.append(_first_attained((r.status, r.delta) for r in ordered))
        status = _all_attain(s.status for s in selections)
        if status != "attained":
            return _Selection(status=status, value=None)
        values = [s.value for s in selections if s.value is not None]
        worst = min(values) if decreasing else max(values)
        return _Selection(status="attained", value=worst)

    def grid_size(self, delta: float, *, arm: str | None = None) -> _Selection:
        """First size at which every judged arm attains the effect, among the supplied sizes."""
        judged = self._judged(arm, delta)
        cells = {
            name: {point.n: point for point in self._arm_grid(name) if point.delta == delta}
            for name in judged
        }
        return _first_attained(
            (_all_attain(cells[name][n].status for name in judged), n) for n in self.sizes
        )


def _windows_per_replicate(b: _Baseline, g: int) -> int:
    # A trajectory block is simulated as its roster average; conversion draws every member.
    shared = len(b.roster) if isinstance(b, SwitchbackConversionBaseline) else 1
    rows = g if b.planning_grain == "unit" else shared
    return rows * b.assignment.periods_per_cycle


def _treatment_arms(b: _Baseline) -> tuple[str, ...] | None:
    """Sorted treatment arms of a several-arm fixed-count schedule, or None for one group."""
    return _arm_names(b.assignment.sequence)


def _treatment_arm_count(b: _Baseline) -> int:
    """Treatment arms each simulated experiment runs on; a two-arm design counts as one."""
    return max(len(_treatment_arms(b) or ()), 1)


def _windows_per_experiment(b: _Baseline, n: int, g: int) -> int:
    # Each treatment arm keeps its own windows, so a size-n experiment holds n windows per arm.
    return n * _windows_per_replicate(b, g) * _treatment_arm_count(b)


def _design(b: _Baseline, n: int, cycles: int | None = None) -> tuple[int, int]:
    """Units and cycles of a grid size: units of ``cycles`` (the pilot's by default) each, or
    blocks of the roster."""
    if b.planning_grain == "unit":
        return n, b.cycles_per_unit if cycles is None else cycles
    return len(b.roster), n


def _windows_per_size(b: _Baseline, units: int, cycles: int, axis: str) -> int:
    """Windows one simulated experiment adds per step of ``axis`` with the other axis fixed."""
    if b.planning_grain == "shared_block":
        return _windows_per_experiment(b, 1, 1)
    if axis == "units":
        return _windows_per_experiment(b, 1, cycles)
    return _windows_per_experiment(b, units, 1)


def _window_ceiling(b: _Baseline, units: int, cycles: int, axis: str) -> int:
    """The largest size on ``axis`` whose simulated experiment fits the window budget."""
    return _MAX_WINDOWS // _windows_per_size(b, units, cycles, axis)


def _assumption(
    b: _Baseline, cycles: int
) -> Literal["pilot_cycles", "resampled_cycles", "independent_windows"]:
    """How a design's cycles are drawn: independent conversion windows, the pilot's own cycles,
    or whole pilot cycles resampled within each store."""
    if isinstance(b, SwitchbackConversionBaseline):
        return "independent_windows"
    if b.planning_grain == "unit" and cycles != b.cycles_per_unit:
        return "resampled_cycles"
    return "pilot_cycles"


def _window_budget(b: _Baseline, units: int, cycles: int, value: object) -> tuple[int, int]:
    """Independent replicates and cycles per replicate, refused past the window budget."""
    if b.planning_grain == "unit":
        n, g = units, cycles
    else:
        assert units == len(b.roster), "a shared block design runs the whole roster"
        n, g = cycles, 1
    windows = _windows_per_experiment(b, n, g)
    if windows > _MAX_WINDOWS:
        _invalid(
            "n",
            "One simulated experiment across its treatment arms exceeds "
            f"{_MAX_WINDOWS} retained windows.",
            value=value,
            route="Reduce the candidate size or use an external design simulation.",
            cap=_MAX_WINDOWS,
            requested=windows,
        )
    return n, g


def _arm_sizes(b: _Baseline) -> dict[str, int]:
    """Treated-period counts per treatment arm of a multi-arm fixed-count schedule."""
    seq = b.assignment.sequence
    assert isinstance(seq, FixedCountOrder) and isinstance(seq.treated_periods, dict)
    return dict(sorted(seq.treated_periods.items()))


def _effect_sequence(values: object) -> tuple[float, ...]:
    """A finite sequence of effects, refused before any element is read."""
    if isinstance(values, (str, bytes, Mapping)):
        _invalid("delta", "Effects must be a finite sequence of numbers.", field="effects")
    try:
        size = len(cast(Sized, values))
    except (TypeError, OverflowError):
        _invalid("delta", "Effects must be a finite sequence of numbers.", field="effects")
    if size > _MAX_CELLS:
        _invalid("delta", f"Supply at most {_MAX_CELLS} effects.", field="effects")
    return tuple(_finite(d, "effects") for d in cast(Iterable[float], values))


def _effect_grid(
    effects: Sequence[float] | Mapping[str, Sequence[float]], arms: tuple[str, ...] | None
) -> tuple[tuple[float, ...], dict[float, tuple[str, ...]] | None]:
    """Union of signed effects, with the arms each one is judged on for several arms."""
    if not isinstance(effects, Mapping):
        ds = _effect_sequence(effects)
        return ds, None if arms is None else dict.fromkeys(ds, arms)
    if arms is None:
        _invalid(
            "delta",
            "Give one sequence of effects for a plan with one treatment group.",
            field="effects",
        )
    by_arm = cast(Mapping[str, object], effects)
    if set(by_arm) != set(arms):
        _invalid(
            "delta", "Give each treatment arm one effect grid and no other arm.", field="effects"
        )
    grids = {arm: _effect_sequence(by_arm[arm]) for arm in arms}
    for arm, grid in grids.items():
        if not grid or len(set(grid)) != len(grid):
            _invalid(
                "delta",
                "Give each arm a nonempty grid of distinct effects.",
                field="effects",
                value=arm,
            )
    ds = tuple(sorted({d for grid in grids.values() for d in grid}))
    return ds, {d: tuple(arm for arm in arms if d in grids[arm]) for d in ds}


def _all_attain(statuses: Iterable[_Status]) -> _Status:
    """Joint verdict over arms for one size: not_attained if any arm is, else undecided if any
    arm is, else attained."""
    items = list(statuses)
    for status in ("not_attained", "undecided"):
        if status in items:
            return status
    return "attained"


def _first_attained(outcomes: Iterable[tuple[_Status, int | float]]) -> _Selection:
    """First attained outcome in scan order; an undecided one blocks."""
    for status, value in outcomes:
        if status == "undecided":
            return _Selection(status="undecided", value=None)
        if status == "attained":
            return _Selection(status="attained", value=value)
    return _Selection(status="not_attained", value=None)


class _ArmCounts(_Frozen):
    zero_se: int = Field(ge=0, strict=True)
    decision_failures: int = Field(ge=0, strict=True)
    rejected: int = Field(ge=0, strict=True)


class _ArmPoints(_Frozen):
    """Each treatment arm's decision counts over the simulated experiments of one design.

    ``assumption`` is ``resampled_cycles`` only when unit-grain cycles are drawn from pilot
    cycles; conversion windows are independently drawn from the declared risks.
    """

    units: int = Field(ge=1, strict=True)
    cycles: int = Field(ge=1, strict=True)
    attempts: int = Field(ge=1, strict=True)
    admission_failures: int = Field(ge=0, strict=True)
    assumption: Literal["pilot_cycles", "resampled_cycles", "independent_windows"]
    arms: dict[str, _ArmCounts]


def _shifts(b: _Baseline, delta: float | Mapping[str, float]) -> dict[str, float]:
    """The effect on each treatment arm, in sorted arm order."""
    arms = _treatment_arms(b) or (b.treatment_group,)
    if not isinstance(delta, Mapping):
        return dict.fromkeys(arms, _finite(delta, "delta"))
    per_arm = cast("Mapping[str, float]", delta)
    if set(per_arm) != set(arms):
        _invalid("delta", "Give one effect per treatment arm and no other arm.", field="delta")
    return {arm: _finite(per_arm[arm], "delta") for arm in arms}


def _simulate_power(
    baseline: _Baseline,
    rule: ContrastDecisionProcedure,
    *,
    units: int,
    cycles: int,
    delta: float | Mapping[str, float],
    repetitions: int,
    rng: np.random.Generator,
    table: _TrajectoryTable | None = None,
) -> _ArmPoints:
    """Simulate ``repetitions`` experiments of ``units`` × ``cycles`` under ``rule``.

    Units are drawn with replacement from the pilot's. At the pilot's cycle count each unit
    keeps its own pilot cycles; otherwise each of its cycles is one of its pilot cycles, drawn
    whole with replacement. A shared schedule runs the whole roster (``units``) for ``cycles``
    blocks, each a pilot block drawn with replacement. Conversion windows are independent given
    arm at any length. ``table`` is the baseline's trajectory table, built when omitted.
    """
    n, g = _window_budget(baseline, units, cycles, (units, cycles))
    shifts = _shifts(baseline, delta)
    arms = _treatment_arms(baseline)
    resample = baseline.planning_grain == "unit" and cycles != baseline.cycles_per_unit
    risks: dict[str, tuple[Fraction, Fraction]] = {}
    if isinstance(baseline, SwitchbackTrajectoryBaseline):
        table = _trajectory_table(baseline) if table is None else table
    else:
        risks = {arm: _risks(baseline, d) for arm, d in shifts.items()}

    def untreated(batch: int) -> np.ndarray:
        assert isinstance(baseline, SwitchbackTrajectoryBaseline) and table is not None
        indices = rng.integers(len(baseline.profiles), size=(batch, n))
        if not resample:
            return table.digits[:, indices]
        picks = rng.integers(baseline.cycles_per_unit, size=(batch, n, g))
        return table.digits[:, indices[..., None], picks]

    def designs(count: int) -> dict[str, np.ndarray]:
        return _multi_arm_assignments(baseline, rng, count, n, g)

    batch_size = min(512, _MAX_WINDOWS // _windows_per_experiment(baseline, n, g))
    admission = 0
    zero = dict.fromkeys(shifts, 0)
    failed = dict.fromkeys(shifts, 0)
    rejected = dict.fromkeys(shifts, 0)
    for start in range(0, repetitions, batch_size):
        batch = min(batch_size, repetitions - start)
        if arms is None:
            (arm,) = shifts
            z = _assignments(baseline, rng, batch, n, g)
            if isinstance(baseline, SwitchbackTrajectoryBaseline):
                assert table is not None
                one = _trajectory_draws(baseline, rule, shifts[arm], untreated(batch), table, z)
            else:
                one = _conversion_draws(baseline, rule, risks[arm], z, rng)
            draws = {arm: one}
            admission += int(
                np.isin(one.reason, ("missing_position_support", "paired_order_split")).sum()
            )
        else:
            masks, found = _multi_arm_designs(designs, batch)
            if isinstance(baseline, SwitchbackTrajectoryBaseline):
                assert table is not None
                draws = _multi_arm_trajectory_draws(
                    baseline, rule, shifts, untreated(batch), table, masks, found
                )
            else:
                draws = _multi_arm_conversion_draws(baseline, rule, risks, masks, found, rng)
            admission += batch - int(found.sum())
        for arm, outcome in draws.items():
            zero[arm] += int(np.count_nonzero(outcome.reason == "zero_se"))
            failed[arm] += int(np.count_nonzero(outcome.reason == "decision_failure"))
            rejected[arm] += int(outcome.rejected.sum())
    return _ArmPoints(
        units=units,
        cycles=cycles,
        attempts=repetitions,
        admission_failures=admission,
        assumption=_assumption(baseline, cycles),
        arms={
            arm: _ArmCounts(
                zero_se=zero[arm], decision_failures=failed[arm], rejected=rejected[arm]
            )
            for arm in shifts
        },
    )


def _point(
    b: _Baseline,
    proc: ContrastDecisionProcedure,
    n: int,
    delta: float,
    reps: int,
    rng: np.random.Generator,
    tail: float,
    table: _TrajectoryTable | None,
    arms_at: tuple[str, ...] = (),
    plan_cycles: int | None = None,
) -> _Point | _MultiArmPoint:
    units, cycles = _design(b, n, plan_cycles)
    counts = _simulate_power(
        b, proc, units=units, cycles=cycles, delta=delta, repetitions=reps, rng=rng, table=table
    )
    if _treatment_arms(b) is None:
        (arm,) = counts.arms.values()
        lo, hi = _bounds(arm.rejected, reps, tail)
        return _Point(
            n=n,
            delta=delta,
            attempts=reps,
            admission_failures=counts.admission_failures,
            zero_se=arm.zero_se,
            decision_failures=arm.decision_failures,
            rejected=arm.rejected,
            power=arm.rejected / reps,
            power_lower=lo,
            power_upper=hi,
        )
    arms: dict[str, _ArmPoint] = {}
    for name in arms_at:
        arm = counts.arms[name]
        lo, hi = _bounds(arm.rejected, reps, tail)
        arms[name] = _ArmPoint(
            zero_se=arm.zero_se,
            decision_failures=arm.decision_failures,
            rejected=arm.rejected,
            power=arm.rejected / reps,
            power_lower=lo,
            power_upper=hi,
        )
    return _MultiArmPoint(
        n=n,
        delta=delta,
        attempts=reps,
        admission_failures=counts.admission_failures,
        arms=arms,
    )


def _profile_plan(
    baseline: _Baseline,
    procedure: ContrastDecisionProcedure,
    *,
    sizes: Sequence[int],
    effects: Sequence[float] | Mapping[str, Sequence[float]],
    target_power: float = 0.8,
    repetitions: int = 4096,
    seed: int = 0,
    mc_error: float = 0.05,
    cycles: int | None = None,
) -> SwitchbackProfilePlan:
    """Plan over sizes and effects under a compiled per-arm rule.

    ``cycles`` fixes the cycles of every store on an independent schedule (None keeps the
    pilot's).
    """
    _check_binding(baseline, procedure)
    if cycles is not None:
        if baseline.planning_grain == "shared_block":
            _size_axis_refusal(
                "A shared schedule is sized in blocks; the grid's sizes are its blocks.",
                field="cycles",
                value=cycles,
                route="Drop cycles= and give the blocks to compare as sizes.",
            )
        cycles = _count(cycles, "cycles", 1)
    treatment_arms = _treatment_arms(baseline)
    if treatment_arms is not None and baseline.control_group in treatment_arms:
        _invalid(
            "baseline",
            "The control arm cannot also be a treatment arm.",
            field="assignment",
            reason="control_as_treatment",
        )
    targets = _finite(target_power, "target_power"), _finite(mc_error, "mc_error")
    if not all(0 < p < 1 for p in targets):
        _invalid(
            "target_power",
            "Target power and Monte Carlo error must be strictly between zero and one.",
        )
    repetitions, seed = _count(repetitions, "repetitions", 1), _count(seed, "seed", 0)
    try:
        size_count = len(sizes)
    except (TypeError, OverflowError):
        _invalid("n", "Sizes must be a finite sequence.")
    ds, arms_at = _effect_grid(effects, treatment_arms)
    cell_count = size_count * len(ds) * _treatment_arm_count(baseline)
    if not 1 <= cell_count <= _MAX_CELLS:
        _invalid(
            "n",
            f"Supply a nonempty size by effect grid of at most {_MAX_CELLS} points, "
            "counting each treatment arm.",
            cap=_MAX_CELLS,
            requested=cell_count,
        )
    ns = tuple(sorted(_count(n, "sizes", 2) for n in sizes))
    _window_budget(baseline, *_design(baseline, ns[-1], cycles), ns[-1])
    if repetitions > 2**53:
        _invalid(
            "n",
            "Repetitions must be representable as an exact binary64 count.",
            field="repetitions",
        )
    if len(set(ns)) != len(ns) or len(set(ds)) != len(ds):
        _invalid("result", "Every sample size and effect must be distinct on its own axis.")
    if isinstance(baseline, SwitchbackConversionBaseline):
        for d in ds:
            _risks(baseline, d)
    tail = _interval_tail(targets[1], baseline, len(ns) * len(ds))
    rng = np.random.Generator(np.random.PCG64(seed))
    table = (
        _trajectory_table(baseline) if isinstance(baseline, SwitchbackTrajectoryBaseline) else None
    )
    rows: dict[tuple[int, float], _Point | _MultiArmPoint] = {}
    for d in ds:
        for n in ns:
            rows[n, d] = _point(
                baseline,
                procedure,
                n,
                d,
                repetitions,
                rng,
                tail,
                table,
                arms_at[d] if arms_at is not None else (),
                cycles,
            )
    points = tuple(rows[cell] for cell in product(ns, ds))
    return SwitchbackProfilePlan(
        baseline=baseline,
        procedure=procedure,
        reference="block_t"
        if baseline.planning_grain == "shared_block"
        else "unit_t_approximation",
        sizes=ns,
        effects=ds,
        repetitions=repetitions,
        seed=seed,
        mc_error=targets[1],
        target_power=targets[0],
        points=points,
        cycles=None if cycles == baseline.cycles_per_unit else cycles,
    )


def switchback_profile_plan(
    baseline: _Baseline,
    plan: AnalysisPlan | None = None,
    *,
    metrics: MetricsArg | Sequence[Metric] | None = None,
    sizes: Sequence[int],
    effects: Sequence[float] | Mapping[str, Sequence[float]],
    target_power: float = 0.8,
    repetitions: int = 4096,
    seed: int = 0,
    mc_error: float = 0.05,
    cycles: int | None = None,
) -> SwitchbackProfilePlan:
    """Estimate fitted-model power over candidate independent sizes and signed effects.

    Every attempted experiment counts, including refused schedules and zero
    standard errors. The simultaneous binomial limits condition on the pilot
    and the prespecified grid. They do not establish type-I control.

    A several-arm plan takes effects as one sequence shared by every arm, or as a
    mapping from each treatment arm to its own grid; each arm is judged on its own.

    ``plan`` and ``metrics`` are the future study's plan and metric declarations; the baseline's
    metric is the one planned, judged under the rule the analysis compiles for it, so a primary's
    level is split across the treatment arms once. ``plan=None`` judges it as an analysis without
    a plan does; ``metrics=None`` declares the baseline's metric alone.

    ``cycles`` gives every store that many cycles on an independent schedule; beyond (or short
    of) the pilot's, each store's cycles are drawn whole, with replacement, from its own pilot
    cycles. None keeps the pilot's. A shared schedule's sizes are blocks and it refuses
    ``cycles`` with ``power.switchback.size``.
    """
    if not isinstance(baseline, (SwitchbackTrajectoryBaseline, SwitchbackConversionBaseline)):
        _invalid("baseline", "Use a complete trajectory or retained-window conversion baseline.")
    baseline = type(baseline).model_validate(baseline)
    return _profile_plan(
        baseline,
        planning_procedure(baseline, plan, metrics=metrics),
        sizes=sizes,
        effects=effects,
        target_power=target_power,
        repetitions=repetitions,
        seed=seed,
        mc_error=mc_error,
        cycles=cycles,
    )


def _size_axis_refusal(message: str, *, field: str, value: object, route: str) -> NoReturn:
    _invalid("size", message, field=field, value=value, route=route, reason="size_axis_unsupported")


SwitchbackPowerResult.model_rebuild(
    _types_namespace={
        "GridPoint": GridPoint,
        "SwitchbackTrajectoryBaseline": SwitchbackTrajectoryBaseline,
        "SwitchbackConversionBaseline": SwitchbackConversionBaseline,
        "SwitchbackBaseline": SwitchbackBaseline,
    }
)


__all__ = [
    "SwitchbackConversionBaseline",
    "SwitchbackProfilePlan",
    "SwitchbackTrajectoryBaseline",
    "switchback_profile_plan",
]
