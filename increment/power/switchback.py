"""Effect-dependent switchback planning over independent units or shared blocks.

The noncentral-t reference is a planning approximation, not an exact finite
branch randomization law. Summaries already include cycle dependence or the
shared roster reduction; neither cycles nor roster size rescale N or variance.

Only constant additive shifts of the retained-window effect are modeled.
Binary outcomes need a separately derived bounded model and are refused.
The solvers do not infer an outcome transformation from a metric name.
"""

from __future__ import annotations

import math
import struct
import sys
import warnings
from collections.abc import Mapping
from decimal import ROUND_CEILING, ROUND_FLOOR, Context, Decimal, localcontext
from fractions import Fraction
from functools import lru_cache
from typing import TYPE_CHECKING, Literal, NoReturn

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
from scipy.optimize import brentq
from scipy.stats import nct

from increment._unit_cycle import _refuse as _unit_refuse
from increment._unit_cycle import unit_cycle_admission_rule
from increment.compatibility import _conservative_divide
from increment.errors import CodedModel, InvalidRequestError
from increment.estimation._student_t import student_t_isf
from increment.estimation.contrast_results import IndependenceGrain, RandomizationLaw
from increment.estimation.decision_types import ContrastDecisionProcedure
from increment.power._noncentral_t import _scalar_power_from_nc
from increment.power._search import (
    _noncentrality,
    bisect_first_true,
    float_from_ordinal,
    float_ordinal,
)
from increment.power._switchback_guards import (
    _check_delta,
    _check_target,
    _invalid,
    _require_null_reasons,
    _search_sign,
    relative_mde,
)
from increment.power._validation import _as_count
from increment.semantics.assignment import BernoulliWindowOrder, SwitchbackAssignment

if TYPE_CHECKING:
    from increment.power.switchback_profiles import (
        GridPoint,
        SwitchbackConversionBaseline,
        SwitchbackTrajectoryBaseline,
    )

UnavailableReason = Literal[
    "not_requested",
    "metadata_mismatch",
    "effect_outside_domain",
    "degenerate_zero_variance",
    "non_favorable_effect",
    "unattained",
    "unrepresentable",
    "numerical_resolution",
    "search_budget_exhausted",
    "given_per_arm",
]


def _window_law_refusal() -> NoReturn:
    _invalid(
        "baseline",
        "Per-window coin-flip schedules plan with SwitchbackWindowBaseline.",
        field="assignment.sequence.scheme",
        value="bernoulli_window",
        route="Use SwitchbackWindowBaseline with the per-window planners.",
    )


class SwitchbackBaseline(CodedModel, BaseModel):
    """Centered (A, G) SD/correlation summary at the independent planning grain.

    ``A`` is the contribution at ``delta_ref``; ``G`` is its additive-shift
    slope, with E[G]=1. ``sd_a**2``, ``sd_g**2``, and ``rho*sd_a*sd_g`` encode
    VarA, VarG, CovAG exactly. PSD, including rho=+/-1, is valid. A zero SD
    requires rho=0 because correlation is then unidentified.

    Independent-order summaries average a fixed ``cycles_per_unit`` within
    each unit. Shared-schedule summaries average the fixed ``shared_roster``
    within each block. These fields are mutually exclusive. Changing assignment,
    window, cycles, roster, or effect model requires newly derived summaries.

    Pilot-estimated moments and reference effects are plug-in estimates.
    Planning conditions on that fitted baseline, not known population moments.
    mean_control and sd_control, when present, are the pilot control level and the standard
    deviation of its order-weighted replicate control level C_i (weights 1/(2p) and
    1/(2(1-p))) across independent replicates (units, or blocks for shared schedules), on
    the scale of sd_a. Planning fills them from a pilot. They set the relative MDE and the
    chance that percent-lift bounds are finite.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    assignment: SwitchbackAssignment
    metric: str = Field(min_length=1)
    control_group: str = Field(min_length=1)
    treatment_group: str = Field(min_length=1)
    aggregation: Literal["sum", "any"]
    estimand: Literal["retained_window_total_difference", "retained_window_conversion_difference"]
    identifying_assumption: Literal["no_residual_carryover_after_discarded_steps"] = (
        "no_residual_carryover_after_discarded_steps"
    )
    cycles_per_unit: int | None = Field(default=None, ge=1, strict=True)
    shared_roster: tuple[str, ...] | None = None
    delta_ref: float = Field(allow_inf_nan=False)
    sd_a: float = Field(ge=0, allow_inf_nan=False)
    sd_g: float = Field(ge=0, allow_inf_nan=False)
    rho: float = Field(ge=-1, le=1, allow_inf_nan=False)
    moment_source: Literal["specified", "pilot_estimated"] = "specified"
    effect_model: Literal["constant_additive"] = "constant_additive"
    effect_bounds: tuple[float, float] | None = None
    mean_control: float | None = Field(default=None, exclude_if=lambda value: value is None)
    sd_control: float | None = Field(default=None, exclude_if=lambda value: value is None)

    @field_validator("assignment", mode="before")
    @classmethod
    def _revalidate_assignment(cls, value: object) -> object:
        # Assignment models do not revalidate instances, so validate their
        # declarations as mappings, including the nested sequence and window.
        if isinstance(value, BaseModel):
            value = dict(value)
        if isinstance(value, Mapping):
            return {key: cls._revalidate_assignment(item) for key, item in value.items()}
        return value

    @model_validator(mode="after")
    def _consistent(self) -> SwitchbackBaseline:
        if isinstance(self.assignment.sequence, BernoulliWindowOrder):
            _window_law_refusal()
        if self.aggregation == "any":
            _invalid(
                "bounded_model_required",
                "binary outcomes do not satisfy the constant-additive contribution model",
                field="aggregation",
                value=self.aggregation,
                constraint="constant-additive model requires aggregation='sum'",
            )
        if self.assignment.sequence.scheme == "fixed_count":
            _invalid(
                "baseline",
                "Fixed-count planning requires complete retained trajectories.",
                field="assignment.sequence.scheme",
                value="fixed_count",
                route="Use switchback_profile_plan with a SwitchbackTrajectoryBaseline.",
            )
        if self.control_group == self.treatment_group:
            _invalid(
                "baseline",
                "control_group and treatment_group must be distinct",
                field="control_group/treatment_group",
                value=(self.control_group, self.treatment_group),
                constraint="distinct nonempty arm identifiers",
            )
        expected = (
            "retained_window_total_difference"
            if self.aggregation == "sum"
            else "retained_window_conversion_difference"
        )
        if self.estimand != expected:
            _invalid(
                "baseline",
                "aggregation and estimand must match",
                field="aggregation/estimand",
                value=(self.aggregation, self.estimand),
                constraint=f"estimand={expected!r} for this aggregation",
            )
        if (self.sd_a == 0 or self.sd_g == 0) and self.rho != 0:
            _invalid(
                "baseline",
                "zero SD requires rho=0",
                field="sd_a/sd_g/rho",
                value=(self.sd_a, self.sd_g, self.rho),
                constraint="rho=0 whenever either standard deviation is zero",
            )
        if self.randomization_law == "independent_bernoulli_order":
            if self.cycles_per_unit is None or self.shared_roster is not None:
                _invalid(
                    "baseline",
                    "independent orders require cycles_per_unit only",
                    field="cycles_per_unit/shared_roster",
                    value=(self.cycles_per_unit, self.shared_roster),
                    constraint="independent orders require cycles_per_unit and no shared_roster",
                )
        elif self.cycles_per_unit is not None or self.shared_roster is None:
            _invalid(
                "baseline",
                "shared schedules require shared_roster only",
                field="cycles_per_unit/shared_roster",
                value=(self.cycles_per_unit, self.shared_roster),
                constraint="shared schedules require shared_roster and no cycles_per_unit",
            )
        if self.shared_roster is not None and (
            not self.shared_roster
            or any(not key.strip() for key in self.shared_roster)
            or len(set(self.shared_roster)) != len(self.shared_roster)
        ):
            _invalid(
                "roster",
                "shared_roster must contain distinct nonempty unit identifiers",
                field="shared_roster",
                value=self.shared_roster,
                constraint="nonempty distinct identifiers",
            )
        if self.effect_bounds is not None:
            lo, hi = self.effect_bounds
            if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
                _invalid(
                    "baseline",
                    "effect_bounds must be a finite increasing closed interval",
                    field="effect_bounds",
                    value=self.effect_bounds,
                    constraint="finite increasing closed interval",
                )
            if not lo <= self.delta_ref <= hi:
                _invalid(
                    "baseline",
                    "delta_ref must belong to effect_bounds",
                    field="delta_ref/effect_bounds",
                    value=(self.delta_ref, self.effect_bounds),
                    constraint="delta_ref within effect_bounds",
                )
        if self.mean_control is not None and not (
            math.isfinite(self.mean_control) and self.mean_control > 0
        ):
            _invalid(
                "baseline",
                "mean_control must be a finite positive control level",
                field="mean_control",
                value=self.mean_control,
                constraint="finite and > 0",
            )
        if self.sd_control is not None and not (
            math.isfinite(self.sd_control) and self.sd_control >= 0
        ):
            _invalid(
                "baseline",
                "sd_control must be a finite nonnegative spread",
                field="sd_control",
                value=self.sd_control,
                constraint="finite and >= 0",
            )
        if (self.mean_control is None) != (self.sd_control is None):
            _invalid(
                "baseline",
                "mean_control and sd_control must be provided together",
                field="sd_control" if self.mean_control is None else "mean_control",
                value=(self.mean_control, self.sd_control),
                constraint="both control fields or neither",
            )
        return self

    @property
    def randomization_law(self) -> RandomizationLaw:
        sequence = self.assignment.sequence
        if isinstance(sequence, BernoulliWindowOrder):
            _window_law_refusal()
        return sequence.scheme

    @property
    def independence_grain(self) -> IndependenceGrain:
        """Assignment grain; planning N still counts units for unit_cycle."""
        return self.assignment.sequence.independence_unit

    @property
    def planning_grain(self) -> Literal["unit", "shared_block"]:
        return "unit" if self.randomization_law == "independent_bernoulli_order" else "shared_block"


class SwitchbackPowerResult(CodedModel, BaseModel):
    """Immutable power result with a separate reason for every numeric null.

    ``mde_abs`` is the absolute favorable effect delta, not a standardized or
    relative lift. ``mde_relative`` is the total effect over the control level,
    ``mde_abs / mean_control``, not measured from the null. Achieved-power and
    required-N leave ``mde_abs`` null with ``mde_unavailable_reason='not_requested'``.
    Full assignment/window, labels, assumptions and decision metadata are
    retained in ``baseline`` and ``procedure`` (the rule compiled from the plan) and in
    their JSON serialization.

    A pilot baseline is answered by simulation. ``size_axis`` names what ``n`` counts: stores
    (``units``), cycles per store (``cycles``) or shared blocks (``blocks``). ``power``,
    ``power_lower`` and ``power_upper`` are the hardest treatment arm's power and simultaneous
    Monte Carlo bounds at the answer, or at the best size simulated when there is no answer;
    ``status`` is that design's verdict on the target, or ``ceiling_reached`` when the search
    reached its largest size first, with that size in ``limit`` and what set it in
    ``limit_kind``. ``bracket`` is the last size (or effect) found below the target and the first
    found at or above it; ``points`` are the designs reported for each arm, and ``assumption``
    how cycles beyond the pilot were drawn.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    power_kind: Literal["moment_t_approximation", "model_based_joint_admission_and_rejection"] = (
        "moment_t_approximation"
    )
    baseline: SwitchbackBaseline | SwitchbackTrajectoryBaseline | SwitchbackConversionBaseline
    procedure: ContrastDecisionProcedure
    n: int | None = Field(ge=2, strict=True)
    df: int | None = Field(ge=1, strict=True)
    delta: float | None = Field(allow_inf_nan=False)
    standard_error: float | None = Field(gt=0, allow_inf_nan=False)
    power: float | None = Field(ge=0, le=1, allow_inf_nan=False)
    mde_abs: float | None = Field(allow_inf_nan=False)
    admission_probability: float | None = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    mde_relative: float | None = Field(allow_inf_nan=False)
    relative_bounds_probability: float | None = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    n_unavailable_reason: UnavailableReason | None = None
    df_unavailable_reason: UnavailableReason | None = None
    delta_unavailable_reason: UnavailableReason | None = None
    standard_error_unavailable_reason: UnavailableReason | None = None
    power_unavailable_reason: UnavailableReason | None = None
    mde_unavailable_reason: UnavailableReason | None = None
    admission_probability_unavailable_reason: UnavailableReason | None = None
    mde_relative_unavailable_reason: UnavailableReason | None = None
    relative_bounds_probability_unavailable_reason: UnavailableReason | None = None
    status: Literal["attained", "undecided", "not_attained", "ceiling_reached"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    power_lower: float | None = Field(
        default=None, ge=0, le=1, allow_inf_nan=False, exclude_if=lambda value: value is None
    )
    power_upper: float | None = Field(
        default=None, ge=0, le=1, allow_inf_nan=False, exclude_if=lambda value: value is None
    )
    bracket: tuple[int | float | None, int | float] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    points: tuple[GridPoint, ...] = Field(default=(), exclude_if=lambda value: not value)
    size_axis: Literal["units", "cycles", "blocks"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    assumption: Literal["pilot_cycles", "resampled_cycles", "independent_windows"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    route: str | None = Field(default=None, exclude_if=lambda value: value is None)
    limit: int | float | None = Field(default=None, exclude_if=lambda value: value is None)
    limit_kind: Literal["search_bound", "window_budget", "effect_domain"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def _consistent(self) -> SwitchbackPowerResult:
        _require_null_reasons(
            self,
            {
                "n": "n_unavailable_reason",
                "df": "df_unavailable_reason",
                "delta": "delta_unavailable_reason",
                "standard_error": "standard_error_unavailable_reason",
                "power": "power_unavailable_reason",
                "mde_abs": "mde_unavailable_reason",
                "admission_probability": "admission_probability_unavailable_reason",
                "mde_relative": "mde_relative_unavailable_reason",
                "relative_bounds_probability": "relative_bounds_probability_unavailable_reason",
            },
        )
        # With cycles per store as the answer, df counts the fixed stores instead.
        counts_replicates = self.size_axis != "cycles"
        if (self.n is None) != (self.df is None) or (
            counts_replicates and self.n is not None and self.df != self.n - 1
        ):
            _invalid(
                "result",
                "df must equal n - 1 at the independent planning grain",
                field="n/df",
                value=(self.n, self.df),
                constraint="df=n-1 when n is provided, or both null",
            )
        if self.mde_abs is not None and self.mde_abs != self.delta:
            _invalid(
                "result",
                "mde_abs must equal the returned absolute effect delta",
                field="mde_abs/delta",
                value=(self.mde_abs, self.delta),
                constraint="mde_abs equals delta",
            )
        if self.mde_relative is not None and (
            not isinstance(self.baseline, SwitchbackBaseline)
            or self.baseline.mean_control is None
            or self.mde_abs is None
            or self.mde_relative != self.mde_abs / self.baseline.mean_control
        ):
            _invalid(
                "result",
                "mde_relative must equal mde_abs over the control level",
                field="mde_relative",
                value=(self.mde_relative, self.mde_abs),
                constraint="mde_relative = mde_abs / mean_control",
            )
        return self

    @property
    def planning_grain(self) -> Literal["unit", "shared_block"]:
        return self.baseline.planning_grain

    def __repr__(self) -> str:
        if self.power_kind != "model_based_joint_admission_and_rejection":
            return super().__repr__()
        return "\n".join(("SwitchbackPowerResult(", *_search_lines(self), ")"))

    __str__ = __repr__


def _percent(value: float) -> str:
    return f"{100 * value:.0f}%"


def _search_design(units: int | None, cycles: int | None, axis: str) -> str:
    if axis == "blocks":
        return f"{cycles} blocks"
    if axis == "cycles":
        return f"{cycles} cycles per unit, with {units} units"
    return f"{units} units, each running {cycles} cycles"


_SIZE_NOUNS = {"units": "units", "cycles": "cycles per unit", "blocks": "blocks"}

_ASSUMPTIONS = {
    "pilot_cycles": "future {noun} look like the pilot's {noun}",
    "resampled_cycles": "later cycles look like the pilot's cycles",
    "independent_windows": "each window converts on its own, at the pilot's rate",
}


def _no_answer(result: SwitchbackPowerResult, noun: str, best: str) -> str:
    """Why there is no answer and what to do next, in plain sentences."""
    reason = result.n_unavailable_reason if result.size_axis else result.mde_unavailable_reason
    if result.status == "ceiling_reached":
        limit = "" if result.limit is None else f" up to {result.limit:.4g}{noun}"
        what = "effect" if result.size_axis is None else "size"
        return f"none. No {what}{limit} reaches the target power."
    if reason == "non_favorable_effect":
        return "none. The effect is zero or in the direction the test does not look for."
    if reason == "effect_outside_domain":
        return "none. No effect keeps the conversion rate between 0% and 100%."
    if result.status == "undecided":
        return (
            f"none. At {best}, simulation error leaves it unclear whether power reaches the "
            "target; ask again with a slightly larger effect or size."
        )
    best_text = f" The best was {best}." if best else ""
    return (
        f"none. None of the sizes checked reaches the target power.{best_text} "
        "Ask again with a larger effect or more units."
    )


def _search_lines(result: SwitchbackPowerResult) -> list[str]:
    """The answer with its unit, the power and its simulation error, and what was assumed."""
    effect_search = result.size_axis is None
    axis = result.size_axis or ("blocks" if result.planning_grain == "shared_block" else "units")
    if effect_search:
        at = [p for p in result.points if p.delta == result.mde_abs]
    else:
        at = [p for p in result.points if result.n is not None and p.n == result.n]
    shown = at or [
        p for p in result.points if p.power == result.power and p.power_lower == result.power_lower
    ]
    first = shown[0] if shown else None
    design = "" if first is None else _search_design(first.units, first.cycles, axis)
    if effect_search:
        if result.mde_abs is not None:
            lines = [
                f"  smallest effect: {result.mde_abs:.3g} in {result.baseline.metric}, with {design}"
            ]
        else:
            lines = [f"  smallest effect: {_no_answer(result, '', design)}"]
    elif result.n is not None:
        lines = [f"  answer: {design}"]
    else:
        lines = [f"  answer: {_no_answer(result, f' {_SIZE_NOUNS[axis]}', design)}"]
    if result.power is not None and result.power_lower is not None:
        several = len({p.arm for p in result.points}) > 1
        lines.append(
            f"  power: {_percent(result.power)} ({_percent(result.power_lower)} to "
            f"{_percent(result.power_upper or result.power)} allowing for simulation error)"
            f"{', for the hardest arm to detect' if several else ''}"
        )
    if result.assumption is not None:
        noun = "blocks" if axis == "blocks" else "units"
        lines.append(f"  assumes: {_ASSUMPTIONS[result.assumption].format(noun=noun)}")
    if result.route is not None:
        lines.append(f"  next step: {result.route}")
    return lines


def _result(
    baseline: SwitchbackBaseline,
    procedure: ContrastDecisionProcedure,
    *,
    n: int | None,
    delta: float | None,
    reason: UnavailableReason = "numerical_resolution",
    se: float | None = None,
    power: float | None = None,
    mde: float | None = None,
    mde_reason: UnavailableReason | None = "not_requested",
    se_reason: UnavailableReason | None = None,
) -> SwitchbackPowerResult:
    admission_probability = _admission_value(n, baseline) if n is not None else None
    admission_reason: UnavailableReason | None
    if n is None:
        admission_reason = reason
    elif admission_probability is None:
        admission_reason = "numerical_resolution"
    else:
        admission_reason = None
    mde_relative, mde_relative_reason = relative_mde(baseline.mean_control, mde, mde_reason)
    relative_probability, relative_reason = _relative_bounds_probability(
        n, baseline, procedure, admission_probability, reason
    )
    return SwitchbackPowerResult(
        baseline=baseline,
        procedure=procedure,
        n=n,
        df=None if n is None else n - 1,
        delta=delta,
        standard_error=se,
        power=power,
        mde_abs=mde,
        admission_probability=admission_probability,
        mde_relative=mde_relative,
        relative_bounds_probability=relative_probability,
        n_unavailable_reason=reason if n is None else None,
        df_unavailable_reason=reason if n is None else None,
        admission_probability_unavailable_reason=admission_reason,
        delta_unavailable_reason=reason if delta is None else None,
        standard_error_unavailable_reason=(se_reason or reason) if se is None else None,
        power_unavailable_reason=reason if power is None else None,
        mde_unavailable_reason=mde_reason if mde is None else None,
        mde_relative_unavailable_reason=mde_relative_reason,
        relative_bounds_probability_unavailable_reason=relative_reason,
    )


def _moment_baseline(result: SwitchbackPowerResult) -> SwitchbackBaseline:
    """The paired-mean baseline of a result the moment solvers produced."""
    assert isinstance(result.baseline, SwitchbackBaseline)
    return result.baseline


def _checked_baseline(baseline: object) -> SwitchbackBaseline:
    """A revalidated copy of a moment baseline, refusing any other object."""
    if not isinstance(baseline, SwitchbackBaseline):
        _invalid(
            "baseline",
            "baseline must be SwitchbackBaseline",
            field="baseline",
            value=baseline,
            constraint="SwitchbackBaseline instance",
        )
    try:
        return SwitchbackBaseline.model_validate(baseline)
    except InvalidRequestError:
        raise
    except ValidationError as exc:
        _invalid(
            "baseline",
            str(exc),
            field="baseline",
            value=baseline,
            constraint="valid SwitchbackBaseline model",
        )


def _prepare(
    baseline: SwitchbackBaseline, procedure: ContrastDecisionProcedure
) -> tuple[SwitchbackBaseline, ContrastDecisionProcedure, UnavailableReason | None]:
    baseline = _checked_baseline(baseline)
    if baseline.planning_grain == "shared_block" and procedure.reference is not None:
        _unit_refuse(
            "unit_cycle.reference_mismatch",
            reason="unit_reference_on_shared_schedule",
        )
    if procedure.reference is not None and procedure.reference.kind != "unit_t_approximation":
        _invalid(
            "plan",
            "variance-envelope references require unit_cycle_model_power",
            field="plan",
            value=procedure.reference.kind,
            constraint="unit_t_approximation for switchback planning",
            route="Use unit_cycle_model_power for a variance-envelope reference.",
        )
    reason: UnavailableReason | None = (
        "metadata_mismatch" if baseline.metric != procedure.metric else None
    )
    return baseline, procedure, reason


def _check_n(n: object) -> int:
    count = _as_count(n)
    if count is None or not 2 <= count <= 2**53:
        _invalid(
            "n",
            "n must be an independent unit/block integer in [2, 2**53]",
            field="n",
            value=n,
            constraint="integer in [2, 2**53], excluding bool",
        )
    return count


_ADMISSION_PRECISIONS = (80, 160, 320)
_ADMISSION_MAX_COUNTS = 65_536
_ADMISSION_TAIL_SCALE = 2**72
_ADMISSION_MAX_WIDTH = Fraction(1, 2**60)
_REQUIRED_SCAN_LIMIT = 4096
_ZERO = Decimal(0)
_ONE = Decimal(1)


def _admission_bounds(n: int, baseline: SwitchbackBaseline) -> tuple[Fraction, Fraction] | None:
    """Enclosure of the probability both cycle orders occur and the split passes the 1e-6 check.

    Independent-order designs have no such refusal, so admission is exactly 1. None means the
    enclosure is unresolved, which is distinct from any probability value.
    """
    if baseline.planning_grain != "shared_block":
        return Fraction(1), Fraction(1)
    sequence = baseline.assignment.sequence
    assert sequence.scheme == "shared_schedule"
    return _shared_admission(n, sequence.probability_ct)


def _published_admission(bounds: tuple[Fraction, Fraction]) -> float:
    """Binary64 midpoint of an admission enclosure, within one ulp of the exact value.

    The enclosure is at most 2**-60 wide and its endpoints round to adjacent binary64 values,
    so the midpoint is within one ulp of the exact admission.
    """
    return float((bounds[0] + bounds[1]) / 2)


def _admission_value(n: int, baseline: SwitchbackBaseline) -> float | None:
    """Published binary64 admission, or None while its enclosure is unresolved."""
    bounds = _admission_bounds(n, baseline)
    return None if bounds is None else _published_admission(bounds)


@lru_cache(maxsize=4096)
def _shared_admission(n: int, p: float) -> tuple[Fraction, Fraction] | None:
    """Enclose the mass of block counts whose two-sided binomial p-value clears 1e-6.

    The accepted counts are the contiguous interval from unit_cycle_admission_rule, intersected
    with the counts that realize both orders (1..n-1). An empty intersection is exactly zero
    admission, not uncertainty; a refusal of the interval provider is unresolved.
    """
    try:
        rule = unit_cycle_admission_rule(n, p)
    except InvalidRequestError:
        return None
    low, high = max(1, rule.minimum_ct), min(n - 1, rule.maximum_ct)
    if low > high:
        return Fraction(0), Fraction(0)
    for digits in _ADMISSION_PRECISIONS:
        bounds = _admission_mass(n, p, low, high, digits)
        if bounds is None:
            # Count-window exhaustion is final; more digits only refine an enclosure.
            return None
        lower, upper = bounds
        adjacent = math.nextafter(float(lower), 1.0) >= float(upper)
        if upper - lower <= _ADMISSION_MAX_WIDTH and adjacent:
            return bounds
    return None


def _admission_mass(
    n: int, p: float, low: int, high: int, digits: int
) -> tuple[Fraction, Fraction] | None:
    """Outward-rounded bounds on the binomial mass of counts in [low, high].

    Weights are masses divided by the modal mass, so the normalizer cancels. Each neighbouring
    ratio is an exact integer quotient rounded outward. The ratio decreases away from the mode,
    so each omitted tail is bounded by a geometric series in its boundary ratio. None means the
    window exceeded the count budget.
    """
    a, b = p.as_integer_ratio()
    c = b - a
    down = Context(prec=digits, rounding=ROUND_FLOOR)
    up = Context(prec=digits, rounding=ROUND_CEILING)

    def ratio(numerator: int, denominator: int) -> tuple[Decimal, Decimal]:
        return (
            down.divide(Decimal(numerator), Decimal(denominator)),
            up.divide(Decimal(numerator), Decimal(denominator)),
        )

    def tail(boundary_ratio: Decimal | None, boundary_weight: Decimal) -> Decimal | None:
        if boundary_ratio is None:
            return _ZERO
        if boundary_ratio >= _ONE:
            return None
        return up.divide(
            up.multiply(boundary_weight, boundary_ratio), down.subtract(_ONE, boundary_ratio)
        )

    mode = min(n, (n + 1) * a // b)
    left, left_lo, left_hi = mode, _ONE, _ONE
    right, right_lo, right_hi = mode, _ONE, _ONE
    total_lo = total_hi = _ONE
    accepted_lo = accepted_hi = _ONE if low <= mode <= high else _ZERO
    window = 1
    while True:
        left_step = ratio(left * c, (n - left + 1) * a) if left > 0 else None
        right_step = ratio((n - right) * a, (right + 1) * c) if right < n else None
        left_tail = tail(None if left_step is None else left_step[1], left_hi)
        right_tail = tail(None if right_step is None else right_step[1], right_hi)
        if left_tail is not None and right_tail is not None:
            omitted = up.add(left_tail, right_tail)
            if Fraction(omitted) * _ADMISSION_TAIL_SCALE <= Fraction(total_lo):
                excess = _ZERO
                if left > 0 and low <= left - 1:
                    excess = up.add(excess, left_tail)
                if right < n and right + 1 <= high:
                    excess = up.add(excess, right_tail)
                lower = down.divide(accepted_lo, up.add(total_hi, omitted))
                upper = up.divide(up.add(accepted_hi, excess), total_lo)
                return Fraction(lower), min(Fraction(1), Fraction(upper))
        if window >= _ADMISSION_MAX_COUNTS:
            return None
        expand_left = left_step is not None and (
            left_tail is None or (right_tail is not None and left_tail >= right_tail)
        )
        if expand_left:
            assert left_step is not None
            left -= 1
            left_lo = down.multiply(left_lo, left_step[0])
            left_hi = up.multiply(left_hi, left_step[1])
            new_lo, new_hi, count = left_lo, left_hi, left
        else:
            assert right_step is not None
            right += 1
            right_lo = down.multiply(right_lo, right_step[0])
            right_hi = up.multiply(right_hi, right_step[1])
            new_lo, new_hi, count = right_lo, right_hi, right
        total_lo = down.add(total_lo, new_lo)
        total_hi = up.add(total_hi, new_hi)
        if low <= count <= high:
            accepted_lo = down.add(accepted_lo, new_lo)
            accepted_hi = up.add(accepted_hi, new_hi)
        window += 1


def _relative_bounds_probability(
    n: int | None,
    baseline: SwitchbackBaseline,
    procedure: ContrastDecisionProcedure,
    admission_probability: float | None,
    reason: UnavailableReason,
) -> tuple[float | None, UnavailableReason | None]:
    """Chance the percent-lift bounds are finite: P(sqrt(n)*mean_C/sd_C > q) times admission.

    q is the Student-t critical value on n-1 df: alpha/2 two-sided, alpha one-sided.
    The noncentral survival function evaluates this upper tail directly, not as 1 - alpha.
    A degenerate additive variance at the requested effect, or a metadata mismatch (the
    baseline describes another procedure), withholds the bounds. So does an admission
    probability that cannot be resolved.
    """
    if baseline.mean_control is None or baseline.sd_control is None:
        return None, "not_requested"
    if n is None or reason in {"degenerate_zero_variance", "metadata_mismatch"}:
        return None, reason
    if baseline.sd_control == 0:
        return 0.0, None
    if admission_probability is None:
        return None, "numerical_resolution"
    tail = procedure.alpha / 2 if procedure.alternative == "two-sided" else procedure.alpha
    try:
        critical = student_t_isf(tail, n - 1)
    except ArithmeticError:
        return None, "numerical_resolution"
    ncp = math.sqrt(n) * baseline.mean_control / baseline.sd_control
    if not math.isfinite(critical) or not math.isfinite(ncp):
        return None, "unrepresentable"
    value = admission_probability * float(nct.sf(critical, n - 1, ncp))
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        return None, "numerical_resolution"
    return value, None


def _variance(delta: Fraction, baseline: SwitchbackBaseline) -> Fraction:
    """Exact Cholesky squares for binary64 inputs, including exact zero tests.

    Rational arithmetic also protects delta-delta_ref, intermediate squares,
    and near cancellation. The residual uses (1-|rho|)(1+|rho|), never 1-rho².
    """
    sa, sg, rho = map(Fraction, (baseline.sd_a, baseline.sd_g, baseline.rho))
    dsg = (delta - Fraction(baseline.delta_ref)) * sg
    return (sa + rho * dsg) ** 2 + dsg**2 * (1 - abs(rho)) * (1 + abs(rho))


def _decimal(value: Fraction) -> Decimal:
    return Decimal(value.numerator) / Decimal(value.denominator)


def _sqrt(value: Fraction) -> float:
    with localcontext() as ctx:
        ctx.prec = 100
        result = float(_decimal(value).sqrt())
    if not math.isfinite(result):
        return result
    # Decimal-to-float rounding can straddle an exact binary midpoint.
    # Compare squared rational midpoints, including half the least subnormal.
    even = struct.unpack(">Q", struct.pack(">d", result))[0] % 2 == 0
    if result > 0:
        previous = math.nextafter(result, 0.0)
        midpoint = (Fraction(previous) + Fraction(result)) / 2
        if value < midpoint**2 or (value == midpoint**2 and not even):
            return previous
    following = math.nextafter(result, math.inf)
    if math.isfinite(following):
        midpoint = (Fraction(result) + Fraction(following)) / 2
        if value > midpoint**2 or (value == midpoint**2 and not even):
            return following
    return result


def _nc(distance: Fraction, variance: Fraction, n: int) -> float:
    if distance == 0:
        return 0.0
    # A dimensionless variance avoids cancelling huge logarithms. The existing
    # helper supplies its signed overflow limit without raw float squares.
    ratio = variance / (n * distance**2)
    with localcontext() as ctx:
        ctx.prec = 80
        log_ratio = float(_decimal(ratio).ln())
    return _noncentrality(1.0 if distance > 0 else -1.0, log_ratio)


def _power(nc: float, n: int, procedure: ContrastDecisionProcedure) -> float | None:
    try:
        tail = (
            _conservative_divide(procedure.alpha, 2)
            if procedure.alternative == "two-sided"
            else procedure.alpha
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            value = _scalar_power_from_nc(
                nc,
                alternative=procedure.alternative,
                tail_alpha=tail,
                dof=n - 1,
            )
    except (InvalidRequestError, OverflowError, FloatingPointError, RuntimeWarning):
        return None
    return value if math.isfinite(value) and 0 <= value <= 1 else None


def _inside(delta: float, baseline: SwitchbackBaseline) -> bool:
    return (
        baseline.effect_bounds is None
        or baseline.effect_bounds[0] <= delta <= baseline.effect_bounds[1]
    )


def _two_arm_achieved_power(
    n: int,
    delta: float,
    baseline: SwitchbackBaseline,
    procedure: ContrastDecisionProcedure,
) -> SwitchbackPowerResult:
    """Noncentral-t planning power at SE=sqrt(V(delta)/n), df=n-1, under a compiled rule.

    A true zero variance is unavailable. Positive variance below float range
    remains positive for power calculation; only an unrepresentable SE is null.
    Effects are normalized to binary64 before calculation and recording.
    """
    n = _check_n(n)
    delta = _check_delta(delta)
    baseline, procedure, reason = _prepare(baseline, procedure)
    if reason is not None:
        return _result(baseline, procedure, n=n, delta=delta, reason=reason)
    if not _inside(delta, baseline):
        return _result(baseline, procedure, n=n, delta=delta, reason="effect_outside_domain")
    variance = _variance(Fraction(delta), baseline)
    if variance == 0:
        return _result(baseline, procedure, n=n, delta=delta, reason="degenerate_zero_variance")
    se = _sqrt(variance / n)
    power_given_admissible = _power(
        _nc(Fraction(delta) - Fraction(procedure.null_abs), variance, n), n, procedure
    )
    admission = _admission_value(n, baseline)
    power = (
        None
        if power_given_admissible is None or admission is None
        else power_given_admissible * admission
    )
    return _result(
        baseline,
        procedure,
        n=n,
        delta=delta,
        power=power,
        se=se if 0 < se < math.inf else None,
        se_reason="unrepresentable",
    )


def _coefficients(
    baseline: SwitchbackBaseline, null: float, sign: int
) -> tuple[Fraction, Fraction, Fraction]:
    sa, sg, rho = map(Fraction, (baseline.sd_a, baseline.sd_g, baseline.rho))
    d0 = Fraction(null) - Fraction(baseline.delta_ref)
    a = sg**2
    b = sign * (sa * sg * rho + d0 * a)
    return a, b, _variance(Fraction(null), baseline)


def _quadratic_roots(
    n: int,
    level: float,
    a: Fraction,
    b: Fraction,
    c: Fraction,
) -> tuple[Decimal, ...]:
    """Solve (signal_scale-L²a)x²-2L²bx-L²c=0; signal_scale=n.

    All discriminant arithmetic is exact. One root uses the large-magnitude
    sum, the other the product of roots, so neither loses a small root.
    """
    l2 = Fraction(level) ** 2
    leading, half_linear, constant = Fraction(n) - l2 * a, -l2 * b, -l2 * c
    if leading == 0:
        return () if half_linear == 0 else (_decimal(-constant / (2 * half_linear)),)
    discriminant = half_linear**2 - leading * constant
    if discriminant < 0:
        return ()
    with localcontext() as ctx:
        ctx.prec = 100
        radical = _decimal(discriminant).sqrt()
        q = -_decimal(half_linear) - (radical if half_linear >= 0 else -radical)
        if q == 0:
            return (Decimal(0),)
        roots = (q / _decimal(leading), _decimal(constant) / q)
        return tuple(sorted(root for root in roots if root >= 0))


def _effect(null: float, sign: int, distance: Fraction | Decimal) -> float:
    with localcontext() as ctx:
        ctx.prec = 100
        x = _decimal(distance) if isinstance(distance, Fraction) else distance
        return float(Decimal.from_float(null) + sign * x)


def _favorable_power(nc: float, n: int, procedure: ContrastDecisionProcedure) -> float | None:
    return _power(-nc if procedure.alternative == "less" else nc, n, procedure)


def _required_nc(n: int, procedure: ContrastDecisionProcedure, target: float) -> float | None:
    """Invert only the scalar reference distribution, once per MDE query."""
    upper = 1.0
    for _ in range(1024):
        value = _favorable_power(upper, n, procedure)
        if value is None:
            return None
        if value >= target:
            break
        upper *= 2
    else:
        return None

    def objective(nc: float) -> float:
        value = _favorable_power(nc, n, procedure)
        return math.nan if value is None else value - target

    try:
        return float(
            brentq(objective, 0, upper, xtol=math.ulp(0.0), rtol=4 * sys.float_info.epsilon)
        )
    except (ValueError, RuntimeError):
        return None


def _certify_effect(
    candidate: float,
    start: float,
    top: float,
    n: int,
    baseline: SwitchbackBaseline,
    procedure: ContrastDecisionProcedure,
    target: float,
) -> SwitchbackPowerResult:
    """Round an analytic root to the first feasible public float on its branch.

    Float-key refinement is secondary to the analytic inversion and restricted
    to the proven ascending branch. Both the answer and predecessor are checked
    through the public achieved-power calculation, including shifted-null rounding.
    """
    sign = _search_sign(procedure)

    def evaluate(t: float) -> SwitchbackPowerResult:
        return _two_arm_achieved_power(n, sign * t, baseline, procedure)

    def finish(row: SwitchbackPowerResult) -> SwitchbackPowerResult:
        return row.model_copy(update={"mde_abs": row.delta, "mde_unavailable_reason": None})

    def failed(reason: UnavailableReason) -> SwitchbackPowerResult:
        return _result(baseline, procedure, n=n, delta=None, reason=reason, mde_reason=reason)

    lower, upper = sign * start, sign * top
    t = min(upper, max(lower, sign * candidate))
    # Usually rounding the analytic root needs fewer than ten neighboring floats.
    for _ in range(32):
        row = evaluate(t)
        if row.power is None:
            return failed("numerical_resolution")
        if row.power >= target:
            prev = math.nextafter(t, -math.inf)
            if prev < lower:
                return finish(row)
            previous = evaluate(prev)
            if previous.power is None:
                return failed("numerical_resolution")
            if previous.power < target:
                return finish(row)
            upper, t = t, prev
        else:
            lower = math.nextafter(t, math.inf)
            if lower > upper:
                return failed("unrepresentable")
            t = lower
    # For a large offset or flat peak, refine float rounding, not the quadratic.
    high_row = evaluate(upper)
    if high_row.power is None:
        return failed("numerical_resolution")
    if high_row.power < target:
        return failed("numerical_resolution")
    lo_ordinal, hi_ordinal = float_ordinal(lower), float_ordinal(upper)
    while lo_ordinal < hi_ordinal:
        mid = (lo_ordinal + hi_ordinal) // 2
        row = evaluate(float_from_ordinal(mid))
        if row.power is None:
            return failed("numerical_resolution")
        if row.power >= target:
            hi_ordinal = mid
        else:
            lo_ordinal = mid + 1
    row = evaluate(float_from_ordinal(lo_ordinal))
    previous_t = math.nextafter(float_from_ordinal(lo_ordinal), -math.inf)
    if previous_t >= sign * start:
        previous = evaluate(previous_t)
        if previous.power is None or previous.power >= target:
            return failed("numerical_resolution")
    return finish(row)


def _peak_bounds(
    n: int,
    baseline: SwitchbackBaseline,
    procedure: ContrastDecisionProcedure,
    target: float,
    start_t: float,
    top_t: float,
) -> tuple[float, float | None, UnavailableReason | None]:
    """Limit the ascending branch and retain the first descending public float."""
    sign = _search_sign(procedure)
    null = procedure.null_abs
    a, b, c = _coefficients(baseline, null, sign)
    descending_start: float | None = None
    if b < 0:
        peak = -c / b
        peak_variance = a * peak**2 + 2 * b * peak + c
        if peak_variance:
            peak_power = _favorable_power(_nc(peak, peak_variance, n), n, procedure)
            if peak_power is not None and peak_power < target:
                return top_t, None, "unattained"
            # A huge peak NC can exceed the tail backend's range while the
            # ascending root is resolvable. The quadratic still identifies it.
        exact_t = Fraction(sign) * Fraction(null) + peak
        try:
            peak_t = float(exact_t)
        except OverflowError:
            peak_t = math.inf
        # There may be no feasible ascending float, but the first descending
        # float can still lie between the roots. Keep that candidate too.
        if math.isfinite(peak_t):
            descending_t = peak_t
            if Fraction(descending_t) < exact_t or (
                peak_variance == 0 and Fraction(descending_t) == exact_t
            ):
                descending_t = math.nextafter(descending_t, math.inf)
            if start_t <= descending_t <= top_t:
                descending_start = sign * descending_t
            if Fraction(peak_t) > exact_t or (peak_variance == 0 and Fraction(peak_t) == exact_t):
                peak_t = math.nextafter(peak_t, -math.inf)
            top_t = min(top_t, peak_t)
    return top_t, descending_start, None


def _finish_mde(
    result: SwitchbackPowerResult,
    descending_start: float | None,
    top_t: float,
    target: float,
) -> SwitchbackPowerResult:
    """Check the descending candidate only after excluding every ascending float."""
    n, baseline, procedure = result.n, _moment_baseline(result), result.procedure
    assert n is not None
    sign = _search_sign(procedure)

    def failed(reason: UnavailableReason) -> SwitchbackPowerResult:
        return _result(baseline, procedure, n=n, delta=None, reason=reason, mde_reason=reason)

    if result.mde_unavailable_reason == "unrepresentable" and descending_start is not None:
        descending = _two_arm_achieved_power(n, descending_start, baseline, procedure)
        if descending.power is None:
            return failed("numerical_resolution")
        if descending.power >= target:
            previous_delta = sign * math.nextafter(sign * descending_start, -math.inf)
            previous = _two_arm_achieved_power(n, previous_delta, baseline, procedure)
            if (previous.power is not None and previous.power < target) or (
                previous.power_unavailable_reason == "degenerate_zero_variance"
            ):
                return descending.model_copy(
                    update={
                        "mde_abs": descending_start,
                        "mde_unavailable_reason": None,
                    }
                )
            return failed("numerical_resolution")
    if result.mde_unavailable_reason == "unrepresentable" and baseline.effect_bounds is not None:
        endpoint = sign * (baseline.effect_bounds[0] if sign < 0 else baseline.effect_bounds[1])
        if top_t == endpoint:
            return failed("unattained")
    return result


def _constant_mde(
    n: int,
    baseline: SwitchbackBaseline,
    procedure: ContrastDecisionProcedure,
    target_power: float,
    target_power_given_admissible: float,
    start_t: float,
    top_t: float,
) -> SwitchbackPowerResult:
    """Handle an excluded zero-variance null and a constant positive half-line."""
    sign = _search_sign(procedure)
    a = Fraction(baseline.sd_g) ** 2

    def failed(reason: UnavailableReason) -> SwitchbackPowerResult:
        return _result(baseline, procedure, n=n, delta=None, reason=reason, mde_reason=reason)

    constant = _favorable_power(_nc(Fraction(1), a, n), n, procedure)
    if constant is None:
        return failed("numerical_resolution")
    if constant < target_power_given_admissible:
        return failed("unattained")
    start_t = max(start_t, math.nextafter(sign * procedure.null_abs, math.inf))
    if start_t > top_t or not math.isfinite(start_t):
        return failed("unrepresentable")
    return _certify_effect(
        sign * start_t, sign * start_t, sign * top_t, n, baseline, procedure, target_power
    )


def _conditional_target(
    n: int, baseline: SwitchbackBaseline, target_power: float
) -> float | Literal["unattained", "numerical_resolution"]:
    """Power required given an admissible schedule, or why no effect can reach the target."""
    bounds = _admission_bounds(n, baseline)
    if bounds is None:
        return "numerical_resolution"
    admission_low, admission_high = bounds
    if admission_high <= Fraction(target_power):
        # Conditional power is a survival probability below 1 at every finite delta, so a
        # rescaled target >= 1 is unattainable (equality included, as at the asymptote). Report
        # "unattained" before _required_nc sees it: with a=0 it would return None and misreport
        # "numerical_resolution". Admission is not monotone in blocks; probability_ct nearer 0.5 raises the both-orders probability.
        return "unattained"
    if admission_low <= Fraction(target_power):
        # The enclosure straddles the target, so the ceiling is undecided at this resolution.
        return "numerical_resolution"
    return target_power / _published_admission(bounds)


def _two_arm_minimum_detectable_effect(
    n: int,
    baseline: SwitchbackBaseline,
    procedure: ContrastDecisionProcedure,
    *,
    target_power: float,
) -> SwitchbackPowerResult:
    """First favorable absolute effect attaining target_power, analytically inverted.

    mde_relative is mde_abs over the control level. It is recomputed here on the
    returned row, since several solver paths copy mde_abs without revalidating.
    """
    row = _minimum_detectable_effect(n, baseline, procedure, target_power=target_power)
    mde_relative, reason = relative_mde(
        _moment_baseline(row).mean_control, row.mde_abs, row.mde_unavailable_reason
    )
    return row.model_copy(
        update={"mde_relative": mde_relative, "mde_relative_unavailable_reason": reason}
    )


def _minimum_detectable_effect(
    n: int,
    baseline: SwitchbackBaseline,
    procedure: ContrastDecisionProcedure,
    *,
    target_power: float,
) -> SwitchbackPowerResult:
    """First favorable absolute effect attaining target_power, analytically inverted.

    Write delta=null_abs+sign*x, x>=0, and V=a*x²+2*b*x+c. The derivative
    of x/sqrt(V) has sign b*x+c. For b<0 the maximum is at -c/b;
    otherwise the curve increases to sqrt(n/a) (or infinity when a=0).
    A zero-variance maximum is excluded. c=0 is a constant positive
    half-line; a=c=0 is wholly degenerate. Asymptote equality is unattained.
    """
    n = _check_n(n)
    _check_target(target_power)

    def failed(reason: UnavailableReason) -> SwitchbackPowerResult:
        return _result(baseline, procedure, n=n, delta=None, reason=reason, mde_reason=reason)

    baseline, procedure, reason = _prepare(baseline, procedure)
    if reason is not None:
        return failed(reason)
    conditional = _conditional_target(n, baseline, target_power)
    if isinstance(conditional, str):
        return failed(conditional)
    target_power_given_admissible = conditional
    sign = _search_sign(procedure)
    null = procedure.null_abs
    a, b, c = _coefficients(baseline, null, sign)
    start_t = sign * null
    top_t = sys.float_info.max
    if baseline.effect_bounds is not None:
        bounds = sorted(sign * value for value in baseline.effect_bounds)
        start_t, top_t = max(start_t, bounds[0]), bounds[1]
    if start_t > top_t:
        return failed("effect_outside_domain")
    start = sign * start_t
    initial = _two_arm_achieved_power(n, start, baseline, procedure)
    if start == null and initial.power is not None and initial.power >= target_power:
        return initial.model_copy(update={"mde_abs": start, "mde_unavailable_reason": None})
    if initial.power is None and initial.power_unavailable_reason != "degenerate_zero_variance":
        return failed("numerical_resolution")
    if a == 0 and c == 0:
        return failed("degenerate_zero_variance")
    if c == 0:
        return _constant_mde(
            n, baseline, procedure, target_power, target_power_given_admissible, start_t, top_t
        )

    if a > 0 and b >= 0:
        asymptote = _favorable_power(_nc(Fraction(1), a, n), n, procedure)
        if asymptote is None:
            return failed("numerical_resolution")
        if asymptote <= target_power_given_admissible:
            return failed("unattained")

    if initial.power is not None and initial.power >= target_power:
        return initial.model_copy(update={"mde_abs": start, "mde_unavailable_reason": None})
    top_t, descending_start, reason = _peak_bounds(
        n,
        baseline,
        procedure,
        target_power_given_admissible,
        start_t,
        top_t,
    )
    if reason is not None:
        return failed(reason)
    if start_t > top_t:
        if descending_start is not None:
            return _finish_mde(failed("unrepresentable"), descending_start, top_t, target_power)
        return failed("unattained")
    if _variance(Fraction(sign * start_t), baseline) == 0:
        start_t = math.nextafter(start_t, math.inf)
    if start_t > top_t:
        return failed("unrepresentable")
    null_power = _favorable_power(0, n, procedure)
    if null_power is None:
        return failed("numerical_resolution")
    if null_power >= target_power_given_admissible:
        return _certify_effect(
            sign * start_t, sign * start_t, sign * top_t, n, baseline, procedure, target_power
        )
    level = _required_nc(n, procedure, target_power_given_admissible)
    if level is None:
        return failed("numerical_resolution")
    roots = _quadratic_roots(n, level, a, b, c)
    # Near tangency the reference inversion can round L just above the maximum.
    # The directly evaluated peak is the feasible rounding bracket in that case.
    candidate = _effect(null, sign, roots[0]) if roots else sign * top_t
    result = _certify_effect(
        candidate, sign * start_t, sign * top_t, n, baseline, procedure, target_power
    )
    return _finish_mde(result, descending_start, top_t, target_power)


class _PowerUnavailable(Exception):
    """Raised when a planning power cannot be enclosed during a size search."""

    def __init__(self, reason: UnavailableReason) -> None:
        super().__init__(reason)
        self.reason = reason


def _both_orders_probability(probability: float, count: int) -> float:
    """Probability that count blocks realize both cycle orders, in binary64.

    Logarithms keep tiny and large powers accurate.
    """
    all_ct = math.exp(count * math.log(probability))
    all_control = math.exp(count * math.log1p(-probability))
    return 1.0 - all_ct - all_control


def _joint_requirement(
    delta: float,
    baseline: SwitchbackBaseline,
    procedure: ContrastDecisionProcedure,
    probability: float,
    target_power: float,
) -> int:
    """Smallest n whose conditional power times both-orders probability reaches target.

    Achieved shared-schedule power is conditional power times admission, and admission is at
    most the probability that both cycle orders occur. Both factors are nondecreasing in n for
    favorable effects, so their product is too, and this bounds the requirement from below.
    The margin absorbs floating-point rounding so the bound never exceeds the true requirement.
    """
    variance = _variance(Fraction(delta), baseline)
    distance = Fraction(delta) - Fraction(procedure.null_abs)
    threshold = target_power - 1e-9

    def reaches(count: int) -> bool:
        power = _power(_nc(distance, variance, count), count, procedure)
        if power is None:
            raise _PowerUnavailable("numerical_resolution")
        return power * _both_orders_probability(probability, count) >= threshold

    low, high = 2, 4
    while not reaches(high):
        if high == 2**53:
            raise _PowerUnavailable("unrepresentable")
        low, high = high, min(2**53, high * 2)
    return bisect_first_true(low + 1, high, reaches)


def _two_arm_required_blocks_or_units(
    delta: float,
    baseline: SwitchbackBaseline,
    procedure: ContrastDecisionProcedure,
    *,
    target_power: float,
) -> SwitchbackPowerResult:
    """Smallest integer independent N>=2 meeting target, with df=N-1 each time.

    For fixed delta, V(delta)>0 is fixed and the reference is the one-sample
    Gaussian t experiment with noncentrality sqrt(N)*(delta-null)/sqrt(V).
    Its one-sided invariant test (two-sided symmetric unbiased test) is most
    powerful in its class. Ignoring the added observation gives an admissible
    test at N+1 with the old power; optimality therefore proves nondecreasing
    power. This argument is for the planning reference, not the branch law.
    Independent-order doubling and bisection use that property for favorable effects.
    Shared-schedule admission breaks it: the product of conditional power and the both-orders
    probability bounds the search from below, and candidates from that bound are scanned in order.
    The exact-integer float reference range is capped at 2**53.
    """
    _check_target(target_power)
    first = _two_arm_achieved_power(2, delta, baseline, procedure)
    assert first.delta is not None
    delta = first.delta
    baseline, procedure = _moment_baseline(first), first.procedure

    def failed(reason: UnavailableReason) -> SwitchbackPowerResult:
        return _result(baseline, procedure, n=None, delta=delta, reason=reason)

    if first.power is None:
        return failed(first.power_unavailable_reason or "numerical_resolution")
    distance = Fraction(delta) - Fraction(procedure.null_abs)
    if (
        distance == 0
        or (procedure.alternative == "greater" and distance < 0)
        or (procedure.alternative == "less" and distance > 0)
    ):
        return failed("non_favorable_effect")
    if first.power >= target_power:
        return first
    if baseline.planning_grain == "shared_block":
        # Achieved power is at most conditional power times the both-orders probability. That
        # product is nondecreasing in n, so its first crossing of the target bounds the search
        # from below. Admission is not monotone, so candidates from that bound are checked in order.
        sequence = baseline.assignment.sequence
        assert sequence.scheme == "shared_schedule"
        try:
            start = _joint_requirement(
                delta, baseline, procedure, float(sequence.probability_ct), target_power
            )
        except _PowerUnavailable as error:
            return failed(error.reason)
        for count in range(start, min(2**53, start + _REQUIRED_SCAN_LIMIT - 1) + 1):
            row = _two_arm_achieved_power(count, delta, baseline, procedure)
            if row.power is None:
                return failed(row.power_unavailable_reason or "numerical_resolution")
            if row.power >= target_power:
                return row
        # Every candidate up to the scan limit failed. A larger size may still reach the target.
        return failed("search_budget_exhausted")
    low, high = 2, 4
    while True:
        row = _two_arm_achieved_power(high, delta, baseline, procedure)
        if row.power is None:
            return failed(row.power_unavailable_reason or "numerical_resolution")
        if row.power >= target_power:
            break
        if high == 2**53:
            return failed("unrepresentable")
        low, high = high, min(2**53, high * 2)

    def accepts(n: int) -> bool:
        row = _two_arm_achieved_power(n, delta, baseline, procedure)
        if row.power is None:
            raise _PowerUnavailable(row.power_unavailable_reason or "numerical_resolution")
        return row.power >= target_power

    try:
        high = bisect_first_true(low + 1, high, accepts)
    except _PowerUnavailable as error:
        return failed(error.reason)
    result = _two_arm_achieved_power(high, delta, baseline, procedure)
    predecessor = _two_arm_achieved_power(high - 1, delta, baseline, procedure)
    if (
        result.power is None
        or result.power < target_power
        or predecessor.power is None
        or predecessor.power >= target_power
    ):
        return failed("numerical_resolution")
    return result


__all__ = [
    "SwitchbackBaseline",
    "SwitchbackPowerResult",
]
