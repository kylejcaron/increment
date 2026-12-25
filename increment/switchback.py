"""Eager narwhals switchback source construction.

A switchback frame is deliberately narrower than the ordinary frame sources:
its rows are one unit x cycle x period x step cell, and its only estimand is a
fixed additive contrast over a declared retained window. This module never
imports a warehouse adapter or a dataframe backend.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import TYPE_CHECKING, Any, Literal, NoReturn

import narwhals as nw
import numpy as np
from pydantic import ConfigDict, Field, model_validator

from increment._frame_switchback_calendar import EventHorizon, combine_step_events, place_events
from increment._frame_switchback_metrics import (
    _arm_averages,
    forecast_data,
    reduce_joint_metrics,
    validate_metric_columns,
)
from increment._frame_switchback_observations import (
    MissingSwitchbackResponse as MissingSwitchbackResponse,
)
from increment._frame_switchback_observations import (
    _validate_response_columns,
    carry_draw_fields,
    reconcile_switchback_observations,
)
from increment._frame_validation import (
    MissingForecast as MissingForecast,
)
from increment._frame_validation import (
    _is_missing,
    _missing_count,
)
from increment._frame_validation import (
    classify_forecast_values as classify_forecast_values,
)
from increment._study import (
    SwitchbackStudyEnvelope,
    allocation_defect,
    derive_window_allocation,
    refuse_allocation_defect,
    with_derived_allocation,
)
from increment._switchback_metric_admission import validate_switchback_metric_admission
from increment._switchback_procedures import compile_switchback_procedures
from increment._switchback_refusals import (
    SWITCHBACK_ASSIGNMENT as _SWITCHBACK_ASSIGNMENT,
)
from increment._switchback_refusals import (
    SWITCHBACK_COLUMNS as _SWITCHBACK_COLUMNS,
)
from increment._switchback_refusals import (
    SWITCHBACK_CONTRAST_REFERENCE,
    SWITCHBACK_IDENTIFICATION,
    SWITCHBACK_OBSERVATION_DESIGN,
    refuse_switchback_step_roles,
)
from increment._switchback_refusals import (
    SWITCHBACK_DOMAIN as _SWITCHBACK_DOMAIN,
)
from increment._switchback_refusals import (
    SWITCHBACK_METRIC as _SWITCHBACK_METRIC,
)
from increment._switchback_refusals import (
    SWITCHBACK_MISSINGNESS as _SWITCHBACK_MISSINGNESS,
)
from increment._switchback_refusals import (
    SWITCHBACK_NUMERIC as _SWITCHBACK_NUMERIC,
)
from increment._switchback_refusals import (
    SWITCHBACK_SCHEDULE as _SWITCHBACK_SCHEDULE,
)
from increment._switchback_refusals import (
    SWITCHBACK_UNITS as _SWITCHBACK_UNITS,
)
from increment._unit_cycle import (
    _fixed_count_moments,
    unit_cycle_admission_outcome,
    unit_cycle_envelope_cutoff,
    window_admission_rule,
)
from increment._unit_cycle import (
    _refuse as _unit_refuse,
)
from increment._unit_cycle_references import default_unit_cycle_references
from increment.decision import (
    ContrastContext,
)
from increment.errors import (
    RefusalSpec,
    refuse,
)
from increment.estimation.contrast import (
    ContrastEvidenceStats,
    ContrastPartition,
    ContrastStats,
    SwitchbackArmComparisons,
    SwitchbackMetricStats,
    UnavailableContrastStats,
    WindowArmComparisons,
    WindowContrastStats,
    _exact_sum,
    _unit_centered_comoment,
    reduce_contrast_partitions,
)
from increment.estimation.contrast_results import (
    IndependenceGrain,
    RandomizationLaw,
    _FixedCountMetadata,
    _validate_assignment_metadata,
    _validate_order_counts,
    _validate_replication_counts,
    _validate_retained_window,
)
from increment.estimation.switchback_windows import series_moments, zero_denominator
from increment.power.switchback_profiles import (
    SwitchbackConversionBaseline,
    SwitchbackTrajectoryBaseline,
)
from increment.power.switchback_windows import SwitchbackWindowBaseline
from increment.semantics.assignment import (
    BernoulliWindowOrder,
    FixedCountOrder,
    SwitchbackAssignment,
    SwitchbackWindow,
)
from increment.semantics.design import Randomized
from increment.semantics.unit_cycle import (
    UnitCycleReference,
    UnitCycleVarianceEnvelope,
    _copy_references,
)

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame

    from increment._frame_switchback_observations import SwitchbackObservationSchedule
    from increment._frame_validation import SwitchbackSchedule
    from increment._metric_specs import MetricsArg, MetricSpec
    from increment._source_types import EvidenceCapabilities
    from increment.power.switchback import SwitchbackBaseline
    from increment.semantics.models import AnalysisPlan, Metric


def _reject(
    spec: RefusalSpec,
    *,
    message: str,
    **context: object,
) -> NoReturn:
    refuse(spec, message=message, **context)


def _reject_assignment(*, message: str, **context: object) -> NoReturn:
    _reject(_SWITCHBACK_ASSIGNMENT, message=message, **context)


def _reject_identification(*, message: str, **context: object) -> NoReturn:
    _reject(SWITCHBACK_IDENTIFICATION, message=message, **context)


def _reject_metric(*, message: str, **context: object) -> NoReturn:
    _reject(_SWITCHBACK_METRIC, message=message, **context)


def _reject_columns(*, message: str, **context: object) -> NoReturn:
    _reject(_SWITCHBACK_COLUMNS, message=message, **context)


def _reject_domain(*, message: str, **context: object) -> NoReturn:
    _reject(_SWITCHBACK_DOMAIN, message=message, **context)


def _reject_schedule(*, message: str, **context: object) -> NoReturn:
    _reject(_SWITCHBACK_SCHEDULE, message=message, **context)


def _reject_missingness(*, message: str, **context: object) -> NoReturn:
    _reject(_SWITCHBACK_MISSINGNESS, message=message, **context)


def _reject_numeric(*, message: str, **context: object) -> NoReturn:
    _reject(_SWITCHBACK_NUMERIC, message=message, **context)


def _reject_units(*, message: str, **context: object) -> NoReturn:
    _reject(_SWITCHBACK_UNITS, message=message, **context)


class SwitchbackAssignmentDiagnostic(_FixedCountMetadata):
    """Construction-time schedule and assignment integrity evidence.

    ``ct_cycles``/``tc_cycles`` count the realized independent CT/TC order
    draws: one per unit-cycle under ``independent_bernoulli_order``, or one
    per two-period block (shared by the whole roster) under
    ``shared_schedule``. ``n_blocks`` is ``None`` for the unit-cycle law and
    the declared block count for a shared schedule. ``n_units`` is the fixed
    roster size, except under the per-window law with unit grain, where it
    counts the units kept by window admission (``excluded_units`` counts the
    rest). A shared law's ``n_units`` is never the inferential replicate count.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    probability_ct: float | None = Field(gt=0.0, lt=1.0)
    randomization_law: RandomizationLaw
    independence_grain: IndependenceGrain
    schedule_complete: bool
    n_units: int = Field(ge=1)
    n_cycles: int = Field(ge=1)
    ct_cycles: int | None = Field(ge=0, strict=True)
    tc_cycles: int | None = Field(ge=0, strict=True)
    n_blocks: int | None = Field(default=None, ge=1, strict=True)
    washout_steps: int = Field(ge=0)
    observation_steps: int = Field(ge=1)
    retained_steps: int = Field(ge=1)
    washout_rows: int = Field(ge=0)
    burnout_rows: int = Field(default=0, ge=0, exclude_if=lambda v: v == 0)
    observation_rows: int = Field(ge=1)
    retained_rows: int = Field(ge=1)
    carryover_order: int = Field(ge=0)
    burnout_steps: int = Field(default=0, ge=0, exclude_if=lambda v: v == 0)
    identifying_assumption: Literal["no_residual_carryover_after_discarded_steps"] = (
        "no_residual_carryover_after_discarded_steps"
    )
    integrity_failures: tuple[str, ...] = ()
    events_before_start: int | None = Field(default=None, ge=0, exclude_if=lambda v: v is None)
    events_after_end: int | None = Field(default=None, ge=0, exclude_if=lambda v: v is None)
    per_arm_treated_periods: dict[str, int] | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    per_arm_treatment_probability: dict[str, float] | None = Field(
        default=None, exclude_if=lambda v: v is None
    )

    @model_validator(mode="after")
    def _consistent_design(self) -> SwitchbackAssignmentDiagnostic:
        _validate_assignment_metadata(self.randomization_law, self.independence_grain)
        self._validate_exposure(
            self.randomization_law,
            self.probability_ct,
            per_arm_treated_periods=self.per_arm_treated_periods,
            per_arm_treatment_probability=self.per_arm_treatment_probability,
        )
        _validate_replication_counts(
            self.randomization_law,
            self.independence_grain,
            self.n_units,
            self.n_cycles,
            self.n_blocks,
        )
        _validate_order_counts(
            self.randomization_law, self.n_cycles, self.n_blocks, self.ct_cycles, self.tc_cycles
        )
        _validate_retained_window(self.observation_steps, self.retained_steps, self.carryover_order)
        return self

    def __getitem__(self, name: str) -> object:
        """Permit the compact ``diagnostics["field"]`` inspection style."""
        return getattr(self, name)

    def as_dict(self) -> dict[str, object]:
        return self.model_dump()

    @property
    def ct_count(self) -> int | None:
        return self.ct_cycles

    @property
    def tc_count(self) -> int | None:
        return self.tc_cycles


@dataclass(frozen=True, slots=True)
class _PlanningMoments:
    sd_a: float
    sd_g: float
    rho: float


def _planning_moments(
    partition: ContrastPartition, stats: ContrastStats, slopes: Mapping[str, float]
) -> _PlanningMoments | None:
    keys = sorted(partition.unit_deltas)
    if len(keys) < 2:
        return None
    reference_g = slopes[keys[0]]
    offsets_g = [slopes[key] - reference_g for key in keys]
    mean_g = math.fsum(offsets_g) / len(keys)
    residuals_g = [value - mean_g for value in offsets_g]
    norm_g = math.hypot(*residuals_g)
    norm_a = math.sqrt(stats.m2_delta)
    divisor = math.sqrt(len(keys) - 1)
    rho = 0.0
    if norm_a and norm_g:
        rho = math.fsum(
            ((partition.unit_deltas[key] - stats.reference_delta - stats.mean_residual) / norm_a)
            * (residual_g / norm_g)
            for key, residual_g in zip(keys, residuals_g, strict=True)
        )
        # A unit-vector dot product can round just outside its mathematical range.
        rho = max(-1.0, min(1.0, rho))
    return _PlanningMoments(norm_a / divisor, norm_g / divisor, rho)


class FrameSwitchbackSource:
    """A validated eager frame for fixed switchback contrasts.

    The source stores reduced unit or block contrast contributions, immutable
    contrast context, and construction diagnostics. Raw panel rows are
    released after eager validation and reduction.
    """

    @property
    def evidence(self) -> EvidenceCapabilities:
        from increment._source_types import EvidenceCapabilities

        return EvidenceCapabilities(
            kind="switchback",
            grains=frozenset(),
            breakouts=(),
            shape=None,
            operations=frozenset(),
            unit_rows=False,
            raw_outcomes=False,
            method_fit="none",
            compliance_axis="none",
            count_grains=frozenset(),
            populations=frozenset({"assigned"}),
            sequential_capture="none",
            scalar=None,
            available_covariates=None,
            assignment_relation="reduced",
            value_scale_overrides=True,
            fixed_triggered=False,
            windowed_breakout_quantiles=True,
            temporal_quantiles=True,
            temporal_clusters=True,
            dimensioned_daily_metrics="any",
        )

    def declaration_identity(self) -> Mapping[str, Any]:
        """Describe switchback design and metric declarations without row values."""
        return {
            "study_id": self._context.study_id,
            "study": self._context.study.model_dump(mode="json"),
            "metrics": [metric.model_dump(mode="json") for metric in self._context.metrics],
            "contrast_references": {
                name: reference.model_dump(mode="json")
                for name, reference in self._context.contrast_references.items()
            },
            **self._metric_inputs,
        }

    def __init__(
        self,
        *,
        context: ContrastContext,
        diagnostics: SwitchbackAssignmentDiagnostic,
        stats: Mapping[str, ContrastEvidenceStats],
        metric_inputs: Mapping[str, object],
        missing: Mapping[str, MissingSwitchbackResponse],
        planning: Mapping[str, _PlanningMoments | None],
        profiles: Mapping[str, np.ndarray],
        treated: np.ndarray | Mapping[str, np.ndarray] | None,
        roster: Sequence[str],
        assignment_evidence: Any,
        order_cycles: Sequence[tuple[str, str, str]],
    ) -> None:
        self._context = context
        self._diagnostics = diagnostics
        self._stats = dict(stats)
        self._metric_inputs = dict(metric_inputs)
        self._missing = dict(missing)
        self._planning = dict(planning)
        self._profiles = dict(profiles)
        self._treated = treated
        self._roster = tuple(roster)
        self._assignment_evidence = assignment_evidence
        self._order_cycles = tuple(order_cycles)

    @property
    def context(self) -> ContrastContext:
        return self._context

    @property
    def contrast_references(self) -> Mapping[str, UnitCycleReference]:
        return self._context.contrast_references

    @property
    def diagnostics(self) -> SwitchbackAssignmentDiagnostic:
        return self._diagnostics

    def assignment_evidence(self, request: Any) -> Any:
        """Return retained switchback arm counts and independent order draws."""
        from increment._assignment_refusals import refuse_assignment_selection
        from increment._evidence_types import AssignmentEvidence

        evidence = self._assignment_evidence
        if (
            request.experiment != evidence.experiment
            or request.version not in (None, 1)
            or request.population != "assigned"
        ):
            refuse_assignment_selection(
                self,
                requested={
                    "experiment": request.experiment,
                    "version": request.version,
                    "population": request.population,
                },
                offered={
                    "experiment": evidence.experiment,
                    "version": (1,),
                    "population": "assigned",
                },
            )
        if request.period is not None:
            selected = (request.period,)
        elif request.all_periods:
            selected = evidence.periods
        elif len(evidence.periods) == 1:
            selected = evidence.periods
        else:
            refuse_assignment_selection(
                self,
                requested={"period": None},
                offered={"periods": evidence.periods, "route": "set all_periods=True"},
            )
        missing = tuple(item for item in selected if item not in evidence.periods)
        if missing:
            refuse_assignment_selection(
                self,
                requested={"period": missing},
                offered={"periods": evidence.periods},
            )
        selected_cycles = {item.split(":period=", maxsplit=1)[0] for item in selected}
        return AssignmentEvidence(
            experiment=evidence.experiment,
            population=request.population,
            versions=evidence.versions,
            periods=selected,
            arm_counts=tuple(item for item in evidence.arm_counts if item[1] in selected),
            independence_grain=evidence.independence_grain,
            probabilities=evidence.probabilities,
            replay_status=evidence.replay_status,
            order_draws=tuple(
                (block, order)
                for cycle, block, order in self._order_cycles
                if cycle in selected_cycles
            ),
            randomization_law=evidence.randomization_law,
        )

    @property
    def metrics(self) -> tuple[Metric, ...]:
        return self._context.metrics

    def contrast_stats(self, metric: Metric) -> ContrastEvidenceStats:
        """Return contrast statistics reduced over independent units or shared blocks."""
        try:
            return self._stats[metric.name]
        except KeyError:
            declared = sorted(self._stats)
            _reject_metric(
                message=(
                    f"metric {metric.name!r} was not declared on this switchback source; "
                    f"declared metrics: {declared!r}"
                ),
                metric=metric.name,
                declared=declared,
                reason="undeclared_metric",
            )

    def _several_arm_planning_baseline(
        self, metric: Metric, stats: SwitchbackArmComparisons, delta_ref: float | None
    ) -> SwitchbackTrajectoryBaseline | SwitchbackConversionBaseline:
        """Each treatment arm's fitted shift removed from that arm's own pilot profiles.

        A scalar ``delta_ref`` replaces every arm's fitted shift.
        """
        arms = tuple(sorted(stats.treated_periods))
        rows = {row.treatment_group: row for row in stats.comparisons}
        shifts: dict[str, float] = {}
        for arm in arms:
            row = rows[arm]
            if isinstance(row, UnavailableContrastStats):
                if row.failure_code == "source.frame.switchback.response_unobserved":
                    self._missing[metric.name].refuse_planning()
                _reject_metric(
                    message=(
                        f"Metric {metric.name!r} has no estimable contrast for arm {arm!r} "
                        "in the pilot, so its planning baseline cannot be built."
                    ),
                    **row.failure_context,
                )
            if isinstance(row, SwitchbackMetricStats):
                _reject_metric(
                    message=(
                        "Sizing this metric needs a model for its joint measurements; "
                        "use a design-matched simulation."
                    ),
                    metric=metric.name,
                    reason="planning_requires_outcome_model",
                    arm=arm,
                )
            aggregation = row.aggregation
            shift = (
                float(math.fsum((row.reference_delta, row.mean_residual)))
                if delta_ref is None
                else delta_ref
            )
            if not math.isfinite(shift):
                _reject_numeric(
                    message="switchback pilot reference effect must be finite",
                    metric=metric.name,
                    arm=arm,
                    reason="nonfinite_reference_effect",
                )
            shifts[arm] = shift
        assert metric.name in self._profiles and isinstance(self._treated, dict)
        model = (
            SwitchbackConversionBaseline if aggregation == "any" else SwitchbackTrajectoryBaseline
        )
        # A several-arm baseline reads its arms from the assignment; this label names the first.
        return model.from_pilot(
            assignment=self.context.study.assignment,
            metric=stats.metric,
            control_group=stats.control_group,
            treatment_group=arms[0],
            roster=self._roster,
            observed=self._profiles[metric.name],
            treated=self._treated,
            delta_ref=shifts,
        )

    def _check_window_arm_pilots(self, metric: Metric, stats: WindowArmComparisons) -> None:
        """Each treatment arm's window pilot against the shared control, refusing unusable rows."""
        for row in stats.comparisons:
            if isinstance(row, UnavailableContrastStats):
                if row.failure_code == "source.frame.switchback.response_unobserved":
                    self._missing[metric.name].refuse_planning()
                _reject_metric(
                    message=(
                        f"Metric {metric.name!r} has no estimable contrast for arm "
                        f"{row.treatment_group!r} in the pilot, so its planning baseline cannot be built."
                    ),
                    **row.failure_context,
                )
            if row.aggregation == "ratio":
                zero = zero_denominator(row.series)
                if zero is not None:
                    _reject_metric(
                        message=(
                            f"Metric {metric.name!r} has a zero mean denominator across the "
                            f"pilot's units ({zero.arm} arm); a ratio has no planning spread."
                        ),
                        metric=metric.name,
                        reason=zero.reason,
                        arm=zero.arm,
                    )

    def planning_baseline(
        self, metric: Metric, *, delta_ref: float | None = None
    ) -> (
        SwitchbackBaseline
        | SwitchbackTrajectoryBaseline
        | SwitchbackConversionBaseline
        | SwitchbackWindowBaseline
    ):
        """Fit the planning model corresponding to the observed metric and schedule."""
        from increment.power.switchback import SwitchbackBaseline

        stats = self.contrast_stats(metric)
        if isinstance(stats, UnavailableContrastStats):
            if stats.failure_code == "source.frame.switchback.response_unobserved":
                self._missing[metric.name].refuse_planning()
            _reject_metric(
                message=(
                    f"Metric {metric.name!r} is missing a forecast in {stats.forecast_column!r} "
                    f"at {stats.failure_context['first_missing_key']!r}."
                ),
                **stats.failure_context,
            )
        if isinstance(stats, WindowContrastStats):
            if stats.aggregation == "ratio":
                zero = zero_denominator(stats.series)
                if zero is not None:
                    _reject_metric(
                        message=(
                            f"Metric {metric.name!r} has a zero mean denominator across the "
                            f"pilot's units ({zero.arm} arm); a ratio has no planning spread."
                        ),
                        metric=metric.name,
                        reason=zero.reason,
                        arm=zero.arm,
                    )
            return SwitchbackWindowBaseline.from_pilot(stats, self.context.study.assignment)
        if isinstance(stats, SwitchbackMetricStats):
            _reject_metric(
                message="Sizing this metric needs a model for its joint measurements; use a design-matched simulation.",
                metric=metric.name,
                reason="planning_requires_outcome_model",
            )
        if isinstance(stats, WindowArmComparisons):
            self._check_window_arm_pilots(metric, stats)
            return SwitchbackWindowBaseline.from_pilot(stats, self.context.study.assignment)
        if isinstance(stats, SwitchbackArmComparisons):
            return self._several_arm_planning_baseline(metric, stats, delta_ref)
        shared = stats.independence_grain == "shared_block"
        moments = self._planning.get(metric.name)
        if metric.name not in self._profiles and moments is None:
            _reject_units(
                message="switchback pilot planning requires at least two independent replicates",
                n_replicates=stats.n_blocks if shared else stats.n_units,
                reason="planning_requires_replicates",
            )
        fitted_reference = (
            float(math.fsum((stats.reference_delta, stats.mean_residual)))
            if delta_ref is None
            else delta_ref
        )
        if not math.isfinite(fitted_reference):
            _reject_numeric(
                message="switchback pilot reference effect must be finite",
                metric=metric.name,
                reason="nonfinite_reference_effect",
            )
        if metric.name in self._profiles:
            model = (
                SwitchbackConversionBaseline
                if stats.aggregation == "any"
                else SwitchbackTrajectoryBaseline
            )
            # Pilot profiles are built with the treated mask; multi-arm comparisons raise above.
            assert self._treated is not None
            return model.from_pilot(
                assignment=self.context.study.assignment,
                metric=stats.metric,
                control_group=stats.control_group,
                treatment_group=stats.treatment_group,
                roster=self._roster,
                observed=self._profiles[metric.name],
                treated=self._treated,
                delta_ref=fitted_reference,
            )
        assert moments is not None
        mean_control: float | None = None
        sd_control: float | None = None
        replicates = stats.n_blocks if shared else stats.n_units
        if (
            stats.reference_control is not None
            and stats.mean_control_residual is not None
            and stats.m2_control is not None
            and replicates is not None
            and replicates >= 2
        ):
            level = float(math.fsum((stats.reference_control, stats.mean_control_residual)))
            if level > 0:
                mean_control = level
                sd_control = math.sqrt(stats.m2_control / (replicates - 1))
        return SwitchbackBaseline(
            assignment=self.context.study.assignment,
            metric=stats.metric,
            control_group=stats.control_group,
            treatment_group=stats.treatment_group,
            aggregation=stats.aggregation,
            estimand=(
                "retained_window_total_difference"
                if stats.aggregation == "sum"
                else "retained_window_conversion_difference"
            ),
            cycles_per_unit=None if shared else stats.n_cycles // stats.n_units,
            shared_roster=self._roster if shared else None,
            delta_ref=fitted_reference,
            sd_a=moments.sd_a,
            sd_g=moments.sd_g,
            moment_source="pilot_estimated",
            rho=moments.rho,
            mean_control=mean_control,
            sd_control=sd_control,
        )

    def diagnostic_report(self) -> dict[str, object]:
        """Return diagnostics as a plain immutable-state copy for reporting."""
        return self._diagnostics.as_dict()

    def close(self) -> None:
        pass


def _exact_signed_total(blocks: Sequence[tuple[int, Iterable[Any]]]) -> Fraction:
    """Accumulate signed scalar blocks without allocating a Fraction per scalar.

    Each block contributes ``sign`` times every one of its scalars. Signing the
    integer numerator keeps the accumulation exact: a rational sum does not
    depend on how its terms are grouped, so one signed accumulation replaces a
    per-term Fraction without moving a single bit of the reduced result.
    """

    def ratios() -> Iterator[tuple[int, int]]:
        for sign, values in blocks:
            for value in values:
                if type(value) in (int, float):
                    numerator, denominator = value.as_integer_ratio()
                else:
                    try:
                        exact = Fraction(value)
                    except (TypeError, ValueError, OverflowError):
                        exact = Fraction(float(value))
                    numerator, denominator = int(exact.numerator), int(exact.denominator)
                yield (-numerator if sign < 0 else numerator, denominator)

    return _exact_sum(ratios())


def _exact_group_sums(
    values: np.ndarray, signs: np.ndarray, groups: np.ndarray, n_groups: int
) -> list[Fraction]:
    """Exact signed sums of numeric array scalars, one rational per group.

    Every finite double is an integer mantissa times a power of two, and every
    integer is its own mantissa. Mantissas are summed per group and exponent in
    32-bit halves, which cannot overflow, and the buckets are combined with
    Python integers: a rational sum does not depend on how its terms are grouped.
    """
    if values.dtype.kind == "f":
        fraction, binary_exponent = np.frexp(values.astype(np.float64, copy=False))
        mantissa = np.ldexp(fraction, 53).astype(np.int64)
        exponent = binary_exponent.astype(np.int64) - 53
    elif values.dtype == np.uint64:
        # Two 32-bit halves per value both fit a signed mantissa.
        mantissa = np.concatenate(
            (
                (values >> np.uint64(32)).astype(np.int64),
                (values & np.uint64(0xFFFFFFFF)).astype(np.int64),
            )
        )
        exponent = np.repeat(np.array([32, 0], dtype=np.int64), values.size)
        signs = np.concatenate((signs, signs))
        groups = np.concatenate((groups, groups))
    else:
        mantissa = values.astype(np.int64)
        exponent = np.zeros(values.size, dtype=np.int64)
    if mantissa.size == 0:
        return [Fraction(0)] * n_groups
    high = (mantissa >> 32) * signs
    low = (mantissa & 0xFFFFFFFF) * signs
    e_min = int(exponent.min())
    span = int(exponent.max()) - e_min + 1
    buckets, inverse = np.unique(
        groups.astype(np.int64) * span + (exponent - e_min), return_inverse=True
    )
    high_sums = np.zeros(buckets.size, dtype=np.int64)
    low_sums = np.zeros(buckets.size, dtype=np.int64)
    np.add.at(high_sums, inverse, high)
    np.add.at(low_sums, inverse, low)
    totals = [0] * n_groups
    for bucket, high_sum, low_sum in zip(
        buckets.tolist(), high_sums.tolist(), low_sums.tolist(), strict=True
    ):
        group, shift = divmod(bucket, span)
        totals[group] += ((high_sum << 32) + low_sum) << shift
    if e_min < 0:
        return [Fraction(total, 1 << -e_min) for total in totals]
    return [Fraction(total << e_min) for total in totals]


def _exact_shared_block_sums(
    values: np.ndarray, *, n_units: int, n_cycles: int, rows: int
) -> list[Fraction]:
    """Accumulate each shared block's signed roster total exactly in one grouped pass."""
    shape = (n_units, n_cycles, 2, rows)
    signs = np.broadcast_to(np.array([-1, 1], dtype=np.int64)[None, None, :, None], shape).ravel()
    groups = np.broadcast_to(
        np.arange(n_cycles, dtype=np.int64)[None, :, None, None], shape
    ).ravel()
    return _exact_group_sums(values.reshape(shape).ravel(), signs, groups, n_cycles)


def _exact_branch_sums(
    values: np.ndarray | Sequence[Any], control_first: np.ndarray, rows: int
) -> tuple[list[Fraction], list[Fraction]]:
    """Exact per-unit signed sums of retained scalars for the CT and TC branches.

    ``values`` holds every retained scalar in block order: unit, cycle, period,
    then step. Under a CT order the second period gains and the first loses;
    under TC the reverse. Each branch sum is the exact rational a unit's HT
    contribution is built from, before the fixed branch weight is applied.
    """
    n_units, n_cycles = control_first.shape
    if isinstance(values, np.ndarray):
        shape = (n_units, n_cycles, 2, rows)
        gains = control_first[:, :, None, None] == np.array([False, True])[None, None, :, None]
        branch = np.where(control_first, 0, 1)[:, :, None, None]
        group = np.arange(n_units)[:, None, None, None] * 2 + branch
        sums = _exact_group_sums(
            np.reshape(values, shape).ravel(),
            np.broadcast_to(np.where(gains, 1, -1), shape).ravel(),
            np.broadcast_to(group, shape).ravel(),
            2 * n_units,
        )
        return sums[0::2], sums[1::2]
    ct_sums: list[Fraction] = []
    tc_sums: list[Fraction] = []
    for index in range(n_units):
        ct_gain: list[Any] = []
        ct_loss: list[Any] = []
        tc_gain: list[Any] = []
        tc_loss: list[Any] = []
        for offset in range(n_cycles):
            block = (index * n_cycles + offset) * 2
            first = values[block * rows : (block + 1) * rows]
            second = values[(block + 1) * rows : (block + 2) * rows]
            if control_first[index, offset]:
                ct_gain += second
                ct_loss += first
            else:
                tc_gain += first
                tc_loss += second
        ct_sums.append(_exact_signed_total(((1, ct_gain), (-1, ct_loss))))
        tc_sums.append(_exact_signed_total(((1, tc_gain), (-1, tc_loss))))
    return ct_sums, tc_sums


@dataclass(frozen=True, slots=True)
class _RetainedBlocks:
    """Retained observation rows in unit-cycle-period block order."""

    units: tuple[object, ...]
    cycles: Sequence[int]
    periods_per_cycle: int
    rows: int
    values: dict[str, np.ndarray | list[Any]]
    raw_columns: dict[str, np.ndarray | list[Any]]


@dataclass(frozen=True, slots=True)
class RetainedPeriodSummaries:
    """Schedule-keyed exact retained totals at the estimator boundary."""

    units: tuple[object, ...]
    cycles: Sequence[int]
    periods_per_cycle: int
    keys: tuple[tuple[object, int, int], ...]
    arms: tuple[str, ...]
    control_group: str
    treatment_group: str | None
    values: dict[str, np.ndarray | list[Any]]
    window: SwitchbackWindow
    forecasts: Mapping[str, np.ndarray | MissingForecast] = field(default_factory=dict)
    # Ratio operand totals, keyed by column, kept apart from metric values in `values`.
    column_totals: dict[str, np.ndarray | list[Any]] = field(default_factory=dict)


def _summarize_retained_periods(
    blocks: _RetainedBlocks,
    reduced: Mapping[str, list[bool]],
    *,
    specs: Sequence[MetricSpec],
    schedule: SwitchbackSchedule,
    control: str,
    treatment: str | None,
    window: SwitchbackWindow,
) -> RetainedPeriodSummaries:
    position = {unit: index for index, unit in enumerate(schedule.units)}
    ordered_units = [position[unit] for unit in blocks.units]
    schedule_rows = _schedule_arm_labels(schedule, control)[ordered_units]
    arms = tuple(str(arm) for arm in schedule_rows.reshape(-1))
    keys = tuple(
        (unit, int(cycle), period)
        for unit in blocks.units
        for cycle in blocks.cycles
        for period in range(blocks.periods_per_cycle)
    )
    values: dict[str, np.ndarray | list[Any]] = {}
    for spec in specs:
        if spec.type == "conversion":
            values[spec.name] = np.asarray(reduced[spec.name], dtype=np.int64)
        else:
            values[spec.name] = _exact_period_totals(blocks.values[spec.name], blocks.rows)
    return RetainedPeriodSummaries(
        units=blocks.units,
        cycles=blocks.cycles,
        periods_per_cycle=blocks.periods_per_cycle,
        keys=keys,
        arms=arms,
        control_group=control,
        treatment_group=treatment,
        values=values,
        window=window,
    )


def _retained_blocks(
    frame: nw.DataFrame[Any],
    *,
    unit: str,
    cycle: str,
    period: str,
    step: str,
    specs: Sequence[MetricSpec],
    washout_steps: int,
    observation_steps: int,
    carryover_order: int,
    cycles: Sequence[int],
    periods_per_cycle: int = 2,
) -> _RetainedBlocks:
    """Group retained observation steps by unit-cycle-period.

    Retained steps satisfy ``washout_steps + carryover_order <= step <
    washout_steps + observation_steps``: the declared washout and any additional
    post-washout steps still assumed contaminated are discarded. Burn-out steps
    at the end of each period are logged but dropped before grouping.

    Discarding and ordering run in the frame engine over whole columns.
    Ordering by the key columns and then by the row index leaves every block
    holding exactly the rows it would hold under a row-wise scan, in the same
    order, so the reductions built on top of these blocks are unchanged.
    """
    keys = [unit, cycle, period]
    measures = dict.fromkeys(
        col for spec in specs for col in (spec.y_column, spec.denominator) if col is not None
    )
    schema = frame.schema
    selected = frame.select(*dict.fromkeys((*keys, step, *measures)))
    retain_from_step = washout_steps + carryover_order
    retain_to_step = washout_steps + observation_steps
    selected = selected.filter((nw.col(step) >= retain_from_step) & (nw.col(step) < retain_to_step))
    ordered = selected.with_row_index("__row_order__").sort(*keys, "__row_order__")
    rows = observation_steps - carryover_order
    per_unit = len(cycles) * periods_per_cycle * rows
    # Blocks are uniform: _validate_switchback_domains fixed the step domain and
    # _validate_switchback_schedule required every unit-cycle-period cell once.
    units = tuple(ordered[unit].gather_every(per_unit).to_list())
    extracted: dict[str, np.ndarray | list[Any]] = {}
    for column in measures:
        dtype = schema[column]
        series = ordered[column]
        extracted[column] = (
            series.to_numpy() if dtype.is_float() or dtype.is_integer() else series.to_list()
        )
    return _RetainedBlocks(
        units=units,
        cycles=cycles,
        periods_per_cycle=periods_per_cycle,
        rows=rows,
        values={spec.name: extracted[spec.y_column] for spec in specs},
        raw_columns=extracted,
    )


def _reduce_blocks(
    blocks: _RetainedBlocks,
    specs: Sequence[MetricSpec],
) -> dict[str, list[bool]]:
    """Collapse each retained conversion block to whether it had an event."""
    reduced: dict[str, list[bool]] = {}
    for spec in specs:
        observations = blocks.values[spec.name]
        if isinstance(observations, np.ndarray):
            reduced[spec.name] = (
                np.reshape(observations, (-1, blocks.rows)).astype(bool).any(axis=1).tolist()
            )
        else:
            reduced[spec.name] = [
                any(bool(value) for value in observations[start : start + blocks.rows])
                for start in range(0, len(observations), blocks.rows)
            ]
    return reduced


def _unit_cycle_contribution(
    first: Any, second: Any, ct: Any, probability_ct: float
) -> tuple[Any, Any]:
    """HT contribution and additive-shift slope, scalar or broadcast arrays.

    Inputs are already retained period totals. Average cycles within each unit
    before reducing independent units; the arrays do not declare extra N.
    """
    if (
        isinstance(ct, (bool, np.bool_))
        and type(first) is float
        and type(second) is float
        and 0.0 < probability_ct < 1.0
    ):
        # Retained period totals are Python floats; keep array/scalar coercion
        # and exceptional-input behavior in the NumPy path below.
        weight = 2.0 * probability_ct if ct else 2.0 * (1.0 - probability_ct)
        difference = second - first if ct else first - second
        return difference / weight, 1.0 / weight
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        weight = np.where(ct, 2.0 * probability_ct, 2.0 * (1.0 - probability_ct))
        difference = np.where(ct, np.asarray(second) - first, np.asarray(first) - second)
        return difference / weight, 1.0 / weight


def _unit_cycle_average(contributions: Sequence[float]) -> float:
    """Correctly rounded mean of one unit's cycle contributions.

    Partial sums that overflow are accumulated exactly instead, so only a mean
    that is itself unrepresentable raises OverflowError.
    """
    try:
        return math.fsum(contributions) / len(contributions)
    except OverflowError:
        return float(sum(map(Fraction, contributions), Fraction(0)) / len(contributions))


def _weighted_exact_average(
    ct_sum: Fraction, tc_sum: Fraction, w_ct: Fraction, w_tc: Fraction, n_cycles: int
) -> Fraction:
    """``(ct_sum * w_ct + tc_sum * w_tc) / n_cycles`` reduced once, not per operation."""
    ct_denominator = ct_sum.denominator * w_ct.denominator
    tc_denominator = tc_sum.denominator * w_tc.denominator
    return Fraction(
        ct_sum.numerator * w_ct.numerator * tc_denominator
        + tc_sum.numerator * w_tc.numerator * ct_denominator,
        ct_denominator * tc_denominator * n_cycles,
    )


def _unit_order(units: Sequence[object], reject_units: Callable[..., NoReturn]) -> list[int]:
    """Indices of ``units`` in string-token order, refusing colliding tokens."""
    order = sorted(range(len(units)), key=lambda index: str(units[index]))
    unit_tokens: dict[str, object] = {}
    for index in order:
        value = units[index]
        token = str(value)
        prior = unit_tokens.get(token)
        if prior is not None and prior != value:
            reject_units(
                message=(
                    f"switchback unit identities are unstable after string conversion: {value!r}"
                ),
                unit=value,
                reason="unstable_unit_identity",
            )
        unit_tokens[token] = value
    return order


def _switchback_groups(
    identification: Randomized, assignment: SwitchbackAssignment
) -> tuple[str, tuple[str, ...]]:
    identification = with_derived_allocation(identification, assignment)
    allocation = identification.allocation
    control = str(identification.control_group)
    if allocation is None or control not in allocation:
        _reject_identification(
            message=(
                "switchback identification must declare an allocation that "
                "includes its control group"
            ),
            allocation=allocation,
            control_group=control,
            reason="invalid_allocation",
        )
    defect = allocation_defect(allocation, control, assignment)
    if defect is not None:
        refuse_allocation_defect(
            defect, allocation=allocation, control_group=control, assignment=assignment
        )
    treatments = tuple(str(arm) for arm in allocation if arm != control)
    return control, treatments


def _single_treatment(
    identification: Randomized,
    assignment: SwitchbackAssignment,
    control: str,
    treatments: tuple[str, ...],
) -> str:
    """The lone treatment arm for an ordinary two-arm assignment."""
    if assignment.per_arm_allocation or len(treatments) != 1:
        _reject_identification(
            message=(
                "switchback identification allocation must contain exactly "
                "its control and one treatment weight"
            ),
            allocation=identification.allocation,
            control_group=control,
            reason="invalid_allocation",
        )
    return treatments[0]


def _frame_treatments(
    identification: Randomized,
    assignment: SwitchbackAssignment,
    control: str,
    treatments: tuple[str, ...],
) -> tuple[str, ...]:
    """Return treatment arms for multi-arm counts, or the scalar treatment."""
    if assignment.per_arm_allocation and len(treatments) > 1:
        return treatments
    return (_single_treatment(identification, assignment, control, treatments),)


def _frame_groups(
    identification: Randomized, assignment: SwitchbackAssignment
) -> tuple[str, tuple[str, ...]]:
    """The control and the treatment arms the frame route analyses."""
    control, treatments = _switchback_groups(identification, assignment)
    return control, _frame_treatments(identification, assignment, control, treatments)


def _schedule_arm_labels(schedule: Any, control: str) -> np.ndarray:
    """The arm of every (unit, cycle, period) cell, in the schedule's unit order."""
    shape = np.shape(next(iter(schedule.treated_by_arm.values())))
    labels = np.full(shape, control, dtype=object)
    for arm, mask in schedule.treated_by_arm.items():
        labels[np.asarray(mask, dtype=bool)] = arm
    return labels


def _declared_probabilities(
    assignment: SwitchbackAssignment, control_arm: str, treatment_arm: str | None
) -> tuple[tuple[str, float], ...]:
    """The declared probability of each arm, as the evidence records it."""
    if assignment.per_arm_allocation:
        return tuple(assignment.exposure_by_arm(control_arm).items())
    sequence = assignment.sequence
    if isinstance(sequence, (FixedCountOrder, BernoulliWindowOrder)):
        assert treatment_arm is not None
        return tuple(zip((control_arm, treatment_arm), assignment.exposure, strict=True))
    return (("ct", sequence.probability_ct), ("tc", 1.0 - sequence.probability_ct))


def _derive_window_identification(
    identification: Randomized,
    assignment: SwitchbackAssignment,
    sequence: BernoulliWindowOrder,
    realized_labels: Sequence[str],
) -> Randomized:
    """Fill an omitted window-law allocation from the labels its schedule realized."""
    control = str(identification.control_group)
    allocation = derive_window_allocation(sequence.two_arm_probability(), control, realized_labels)
    if allocation is None:
        expected_control_weight, expected_treatment_weight = assignment.exposure
        _reject_identification(
            message=(
                "per-window coin-flip switchback frame must realize exactly one non-control "
                f"group; expected control weight {expected_control_weight!r} for {control!r} "
                f"and treatment weight {expected_treatment_weight!r}"
            ),
            allocation=None,
            control_group=control,
            expected_control_weight=expected_control_weight,
            expected_treatment_weight=expected_treatment_weight,
            reason="invalid_allocation",
        )
    return Randomized(
        control_group=identification.control_group,
        allocation=allocation,
        allocation_scheme=identification.allocation_scheme,
    )


def _refuse_window_law_references(
    references: Mapping[str, UnitCycleReference] | None, assignment: SwitchbackAssignment
) -> None:
    copied = dict(_copy_references(references))
    if copied and isinstance(assignment.sequence, BernoulliWindowOrder):
        refuse(
            SWITCHBACK_CONTRAST_REFERENCE,
            metrics=tuple(sorted(copied)),
            reason="window_law_reference",
        )


def _validated_unit_cycle_references(
    references: Mapping[str, UnitCycleReference] | None,
    specs: Sequence[MetricSpec],
    assignment: SwitchbackAssignment,
    control: str,
    treatment: str | None,
) -> Mapping[str, UnitCycleReference]:
    _refuse_window_law_references(references, assignment)
    copied = dict(_copy_references(references))
    # Several arms need no refusal here. Given which periods hold the other arms, each pair's
    # periods are arranged as its two-arm design would arrange them, so the default
    # t-approximation interval applies to each pair unchanged (spec D8). Envelopes are checked
    # below: they need an independent coin-flip order and one treatment group.
    declared_metrics = {spec.name: spec for spec in specs}
    for name, reference in copied.items():
        if name not in declared_metrics:
            _unit_refuse("unit_cycle.reference_mismatch", reason="undeclared_metric", metric=name)
        if (
            declared_metrics[name].type == "ratio"
            or declared_metrics[name].decision_method is not None
        ):
            _unit_refuse(
                "unit_cycle.reference_mismatch",
                metric=name,
                reason="unadjusted_reference_on_joint_metric",
            )
        if assignment.sequence.independence_unit != "unit_cycle":
            _unit_refuse(
                "unit_cycle.reference_mismatch", reason="unit_reference_on_shared_schedule"
            )
        if isinstance(reference, UnitCycleVarianceEnvelope):
            if (
                assignment.sequence.scheme != "independent_bernoulli_order"
                or reference.assignment != assignment
                or reference.control_group != control
                or reference.treatment_group != treatment
            ):
                _unit_refuse("unit_cycle.reference_mismatch", reason="assignment_or_groups")
            if declared_metrics[name].type != "mean":
                _unit_refuse(
                    "unit_cycle.reference_mismatch", reason="additive_conversion_unsupported"
                )
    defaults = default_unit_cycle_references(specs, assignment.sequence)
    for name, reference in defaults.items():
        copied.setdefault(name, reference)
    return copied


def _pair_treatment_probability(probabilities: Mapping[str, float], treatment: str) -> float:
    """One arm's treated probability against control on its own windows: p / (p + p_control)."""
    probability = probabilities[treatment]
    control_probability = 1 - sum(probabilities.values())
    return probability / (probability + control_probability)


def _unavailable_pair_metadata(
    metadata: Mapping[str, Any], probability: float | dict[str, float], treatment: str | None
) -> dict[str, Any]:
    """An unavailable pair's metadata; a per-arm law gives the pair its own treated probability."""
    if isinstance(probability, dict):
        assert treatment is not None
        return {
            **metadata,
            "treatment_probability": _pair_treatment_probability(probability, treatment),
        }
    return dict(metadata)


def _insufficient_pair_stats(
    spec: MetricSpec,
    summaries: RetainedPeriodSummaries,
    metadata: Mapping[str, Any],
    forecast_columns: Mapping[str, str],
) -> UnavailableContrastStats:
    """A pair with no admitted unit: one row per metric that keeps the pair's identity."""
    column = None if spec.type == "ratio" else forecast_columns.get(spec.name)
    if spec.type == "ratio":
        aggregation = "ratio"
    elif column is not None or spec.type != "conversion":
        aggregation = "sum"
    else:
        aggregation = "any"
    return UnavailableContrastStats(
        metric=spec.name,
        aggregation=aggregation,
        forecast_column=column,
        failure_code="source.frame.switchback.schedule",
        failure_context={
            "metric": spec.name,
            "treatment_group": summaries.treatment_group,
            "reason": "insufficient_windows_per_arm",
        },
        **metadata,
    )


def window_contrast_stats(
    summaries: RetainedPeriodSummaries,
    specs: Sequence[MetricSpec],
    sequence: BernoulliWindowOrder,
    metadata: Mapping[str, Any],
    forecast_columns: Mapping[str, str],
    column_totals: Mapping[str, np.ndarray | list[Any]],
) -> dict[str, WindowContrastStats | UnavailableContrastStats]:
    """Per-window series for the per-window law, one per admitted unit or one shared series.

    Only windows labelled with the control or the treatment group enter the contrast, so an
    arm pair is estimated on its own windows. Excluded units are dropped here, after reduction.
    Shared grain averages the roster within each window, giving one series on the mean-unit
    scale. A pair with no admitted unit reports one unavailable row per metric.
    """
    shared = sequence.independence_unit == "shared_block"
    n_units, n_windows = len(summaries.units), len(summaries.cycles)
    labels = np.asarray(summaries.arms).reshape(n_units, n_windows)
    groups = np.array([summaries.control_group, summaries.treatment_group], dtype=object)
    pair = np.isin(labels, groups)
    treated = (labels == summaries.treatment_group) & pair
    kept = _window_kept(treated, (labels == summaries.control_group) & pair)
    if not kept.any():
        roster = {
            **_unavailable_pair_metadata(
                metadata, sequence.probability_treated, summaries.treatment_group
            ),
            "n_units": 0,
            "n_cycles": 0,
            "excluded_units": n_units,
        }
        return {
            spec.name: _insufficient_pair_stats(spec, summaries, roster, forecast_columns)
            for spec in specs
        }

    def draws(column: np.ndarray | list[Any]) -> list[tuple[list[bool], list[Fraction]]]:
        grid = np.asarray(column, dtype=object).reshape(n_units, n_windows)
        if shared:
            means = [
                sum((Fraction(value) for value in grid[:, c]), Fraction(0)) / n_units
                for c in np.flatnonzero(pair[0])
            ]
            return [(treated[0][pair[0]].tolist(), means)]
        return [
            (treated[u][pair[u]].tolist(), [Fraction(value) for value in grid[u][pair[u]]])
            for u in range(n_units)
            if kept[u]
        ]

    stats: dict[str, WindowContrastStats | UnavailableContrastStats] = {}
    for spec in specs:
        if spec.type == "ratio":
            assert spec.denominator is not None
            numerators = draws(column_totals[spec.y_column])
            denominators = draws(column_totals[spec.denominator])
            stats[spec.name] = WindowContrastStats(
                metric=spec.name,
                aggregation="ratio",
                series=tuple(
                    series_moments(arms, ys, ds)
                    for (arms, ys), (_, ds) in zip(numerators, denominators, strict=True)
                ),
                **metadata,
            )
            continue
        outcomes = draws(summaries.values[spec.name])
        column = forecast_columns.get(spec.name)
        if column is None:
            stats[spec.name] = WindowContrastStats(
                metric=spec.name,
                aggregation="any" if spec.type == "conversion" else "sum",
                series=tuple(series_moments(arms, ys) for arms, ys in outcomes),
                **metadata,
            )
            continue
        forecast = summaries.forecasts[column]
        if isinstance(forecast, MissingForecast):
            # Units hold different numbers of the pair's windows, so the restriction is flat.
            gap = _pair_forecast(forecast, pair[..., None], summaries.keys, (-1,))
            if isinstance(gap, MissingForecast):
                stats[spec.name] = UnavailableContrastStats(
                    metric=spec.name,
                    forecast_column=column,
                    aggregation="sum",
                    failure_code="source.frame.switchback.metric",
                    failure_context={
                        "metric": spec.name,
                        "column": column,
                        "reason": "missing_forecast",
                        "missing_count": gap.count,
                        "first_missing_key": gap.first_key,
                    },
                    **metadata,
                )
                continue
            forecast = forecast.values
        predictors = draws(forecast)
        stats[spec.name] = WindowContrastStats(
            metric=spec.name,
            aggregation="sum",
            forecast_column=column,
            series=tuple(series_moments(arms, ys) for arms, ys in outcomes),
            window_rows=tuple(
                tuple((bool(arm), y, f) for arm, y, f in zip(arms, ys, fs, strict=True))
                for (arms, ys), (_, fs) in zip(outcomes, predictors, strict=True)
            ),
            **metadata,
        )
    return stats


def _multi_arm_window_stats(
    specs: Sequence[MetricSpec],
    sequence: BernoulliWindowOrder,
    summaries: RetainedPeriodSummaries,
    metadata: Mapping[str, Any],
    forecast_columns: Mapping[str, str],
) -> dict[str, WindowArmComparisons]:
    """Each treatment arm against control, on the windows labelled with that pair.

    Windows are independent draws, so within a pair each window is treated with probability
    p_arm / (p_arm + p_control). Each pair is judged as a two-arm window law on its own windows.
    """
    probabilities = sequence.probability_treated
    assert isinstance(probabilities, dict)
    labels = np.asarray(summaries.arms).reshape(len(summaries.units), len(summaries.cycles))
    shared = sequence.independence_unit == "shared_block"
    pairs = {
        arm: window_contrast_stats(
            replace(summaries, treatment_group=arm),
            specs,
            sequence,
            {
                **metadata,
                "treatment_group": arm,
                "treatment_probability": _pair_treatment_probability(probabilities, arm),
                "multi_arm_comparison": True,
                **_pair_window_counts(labels, summaries.control_group, arm, shared=shared),
            },
            forecast_columns,
            summaries.column_totals,
        )
        for arm in sorted(probabilities)
    }
    return {
        spec.name: WindowArmComparisons(
            metric=spec.name,
            control_group=summaries.control_group,
            independence_grain=sequence.independence_unit,
            treatment_probabilities=probabilities,
            windows=len(summaries.cycles),
            comparisons=tuple(pairs[arm][spec.name] for arm in sorted(probabilities)),
        )
        for spec in specs
    }


def _joint_metric_stats(
    specs: Sequence[MetricSpec],
    sequence: Any,
    summaries: RetainedPeriodSummaries,
    metadata: dict[str, Any],
    forecast_columns: Mapping[str, str],
) -> dict[str, SwitchbackMetricStats | UnavailableContrastStats]:
    """Ratio and forecast-adjusted metrics of one treatment arm against control, in one pass."""
    treated = (np.asarray(summaries.arms) == summaries.treatment_group).reshape(
        len(summaries.units), len(summaries.cycles), summaries.periods_per_cycle
    )
    totals: dict[str, np.ndarray] = {}
    for spec in specs:
        if spec.type == "ratio":
            for column in (spec.y_column, spec.denominator):
                if column is not None:
                    totals[column] = np.asarray(summaries.column_totals[column])
        else:
            totals[spec.y_column] = np.asarray(summaries.values[spec.name])
    return reduce_joint_metrics(
        specs,
        sequence=sequence,
        totals=totals,
        treated=treated,
        forecast_columns=forecast_columns,
        forecasts=summaries.forecasts,
        metadata=metadata,
    )


def _aligned_treated(
    treated: np.ndarray, realized_units: Sequence[object], block_units: Sequence[object]
) -> np.ndarray:
    """Treated flags of the realized schedule, reordered to the block roster."""
    if block_units != realized_units:
        positions = {label: i for i, label in enumerate(realized_units)}
        treated = treated[[positions[label] for label in block_units]]
    return treated


def _all_arm_joint_stats(
    joint: Sequence[MetricSpec],
    joint_columns: Iterable[str],
    base: RetainedPeriodSummaries,
    blocks: _RetainedBlocks,
    sequence: Any,
    assignment: SwitchbackAssignment,
    keys: tuple[str, str, str],
    metadata: dict[str, Any],
    forecasts: Mapping[str, str],
    pre_assignment_forecasts: IntoDataFrame | None,
    cycles: Sequence[int],
) -> dict[str, Any]:
    """Ratio and forecast-adjusted metrics of each arm against control, from all-arm summaries."""
    joint_summaries = replace(
        base,
        values={
            **base.values,
            **{
                spec.name: _exact_period_totals(blocks.raw_columns[spec.y_column], blocks.rows)
                for spec in joint
                if spec.type != "ratio"
            },
        },
        column_totals={
            col: _exact_period_totals(blocks.raw_columns[col], blocks.rows) for col in joint_columns
        },
        forecasts=forecast_data(
            pre_assignment_forecasts,
            forecasts,
            keys=keys,
            units=blocks.units,
            cycles=cycles,
            periods=assignment.periods_per_cycle,
            reject=_reject_metric,
        ),
    )
    return reduce_switchback_period_summaries(
        joint, sequence, assignment, joint_summaries, metadata, forecast_columns=forecasts
    )[0]


def reduce_switchback_period_summaries(
    specs: Sequence[MetricSpec],
    sequence: Any,
    assignment: SwitchbackAssignment,
    summaries: RetainedPeriodSummaries,
    metadata: dict[str, Any],
    forecast_columns: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Dispatch retained period summaries through the shared switchback reducers."""
    if not specs:
        return {}, {}
    columns_by_metric = forecast_columns or {}
    if isinstance(sequence, BernoulliWindowOrder):
        if sequence.multi_arm and summaries.treatment_group is None:
            return (
                _multi_arm_window_stats(specs, sequence, summaries, metadata, columns_by_metric),
                {},
            )
        # Warehouse ratio operands travel in `column_totals`, apart from metric values in `values`.
        return (
            window_contrast_stats(
                summaries,
                specs,
                sequence,
                metadata,
                columns_by_metric,
                summaries.column_totals,
            ),
            {},
        )
    if all(spec.type == "ratio" or spec.name in columns_by_metric for spec in specs):
        if summaries.treatment_group is None:
            return _multi_arm_joint_stats(
                specs, sequence, summaries, metadata, columns_by_metric
            ), {}
        return _joint_metric_stats(specs, sequence, summaries, metadata, columns_by_metric), {}
    if any(spec.name in columns_by_metric for spec in specs):
        raise AssertionError(
            "forecast-adjusted metrics cannot share a reducer batch with unadjusted metrics"
        )
    if isinstance(sequence, FixedCountOrder):
        return _fixed_count_stats(assignment, specs, summaries), {}
    if sequence.independence_unit == "shared_block":
        return _build_shared_stats(
            summaries,
            specs=specs,
            assignment=assignment,
            probability_ct=sequence.probability_ct,
            randomization_law=sequence.scheme,
            independence_grain=sequence.independence_unit,
            reject_numeric=_reject_numeric,
        )
    return _build_stats(
        summaries,
        specs=specs,
        assignment=assignment,
        probability_ct=sequence.probability_ct,
        randomization_law=sequence.scheme,
        independence_grain=sequence.independence_unit,
        reject_numeric=_reject_numeric,
        reject_units=_reject_units,
    )


def _finite_period_total(
    summaries: RetainedPeriodSummaries,
    metric: str,
    block: int,
    reject_numeric: Callable[..., NoReturn],
) -> float:
    value = summaries.values[metric][block]
    try:
        total = float(value)
    except OverflowError:
        unit, cycle, period = summaries.keys[block]
        reject_numeric(
            message=f"metric {metric!r}: aggregated switchback outcome overflowed",
            metric=metric,
            unit=unit,
            cycle=cycle,
            period=period,
            reason="aggregated_outcome_overflow",
        )
    if not math.isfinite(total):
        unit, cycle, period = summaries.keys[block]
        reject_numeric(
            message=f"metric {metric!r}: aggregated switchback outcome is not finite",
            metric=metric,
            unit=unit,
            cycle=cycle,
            period=period,
            reason="aggregated_outcome_nonfinite",
        )
    return total


def _build_stats(
    summaries: RetainedPeriodSummaries,
    *,
    specs: Sequence[MetricSpec],
    assignment: SwitchbackAssignment,
    probability_ct: float,
    randomization_law: Literal["independent_bernoulli_order", "shared_schedule"],
    independence_grain: IndependenceGrain,
    reject_numeric: Callable[..., NoReturn],
    reject_units: Callable[..., NoReturn],
) -> tuple[dict[str, ContrastStats], dict[str, _PlanningMoments | None]]:
    assert summaries.treatment_group is not None
    n_units, n_cycles = len(summaries.units), len(summaries.cycles)
    treated = (np.asarray(summaries.arms) == summaries.treatment_group).reshape(
        n_units, n_cycles, summaries.periods_per_cycle
    )
    ct = ~treated[:, :, 0]
    order = _unit_order(summaries.units, reject_units)
    tokens = [str(value) for value in summaries.units]
    planning: dict[str, _PlanningMoments | None] = {}
    control_slope = 1.0 / (2.0 * probability_ct)
    treatment_slope = 1.0 / (2.0 * (1.0 - probability_ct))
    slope_terms = np.where(ct, control_slope, treatment_slope).tolist()
    slopes: dict[str, float] = {}
    for index in order:
        try:
            slope = _unit_cycle_average(slope_terms[index])
        except (OverflowError, ValueError):
            reject_numeric(
                message="unit-cycle slope cannot be represented",
                unit=summaries.units[index],
                reason="unit_slope_nonfinite",
            )
        if not math.isfinite(slope) or slope <= 0:
            reject_numeric(
                message="unit-cycle slope cannot be represented",
                unit=summaries.units[index],
                reason="unit_slope_nonfinite",
            )
        slopes[tokens[index]] = slope
    ct_counts_by_unit = {tokens[index]: int(ct[index].sum()) for index in order}
    p = Fraction(probability_ct)
    w_ct, w_tc = 1 / (2 * p), 1 / (2 * (1 - p))
    stats: dict[str, ContrastStats] = {}
    for spec in specs:
        exact_values = summaries.values[spec.name]
        approximate = [
            _finite_period_total(summaries, spec.name, block, reject_numeric)
            for block in range(len(summaries.keys))
        ]
        totals = np.asarray(approximate).reshape(n_units, n_cycles, summaries.periods_per_cycle)
        contributions, _ = _unit_cycle_contribution(
            totals[..., 0], totals[..., 1], ct, probability_ct
        )
        finite = np.isfinite(contributions)
        if not finite.all():
            index = next(index for index in order if not finite[index].all())
            reject_numeric(
                message=f"metric {spec.name!r}: inverse-probability contribution is not finite",
                metric=spec.name,
                unit=summaries.units[index],
                cycle=summaries.cycles[int(np.argmin(finite[index]))],
                reason="inverse_probability_nonfinite",
            )
        branch_values = (
            list(exact_values)
            if isinstance(exact_values, np.ndarray) and exact_values.dtype.kind == "O"
            else exact_values
        )
        ct_sums, tc_sums = _exact_branch_sums(branch_values, ct, rows=1)
        control_levels = _representable_control_levels(
            np.asarray(exact_values).reshape(treated.shape), treated, assignment
        )
        deltas: dict[str, float] = {}
        exact_deltas: dict[str, tuple[int, int]] = {}
        cycles_by_unit: dict[str, int] = {}
        for index in order:
            token = tokens[index]
            try:
                exact_average = _weighted_exact_average(
                    ct_sums[index], tc_sums[index], w_ct, w_tc, n_cycles
                )
                # Round once, after exact cancellation of the weighted terms.
                cycle_average = float(exact_average)
            except OverflowError:
                reject_numeric(
                    message=(
                        f"metric {spec.name!r}: cycle contributions overflowed during aggregation"
                    ),
                    metric=spec.name,
                    unit=summaries.units[index],
                    reason="cycle_contribution_overflow",
                )
            deltas[token] = cycle_average
            exact_deltas[token] = (exact_average.numerator, exact_average.denominator)
            cycles_by_unit[token] = n_cycles
        unit_control_levels = (
            {}
            if control_levels is None
            else {tokens[index]: control_levels[index] for index in order}
        )
        window = summaries.window
        partition = ContrastPartition(
            metric=spec.name,
            aggregation="any" if spec.type == "conversion" else "sum",
            probability_ct=probability_ct,
            randomization_law=randomization_law,
            independence_grain=independence_grain,
            carryover_order=window.carryover_order,
            observation_steps=window.observation_steps,
            retained_steps=window.observation_steps - window.carryover_order,
            control_group=summaries.control_group,
            treatment_group=summaries.treatment_group,
            unit_deltas=deltas,
            unit_control_levels=unit_control_levels,
            exact_unit_deltas=exact_deltas,
            cycles_by_unit=cycles_by_unit,
            unit_slopes=slopes,
            ct_counts_by_unit=ct_counts_by_unit,
            washout_steps=window.washout_steps,
        )
        try:
            stats[spec.name] = reduce_contrast_partitions([partition])
            planning[spec.name] = _planning_moments(partition, stats[spec.name], slopes)
        except (OverflowError, ValueError):
            reject_numeric(
                message=(
                    f"metric {spec.name!r}: centered contrast reduction overflowed "
                    "or produced non-finite moments"
                ),
                metric=spec.name,
                reason="centered_contrast_reduction_overflow",
            )
    return stats, planning


def _validate_shared_block_orders(
    schedule: SwitchbackSchedule,
    *,
    control: str,
    treatment: str,
    cycles: Sequence[int],
    reject_schedule: Callable[..., NoReturn],
) -> np.ndarray:
    """Require one identical realized CT/TC order per two-period block.

    A shared schedule draws one order per block for the whole fixed roster.
    ``_validate_switchback_schedule`` already confirmed every unit-cycle-period
    cell holds exactly one of ``control``/``treatment`` with no third arm;
    this additionally requires that order to agree across every unit in the
    roster for a given block, and returns the agreed CT flag per block.
    """
    control_first = schedule.control_first
    agreed = control_first.all(axis=0) | (~control_first).all(axis=0)
    if not agreed.all():
        current_cycle = cycles[int(np.argmin(agreed))]
        sequences = {(control, treatment), (treatment, control)}
        reject_schedule(
            message=(
                "shared switchback schedule requires the identical realized "
                f"CT/TC order for every unit in block (cycle) {current_cycle}; "
                f"observed {sorted(str(seq) for seq in sequences)!r}"
            ),
            cycle=current_cycle,
            reason="shared_block_order_mismatch",
        )
    return control_first[0]


def _build_shared_stats(
    summaries: RetainedPeriodSummaries,
    *,
    specs: Sequence[MetricSpec],
    assignment: SwitchbackAssignment,
    probability_ct: float,
    randomization_law: Literal["independent_bernoulli_order", "shared_schedule"],
    independence_grain: IndependenceGrain,
    reject_numeric: Callable[..., NoReturn],
) -> tuple[dict[str, ContrastStats], dict[str, _PlanningMoments | None]]:
    """Reduce shared-order HT block contrasts: x_b = mean_i[(Y_t - Y_c) / (2 P(order_b))]."""
    assert summaries.treatment_group is not None
    n_units, n_cycles = len(summaries.units), len(summaries.cycles)
    treated = (np.asarray(summaries.arms) == summaries.treatment_group).reshape(
        n_units, n_cycles, summaries.periods_per_cycle
    )
    block_ct = (~treated[0, :, 0]).tolist()
    roster = sorted(range(n_units), key=lambda index: str(summaries.units[index]))
    cycles = summaries.cycles
    slopes = {
        str(cycle): 1.0 / (2.0 * (probability_ct if is_ct else 1.0 - probability_ct))
        for cycle, is_ct in zip(cycles, block_ct, strict=True)
    }
    stats: dict[str, ContrastStats] = {}
    planning: dict[str, _PlanningMoments | None] = {}
    exact_probability = Fraction(probability_ct)
    exact_weights = [
        2 * exact_probability if is_ct else -2 * (1 - exact_probability) for is_ct in block_ct
    ]
    for spec in specs:
        observations = summaries.values[spec.name]
        if not (isinstance(observations, np.ndarray) and observations.dtype.kind in "fiu"):
            for block in range(len(summaries.keys)):
                _finite_period_total(summaries, spec.name, block, reject_numeric)
        rows = 1
        exact_block_totals = (
            _exact_shared_block_sums(observations, n_units=n_units, n_cycles=n_cycles, rows=rows)
            if isinstance(observations, np.ndarray) and observations.dtype.kind in "fiu"
            else None
        )
        control_levels = _representable_control_levels(
            np.asarray(observations).reshape(treated.shape), treated, assignment
        )
        block_deltas: dict[str, float] = {}
        block_sizes: dict[str, int] = {}
        for offset, current_cycle in enumerate(cycles):
            try:
                if exact_block_totals is not None:
                    exact_total = exact_block_totals[offset]
                else:
                    exact_total = Fraction(0)
                    for index in roster:
                        block = (index * n_cycles + offset) * 2
                        first = observations[block * rows : (block + 1) * rows]
                        second = observations[(block + 1) * rows : (block + 2) * rows]
                        exact_total += _exact_signed_total(((1, second), (-1, first)))
                exact_delta = exact_total / (n_units * exact_weights[offset])
                x_b = float(exact_delta)
            except OverflowError:
                reject_numeric(
                    message=f"metric {spec.name!r}: shared-block contribution overflowed",
                    metric=spec.name,
                    cycle=current_cycle,
                    reason="inverse_probability_nonfinite",
                )
            if not math.isfinite(x_b):
                reject_numeric(
                    message=(
                        f"metric {spec.name!r}: shared-block inverse-probability "
                        "contribution is not finite"
                    ),
                    metric=spec.name,
                    cycle=current_cycle,
                    reason="inverse_probability_nonfinite",
                )
            token = str(current_cycle)
            block_deltas[token] = x_b
            block_sizes[token] = n_units
        block_controls = (
            {}
            if control_levels is None
            else {str(cycle): level for cycle, level in zip(cycles, control_levels, strict=True)}
        )
        window = summaries.window
        partition = ContrastPartition(
            metric=spec.name,
            aggregation="any" if spec.type == "conversion" else "sum",
            probability_ct=probability_ct,
            randomization_law=randomization_law,
            independence_grain=independence_grain,
            carryover_order=window.carryover_order,
            observation_steps=window.observation_steps,
            retained_steps=window.observation_steps - window.carryover_order,
            control_group=summaries.control_group,
            treatment_group=summaries.treatment_group,
            washout_steps=window.washout_steps,
            unit_deltas=block_deltas,
            unit_control_levels=block_controls,
            cycles_by_unit=block_sizes,
            ct_counts_by_unit={
                str(cycle): int(is_ct) for cycle, is_ct in zip(cycles, block_ct, strict=True)
            },
        )
        try:
            stats[spec.name] = reduce_contrast_partitions([partition])
            planning[spec.name] = _planning_moments(partition, stats[spec.name], slopes)
        except (OverflowError, ValueError):
            reject_numeric(
                message=(
                    f"metric {spec.name!r}: centered contrast reduction overflowed "
                    "or produced non-finite moments"
                ),
                metric=spec.name,
                reason="centered_contrast_reduction_overflow",
            )
    return stats, planning


def _reduce_switchback_assignment_schedule(
    *,
    experiment: str,
    schedule: SwitchbackSchedule,
    cycles: Sequence[int],
    assignment: SwitchbackAssignment,
    control_arm: str,
    treatment_arm: str | None,
) -> tuple[Any, tuple[tuple[str, str, str], ...]]:
    from collections import Counter

    import pyarrow as pa

    from increment._evidence_types import AssignmentEvidence
    from increment._frame_ledger import FrameLedger

    sequence = assignment.sequence
    shared = sequence.independence_unit == "shared_block"
    periods = tuple(
        f"{cycle}:period={period}"
        for cycle in cycles
        for period in range(assignment.periods_per_cycle)
    )
    unit_indices = {str(unit): i for i, unit in enumerate(schedule.units)}
    labels = _schedule_arm_labels(schedule, control_arm)
    rows = []
    for unit_index, unit in enumerate(schedule.units):
        for cycle_index, cycle in enumerate(cycles):
            for period_index, arm in enumerate(labels[unit_index, cycle_index]):
                rows.append(
                    {
                        "unit": str(unit),
                        "experiment": experiment,
                        "arm": str(arm),
                        "version": 1,
                        "period": f"{cycle}:period={period_index}",
                    }
                )

    ledger = FrameLedger(
        pa.Table.from_pylist(rows),
        roles={
            "unit": "unit",
            "experiment": "experiment",
            "arm": "arm",
            "version": "version",
            "period": "period",
        },
    )
    joined = ledger.exposure(experiment=experiment, version=1, period_order=periods)
    counts: Counter[tuple[int, str, str]] = Counter()
    order_cycles: list[tuple[str, str, str]] = []
    shared_cycles: set[str] = set()
    for unit, period, arm, next_arm in joined:
        counts[(1, period, arm)] += 1
        if next_arm is None and not isinstance(sequence, BernoulliWindowOrder):
            continue
        cycle_id, period_number = period.split(":period=", maxsplit=1)
        if period_number != "0":
            continue
        block = f"block:{cycle_id}" if shared else f"unit-cycle:{unit}:{cycle_id}"
        if shared and cycle_id in shared_cycles:
            continue
        if isinstance(sequence, FixedCountOrder):
            cells = labels[unit_indices[unit], int(cycle_id)]
            if treatment_arm is None:
                # Labels may be several characters long, so each cell is a JSON string.
                order = json.dumps([str(cell) for cell in cells], separators=(",", ":"))
            else:
                order = "".join("t" if cell == treatment_arm else "c" for cell in cells)
        elif isinstance(sequence, BernoulliWindowOrder):
            order = "t" if arm == treatment_arm else "c"
        else:
            order = "ct" if arm == control_arm else "tc"
        order_cycles.append((cycle_id, block, order))
        if shared:
            shared_cycles.add(cycle_id)
    evidence = AssignmentEvidence(
        experiment=experiment,
        population="assigned",
        versions=(1,),
        periods=periods,
        arm_counts=tuple(
            sorted(
                (version, period, arm, count) for (version, period, arm), count in counts.items()
            )
        ),
        independence_grain=sequence.independence_unit,
        probabilities=_declared_probabilities(assignment, control_arm, treatment_arm),
        randomization_law=sequence.scheme,
        order_draws=tuple((block, order) for _, block, order in order_cycles),
    )
    return evidence, tuple(order_cycles)


def _admit_paired_schedule(
    schedule: SwitchbackSchedule,
    cycles: Sequence[int],
    control: str,
    treatment: str,
    *,
    is_shared: bool,
    p_ct: float,
) -> tuple[int, int]:
    ct_cycles, tc_cycles = schedule.ct_cycles, schedule.tc_cycles

    n_blocks: int | None = None
    if is_shared:
        block_orders = _validate_shared_block_orders(
            schedule,
            control=control,
            treatment=treatment,
            cycles=cycles,
            reject_schedule=_reject_schedule,
        )
        # A shared schedule draws one independent Bernoulli order per
        # block, not per unit-cycle: unit-cycle-inflated counts would
        # misstate both the integrity check below and the diagnostic
        # evidence, since the whole roster shares a single realized order.
        ct_cycles = int(block_orders.sum())
        tc_cycles = len(cycles) - ct_cycles
        n_blocks = len(cycles)

    drawn = ct_cycles + tc_cycles
    if is_shared:
        from scipy.stats import binomtest

        split_p_value = float(binomtest(ct_cycles, drawn, p_ct).pvalue)
        if not math.isfinite(split_p_value):
            _unit_refuse("unit_cycle.numerical", reason="binomial_admission_nonfinite")
        mechanism_rejected = split_p_value < 1e-6
    else:
        mechanism_rejected = not unit_cycle_admission_outcome(drawn, p_ct, ct_cycles)
    # With a shared schedule, the between-block variance estimates a treatment
    # contrast only if both cycle orders appear. A missing order is a positivity
    # failure and refuses even when the binomial test passes (e.g. 6/6 blocks at
    # probability_ct=0.8, p=0.26).
    missing_order = is_shared and drawn > 0 and (ct_cycles == 0 or tc_cycles == 0)
    if drawn and (mechanism_rejected or missing_order):
        # Construction-time evidence the declared mechanism is wrong, or
        # that the realized split cannot support inference at all: do not
        # infer the true law from this test, and do not defer this to a
        # soft diagnostic surfaced only after results already exist.
        _reject_schedule(
            message=(
                f"declared probability_ct={p_ct} is incompatible with the realized "
                f"{ct_cycles}/{tc_cycles} CT/TC split"
            )
            if mechanism_rejected
            else (
                f"shared-schedule block-t requires both cycle orders to occur across "
                f"the {n_blocks} declared block(s); the realized split is "
                f"{ct_cycles} CT / {tc_cycles} TC, so between-block variance would "
                f"measure only observation noise, not the treatment contrast"
            ),
            probability_ct=p_ct,
            ct_cycles=ct_cycles,
            tc_cycles=tc_cycles,
            n_blocks=n_blocks,
            route=(
                "confirm the declared probability_ct matches how the panel was actually "
                "assigned, or re-check the shared-schedule declaration"
                if mechanism_rejected
                else (
                    "declare more blocks, or a probability_ct closer to 0.5, so both cycle "
                    "orders are likely to occur; the realized order is known before launch, "
                    "so this can be checked before collecting outcomes"
                )
            ),
            reason=(
                "implausible_realized_split"
                if mechanism_rejected
                else "shared_schedule_missing_cycle_order"
            ),
        )
    return ct_cycles, tc_cycles


def _admit_fixed_count(
    treated: np.ndarray, *, shared: bool, allow_missing: bool = False
) -> np.ndarray:
    if shared:
        agreement = (treated == treated[:1]).all(axis=(0, 2))
        if not agreement.all():
            _reject_schedule(
                message="Every roster member must follow the same treatment order within each shared block.",
                cycle=int(np.argmin(agreement)),
                reason="shared_block_order_mismatch",
            )
        draws = treated[0]
    else:
        draws = treated.reshape(-1, treated.shape[-1])
    unsupported = np.flatnonzero(draws.all(axis=0) | ~draws.any(axis=0))
    if unsupported.size and not allow_missing:
        _reject_schedule(
            message="Both arms must occur at every position across independent schedule draws.",
            positions=tuple(unsupported.tolist()),
            order_draws=len(draws),
            reason="missing_position_support",
        )
    return unsupported


def _unsupported_pair_positions(
    labels: np.ndarray, control: str, arm: str, *, shared: bool
) -> np.ndarray:
    """Positions where the control-versus-``arm`` comparison lacks support across the draws.

    ``labels`` holds each cell's arm, shaped ``(units, cycles, periods)``. A position the pair
    occupies in any draw is unsupported when the arm or the control is absent from every draw
    there. A position only a third arm occupies is not a gap in this pair's support.
    """
    treated = labels == arm
    control_mask = labels == control
    unsupported = np.union1d(
        _admit_fixed_count(treated, shared=shared, allow_missing=True),
        _admit_fixed_count(control_mask, shared=shared, allow_missing=True),
    )
    pair_occupied = treated | control_mask
    pair_occupied = pair_occupied[0] if shared else pair_occupied.reshape(-1, labels.shape[-1])
    return unsupported[pair_occupied.any(axis=0)[unsupported]]


@dataclass(frozen=True, slots=True)
class AdmittedSchedule:
    """Per-window admission: kept units and window counts over kept draws and the assignment."""

    kept: np.ndarray
    excluded_ids: tuple[str, ...]
    treated_windows: int
    control_windows: int
    assigned_treated_windows: int
    assigned_control_windows: int


def _window_kept(treated: np.ndarray, control: np.ndarray) -> np.ndarray:
    """Units whose realized treated and control windows each number at least two.

    A pair is judged on its own windows: a third arm's windows count toward neither side.
    The minimum is the two-arm rule's ``minimum_per_arm``.
    """
    return (treated.sum(axis=1) >= 2) & (control.sum(axis=1) >= 2)


def _pair_window_counts(
    labels: np.ndarray, control_group: str, arm: str, *, shared: bool
) -> dict[str, int]:
    """Window and unit counts of one arm pair, as its two-arm window law admits them.

    Unit grain keeps units with two windows per arm inside the pair. Shared grain judges row 0
    alone, since every unit shares one window order; its roster stands for the pair's blocks.
    """
    rows = labels.shape[0]
    pair = np.isin(labels, (control_group, arm))
    treated = (labels == arm) & pair
    control = (labels == control_group) & pair
    kept = _window_kept(treated[:1], control[:1]) if shared else _window_kept(treated, control)
    kept_units = np.full(rows, bool(kept[0])) if shared else kept
    assigned_treated = treated[:1] if shared else treated
    assigned_control = control[:1] if shared else control
    counts = {
        "assigned_treated_windows": int(assigned_treated.sum()),
        "assigned_control_windows": int(assigned_control.sum()),
        "excluded_units": rows - int(kept_units.sum()),
        "treated_windows": 0,
        "control_windows": 0,
    }
    if not kept_units.any():
        return counts
    drawn_treated = treated[:1] if shared else treated[kept]
    drawn_control = control[:1] if shared else control[kept]
    windows = int(drawn_treated.sum() + drawn_control.sum())
    counts.update(
        n_units=int(kept_units.sum()),
        treated_windows=int(drawn_treated.sum()),
        control_windows=int(drawn_control.sum()),
    )
    if shared:
        return {**counts, "n_blocks": windows, "n_cycles": rows * windows}
    return {**counts, "n_cycles": windows}


def admit_window_schedule(
    schedule: Any, *, shared: bool, probability_treated: float
) -> AdmittedSchedule:
    """Admit a per-window schedule: drop thin unit series, or refuse when nothing is admitted."""
    units = tuple(schedule.units)
    treated = np.asarray(schedule.treated, dtype=bool).reshape(len(units), -1)
    if shared and not (treated == treated[:1]).all():
        _reject_schedule(
            message="shared per-window schedule must give every unit the same window order",
            reason="shared_block_order_mismatch",
        )
    kept = _window_kept(treated, ~treated)
    if not kept.any():
        rule = window_admission_rule(treated.shape[1], probability_treated)
        _reject_schedule(
            message=(
                f"no unit has at least {rule.minimum_per_arm} treated and control windows; "
                "lengthen the experiment or use fewer, longer windows"
            ),
            reason="insufficient_windows_per_arm",
            minimum_per_arm=rule.minimum_per_arm,
            windows=treated.shape[1],
            failing_unit_count=len(units),
            units=[
                {
                    "unit": str(units[i]),
                    "treated_windows": int(treated[i].sum()),
                    "control_windows": int(treated.shape[1] - treated[i].sum()),
                }
                for i in range(min(len(units), 20))
            ],
        )
    full = treated[:1] if shared else treated
    drawn = treated[:1] if shared else treated[kept]
    treated_drawn = int(drawn.sum())
    treated_assigned = int(full.sum())
    return AdmittedSchedule(
        kept=kept,
        excluded_ids=tuple(sorted(str(units[i]) for i in range(len(units)) if not kept[i])),
        treated_windows=treated_drawn,
        control_windows=int(drawn.size) - treated_drawn,
        assigned_treated_windows=treated_assigned,
        assigned_control_windows=int(full.size) - treated_assigned,
    )


def _admit_window_arms(schedule: Any, *, shared: bool) -> None:
    """Shared-order check for a several-arm window schedule.

    Pair support is not refused for the whole schedule: each comparison judges its own arm.
    """
    units = tuple(schedule.units)
    for mask in schedule.treated_by_arm.values():
        treated = np.asarray(mask, dtype=bool).reshape(len(units), -1)
        if shared and not (treated == treated[:1]).all():
            _reject_schedule(
                message="shared per-window schedule must give every unit the same window order",
                reason="shared_block_order_mismatch",
            )


def admit_switchback_assignment(
    schedule: Any,
    assignment: SwitchbackAssignment,
    cycles: Sequence[int],
    control: str,
    treatment: str | None,
) -> SwitchbackAssignmentDiagnostic:
    """Admit a realized schedule and construct its shared assignment diagnostic."""
    sequence = assignment.sequence
    shared = sequence.independence_unit == "shared_block"
    windowed = isinstance(sequence, (FixedCountOrder, BernoulliWindowOrder))
    admitted: AdmittedSchedule | None = None
    ct_cycles: int | None = None
    tc_cycles: int | None = None
    if isinstance(sequence, BernoulliWindowOrder):
        if isinstance(sequence.probability_treated, dict):
            _admit_window_arms(schedule, shared=shared)
        else:
            admitted = admit_window_schedule(
                schedule, shared=shared, probability_treated=sequence.two_arm_probability()
            )
    elif isinstance(sequence, FixedCountOrder):
        if isinstance(sequence.treated_periods, dict):
            # Each comparison judges its own position support; here only order agreement.
            for mask in schedule.treated_by_arm.values():
                _admit_fixed_count(mask, shared=shared, allow_missing=True)
        else:
            _admit_fixed_count(schedule.treated, shared=shared)
    else:
        # Only per-arm fixed counts run without a single treatment.
        assert treatment is not None
        ct_cycles, tc_cycles = _admit_paired_schedule(
            schedule,
            cycles,
            control,
            treatment,
            is_shared=shared,
            p_ct=sequence.probability_ct,
        )
    units = schedule.units
    window = assignment.window
    scheduled_periods = len(units) * len(cycles) * assignment.periods_per_cycle
    # Unit grain counts kept units only; shared grain keeps the whole roster as one block order.
    kept_units = len(units) if admitted is None or shared else int(admitted.kept.sum())
    return SwitchbackAssignmentDiagnostic(
        probability_ct=None if windowed else sequence.probability_ct,
        periods_per_cycle=assignment.periods_per_cycle if windowed else None,
        treated_periods=(
            sequence.treated_periods
            if isinstance(sequence, FixedCountOrder) and isinstance(sequence.treated_periods, int)
            else None
        ),
        per_arm_treated_periods=(
            dict(sequence.treated_periods)
            if isinstance(sequence, FixedCountOrder) and isinstance(sequence.treated_periods, dict)
            else None
        ),
        per_arm_treatment_probability=(
            dict(sequence.probability_treated)
            if isinstance(sequence, BernoulliWindowOrder)
            and isinstance(sequence.probability_treated, dict)
            else None
        ),
        treatment_probability=(
            assignment.exposure[1] if windowed and not assignment.per_arm_allocation else None
        ),
        treated_windows=admitted.treated_windows if admitted else None,
        control_windows=admitted.control_windows if admitted else None,
        assigned_treated_windows=admitted.assigned_treated_windows if admitted else None,
        assigned_control_windows=admitted.assigned_control_windows if admitted else None,
        excluded_units=len(admitted.excluded_ids) if admitted else None,
        randomization_law=sequence.scheme,
        independence_grain=sequence.independence_unit,
        schedule_complete=True,
        n_units=kept_units,
        n_cycles=kept_units * len(cycles),
        ct_cycles=ct_cycles,
        tc_cycles=tc_cycles,
        n_blocks=len(cycles) if shared else None,
        washout_steps=window.washout_steps,
        observation_steps=window.observation_steps,
        burnout_steps=window.burnout_steps,
        retained_steps=window.observation_steps - window.carryover_order,
        washout_rows=scheduled_periods * window.washout_steps,
        burnout_rows=scheduled_periods * window.burnout_steps,
        observation_rows=scheduled_periods * window.observation_steps,
        retained_rows=scheduled_periods * (window.observation_steps - window.carryover_order),
        carryover_order=window.carryover_order,
        integrity_failures=(),
    )


def _exact_period_totals(values: np.ndarray | list[Any], rows: int) -> np.ndarray:
    """Keep neighboring period totals distinct before arm subtraction and pilot fitting."""
    if isinstance(values, np.ndarray) and values.dtype.kind in "fiu":
        if rows == 1:
            return values
        count = values.size // rows
        groups = np.repeat(np.arange(count), rows)
        signs = np.broadcast_to(np.int64(1), groups.shape)
        return np.asarray(_exact_group_sums(values, signs, groups, count), dtype=object)
    return np.asarray(
        [
            _exact_signed_total(((1, values[start : start + rows]),))
            for start in range(0, len(values), rows)
        ],
        dtype=object,
    )


def _pilot_profiles(
    blocks: _RetainedBlocks,
    summaries: RetainedPeriodSummaries,
    schedule: SwitchbackSchedule,
    specs: Sequence[MetricSpec],
    *,
    fixed_count: bool,
) -> tuple[dict[str, np.ndarray], np.ndarray | dict[str, np.ndarray] | None]:
    selected = [spec for spec in specs if fixed_count or spec.type == "conversion"]
    if not selected:
        return {}, None
    # Frame engines may sort labels differently; both arrays follow the Python-sorted roster.
    order = _unit_order(summaries.units, _reject_units)
    draw_order = _unit_order(schedule.units, _reject_units)
    shape = np.shape(next(iter(schedule.treated_by_arm.values())))

    def align(array: np.ndarray, indices: list[int], *, borrowed: bool = False) -> np.ndarray:
        if all(i == j for i, j in enumerate(indices)):
            # A read-only view of a pandas column still follows writes to its parent.
            aligned = array.copy() if borrowed else array
        else:
            aligned = array[indices]
        aligned.setflags(write=False)
        return aligned

    observed = {}
    for spec in selected:
        totals = np.asarray(summaries.values[spec.name])
        observed[spec.name] = align(
            totals.reshape(shape), order, borrowed=totals is blocks.values[spec.name]
        )
    if len(schedule.treated_by_arm) == 1:
        return observed, align(schedule.treated, draw_order)
    return observed, {arm: align(mask, draw_order) for arm, mask in schedule.treated_by_arm.items()}


def _representable_control_levels(
    observations: np.ndarray, treated: np.ndarray, assignment: SwitchbackAssignment
) -> list[float] | None:
    """Per-replicate control-arm levels, or None when any is not representable.

    Control levels are optional evidence: None leaves the control moments unrecorded
    and never refuses the additive row.
    """
    try:
        levels = _arm_averages(observations, treated, assignment.sequence)
        return [float(control) for _, control in levels]
    except (OverflowError, ValueError):
        return None


def _fixed_count_control_moments(
    sums: Sequence[Fraction], n: int, per_replicate: int, m: int, k: int
) -> tuple[float, float, float, float] | None:
    """Control moments from the exact group sums, or None when not representable.

    Replicate i has control level C_i = S_control / ((k - m) * per_replicate) and
    treated level T_i = S_treated / (m * per_replicate); its contrast is T_i - C_i.
    """
    levels = [sums[2 * i] / ((k - m) * per_replicate) for i in range(n)]
    deltas = [sums[2 * i + 1] / (m * per_replicate) - level for i, level in enumerate(levels)]
    try:
        moments = _unit_centered_comoment([float(d) for d in deltas], [float(c) for c in levels])
    except (OverflowError, ValueError):
        return None
    return moments if all(math.isfinite(value) for value in moments) else None


def _fixed_count_stats(
    assignment: SwitchbackAssignment,
    specs: Sequence[MetricSpec],
    summaries: RetainedPeriodSummaries,
) -> dict[str, ContrastStats] | dict[str, SwitchbackArmComparisons]:
    sequence = assignment.sequence
    assert isinstance(sequence, FixedCountOrder)
    if isinstance(sequence.treated_periods, dict):
        return _multi_arm_fixed_count_stats(assignment, specs, summaries)
    return _arm_contrasts(
        specs,
        summaries,
        treated_count=sequence.single_count,
        independence_unit=sequence.independence_unit,
    )


def _arm_contrasts(
    specs: Sequence[MetricSpec],
    summaries: RetainedPeriodSummaries,
    *,
    treated_count: int,
    independence_unit: Literal["unit_cycle", "shared_block"],
    multi_arm_comparison: bool = False,
) -> dict[str, ContrastStats]:
    assert summaries.treatment_group is not None
    order = _unit_order(summaries.units, _reject_units)
    units, cycles, k = len(order), len(summaries.cycles), summaries.periods_per_cycle
    treated = np.asarray(summaries.arms) == summaries.treatment_group
    treated = treated.reshape(len(summaries.units), cycles, k)[order]
    m = treated_count
    shared = independence_unit == "shared_block"
    n = cycles if shared else units
    per_replicate = units if shared else cycles
    replicate = np.arange(n)[None, :, None] if shared else np.arange(n)[:, None, None]
    groups = (2 * replicate + treated).ravel()
    signs = np.broadcast_to(np.int64(1), groups.shape)
    window = summaries.window
    stats = {}
    for spec in specs:
        # Exact period totals may exceed binary64 when the centered contrast cancels them.
        cell_values = np.asarray(summaries.values[spec.name]).reshape(
            len(summaries.units), cycles, k
        )[order]
        values = cell_values.ravel()
        if values.dtype.kind == "O":
            sums = [Fraction(0)] * (2 * n)
            for group, value in zip(groups, values, strict=True):
                sums[group] += Fraction(value)
        else:
            sums = _exact_group_sums(values, signs, groups, 2 * n)
        try:
            numerators = ((k - m) * sums[2 * i + 1] - m * sums[2 * i] for i in range(n))
            total, m2 = _fixed_count_moments(numerators, n, per_replicate * m * (k - m))
            point = float(total / n)
        except (OverflowError, ValueError):
            _reject_numeric(
                message=f"metric {spec.name!r}: centered contrast cannot be represented",
                metric=spec.name,
                reason="centered_contrast_reduction_overflow",
            )
        control = _fixed_count_control_moments(sums, n, per_replicate, m, k)
        control_ref, control_mean, control_m2, control_c2 = control or (None, None, None, None)
        stats[spec.name] = ContrastStats(
            metric=spec.name,
            multi_arm_comparison=multi_arm_comparison,
            aggregation="any" if spec.type == "conversion" else "sum",
            randomization_law="fixed_count",
            independence_grain=independence_unit,
            periods_per_cycle=k,
            treated_periods=m,
            treatment_probability=m / k,
            probability_ct=None,
            washout_steps=window.washout_steps,
            observation_steps=window.observation_steps,
            carryover_order=window.carryover_order,
            retained_steps=window.observation_steps - window.carryover_order,
            control_group=summaries.control_group,
            treatment_group=summaries.treatment_group,
            n_units=units,
            n_cycles=units * cycles,
            n_blocks=cycles if shared else None,
            mean_slope=1.0,
            reference_delta=point,
            mean_residual=0.0,
            exact_delta_total=total.as_integer_ratio(),
            m2_delta=m2,
            reference_control=control_ref,
            mean_control_residual=control_mean,
            m2_control=control_m2,
            c2_delta_control=control_c2,
        )
    return stats


def _metric_aggregation(spec: MetricSpec) -> Literal["ratio", "any", "sum"]:
    """How an unavailable contrast of ``spec`` aggregates its retained positions."""
    if spec.type == "ratio":
        return "ratio"
    return "any" if spec.type == "conversion" else "sum"


def _unavailable_pair(
    spec: MetricSpec,
    *,
    sequence: FixedCountOrder,
    window: SwitchbackWindow,
    control: str,
    treatment: str,
    treated: int,
    pair_k: int,
    units: int,
    cycles: int,
    failure_code: Literal[
        "source.frame.switchback.response_unobserved",
        "source.frame.switchback.schedule",
    ],
    failure_context: Mapping[str, object],
    forecast_column: str | None = None,
) -> UnavailableContrastStats:
    """One control-versus-treatment pair of a multi-arm metric that cannot be estimated."""
    return UnavailableContrastStats(
        metric=spec.name,
        forecast_column=forecast_column,
        aggregation=_metric_aggregation(spec),
        probability_ct=None,
        randomization_law="fixed_count",
        independence_grain=sequence.independence_unit,
        periods_per_cycle=pair_k,
        multi_arm_comparison=True,
        treated_periods=treated,
        treatment_probability=treated / pair_k,
        washout_steps=window.washout_steps,
        carryover_order=window.carryover_order,
        observation_steps=window.observation_steps,
        retained_steps=window.observation_steps - window.carryover_order,
        control_group=control,
        treatment_group=treatment,
        n_units=units,
        n_cycles=units * cycles,
        n_blocks=cycles if sequence.independence_unit == "shared_block" else None,
        mean_slope=1.0,
        failure_code=failure_code,
        failure_context=failure_context,
    )


def _pair_forecast(
    forecast: np.ndarray | MissingForecast,
    mask: np.ndarray,
    keys: Sequence[tuple[object, int, int]],
    shape: tuple[int, ...],
) -> np.ndarray | MissingForecast:
    """Restrict a forecast to a pair's positions; a gap stays a marker only when the pair holds it."""
    if not isinstance(forecast, MissingForecast):
        return np.asarray(forecast).reshape(-1)[mask.reshape(-1)].reshape(shape)
    values = forecast.values[mask].reshape(shape)
    missing = [
        key
        for key, value, keep in zip(
            keys, forecast.values.reshape(-1), mask.reshape(-1), strict=True
        )
        if keep and value is None
    ]
    if not missing:
        return values
    return MissingForecast(len(missing), min(missing), values)


def _pair_summaries(
    summaries: RetainedPeriodSummaries, arm: str, control: str
) -> RetainedPeriodSummaries:
    """Keep the control's and ``arm``'s periods as a two-arm design, re-indexed per unit-cycle."""
    units, cycles, k = len(summaries.units), len(summaries.cycles), summaries.periods_per_cycle
    if not {arm, control} <= set(summaries.arms):
        _reject_schedule(
            message="Each compared arm must appear in the retained periods.",
            reason="invalid_period_assignment",
        )
    labels = np.asarray(summaries.arms, dtype=object).reshape(units, cycles, k)
    mask = (labels == control) | (labels == arm)
    per_cycle = mask.sum(axis=2)
    if (per_cycle != per_cycle.flat[0]).any():
        _reject_schedule(
            message="Each unit-cycle must have the declared fixed arm counts.",
            reason="invalid_period_assignment",
        )
    keep = mask.reshape(-1)
    pair_k = int(per_cycle.flat[0])
    forecasts = {
        name: _pair_forecast(forecast, mask, summaries.keys, (units, cycles, pair_k))
        for name, forecast in summaries.forecasts.items()
    }
    return RetainedPeriodSummaries(
        units=summaries.units,
        cycles=summaries.cycles,
        periods_per_cycle=pair_k,
        keys=tuple(
            (unit, int(cycle), period)
            for unit in summaries.units
            for cycle in summaries.cycles
            for period in range(pair_k)
        ),
        arms=tuple(str(label) for label in labels.reshape(-1)[keep]),
        control_group=control,
        treatment_group=arm,
        values={
            name: np.asarray(column)[keep].tolist() for name, column in summaries.values.items()
        },
        window=summaries.window,
        forecasts=forecasts,
        column_totals={
            name: np.asarray(column)[keep].tolist()
            for name, column in summaries.column_totals.items()
        },
    )


def _unsupported_pair_results(
    specs: Sequence[MetricSpec],
    sequence: FixedCountOrder,
    summaries: RetainedPeriodSummaries,
    *,
    treatment: str,
    treated_count: int,
    pair_k: int,
    positions: tuple[int, ...],
    order_draws: int,
    forecast_columns: Mapping[str, str],
) -> dict[str, UnavailableContrastStats]:
    """Each metric's unavailable row for a treatment arm whose positions lack support."""
    return {
        spec.name: _unavailable_pair(
            spec,
            sequence=sequence,
            window=summaries.window,
            control=summaries.control_group,
            treatment=treatment,
            treated=treated_count,
            pair_k=pair_k,
            units=len(summaries.units),
            cycles=len(summaries.cycles),
            failure_code="source.frame.switchback.schedule",
            failure_context={
                "metric": spec.name,
                "treatment_group": treatment,
                "reason": "missing_position_support",
                "positions": positions,
                "order_draws": order_draws,
            },
            forecast_column=forecast_columns.get(spec.name),
        )
        for spec in specs
    }


def _arm_comparisons(
    specs: Sequence[MetricSpec],
    summaries: RetainedPeriodSummaries,
    sequence: FixedCountOrder,
    comparisons_by_metric: Mapping[
        str, Sequence[ContrastStats | SwitchbackMetricStats | UnavailableContrastStats]
    ],
) -> dict[str, SwitchbackArmComparisons]:
    """Each metric's rows, one per treatment arm against control, in arm order."""
    assert isinstance(sequence.treated_periods, dict)
    units, cycles = len(summaries.units), len(summaries.cycles)
    shared = sequence.independence_unit == "shared_block"
    return {
        spec.name: SwitchbackArmComparisons(
            metric=spec.name,
            control_group=summaries.control_group,
            periods_per_cycle=summaries.periods_per_cycle,
            treated_periods=sequence.treated_periods,
            independence_grain=sequence.independence_unit,
            draws=cycles if shared else units * cycles,
            comparisons=tuple(comparisons_by_metric[spec.name]),
        )
        for spec in specs
    }


def _multi_arm_comparisons(
    specs: Sequence[MetricSpec],
    sequence: FixedCountOrder,
    summaries: RetainedPeriodSummaries,
    forecast_columns: Mapping[str, str],
    reduce_pair: Callable[
        [RetainedPeriodSummaries, int],
        Mapping[str, ContrastStats | SwitchbackMetricStats | UnavailableContrastStats],
    ],
) -> dict[str, SwitchbackArmComparisons]:
    """Each treatment arm against control, reduced by `reduce_pair` on that arm's own periods."""
    assert isinstance(sequence.treated_periods, dict)
    units, cycles, k = len(summaries.units), len(summaries.cycles), summaries.periods_per_cycle
    shared = sequence.independence_unit == "shared_block"
    labels = np.asarray(summaries.arms, dtype=object).reshape(units, cycles, k)
    counts = sequence.treated_periods
    control_count = k - sum(counts.values())
    comparisons_by_metric: dict[
        str, list[ContrastStats | SwitchbackMetricStats | UnavailableContrastStats]
    ] = {spec.name: [] for spec in specs}
    for treatment in sorted(counts):
        m = counts[treatment]
        pair_k = control_count + m
        positions = _unsupported_pair_positions(
            labels, summaries.control_group, treatment, shared=shared
        )
        if positions.size:
            unavailable = _unsupported_pair_results(
                specs,
                sequence,
                summaries,
                treatment=treatment,
                treated_count=m,
                pair_k=pair_k,
                positions=tuple(int(position) for position in positions),
                order_draws=cycles if shared else units * cycles,
                forecast_columns=forecast_columns,
            )
            for spec in specs:
                comparisons_by_metric[spec.name].append(unavailable[spec.name])
            continue
        pair_summary = _pair_summaries(summaries, treatment, summaries.control_group)
        if pair_summary.periods_per_cycle != pair_k:
            _reject_schedule(
                message="Each unit-cycle must have the declared fixed arm counts.",
                reason="invalid_period_assignment",
            )
        pair_stats = reduce_pair(pair_summary, m)
        for spec in specs:
            comparisons_by_metric[spec.name].append(pair_stats[spec.name])
    return _arm_comparisons(specs, summaries, sequence, comparisons_by_metric)


def _multi_arm_fixed_count_stats(
    assignment: SwitchbackAssignment,
    specs: Sequence[MetricSpec],
    summaries: RetainedPeriodSummaries,
) -> dict[str, SwitchbackArmComparisons]:
    sequence = assignment.sequence
    assert isinstance(sequence, FixedCountOrder)

    def reduce_pair(pair_summary: RetainedPeriodSummaries, m: int) -> dict[str, ContrastStats]:
        return _arm_contrasts(
            specs,
            pair_summary,
            treated_count=m,
            independence_unit=sequence.independence_unit,
            multi_arm_comparison=True,
        )

    return _multi_arm_comparisons(specs, sequence, summaries, {}, reduce_pair)


def _multi_arm_joint_stats(
    specs: Sequence[MetricSpec],
    sequence: Any,
    summaries: RetainedPeriodSummaries,
    metadata: dict[str, Any],
    forecast_columns: Mapping[str, str],
) -> dict[str, SwitchbackArmComparisons]:
    """Each treatment arm against control, reduced as the two-arm design of its own periods."""
    assert isinstance(sequence, FixedCountOrder)

    def reduce_pair(pair_summary: RetainedPeriodSummaries, m: int) -> dict[str, Any]:
        pair_k = pair_summary.periods_per_cycle
        pair_metadata = {
            key: value for key, value in metadata.items() if key != "per_arm_treated_periods"
        }
        pair_metadata.update(
            treatment_group=pair_summary.treatment_group,
            periods_per_cycle=pair_k,
            treated_periods=m,
            treatment_probability=m / pair_k,
            multi_arm_comparison=True,
        )
        return _joint_metric_stats(
            specs,
            FixedCountOrder(treated_periods=m, independence_unit=sequence.independence_unit),
            pair_summary,
            pair_metadata,
            forecast_columns,
        )

    return _multi_arm_comparisons(specs, sequence, summaries, forecast_columns, reduce_pair)


def _validate_metric_declarations(
    specs: Sequence[MetricSpec],
    plan: AnalysisPlan | None,
    schedule: SwitchbackObservationSchedule | None,
    pre_assignment_forecasts: IntoDataFrame | None,
    assignment: SwitchbackAssignment,
) -> dict[str, str]:
    return validate_switchback_metric_admission(
        specs,
        plan,
        schedule=schedule,
        pre_assignment_forecasts=pre_assignment_forecasts,
        assignment=assignment,
    )


def _placeholder_unobserved(
    frame: nw.DataFrame[Any], specs: Sequence[MetricSpec]
) -> nw.DataFrame[Any]:
    """Give each unobserved multi-arm response a placeholder so its metric stays numeric.

    Only pairs that include the unobserved arm read these positions, and those pairs are
    replaced by unavailable comparisons, so no placeholder is ever reported.
    """
    columns = dict.fromkeys(
        col for spec in specs for col in (spec.y_column, spec.denominator) if col is not None
    )
    if not columns:
        return frame
    return frame.with_columns(
        *(
            nw.when(_is_missing(frame, col))
            .then(nw.lit(False if frame.schema[col] == nw.Boolean else 0))
            .otherwise(nw.col(col))
            .alias(col)
            for col in columns
        )
    )


def _read_switchback_observations(
    frame: IntoDataFrame,
    *,
    schedule: SwitchbackObservationSchedule | None,
    assignment: SwitchbackAssignment,
    specs: Sequence[MetricSpec],
    unit: str,
    cycle: str,
    period: str,
    step: str,
    group: str,
    timestamp: str | None,
    axes: tuple[str, str, str] | None,
) -> tuple[
    nw.DataFrame[Any],
    dict[str, MissingSwitchbackResponse],
    EventHorizon | None,
    Sequence[MetricSpec],
]:
    """Place calendar events, reconcile the frame with its schedule, then validate the labels."""
    from increment._frame_validation import _validate_switchback_labels, eager_frame

    placed, horizon, reading = _place_calendar_events(
        frame,
        timestamp=timestamp,
        cycles=None if schedule is None else schedule.cycles,
        axes=axes,
        assignment=assignment,
        unit=unit,
        cycle=cycle,
        period=period,
        group=group,
        specs=specs,
    )
    nwf, missing = reconcile_switchback_observations(
        eager_frame(placed),
        schedule=schedule,
        assignment=assignment,
        specs=reading,
        unit=unit,
        cycle=cycle,
        period=period,
        step=step,
        group=group,
        reject_columns=_reject_columns,
        reject_domain=_reject_domain,
        reject_schedule=_reject_schedule,
    )
    _validate_switchback_labels(
        nwf,
        unit=unit,
        group=group,
        reject_unit=_reject_domain,
        reject_group=_reject_columns,
    )
    return nwf, missing, horizon, reading


def _window_identification_from_observed(
    identification: Randomized,
    assignment: SwitchbackAssignment,
    sequence: BernoulliWindowOrder,
    observed: nw.DataFrame[Any],
    group: str,
) -> Randomized:
    """Derive an omitted window-law allocation from the observed group labels.

    Null labels refuse as missingness first; dropping them would shrink the realized label set.
    """
    if _missing_count(observed, group):
        _reject_missingness(
            message=f"switchback group column {group!r} contains null/NaN values",
            column=group,
            reason="null_group",
        )
    labels = [str(label) for label in observed[group].unique().to_list()]
    return _derive_window_identification(identification, assignment, sequence, labels)


def _validate_panel_declarations(
    identification: Randomized, assignment: SwitchbackAssignment
) -> None:
    if not isinstance(identification, Randomized):
        _reject_identification(
            message=(
                "from_switchback_panel requires Randomized identification; "
                "restricted, observational, and encouragement designs are unsupported"
            ),
            identification_type=type(identification).__name__,
            expected="Randomized",
            reason="unsupported_identification",
        )
    if not isinstance(assignment, SwitchbackAssignment):
        _reject_assignment(
            message=(
                "from_switchback_panel requires a SwitchbackAssignment; "
                "ParallelAssignment is a mixed parallel assignment"
            ),
            assignment_type=type(assignment).__name__,
            expected="SwitchbackAssignment",
            reason="unsupported_assignment",
        )
    if isinstance(assignment.sequence, BernoulliWindowOrder):
        # Refuses a malformed two-arm window law before any row is read.
        if not assignment.sequence.multi_arm:
            assignment.sequence.two_arm_probability()
        if assignment.periods_per_cycle != 1:
            _reject_assignment(
                message="per-window coin-flip switchback assignment must declare exactly one period per cycle",
                assignment_type=type(assignment).__name__,
                periods_per_cycle=assignment.periods_per_cycle,
                reason="unsupported_assignment_mechanism",
            )
    elif assignment.periods_per_cycle != 2 and not isinstance(assignment.sequence, FixedCountOrder):
        _reject_assignment(
            message="switchback assignment must declare exactly two periods per cycle",
            assignment_type=type(assignment).__name__,
            periods_per_cycle=assignment.periods_per_cycle,
            reason="unsupported_assignment_mechanism",
        )


def _with_constant_column(frame: IntoDataFrame, name: str) -> IntoDataFrame:
    return (
        nw.from_native(frame, eager_only=True)
        .with_columns(nw.lit(0, nw.Int64).alias(name))
        .to_native()
    )


def _stand_in_omitted_roles(
    frame: IntoDataFrame,
    *,
    schedule: SwitchbackObservationSchedule | None,
    forecasts: IntoDataFrame | None,
    period: str | None,
    step: str | None,
    declared: Iterable[str | None],
) -> tuple[IntoDataFrame, SwitchbackObservationSchedule | None, IntoDataFrame | None, str, str]:
    """Add a constant column for each omitted role, under a name the inputs do not use.

    The stand-in keeps the reader's per-period and per-step paths unchanged: an omitted
    role reads as one period or one step per window. ``declared`` names every column the
    declaration reads; a stand-in never takes one of those names, so a declared column that
    is missing still refuses as missing.
    """
    if period is not None and step is not None:
        return frame, schedule, forecasts, period, step

    from increment._frame_validation import eager_frame, require_eager_frame

    taken = {name for name in declared if name is not None}
    taken |= set(eager_frame(frame).columns)
    if schedule is not None:
        taken |= set(eager_frame(schedule.assignments).columns)
    if forecasts is not None:
        require_eager_frame(forecasts, constructor="pre_assignment_forecasts")
        taken |= set(eager_frame(forecasts).columns)

    def fresh(base: str) -> str:
        name = base
        while name in taken:
            name = f"_{name}"
        taken.add(name)
        return name

    stand_in_period = fresh("period") if period is None else period
    stand_in_step = fresh("step") if step is None else step
    if step is None:
        frame = _with_constant_column(frame, stand_in_step)
    if period is None:
        frame = _with_constant_column(frame, stand_in_period)
        if schedule is not None:
            schedule = carry_draw_fields(
                schedule,
                replace(
                    schedule,
                    assignments=_with_constant_column(schedule.assignments, stand_in_period),
                ),
            )
        if forecasts is not None:
            forecasts = _with_constant_column(forecasts, stand_in_period)
    return frame, schedule, forecasts, stand_in_period, stand_in_step


def _calendar_axes(frame: IntoDataFrame) -> tuple[str, str, str]:
    """Internal cycle, period and step column names for a calendar, none present in the frame."""
    from increment._frame_validation import eager_frame

    taken = set(eager_frame(frame).columns)

    def fresh(axis: str) -> str:
        name = f"__{axis}"
        while name in taken:
            name = f"_{name}"
        taken.add(name)
        return name

    return fresh("cycle"), fresh("period"), fresh("step")


def _place_calendar_events(
    frame: IntoDataFrame,
    *,
    timestamp: str | None,
    cycles: int | None,
    axes: tuple[str, str, str] | None,
    assignment: SwitchbackAssignment,
    unit: str,
    cycle: str,
    period: str,
    group: str,
    specs: Sequence[MetricSpec],
) -> tuple[IntoDataFrame, EventHorizon | None, Sequence[MetricSpec]]:
    """Place each event on the calendar, then combine each step's events into one row.

    Without a calendar, timestamp, or schedule the frame and specs pass through unchanged. The
    placed cycle and period take their declared names; the step keeps its internal name, which
    the reader takes as the step column.
    """
    if axes is None or cycles is None or timestamp is None:
        return frame, None, specs
    from increment._frame_validation import eager_frame

    eager = eager_frame(frame)
    _validate_response_columns(
        eager,
        roles=(("unit", unit), ("timestamp", timestamp)),
        specs=specs,
        identities={unit, cycle, period, group, timestamp},
        reject_columns=_reject_columns,
    )

    cycle_axis, period_axis, step_axis = axes
    placed, horizon = place_events(
        eager,
        timestamp=timestamp,
        assignment=assignment,
        cycles=cycles,
        cycle=cycle_axis,
        period=period_axis,
        step=step_axis,
    )
    combined = combine_step_events(
        placed,
        specs=specs,
        keys=(unit, cycle_axis, period_axis, step_axis),
        group=group if group in placed.columns else None,
    )
    placed_frame = combined.frame.rename({cycle_axis: cycle, period_axis: period})
    return placed_frame.to_native(), horizon, combined.reducer_specs


def _refuse_calendar_without_log(
    assignment: SwitchbackAssignment, schedule: SwitchbackObservationSchedule | None
) -> None:
    """A declared calendar places events against the assignment log, so the log is required."""
    if assignment.calendar is not None and schedule is None:
        refuse(
            SWITCHBACK_OBSERVATION_DESIGN,
            field="schedule",
            reason="a calendar needs a separate assignment log",
        )


def _record_unavailable_metrics(
    stats: dict[str, ContrastEvidenceStats],
    specs: Sequence[MetricSpec],
    missing: Mapping[str, MissingSwitchbackResponse],
    forecasts: Mapping[str, str],
    assignment: SwitchbackAssignment,
    metadata: Mapping[str, Any],
    *,
    control: str,
    units: int,
    cycles: int,
) -> None:
    """Record each metric whose response was unobserved as unavailable.

    On a two-arm frame an unobserved metric is unavailable as a whole. On a per-arm frame only
    the pairs that include an unobserved arm are unavailable; the other pairs keep their own
    estimates.
    """
    for spec in specs:
        failure = missing.get(spec.name)
        if failure is None:
            continue
        window_probabilities = assignment.window_probabilities
        if window_probabilities is not None:
            estimated = stats[spec.name]
            assert isinstance(estimated, WindowArmComparisons)
            stats[spec.name] = unobserved_window_arm_comparisons(
                spec,
                failure,
                estimated,
                control=control,
                units=units,
                cycles=cycles,
                metadata=metadata,
                forecast_column=forecasts.get(spec.name),
                probabilities=window_probabilities,
            )
            continue
        if assignment.per_arm_fixed_count:
            estimated = stats[spec.name]
            assert isinstance(estimated, SwitchbackArmComparisons)
            stats[spec.name] = unobserved_arm_comparisons(
                spec,
                failure,
                estimated,
                assignment,
                control=control,
                units=units,
                cycles=cycles,
                forecast_column=forecasts.get(spec.name),
            )
            continue
        stats[spec.name] = UnavailableContrastStats(
            metric=spec.name,
            forecast_column=forecasts.get(spec.name),
            aggregation=_metric_aggregation(spec),
            failure_code=failure.code,
            failure_context=failure.context(),
            **metadata,
        )


def unobserved_arm_comparisons(
    spec: MetricSpec,
    failure: MissingSwitchbackResponse,
    estimated: SwitchbackArmComparisons,
    assignment: SwitchbackAssignment,
    *,
    control: str,
    units: int,
    cycles: int,
    forecast_column: str | None,
) -> SwitchbackArmComparisons:
    """Replace each pair that includes an unobserved arm; the other pairs keep their estimates."""
    sequence = assignment.sequence
    assert isinstance(sequence, FixedCountOrder)
    assert isinstance(sequence.treated_periods, dict)
    counts = sequence.treated_periods
    k = assignment.periods_per_cycle
    control_count = k - sum(counts.values())
    observed = {row.treatment_group: row for row in estimated.comparisons}
    rows = tuple(
        _unavailable_pair(
            spec,
            sequence=sequence,
            window=assignment.window,
            control=control,
            treatment=treatment,
            treated=m,
            pair_k=control_count + m,
            units=units,
            cycles=cycles,
            failure_code=failure.code,
            failure_context=failure.pair_context(control=control, treatment=treatment),
            forecast_column=forecast_column,
        )
        if control in failure.arms or treatment in failure.arms
        else observed[treatment]
        for treatment, m in sorted(counts.items())
    )
    return estimated.model_copy(update={"comparisons": rows})


def _unobserved_pair_fields(
    metadata: Mapping[str, Any], *, treatment_group: str, units: int, cycles: int
) -> dict[str, Any]:
    """Fields of an unavailable pair row that keep its sample size."""
    return {
        **metadata,
        "treatment_group": treatment_group,
        "multi_arm_comparison": True,
        "n_units": units,
        "n_cycles": units * cycles,
    }


def unobserved_window_arm_comparisons(
    spec: MetricSpec,
    failure: MissingSwitchbackResponse,
    estimated: WindowArmComparisons,
    *,
    control: str,
    units: int,
    cycles: int,
    metadata: Mapping[str, Any],
    probabilities: dict[str, float],
    forecast_column: str | None,
) -> WindowArmComparisons:
    """Replace each window pair that includes an unobserved arm; the other pairs keep their estimates."""
    rows = tuple(
        UnavailableContrastStats(
            metric=spec.name,
            forecast_column=forecast_column,
            aggregation=_metric_aggregation(spec),
            failure_code=failure.code,
            failure_context=failure.pair_context(control=control, treatment=row.treatment_group),
            **_unobserved_pair_fields(
                _unavailable_pair_metadata(metadata, probabilities, row.treatment_group),
                treatment_group=row.treatment_group,
                units=units,
                cycles=cycles,
            ),
        )
        if control in failure.arms or row.treatment_group in failure.arms
        else row
        for row in estimated.comparisons
    )
    return estimated.model_copy(update={"comparisons": rows})


def _with_horizon_counts(
    diagnostics: SwitchbackAssignmentDiagnostic, horizon: EventHorizon | None
) -> SwitchbackAssignmentDiagnostic:
    """Count the events a calendar placed outside its horizon; absent without a calendar."""
    if horizon is None:
        return diagnostics
    return diagnostics.model_copy(
        update={"events_before_start": horizon.before_start, "events_after_end": horizon.after_end}
    )


def _per_arm_frame(assignment: SwitchbackAssignment) -> bool:
    """A frame whose law names each treatment arm, so each arm pair is judged on its own."""
    return assignment.per_arm_fixed_count or assignment.window_probabilities is not None


def from_switchback_panel(  # noqa: PLR0913, PLR0915
    frame: IntoDataFrame,
    *,
    unit: str,
    cycle: str,
    period: str | None = None,
    step: str | None = None,
    timestamp: str | None = None,
    group: str,
    metrics: MetricsArg,
    identification: Randomized,
    assignment: SwitchbackAssignment,
    experiment_id: str = "frame",
    plan: AnalysisPlan | None = None,
    schedule: SwitchbackObservationSchedule | None = None,
    pre_assignment_forecasts: IntoDataFrame | None = None,
    contrast_references: Mapping[str, UnitCycleReference] | None = None,
) -> FrameSwitchbackSource:
    """Build a validated eager switchback source from a complete schedule.

    ``unit`` names a roster member, such as a market or geo. Independent
    unit-cycle schedules average cycles within each unit; shared schedules
    average the roster within each independently randomized block. The paired
    laws draw an order for two periods. The fixed-count law draws a uniform
    subset of treated positions in each cycle.

    Each period retains ``observation_steps - carryover_order`` steps starting
    at ``washout_steps + carryover_order``. Burn-out steps at the end of each period are
    logged but never retained. Identification assumes no residual
    carryover after the discarded steps. Ratios use treated and control ratios
    of retained totals. For a CUPED mean, ``pre_assignment_forecasts`` supplies
    one forecast of that total per unit, cycle and period. Its ``forecast_at``
    timestamps must all strictly precede the earliest ``assigned_at``.
    ``period`` may be omitted only for a per-window coin-flip schedule, where each window is its
    own period. For that schedule, ``step`` may also be omitted when each window has one step,
    no washout and no burn-out. With a declared calendar, pass ``timestamp`` instead of
    ``step``: events are placed on the calendar's cycle, period and step. Events before the
    calendar start or after its horizon are counted in the diagnostics and excluded from the
    estimate.
    """
    from increment._frame_validation import (
        _validate_switchback_domains,
        _validate_switchback_metric_values,
        _validate_switchback_schedule,
        eager_frame,
        require_eager_frame,
    )
    from increment._metric_specs import _metrics_need_schema, coerce_metrics, synthesise_metric

    require_eager_frame(frame, constructor="from_switchback_panel")
    _validate_panel_declarations(identification, assignment)
    refuse_switchback_step_roles(
        period=period,
        step=step,
        timestamp=timestamp,
        calendar=assignment.calendar is not None,
        frame=True,
        scheme=assignment.sequence.scheme,
        washout_steps=assignment.window.washout_steps,
        observation_steps=assignment.window.observation_steps,
        carryover_order=assignment.window.carryover_order,
        burnout_steps=assignment.window.burnout_steps,
    )
    _refuse_calendar_without_log(assignment, schedule)
    window_omitted = (
        isinstance(assignment.sequence, BernoulliWindowOrder) and identification.allocation is None
    )
    if not window_omitted:
        control, arms = _frame_groups(identification, assignment)
    specs = coerce_metrics(
        metrics,
        schema=eager_frame(frame).schema if _metrics_need_schema(metrics) else None,
    )

    forecasts = _validate_metric_declarations(
        specs, plan, schedule, pre_assignment_forecasts, assignment
    )
    axes = _calendar_axes(frame) if assignment.calendar is not None else None
    frame, schedule, pre_assignment_forecasts, period, step = _stand_in_omitted_roles(
        frame,
        schedule=schedule,
        forecasts=pre_assignment_forecasts if forecasts else None,
        period=period,
        step=step if axes is None else axes[2],
        declared=(
            unit,
            cycle,
            group,
            period,
            step,
            timestamp,
            *(axes or ()),
            *(name for spec in specs for name in (spec.y_column, spec.denominator)),
        ),
    )

    # An omitted window allocation comes from the observed labels, so the groups check waits for the
    # frame read. The window-law reference refusal and the plan compile need no labels, so they run
    # first.
    synthesised = [synthesise_metric(spec) for spec in specs]
    observed = None
    if window_omitted:
        _refuse_window_law_references(contrast_references, assignment)
        procedures = compile_switchback_procedures(
            plan, synthesised, assignment, route="frame", forecasts=forecasts
        )
        observed = _read_switchback_observations(
            frame,
            schedule=schedule,
            assignment=assignment,
            specs=specs,
            unit=unit,
            cycle=cycle,
            period=period,
            step=step,
            group=group,
            timestamp=timestamp,
            axes=axes,
        )
        identification = _window_identification_from_observed(
            identification, assignment, assignment.sequence, observed[0], group
        )
        control, arms = _frame_groups(identification, assignment)
    treatment = arms[0] if len(arms) == 1 else None
    study = SwitchbackStudyEnvelope(
        identification=identification,
        assignment=assignment,
        observation_design=schedule.declaration() if schedule is not None else None,
    )
    references = _validated_unit_cycle_references(
        contrast_references, specs, assignment, control, treatment
    )
    if not window_omitted:
        procedures = compile_switchback_procedures(
            plan,
            synthesised,
            assignment,
            route="frame",
            forecasts=forecasts,
            contrast_references=references,
            treatment_arms=arms,
        )
    nwf, missing, horizon, reading = observed or _read_switchback_observations(
        frame,
        schedule=schedule,
        assignment=assignment,
        specs=specs,
        unit=unit,
        cycle=cycle,
        period=period,
        step=step,
        group=group,
        timestamp=timestamp,
        axes=axes,
    )
    if _per_arm_frame(assignment):
        nwf = _placeholder_unobserved(nwf, [spec for spec in reading if spec.name in missing])
    context = ContrastContext(
        study_id=experiment_id,
        study=study,
        metrics=tuple(synthesised),
        procedures=procedures,
        contrast_references=references,
    )

    window = assignment.window
    # Schedule reconciliation keeps only retained steps; the dense route keeps every step of a period.
    step_domain = (
        range(0, window.steps_per_period)
        if schedule is None
        else range(
            window.washout_steps + window.carryover_order,
            window.washout_steps + window.observation_steps,
        )
    )

    cycles, _, _ = _validate_switchback_domains(
        nwf,
        unit=unit,
        cycle=cycle,
        period=period,
        step=step,
        step_domain=step_domain,
        periods_per_cycle=assignment.periods_per_cycle,
        reject_missingness=_reject_missingness,
        reject_domain=_reject_domain,
    )
    for reference in references.values():
        if isinstance(reference, UnitCycleVarianceEnvelope) and reference.cycles_per_unit != len(
            cycles
        ):
            _unit_refuse("unit_cycle.reference_mismatch", reason="cycles_per_unit")
    # A per-arm frame keeps its unobserved metrics: pairs without the unobserved arm still estimate.
    available = [spec for spec in reading if spec.name not in missing or _per_arm_frame(assignment)]
    ordinary = [spec for spec in available if spec.type != "ratio" and spec.name not in forecasts]
    joint = [spec for spec in available if spec.type == "ratio" or spec.name in forecasts]
    _validate_switchback_metric_values(
        nwf,
        ordinary,
        reject_missingness=_reject_missingness,
        reject_numeric=_reject_numeric,
    )
    validate_metric_columns(
        nwf, joint, reject_numeric=_reject_numeric, reject_missingness=_reject_missingness
    )
    units = set(nwf[unit].unique().to_list())
    sequence = assignment.sequence
    is_shared = sequence.independence_unit == "shared_block"
    has_envelopes = all(
        isinstance(references.get(spec.name), UnitCycleVarianceEnvelope) for spec in ordinary
    )
    if (
        len(units) < 2
        and not is_shared
        and not has_envelopes
        and not isinstance(sequence, BernoulliWindowOrder)
    ):
        _reject_units(
            message=(
                f"switchback contrast requires at least two independent units; found {len(units)}"
            ),
            column=unit,
            unit_count=len(units),
            reason="insufficient_independent_units",
        )
    realized = _validate_switchback_schedule(
        nwf,
        keys=(unit, cycle, period, step),
        group=group,
        control=control,
        treatments=arms,
        cycles=cycles,
        step_domain=step_domain,
        periods_per_cycle=assignment.periods_per_cycle,
        treated_periods=(
            sequence.treated_periods
            if isinstance(sequence, FixedCountOrder)
            else None
            if isinstance(sequence, BernoulliWindowOrder)
            else 1
        ),
        reject_missingness=_reject_missingness,
        reject_schedule=_reject_schedule,
    )

    diagnostics = admit_switchback_assignment(realized, assignment, cycles, control, treatment)
    diagnostics = _with_horizon_counts(diagnostics, horizon)

    for name, reference in references.items():
        if isinstance(reference, UnitCycleVarianceEnvelope):
            procedure = procedures[name]
            unit_cycle_envelope_cutoff(
                reference, n=len(units), alpha=procedure.alpha, alternative=procedure.alternative
            )

    blocks = _retained_blocks(
        nwf,
        unit=unit,
        cycle=cycle,
        period=period,
        step=step,
        specs=available,
        cycles=cycles,
        washout_steps=window.washout_steps,
        observation_steps=window.observation_steps,
        carryover_order=window.carryover_order,
        periods_per_cycle=assignment.periods_per_cycle,
    )
    reduced = _reduce_blocks(
        blocks,
        [spec for spec in ordinary if spec.type == "conversion"],
    )
    summaries = (
        _summarize_retained_periods(
            blocks,
            reduced,
            specs=ordinary,
            schedule=realized,
            control=control,
            treatment=treatment,
            window=window,
        )
        if ordinary
        else None
    )
    profiles, treated = (
        _pilot_profiles(
            blocks,
            summaries,
            realized,
            ordinary,
            fixed_count=isinstance(sequence, FixedCountOrder),
        )
        if summaries is not None
        else ({}, None)
    )
    metadata = diagnostics.model_dump(
        exclude={
            "schedule_complete",
            "washout_rows",
            "burnout_steps",
            "burnout_rows",
            "observation_rows",
            "retained_rows",
            "integrity_failures",
            "events_before_start",
            "events_after_end",
            "per_arm_treatment_probability",
        }
    )
    metadata.update(control_group=control, treatment_group=treatment)
    window_law = isinstance(sequence, BernoulliWindowOrder)
    if ordinary and not window_law:
        assert summaries is not None
        scalar_stats, planning = reduce_switchback_period_summaries(
            ordinary,
            sequence,
            assignment,
            summaries,
            metadata,
        )
    else:
        scalar_stats: dict[str, ContrastStats] = {}
        planning: dict[str, _PlanningMoments | None] = {}

    stats: dict[str, ContrastEvidenceStats] = dict(scalar_stats)
    if isinstance(sequence, BernoulliWindowOrder):
        ratio_columns = dict.fromkeys(
            col
            for spec in joint
            if spec.type == "ratio"
            for col in (spec.y_column, spec.denominator)
            if col is not None
        )
        base = (
            summaries
            if summaries is not None
            else _summarize_retained_periods(
                blocks,
                reduced,
                specs=(),
                schedule=realized,
                control=control,
                treatment=treatment,
                window=window,
            )
        )
        # Metric names and ratio operand columns are separate namespaces: a ratio numerator or
        # forecast column named like a metric must not overwrite that metric's values.
        window_values = {
            **base.values,
            **{
                spec.name: _exact_period_totals(blocks.raw_columns[spec.y_column], blocks.rows)
                for spec in joint
                if spec.type != "ratio"
            },
        }
        column_totals = {
            col: _exact_period_totals(blocks.raw_columns[col], blocks.rows) for col in ratio_columns
        }
        window_summaries = replace(
            base,
            values=window_values,
            column_totals=column_totals,
            forecasts=forecast_data(
                pre_assignment_forecasts,
                forecasts,
                keys=(unit, cycle, period),
                units=blocks.units,
                cycles=cycles,
                periods=assignment.periods_per_cycle,
                reject=_reject_metric,
            ),
        )
        stats.update(
            reduce_switchback_period_summaries(
                available,
                sequence,
                assignment,
                window_summaries,
                metadata,
                forecast_columns=forecasts,
            )[0]
        )
    if joint or missing:
        if (joint or forecasts) and not window_law:
            joint_columns = dict.fromkeys(
                col
                for spec in joint
                for col in (spec.y_column, spec.denominator)
                if col is not None
            )
            if treatment is None:
                base = (
                    summaries
                    if summaries is not None
                    else _summarize_retained_periods(
                        blocks,
                        reduced,
                        specs=(),
                        schedule=realized,
                        control=control,
                        treatment=None,
                        window=window,
                    )
                )
                stats.update(
                    _all_arm_joint_stats(
                        joint,
                        joint_columns,
                        base,
                        blocks,
                        sequence,
                        assignment,
                        (unit, cycle, period),
                        metadata,
                        forecasts,
                        pre_assignment_forecasts,
                        cycles,
                    )
                )
            else:
                stats.update(
                    reduce_joint_metrics(
                        joint,
                        sequence=sequence,
                        totals={
                            col: _exact_period_totals(blocks.raw_columns[col], blocks.rows)
                            for col in joint_columns
                        },
                        treated=_aligned_treated(realized.treated, realized.units, blocks.units),
                        forecast_columns=forecasts,
                        forecasts=forecast_data(
                            pre_assignment_forecasts,
                            forecasts,
                            keys=(unit, cycle, period),
                            units=blocks.units,
                            cycles=cycles,
                            periods=assignment.periods_per_cycle,
                            reject=_reject_metric,
                        ),
                        metadata=metadata,
                    )
                )
    _record_unavailable_metrics(
        stats,
        specs,
        missing,
        forecasts,
        assignment,
        metadata,
        control=control,
        units=len(units),
        cycles=len(cycles),
    )
    inputs: dict[str, object] = {}
    outcome_aliases = tuple(
        sorted(
            (spec.name, spec.y_column)
            for spec in specs
            if spec.type != "ratio" and spec.y_column != spec.name
        )
    )
    if outcome_aliases:
        inputs["outcome_columns"] = outcome_aliases
    if forecasts:
        inputs["forecast_columns"] = tuple(sorted(forecasts.items()))
    ratio_columns = {
        spec.name: (spec.numerator, spec.denominator) for spec in specs if spec.type == "ratio"
    }
    if ratio_columns:
        inputs["ratio_columns"] = tuple(sorted(ratio_columns.items()))
    if schedule is not None:
        from hashlib import sha256

        # The declared roster, horizon, arm identities and period count bind the axes;
        # hash the actual assignments in that order, independently of either frame's ordering.
        digest = sha256()
        for index in _unit_order(realized.units, _reject_units):
            for arm in sorted(realized.treated_by_arm):
                digest.update(np.ascontiguousarray(realized.treated_by_arm[arm][index]))
        inputs["logged_assignment_digest"] = digest.hexdigest()
    assignment_evidence, order_cycles = _reduce_switchback_assignment_schedule(
        experiment=context.study_id,
        schedule=realized,
        cycles=cycles,
        assignment=assignment,
        control_arm=control,
        treatment_arm=treatment,
    )
    return FrameSwitchbackSource(
        context=context,
        diagnostics=diagnostics,
        stats=stats,
        metric_inputs=inputs,
        missing=missing,
        planning=planning,
        profiles=profiles,
        treated=treated,
        roster=sorted(str(value) for value in units),
        assignment_evidence=assignment_evidence,
        order_cycles=order_cycles,
    )


__all__ = [
    "FrameSwitchbackSource",
    "SwitchbackAssignmentDiagnostic",
    "from_switchback_panel",
]
