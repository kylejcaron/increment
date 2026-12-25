"""Additive switchback contrast evidence and centered reduction."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

from increment._switchback_refusals import SWITCHBACK_CONTRAST_REFERENCE
from increment._unit_cycle import (
    _centered_t_tail,
    _fixed_count_t_test,
    _float_outward,
    unit_cycle_admission_outcome,
    unit_cycle_envelope_cutoff,
    unit_cycle_report,
    window_admission_rule,
)
from increment._unit_cycle import (
    _refuse as _unit_refuse,
)
from increment.compatibility import Unsupported, refuse_unsupported
from increment.declarations import freeze, thaw
from increment.errors import (
    CodedModel,
    InvalidRequestError,
    raiser,
    refusals,
    refuse,
)
from increment.estimation._tails import student_t_isf, tail_isf
from increment.estimation.arm_contract import (
    CONTRAST_EVIDENCE_CONTRACT,
    ContrastCompatibilityRequest,
)
from increment.estimation.contrast_results import (
    PERCENT_LIFT_UNAVAILABLE,
    ContrastAggregation,
    ContrastResult,
    IndependenceGrain,
    PercentLiftConstruction,
    RandomizationLaw,
    _contrast_identity,
    _FixedCountMetadata,
    _valid_missing_forecast,
    _valid_missing_response,
    _validate_assignment_metadata,
    _validate_order_counts,
    _validate_replication_counts,
    _validate_retained_window,
)
from increment.estimation.decision_types import (
    ContrastDecisionProcedure,
    ContrastHypothesisKey,
    DecisionComputation,
    DecisionFailure,
    FixedInference,
    NoFamily,
    PValueEvidence,
)
from increment.estimation.results import (
    Estimate,
    RejectionSide,
    _contrast_residual_p_value,
    _fraction_endpoint,
    _joint_reference_from_exact,
    contrast_evidence_available,
    contrast_rejection_side,
    contrast_stat_sig,
    relative_confidence_set,
)
from increment.estimation.switchback_metrics import (
    SwitchbackMetricFit,
    switchback_cuped,
    switchback_ratio,
)
from increment.estimation.switchback_windows import (
    SeriesMoments,
    window_control_moments,
    window_difference,
    window_forecast_adjusted,
    window_ratio,
)
from increment.semantics.unit_cycle import UnitCycleVarianceEnvelope

_REFUSALS = refusals(
    InvalidRequestError,
    {
        "estimation.contrast.contrast_partition.contain_least_one": "contrast partition must contain at least one unit",
        "estimation.contrast.contrast_partition.unit_deltas_finite": "contrast partition unit deltas must be finite",
        "estimation.contrast.contrast_partition.cycles_mapping": "contrast partition cycles must be a mapping",
        "estimation.contrast.contrast_partition.cycles_positive_integers": "contrast partition cycles must be positive integers",
        "estimation.contrast.contrast_partition.unit_deltas_cycles": "unit_deltas, cycles_by_unit and ct_counts_by_unit must have identical keys",
        "estimation.contrast.contrast_partition.ct_counts": "CT counts must be a mapping of nonnegative integers bounded by order draws",
        "estimation.contrast.contrast_stats.control_group_treatment": "control_group and treatment_group must be distinct",
        "estimation.contrast.contrast_partition_centered": "contrast partition centered moments must be finite",
        "estimation.contrast.contrast_reduction_least": "contrast reduction requires at least one partition",
        "estimation.contrast.contrast_partition_does": "contrast partition {mismatch} does not match",
        "estimation.contrast.contrast_partitions_disjoint": "contrast partitions must be disjoint; unit overlap detected",
        "estimation.contrast.contrast_reduction_delta_mean_finite": "contrast reduction centered moments must be finite",
        "estimation.contrast.stats_contraststats": "stats must be ContrastStats, got {stats}",
        "estimation.contrast.procedure_contrastdecisionprocedure": "procedure must be ContrastDecisionProcedure, got {procedure}",
        "estimation.contrast.contrast_stats_metric": "contrast stats metric {stats!r} does not match procedure metric {procedure!r}",
        "estimation.contrast.contrast_stats_reference": "contrast stats reference, residual, and M2 must be finite",
        "estimation.contrast.contrast_stats_m2": "contrast stats M2 must be nonnegative",
        "estimation.contrast.switchback_unit_inference": "switchback unit-t inference requires at least two units",
        "estimation.contrast.switchback_block_inference": "switchback block-t inference requires at least two independent blocks",
        "estimation.contrast.shared_roster_size_mismatch": "shared-block partitions must share one fixed roster size across every block; found {roster_sizes!r}",
        "estimation.contrast.contrast_stats_n": "contrast stats n_cycles must be positive",
        "estimation.contrast.contrast_stats_reconstructed": "contrast stats reconstructed mean must be finite",
        "estimation.contrast.contrast_stats_standard": "contrast stats standard error must be finite",
        "estimation.contrast.procedure_alpha": "procedure alpha must be in (0, 1), got {procedure}",
        "estimation.contrast.one_sided_alpha": "one-sided alpha={procedure} doubles to alpha_eff={alpha_eff} >= 1: no displayable two-sided interval exists at that level",
        "estimation.contrast.contrast_interval_half": "contrast interval half-width must be finite",
        "estimation.contrast.metric_components": "The retained components for {metric!r} must match the declared metric and independent replicate count.",
    },
)
_raise = raiser(_REFUSALS)


def contrast_runtime_support(request: ContrastCompatibilityRequest):
    """Evaluate contrast compatibility before evidence reduction."""
    return CONTRAST_EVIDENCE_CONTRACT.runtime_support(request)


def _exact_sum(ratios: Iterable[tuple[int, int]]) -> Fraction:
    """Sum integer ratios exactly, reducing once at the end.

    Denominators accumulate through their least common multiple, so the result
    is the same rational as adding one Fraction per term.
    """
    numerator, denominator = 0, 1
    for term, scale in ratios:
        if denominator % scale == 0:
            numerator += term * (denominator // scale)
        elif scale % denominator == 0:
            numerator = numerator * (scale // denominator) + term
            denominator = scale
        else:
            common = math.gcd(denominator, scale)
            numerator = numerator * (scale // common) + term * (denominator // common)
            denominator *= scale // common
    return Fraction(numerator, denominator)


def _canonical_exact_ratio(value: object) -> tuple[int, int]:
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        _unit_refuse("unit_cycle.sufficient_state", reason="incomplete_unit_metadata")
    numerator, denominator = value
    if (
        isinstance(numerator, bool)
        or not isinstance(numerator, int)
        or isinstance(denominator, bool)
        or not isinstance(denominator, int)
        or denominator <= 0
    ):
        _unit_refuse("unit_cycle.sufficient_state", reason="incomplete_unit_metadata")
    common = math.gcd(numerator, denominator)
    return numerator // common, denominator // common


class ContrastPartition(CodedModel, BaseModel):
    """Float moments plus optional exact raw-row HT unit averages.

    Exact ratios use reduced integer pairs; mappings serialize in key order.
    Exact unit deltas and slopes require each other and realized order counts.
    Order counts also describe shared blocks without unit-only metadata.
    """

    model_config = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always", validate_default=True
    )

    metric: str = Field(min_length=1)
    aggregation: Literal["sum", "any"]
    probability_ct: float = Field(gt=0.0, lt=1.0)
    randomization_law: Literal["independent_bernoulli_order", "shared_schedule"]
    independence_grain: IndependenceGrain
    washout_steps: int = Field(default=0, ge=0, strict=True)
    carryover_order: int = Field(ge=0, strict=True)
    observation_steps: int = Field(ge=1, strict=True)
    retained_steps: int = Field(ge=1, strict=True)
    control_group: str = Field(min_length=1)
    treatment_group: str = Field(min_length=1)
    unit_deltas: Mapping[str, float]
    # Reduced (numerator, positive denominator) pairs from raw-row HT averages.
    exact_unit_deltas: Mapping[str, tuple[int, int]] = Field(default_factory=dict)
    cycles_by_unit: Mapping[str, int]
    unit_slopes: Mapping[str, float] = Field(default_factory=dict)
    ct_counts_by_unit: Mapping[str, int] = Field(default_factory=dict)
    # Per-replicate control-arm level, keyed like unit_deltas; empty when absent.
    unit_control_levels: Mapping[str, float] = Field(
        default_factory=dict, exclude_if=lambda v: not v
    )

    @field_validator("unit_slopes")
    @classmethod
    def _slopes(cls, value: Mapping[str, float]) -> Mapping[str, float]:
        if any(not math.isfinite(v) or v <= 0 for v in value.values()):
            _unit_refuse("unit_cycle.sufficient_state", reason="invalid_unit_slopes")
        return MappingProxyType(dict(value))

    @field_validator("unit_control_levels")
    @classmethod
    def _finite_control_levels(cls, value: Mapping[str, float]) -> Mapping[str, float]:
        if any(not math.isfinite(level) for level in value.values()):
            _unit_refuse("unit_cycle.sufficient_state", reason="invalid_unit_control_levels")
        return MappingProxyType(dict(value))

    @field_validator("exact_unit_deltas", mode="before")
    @classmethod
    def _exact_deltas(cls, value: object) -> dict[str, tuple[int, int]]:
        if not isinstance(value, Mapping):
            _unit_refuse("unit_cycle.sufficient_state", reason="unit_metadata_keys_or_counts")
        result = {}
        for key, ratio in value.items():
            if not isinstance(key, str):
                _unit_refuse("unit_cycle.sufficient_state", reason="unit_metadata_keys_or_counts")
            result[key] = _canonical_exact_ratio(ratio)
        return result

    @field_validator("exact_unit_deltas")
    @classmethod
    def _freeze_exact_deltas(
        cls, value: Mapping[str, tuple[int, int]]
    ) -> Mapping[str, tuple[int, int]]:
        return MappingProxyType(dict(value))

    @field_serializer(
        "unit_deltas",
        "exact_unit_deltas",
        "cycles_by_unit",
        "unit_slopes",
        "ct_counts_by_unit",
        "unit_control_levels",
    )
    def _serialize_mappings(self, value: Mapping[str, object]) -> dict[str, object]:
        return dict(sorted(value.items()))

    @field_validator("unit_deltas")
    @classmethod
    def _finite_deltas(cls, value: Mapping[str, float]) -> Mapping[str, float]:
        copied = dict(value)
        if not copied:
            _raise("estimation.contrast.contrast_partition.contain_least_one")
        if any(not math.isfinite(delta) for delta in copied.values()):
            _raise("estimation.contrast.contrast_partition.unit_deltas_finite")
        return MappingProxyType(copied)

    @field_validator("cycles_by_unit", mode="before")
    @classmethod
    def _positive_cycles(cls, value: object) -> Mapping[str, int]:
        if not isinstance(value, Mapping):
            _raise("estimation.contrast.contrast_partition.cycles_mapping")
        copied = dict(value)
        if not copied:
            _raise("estimation.contrast.contrast_partition.contain_least_one")
        if any(
            isinstance(cycles, bool) or not isinstance(cycles, int) or cycles < 1
            for cycles in copied.values()
        ):
            _raise("estimation.contrast.contrast_partition.cycles_positive_integers")
        return copied

    @field_validator("ct_counts_by_unit", mode="before")
    @classmethod
    def _nonnegative_ct_counts(cls, value: object) -> Mapping[str, int]:
        if not isinstance(value, Mapping):
            _raise("estimation.contrast.contrast_partition.ct_counts")
        copied = dict(value)
        if any(
            isinstance(count, bool) or not isinstance(count, int) or count < 0
            for count in copied.values()
        ):
            _raise("estimation.contrast.contrast_partition.ct_counts")
        return copied

    @field_validator("cycles_by_unit", "ct_counts_by_unit")
    @classmethod
    def _freeze_cycles(cls, value: Mapping[str, int]) -> Mapping[str, int]:
        return MappingProxyType(dict(value))

    @model_validator(mode="after")
    def _matching_units(self) -> ContrastPartition:
        _validate_retained_window(self.observation_steps, self.retained_steps, self.carryover_order)
        _validate_assignment_metadata(self.randomization_law, self.independence_grain)
        if self.unit_deltas.keys() != self.cycles_by_unit.keys():
            _raise("estimation.contrast.contrast_partition.unit_deltas_cycles")
        shared = self.randomization_law == "shared_schedule"
        if (shared or self.ct_counts_by_unit) and (
            self.unit_deltas.keys() != self.ct_counts_by_unit.keys()
        ):
            _raise("estimation.contrast.contrast_partition.unit_deltas_cycles")
        if any(
            count > (1 if shared else self.cycles_by_unit[unit])
            for unit, count in self.ct_counts_by_unit.items()
        ):
            _raise("estimation.contrast.contrast_partition.ct_counts")
        if self.unit_slopes or self.exact_unit_deltas:
            if shared:
                _unit_refuse("unit_cycle.sufficient_state", reason="unit_metadata_on_shared_blocks")
            if not (
                self.unit_deltas.keys()
                == self.unit_slopes.keys()
                == self.exact_unit_deltas.keys()
                == self.ct_counts_by_unit.keys()
            ):
                _unit_refuse("unit_cycle.sufficient_state", reason="unit_metadata_keys_or_counts")
        if self.unit_control_levels and self.unit_control_levels.keys() != self.unit_deltas.keys():
            _unit_refuse("unit_cycle.sufficient_state", reason="unit_control_levels_keys")
        if self.control_group == self.treatment_group:
            _raise("estimation.contrast.contrast_stats.control_group_treatment")
        return self


class ContrastStats(_FixedCountMetadata):
    """Centered moments over the declared independent replicate grain.

    ``exact_delta_total`` is the sum of independent replicate contrasts before
    rounding. It is available for fixed-count panels and is required for a
    unit-cycle envelope. The pair serializes as a JSON array.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")
    metric: str = Field(min_length=1)
    multi_arm_comparison: bool = Field(default=False, strict=True, exclude_if=lambda x: x is False)
    aggregation: Literal["sum", "any"]
    probability_ct: float | None = Field(gt=0.0, lt=1.0)
    randomization_law: RandomizationLaw
    independence_grain: IndependenceGrain
    washout_steps: int = Field(default=0, ge=0, strict=True)
    carryover_order: int = Field(ge=0, strict=True)
    observation_steps: int = Field(ge=1, strict=True)
    retained_steps: int = Field(ge=1, strict=True)
    identifying_assumption: Literal["no_residual_carryover_after_discarded_steps"] = (
        "no_residual_carryover_after_discarded_steps"
    )
    control_group: str = Field(min_length=1)
    treatment_group: str = Field(min_length=1)
    n_units: int = Field(ge=1, strict=True)
    n_cycles: int = Field(ge=1, strict=True)
    n_blocks: int | None = Field(default=None, ge=1, strict=True)
    reference_delta: float = Field(allow_inf_nan=False)
    mean_residual: float = Field(allow_inf_nan=False)
    m2_delta: float = Field(ge=0.0, allow_inf_nan=False)
    mean_slope: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    ct_cycles: int | None = Field(default=None, ge=0, strict=True)
    tc_cycles: int | None = Field(default=None, ge=0, strict=True)
    minimum_cycles_per_unit: int | None = Field(default=None, ge=1, strict=True)
    maximum_cycles_per_unit: int | None = Field(default=None, ge=1, strict=True)
    # Divide by the number of independent units or shared blocks to recover the mean.
    exact_delta_total: tuple[int, int] | None = None
    # Control-arm moments: the level is reference_control + mean_control_residual.
    # Either all four are recorded or none is.
    reference_control: float | None = Field(
        default=None, allow_inf_nan=False, exclude_if=lambda v: v is None
    )
    mean_control_residual: float | None = Field(
        default=None, allow_inf_nan=False, exclude_if=lambda v: v is None
    )
    m2_control: float | None = Field(
        default=None, ge=0.0, allow_inf_nan=False, exclude_if=lambda v: v is None
    )
    c2_delta_control: float | None = Field(
        default=None, allow_inf_nan=False, exclude_if=lambda v: v is None
    )

    @field_validator("exact_delta_total", mode="before")
    @classmethod
    def _exact_total(cls, value: object) -> tuple[int, int] | None:
        return None if value is None else _canonical_exact_ratio(value)

    @model_validator(mode="after")
    def _control_moments_all_or_none(self) -> ContrastStats:
        controls = (
            self.reference_control,
            self.mean_control_residual,
            self.m2_control,
            self.c2_delta_control,
        )
        if any(v is not None for v in controls) and any(v is None for v in controls):
            _unit_refuse("unit_cycle.sufficient_state", reason="incomplete_control_moments")
        return self

    @model_validator(mode="after")
    def _distinct_groups(self) -> ContrastStats:
        if self.randomization_law == "bernoulli_window":
            _raise("estimation.contrast.metric_components", metric=self.metric)
        _validate_retained_window(self.observation_steps, self.retained_steps, self.carryover_order)
        _validate_assignment_metadata(self.randomization_law, self.independence_grain)
        self._validate_exposure(
            self.randomization_law,
            self.probability_ct,
            multi_arm_comparison=self.multi_arm_comparison,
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
        if self.control_group == self.treatment_group:
            _raise("estimation.contrast.contrast_stats.control_group_treatment")
        if self.randomization_law == "fixed_count":
            if self.mean_slope != 1 or any(
                value is not None
                for value in (
                    self.minimum_cycles_per_unit,
                    self.maximum_cycles_per_unit,
                )
            ):
                _unit_refuse("unit_cycle.sufficient_state", reason="invalid_fixed_count_metadata")
            return self
        metadata = (
            self.mean_slope,
            self.minimum_cycles_per_unit,
            self.maximum_cycles_per_unit,
        )
        if any(v is not None for v in (*metadata, self.exact_delta_total)):
            if (
                self.randomization_law != "independent_bernoulli_order"
                or any(v is None for v in metadata)
                or self.ct_cycles is None
                or self.tc_cycles is None
            ):
                _unit_refuse("unit_cycle.sufficient_state", reason="incomplete_unit_metadata")
            assert self.ct_cycles is not None and self.tc_cycles is not None
            assert self.minimum_cycles_per_unit is not None
            assert self.maximum_cycles_per_unit is not None
            if (
                self.ct_cycles + self.tc_cycles != self.n_cycles
                or self.minimum_cycles_per_unit > self.maximum_cycles_per_unit
                or not self.n_units * self.minimum_cycles_per_unit
                <= self.n_cycles
                <= self.n_units * self.maximum_cycles_per_unit
            ):
                _unit_refuse("unit_cycle.sufficient_state", reason="inconsistent_unit_counts")
        return self


class _MetricDesign(_FixedCountMetadata):
    """Design metadata available independently of a metric's measurements."""

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")
    metric: str = Field(min_length=1)
    multi_arm_comparison: bool = Field(default=False, strict=True, exclude_if=lambda x: x is False)
    aggregation: ContrastAggregation
    forecast_column: str | None = Field(default=None, min_length=1, exclude_if=lambda v: v is None)
    probability_ct: float | None = Field(gt=0, lt=1)
    randomization_law: RandomizationLaw
    independence_grain: IndependenceGrain
    washout_steps: int = Field(default=0, ge=0, strict=True)
    carryover_order: int = Field(ge=0, strict=True)
    observation_steps: int = Field(ge=1, strict=True)
    retained_steps: int = Field(ge=1, strict=True)
    identifying_assumption: Literal["no_residual_carryover_after_discarded_steps"] = (
        "no_residual_carryover_after_discarded_steps"
    )
    control_group: str = Field(min_length=1)
    treatment_group: str = Field(min_length=1)
    n_units: int = Field(ge=1, strict=True)
    n_cycles: int = Field(ge=1, strict=True)
    n_blocks: int | None = Field(default=None, ge=1, strict=True)
    ct_cycles: int | None = Field(default=None, ge=0, strict=True)
    tc_cycles: int | None = Field(default=None, ge=0, strict=True)
    mean_slope: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    minimum_cycles_per_unit: int | None = Field(default=None, ge=1, strict=True)
    maximum_cycles_per_unit: int | None = Field(default=None, ge=1, strict=True)

    @model_validator(mode="after")
    def _valid_schedule(self):
        _validate_retained_window(self.observation_steps, self.retained_steps, self.carryover_order)
        _validate_assignment_metadata(self.randomization_law, self.independence_grain)
        self._validate_exposure(
            self.randomization_law,
            self.probability_ct,
            multi_arm_comparison=self.multi_arm_comparison,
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
        if self.control_group == self.treatment_group:
            _raise("estimation.contrast.contrast_stats.control_group_treatment")
        if self.forecast_column is not None and self.aggregation != "sum":
            _raise("estimation.contrast.metric_components", metric=self.metric)
        return self


class SwitchbackMetricStats(_MetricDesign):
    """Exact joint arm totals or signed outcome and forecast contrasts, one per replicate."""

    ratio_components: tuple[tuple[Fraction, Fraction, Fraction, Fraction], ...] = ()
    cuped_outcomes: tuple[Fraction, ...] = ()
    cuped_predictors: tuple[Fraction, ...] = ()

    @model_validator(mode="after")
    def _component_counts(self):
        n = self.n_blocks if self.independence_grain == "shared_block" else self.n_units
        if self.aggregation == "ratio":
            valid = len(self.ratio_components) == n and not (
                self.cuped_outcomes or self.cuped_predictors
            )
        else:
            valid = (
                self.forecast_column is not None
                and not self.ratio_components
                and len(self.cuped_outcomes) == len(self.cuped_predictors) == n
            )
        valid = valid and self.randomization_law != "bernoulli_window"
        if not valid:
            _raise("estimation.contrast.metric_components", metric=self.metric)
        return self


class WindowContrastStats(_MetricDesign):
    """Per-window series of one metric: one series per unit, or one shared schedule."""

    series: tuple[SeriesMoments, ...]
    window_rows: tuple[tuple[tuple[bool, Fraction, Fraction], ...], ...] = ()

    @model_validator(mode="after")
    def _admitted_series(self):
        if self.randomization_law != "bernoulli_window":
            _raise("estimation.contrast.metric_components", metric=self.metric)
        shared = self.independence_grain == "shared_block"
        n = 1 if shared else self.n_units
        windows = sum(s.treated.n + s.control.n for s in self.series)
        replicates = self.n_blocks if shared else self.n_cycles
        denominators = [
            s.treated.den is not None and s.control.den is not None for s in self.series
        ]
        valid = (
            len(self.series) == n
            and replicates == windows
            and (all(denominators) if self.aggregation == "ratio" else not any(denominators))
        )
        probability = self.treatment_probability
        assert probability is not None  # the exposure validator requires it for this law
        admitted = all(
            s.treated.n + s.control.n >= 1
            and window_admission_rule(s.treated.n + s.control.n, probability).admits(s.treated.n)
            for s in self.series
        )
        if self.forecast_column is None:
            rows_valid = not self.window_rows
        else:
            rows_valid = (
                self.aggregation == "sum"
                and len(self.window_rows) == len(self.series)
                and all(
                    len(rows) == s.treated.n + s.control.n
                    for rows, s in zip(self.window_rows, self.series, strict=True)
                )
            )
        if not (valid and admitted and rows_valid):
            _raise("estimation.contrast.metric_components", metric=self.metric)
        return self


class UnavailableContrastStats(_MetricDesign):
    """Complete assignment evidence with missing measurements for this metric only.

    ``n_units`` and ``n_cycles`` are zero when no unit supports the comparison.
    """

    n_units: int = Field(ge=0, strict=True)
    n_cycles: int = Field(ge=0, strict=True)
    failure_code: Literal[
        "source.frame.switchback.response_unobserved",
        "source.frame.switchback.metric",
        "source.frame.switchback.schedule",
    ]
    failure_context: Mapping[str, object]

    @model_validator(mode="after")
    def _missing_measurements(self):
        if self.failure_code == "source.frame.switchback.response_unobserved":
            valid = _valid_missing_response(
                self.failure_context,
                self.metric,
                self.control_group,
                self.treatment_group,
            )
        elif self.failure_code == "source.frame.switchback.metric":
            valid = _valid_missing_forecast(self.failure_context, self.metric, self.forecast_column)
        else:
            valid = (
                self.multi_arm_comparison
                and self.failure_context.get("metric") == self.metric
                and self.failure_context.get("treatment_group") == self.treatment_group
                and self.failure_context.get("reason")
                in ("missing_position_support", "insufficient_windows_per_arm")
            )
        if not valid:
            _raise("estimation.contrast.metric_components", metric=self.metric)
        object.__setattr__(self, "failure_context", freeze(self.failure_context))
        return self

    @field_serializer("failure_context")
    def _dump_context(self, value):
        return thaw(value)


class SwitchbackArmComparisons(CodedModel, BaseModel):
    """Per-arm fixed-count contrasts for one multi-arm switchback metric."""

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")
    metric: str = Field(min_length=1)
    control_group: str = Field(min_length=1)
    periods_per_cycle: int = Field(ge=3, strict=True)
    treated_periods: Mapping[str, int]
    independence_grain: IndependenceGrain
    draws: int = Field(ge=1, strict=True)
    comparisons: tuple[ContrastStats | SwitchbackMetricStats | UnavailableContrastStats, ...]

    @field_validator("treated_periods")
    @classmethod
    def _freeze_treated_periods(cls, value):
        return freeze(value)

    @model_validator(mode="after")
    def _valid_comparisons(self):
        arms = tuple(sorted(self.treated_periods))
        rows = tuple(row.treatment_group for row in self.comparisons)
        control_count = self.periods_per_cycle - sum(self.treated_periods.values())
        if (
            not arms
            or any(type(count) is not int or count <= 0 for count in self.treated_periods.values())
            or control_count <= 0
            or rows != arms
            or any(
                isinstance(row, UnavailableContrastStats)
                and row.failure_code == "source.frame.switchback.response_unobserved"
                and row.failure_context.get("arm") not in (self.control_group, *arms)
                for row in self.comparisons
            )
            or any(
                row.metric != self.metric
                or row.control_group != self.control_group
                or row.periods_per_cycle
                != control_count + self.treated_periods[row.treatment_group]
                or row.treated_periods != self.treated_periods[row.treatment_group]
                or row.independence_grain != self.independence_grain
                for row in self.comparisons
            )
        ):
            _raise("estimation.contrast.metric_components", metric=self.metric)
        return self

    @field_serializer("treated_periods")
    def _dump_treated_periods(self, value):
        return thaw(value)


class WindowArmComparisons(CodedModel, BaseModel):
    """Per-window contrasts of one window-law metric: each treatment arm against control."""

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")
    metric: str = Field(min_length=1)
    control_group: str = Field(min_length=1)
    independence_grain: IndependenceGrain
    treatment_probabilities: Mapping[str, float]
    comparisons: tuple[WindowContrastStats | UnavailableContrastStats, ...]
    # The pilot's window count: every unit carries all ``windows`` windows of the schedule.
    windows: int = Field(ge=1, strict=True)

    @field_validator("treatment_probabilities")
    @classmethod
    def _freeze_probabilities(cls, value):
        return freeze(value)

    @model_validator(mode="after")
    def _valid_comparisons(self):
        arms = tuple(sorted(self.treatment_probabilities))
        rows = tuple(row.treatment_group for row in self.comparisons)
        if (
            not arms
            or rows != arms
            or any(
                row.metric != self.metric
                or row.control_group != self.control_group
                or row.independence_grain != self.independence_grain
                for row in self.comparisons
            )
        ):
            _raise("estimation.contrast.metric_components", metric=self.metric)
        return self

    @field_serializer("treatment_probabilities")
    def _dump_treatment_probabilities(self, value):
        return thaw(value)


type SingleContrastEvidenceStats = (
    ContrastStats | SwitchbackMetricStats | WindowContrastStats | UnavailableContrastStats
)
type ContrastEvidenceStats = (
    SingleContrastEvidenceStats | SwitchbackArmComparisons | WindowArmComparisons
)


def _unit_centered_moments(values: Any) -> tuple[Any, Any, Any]:
    """Centered unit moments along the final axis, including experiment batches.

    Extended accumulation limits rounding in ordinary batches. Scalar runtime
    inputs retain fsum, including cancellation beyond extended precision.
    """
    array = np.asarray(values, dtype=float)
    reference = array[..., 0]
    with np.errstate(over="ignore", invalid="ignore"):
        residuals = array - reference[..., None]
    if array.ndim == 1:
        mean = math.fsum(residuals) / len(array)
        m2 = math.fsum((float(value) - mean) ** 2 for value in residuals)
        return float(reference), mean, m2
    mean = np.sum(residuals, axis=-1, dtype=np.longdouble).astype(float) / array.shape[-1]
    squares = (residuals - mean[..., None]) ** 2
    m2 = np.sum(squares, axis=-1, dtype=np.longdouble).astype(float)
    return reference, mean, m2


def _unit_centered_comoment(
    deltas: Sequence[float], controls: Sequence[float]
) -> tuple[float, float, float, float]:
    """Control reference, mean control residual, S_CC and S_DC for ordered replicates.

    The first replicate is the shift for both series, and every sum is fsum.
    """
    delta_residuals = [delta - deltas[0] for delta in deltas]
    control_residuals = [control - controls[0] for control in controls]
    n_units = len(deltas)
    delta_mean = math.fsum(delta_residuals) / n_units
    control_mean = math.fsum(control_residuals) / n_units
    control_m2 = math.fsum((residual - control_mean) ** 2 for residual in control_residuals)
    c2 = math.fsum(
        (delta - delta_mean) * (control - control_mean)
        for delta, control in zip(delta_residuals, control_residuals, strict=True)
    )
    return controls[0], control_mean, control_m2, c2


def _control_moments(
    part: ContrastPartition, units: Sequence[str]
) -> tuple[float, float, float, float] | None:
    """Control moments of a partition, or None when they are not representable.

    Control levels are optional evidence: an unrepresentable level leaves the
    control moments unrecorded rather than refusing the additive partition.
    """
    if not part.unit_control_levels:
        return None
    try:
        control = _unit_centered_comoment(
            [part.unit_deltas[unit] for unit in units],
            [part.unit_control_levels[unit] for unit in units],
        )
    except (OverflowError, ValueError):
        return None
    return control if all(math.isfinite(value) for value in control) else None


def _merged_control_moments(
    control_a: Sequence[float],
    control_b: Sequence[float],
    weight_b: float,
    cross_scale: float,
    scaled_delta: float,
) -> tuple[float, float, float, float] | None:
    """Chan-merge two control moment sets, or None when the merge is not representable."""
    ref_ca, mean_ca, m2_ca, c2_a = control_a
    ref_cb, mean_cb, m2_cb, c2_b = control_b
    try:
        delta_control = math.fsum((ref_cb, -ref_ca, mean_cb, -mean_ca))
        scaled_control = delta_control * cross_scale
        merged = (
            ref_ca,
            math.fsum((mean_ca, delta_control * weight_b)),
            math.fsum((m2_ca, m2_cb, scaled_control * scaled_control)),
            math.fsum((c2_a, c2_b, scaled_delta * scaled_control)),
        )
    except (OverflowError, ValueError):
        return None
    return merged if all(math.isfinite(value) for value in merged) else None


def _partition_moments(
    part: ContrastPartition,
) -> tuple[int, int, float, float, float, tuple[float, float, float, float] | None]:
    units = sorted(part.unit_deltas)
    n_units = len(units)
    try:
        if part.randomization_law == "independent_bernoulli_order":
            reference, mean_residual, m2_delta = _unit_centered_moments(
                [part.unit_deltas[unit] for unit in units]
            )
        else:
            reference = part.unit_deltas[units[0]]
            residuals = [part.unit_deltas[unit] - reference for unit in units]
            mean_residual = math.fsum(residuals) / n_units
            m2_delta = math.fsum((residual - mean_residual) ** 2 for residual in residuals)
    except (OverflowError, ValueError):
        _raise("estimation.contrast.contrast_partition_centered")
    moments = (reference, mean_residual, m2_delta)
    if not all(math.isfinite(value) for value in moments):
        _raise("estimation.contrast.contrast_partition_centered")
    n_cycles = sum(part.cycles_by_unit.values())
    return n_units, n_cycles, reference, mean_residual, m2_delta, _control_moments(part, units)


def reduce_contrast_partitions(parts: Sequence[ContrastPartition]) -> ContrastStats:
    """Merge disjoint unit partitions with a shifted Chan reduction."""
    if not parts:
        _raise("estimation.contrast.contrast_reduction_least")

    parts = tuple(ContrastPartition.model_validate(part) for part in parts)
    first = parts[0]
    identity = (
        first.metric,
        first.aggregation,
        first.probability_ct,
        first.randomization_law,
        first.independence_grain,
        first.carryover_order,
        first.control_group,
        first.treatment_group,
        first.observation_steps,
        first.retained_steps,
        first.washout_steps,
    )
    shared = identity[3] == "shared_schedule"
    seen_units: set[str] = set()
    roster_sizes: set[int] = set()
    normalized: list[
        tuple[ContrastPartition, tuple[int, int, float, float, float, tuple[float, ...] | None]]
    ] = []
    for part in parts:
        current = (
            part.metric,
            part.aggregation,
            part.probability_ct,
            part.randomization_law,
            part.independence_grain,
            part.carryover_order,
            part.control_group,
            part.treatment_group,
            part.observation_steps,
            part.retained_steps,
            part.washout_steps,
        )
        if current != identity:
            labels = (
                "metric",
                "aggregation",
                "probability_ct",
                "randomization_law",
                "independence_grain",
                "carryover_order",
                "control_group",
                "treatment_group",
                "observation_steps",
                "retained_steps",
                "washout_steps",
            )
            mismatch = next(
                label
                for label, expected, actual in zip(labels, identity, current, strict=True)
                if expected != actual
            )
            _raise("estimation.contrast.contrast_partition_does", mismatch=mismatch)
        units = set(part.unit_deltas)
        if seen_units.intersection(units):
            _raise("estimation.contrast.contrast_partitions_disjoint")
        seen_units.update(units)
        if shared:
            roster_sizes.update(part.cycles_by_unit.values())
        normalized.append((part, _partition_moments(part)))

    # A shared schedule is one fixed, complete roster averaged before
    # reduction (``_build_shared_stats``): every block must record that same
    # roster size, or the recovered ``n_units`` below would be invented.
    if shared and len(roster_sizes) > 1:
        _raise("estimation.contrast.shared_roster_size_mismatch", roster_sizes=sorted(roster_sizes))

    normalized.sort(key=lambda item: min(item[0].unit_deltas))
    n_a, cycles_a, ref_a, mean_a, m2_a, control_a = normalized[0][1]
    for _, state in normalized[1:]:
        n_b, cycles_b, ref_b, mean_b, m2_b, control_b = state
        n_total = n_a + n_b
        delta = math.fsum((ref_b, -ref_a, mean_b, -mean_a))
        cross_scale = math.sqrt(n_a) * math.sqrt(n_b / n_total)
        scaled_delta = delta * cross_scale
        cross = scaled_delta * scaled_delta
        merged_mean = math.fsum((mean_a, delta * (n_b / n_total)))
        if not all(math.isfinite(value) for value in (delta, scaled_delta, cross, merged_mean)):
            _raise("estimation.contrast.contrast_reduction_delta_mean_finite")
        merged_m2 = math.fsum((m2_a, m2_b, cross))
        if not math.isfinite(merged_m2):
            _raise("estimation.contrast.contrast_reduction_delta_mean_finite")
        if control_a is None or control_b is None:
            control_a = None
        else:
            control_a = _merged_control_moments(
                control_a, control_b, n_b / n_total, cross_scale, scaled_delta
            )
        n_a = n_total
        cycles_a += cycles_b
        mean_a = merged_mean
        m2_a = merged_m2

    # For ``independent_bernoulli_order``, each merged key is one unit, and
    # ``n_a`` is directly the unit count. For ``shared_schedule``, each
    # merged key is one block instead, and the uniform roster size validated
    # above (never invented via division) is the roster's ``n_units``.
    n_units = roster_sizes.pop() if shared else n_a
    n_blocks = n_a if shared else None
    ct_cycles = (
        sum(sum(part.ct_counts_by_unit.values()) for part in parts)
        if all(part.ct_counts_by_unit for part in parts)
        else None
    )
    tc_cycles = None if ct_cycles is None else (n_a if shared else cycles_a) - ct_cycles
    missing_metadata = shared or any(not part.exact_unit_deltas for part in parts)
    # Missing historical state stays unavailable; never reconstruct it from floats.
    exact_total = (
        None
        if missing_metadata
        else _exact_sum(ratio for part in parts for ratio in part.exact_unit_deltas.values())
    )
    return ContrastStats(
        metric=identity[0],
        aggregation=identity[1],
        probability_ct=identity[2],
        randomization_law=identity[3],
        independence_grain=identity[4],
        carryover_order=identity[5],
        control_group=identity[6],
        treatment_group=identity[7],
        observation_steps=identity[8],
        retained_steps=identity[9],
        washout_steps=identity[10],
        mean_slope=None
        if missing_metadata
        else float(
            _exact_sum(
                slope.as_integer_ratio() for part in parts for slope in part.unit_slopes.values()
            )
            / n_units
        ),
        exact_delta_total=None
        if exact_total is None
        else (exact_total.numerator, exact_total.denominator),
        minimum_cycles_per_unit=None
        if missing_metadata
        else min(c for part in parts for c in part.cycles_by_unit.values()),
        maximum_cycles_per_unit=None
        if missing_metadata
        else max(c for part in parts for c in part.cycles_by_unit.values()),
        n_units=n_units,
        n_cycles=cycles_a,
        n_blocks=n_blocks,
        ct_cycles=ct_cycles,
        tc_cycles=tc_cycles,
        reference_delta=ref_a,
        mean_residual=mean_a,
        m2_delta=m2_a,
        reference_control=None if control_a is None else control_a[0],
        mean_control_residual=None if control_a is None else control_a[1],
        m2_control=None if control_a is None else control_a[2],
        c2_delta_control=None if control_a is None else control_a[3],
    )


def _unit_t_reference(
    point: Any,
    standard_error: Any,
    dof: float,
    *,
    alpha: float,
    alternative: str,
    null_abs: float,
) -> tuple[Any, Any]:
    """Runtime unit-t arithmetic, also accepting arrays of independent experiments.

    Callers validate metadata and mark zero-SE evidence unavailable. This kernel
    supplies the existing reference; it does not establish finite-sample coverage.
    """
    from scipy.stats import t as _t

    tail = alpha / 2.0 if alternative == "two-sided" else alpha
    critical = tail_isf(student_t_isf, tail, dof, what="fixed unit-t critical value")
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        half_width = critical * np.asarray(standard_error)
        statistic = (np.asarray(point) - null_abs) / standard_error
    if alternative == "greater":
        p_value = _t.sf(statistic, dof)
    elif alternative == "less":
        p_value = _t.cdf(statistic, dof)
    else:
        p_value = 2.0 * _t.sf(np.abs(statistic), dof)
    return half_width, p_value


def _envelope_result(
    stats: ContrastStats,
    procedure: ContrastDecisionProcedure,
    envelope: UnitCycleVarianceEnvelope,
) -> ContrastResult:
    window = envelope.assignment.window
    if (
        stats.randomization_law != "independent_bernoulli_order"
        or stats.aggregation != "sum"
        or stats.metric != envelope.metric
        or stats.control_group != envelope.control_group
        or stats.treatment_group != envelope.treatment_group
        or envelope.assignment.sequence.scheme != "independent_bernoulli_order"
        or stats.probability_ct is None
        or stats.probability_ct != envelope.assignment.sequence.probability_ct
        or stats.washout_steps != window.washout_steps
        or stats.observation_steps != window.observation_steps
        or stats.carryover_order != window.carryover_order
    ):
        _unit_refuse("unit_cycle.reference_mismatch", reason="envelope_identity")
    if (
        stats.mean_slope is None
        or stats.ct_cycles is None
        or stats.tc_cycles is None
        or stats.exact_delta_total is None
        or stats.minimum_cycles_per_unit is None
        or stats.maximum_cycles_per_unit is None
    ):
        _unit_refuse("unit_cycle.sufficient_state", reason="missing_slope_or_order_counts")
    if (
        stats.minimum_cycles_per_unit != envelope.cycles_per_unit
        or stats.maximum_cycles_per_unit != envelope.cycles_per_unit
        or stats.n_cycles != stats.n_units * envelope.cycles_per_unit
    ):
        _unit_refuse("unit_cycle.reference_mismatch", reason="cycles_per_unit")
    if not unit_cycle_admission_outcome(stats.n_cycles, stats.probability_ct, stats.ct_cycles):
        _unit_refuse(
            "unit_cycle.implausible_realized_split",
            reason="replayed_split_refused",
            ct_cycles=stats.ct_cycles,
            tc_cycles=stats.tc_cycles,
        )
    cutoff = unit_cycle_envelope_cutoff(
        envelope, n=stats.n_units, alpha=procedure.alpha, alternative=procedure.alternative
    )
    x = Fraction(*stats.exact_delta_total) / stats.n_units
    p = Fraction(stats.probability_ct)
    w_ct, w_tc = 1 / (2 * p), 1 / (2 * (1 - p))
    slope = (stats.ct_cycles * w_ct + stats.tc_cycles * w_tc) / stats.n_cycles
    alternative = procedure.alternative
    point, lower, upper, reported_slope = unit_cycle_report(x, slope, cutoff.value, alternative)
    estimate = Estimate(
        value=point,
        lb=lower,
        ub=upper,
        alpha=procedure.alpha,
        level=math.fsum((1.0, -procedure.alpha)),
        open_side="upper"
        if alternative == "greater"
        else "lower"
        if alternative == "less"
        else None,
    )
    residual = x - Fraction(procedure.null_abs) * slope
    residual_side: RejectionSide = (
        "greater" if residual > 0 else "less" if residual < 0 else "split"
    )
    favorable = -residual if alternative == "less" else residual
    v = Fraction(envelope.residual_variance_upper) / stats.n_units
    if residual == 0 or (alternative != "two-sided" and favorable <= 0):
        probability = Fraction(1)
    elif alternative == "two-sided":
        probability = min(Fraction(1), v / residual**2)
    else:
        probability = v / (v + residual**2)
    probability = min(Fraction(1), probability + Fraction(cutoff.refusal_probability_upper))
    # Evidence rounds the residual probability independently of the display bounds.
    p_value = _float_outward(probability, upper=True)
    standard_error = (
        math.sqrt(stats.m2_delta) / math.sqrt(stats.n_units - 1) / math.sqrt(stats.n_units)
        if stats.n_units > 1
        else None
    )
    return ContrastResult(
        **_percent_lift_fields(
            metric=stats.metric,
            control_group=stats.control_group,
            alternative=alternative,
            alpha=procedure.alpha,
            point=estimate.value,
            construction="variance_envelope",
        ),
        metric=stats.metric,
        control_group=stats.control_group,
        treatment_group=stats.treatment_group,
        method="switchback_unit_variance_envelope",
        reference="residual_chebyshev" if alternative == "two-sided" else "residual_cantelli",
        role=procedure.role,
        estimand="mean_unit_retained_window_difference",
        aggregation=stats.aggregation,
        multi_arm_comparison=stats.multi_arm_comparison,
        probability_ct=stats.probability_ct,
        randomization_law=stats.randomization_law,
        independence_grain=stats.independence_grain,
        carryover_order=stats.carryover_order,
        washout_steps=stats.washout_steps,
        observation_steps=stats.observation_steps,
        retained_steps=stats.retained_steps,
        identifying_assumption=stats.identifying_assumption,
        estimate=estimate,
        standard_error=standard_error,
        standard_error_unavailable_reason="insufficient_replicates"
        if standard_error is None
        else None,
        alternative=alternative,
        preferred_direction=procedure.preferred_direction,
        null_abs=procedure.null_abs,
        alpha=procedure.alpha,
        n_units=stats.n_units,
        n_cycles=stats.n_cycles,
        n_blocks=None,
        dof=None,
        dof_unavailable_reason="not_applicable",
        mean_slope=reported_slope,
        ct_cycles=stats.ct_cycles,
        tc_cycles=stats.tc_cycles,
        minimum_cycles_per_unit=stats.minimum_cycles_per_unit,
        maximum_cycles_per_unit=stats.maximum_cycles_per_unit,
        effective_alpha=cutoff.effective_alpha,
        refusal_probability_upper=cutoff.refusal_probability_upper,
        residual_cutoff=cutoff.value,
        residual_p_value=p_value,
        residual_side=residual_side,
        reference_spec=envelope,
        provenance=envelope.provenance,
        response_meaning=envelope.response_meaning,
    )


def _validated_inputs(
    stats: ContrastEvidenceStats, procedure: ContrastDecisionProcedure
) -> tuple[ContrastEvidenceStats, ContrastDecisionProcedure]:
    if not isinstance(
        stats, (ContrastStats, SwitchbackMetricStats, WindowContrastStats, UnavailableContrastStats)
    ):
        _raise("estimation.contrast.stats_contraststats", stats=type(stats).__name__)
    if not isinstance(procedure, ContrastDecisionProcedure):
        _raise(
            "estimation.contrast.procedure_contrastdecisionprocedure",
            procedure=type(procedure).__name__,
        )

    # These contracts are deliberately narrow.  Check the discriminators
    # before revalidation so forged model instances fail with the supported
    # adaptation they attempted, rather than being silently coerced.
    if not isinstance(procedure.family, NoFamily) or procedure.family.kind != "none":
        refuse_unsupported(
            Unsupported("contrast.decision"),
            message=(
                "switchback contrasts do not support multiplicity or family-adjusted inference"
            ),
        )
    if not isinstance(procedure.inference, FixedInference) or procedure.inference.kind != "fixed":
        refuse_unsupported(
            Unsupported("contrast.inference"),
            message="switchback contrasts do not support sequential inference",
        )
    if isinstance(stats, ContrastStats) and stats.aggregation not in ("sum", "any"):
        refuse_unsupported(
            Unsupported("contrast.metric"),
            message=("additive switchback statistics require sum or any aggregation"),
        )

    # Both models are frozen, but model_construct/object.__setattr__ can still
    # create invalid instances.  Revalidation is therefore intentional here,
    # not redundant with the constructor.
    stats = type(stats).model_validate(stats)
    procedure = ContrastDecisionProcedure.model_validate(procedure)
    shared = stats.independence_grain == "shared_block"
    window = isinstance(stats, WindowContrastStats)
    forecast = None if isinstance(stats, ContrastStats) else stats.forecast_column
    fitted = stats.aggregation == "ratio" or forecast is not None
    if window and procedure.reference is not None:
        refuse(
            SWITCHBACK_CONTRAST_REFERENCE,
            metrics=(stats.metric,),
            reason="window_law_reference",
        )
    if fitted and procedure.reference is not None:
        _unit_refuse(
            "unit_cycle.reference_mismatch",
            metric=stats.metric,
            reason="unadjusted_reference_on_joint_metric",
        )
    if forecast != procedure.forecast_column:
        _unit_refuse("unit_cycle.reference_mismatch", metric=stats.metric, reason="forecast_column")
    unavailable = isinstance(stats, UnavailableContrastStats)
    if not shared and not fitted and not window and not unavailable and procedure.reference is None:
        _unit_refuse(
            "unit_cycle.envelope_required",
            reason="unit_cycle_reference_required",
            metric=stats.metric,
        )
    if shared and procedure.reference is not None:
        _unit_refuse("unit_cycle.reference_mismatch", reason="unit_reference_on_shared_schedule")
    if stats.metric != procedure.metric:
        _raise(
            "estimation.contrast.contrast_stats_metric",
            procedure=procedure.metric,
            stats=stats.metric,
        )

    return stats, procedure


def _t_reference_result(
    stats: ContrastStats, procedure: ContrastDecisionProcedure, *, shared: bool
) -> ContrastResult:
    reference_delta = stats.reference_delta
    mean_residual = stats.mean_residual
    m2_delta = stats.m2_delta
    if not all(math.isfinite(value) for value in (reference_delta, mean_residual, m2_delta)):
        _raise("estimation.contrast.contrast_stats_reference")
    if m2_delta < 0.0:
        _raise("estimation.contrast.contrast_stats_m2")
    n_units = stats.n_units
    if shared:
        if stats.n_blocks is None or stats.n_blocks < 2:
            _raise("estimation.contrast.switchback_block_inference")
        replicates = stats.n_blocks
    else:
        if n_units < 2:
            _raise("estimation.contrast.switchback_unit_inference")
        replicates = n_units
    if stats.n_cycles < 1:
        _raise("estimation.contrast.contrast_stats_n")

    center = None
    if stats.randomization_law == "fixed_count":
        # Older sufficient statistics carry only the two centered float moments.
        center = (
            Fraction(*stats.exact_delta_total) / replicates
            if stats.exact_delta_total is not None
            else Fraction(reference_delta) + Fraction(mean_residual)
        )
        try:
            point = float(center)
        except OverflowError:
            _raise("estimation.contrast.contrast_stats_reconstructed")
    else:
        point = math.fsum((reference_delta, mean_residual))
    if not math.isfinite(point):
        _raise("estimation.contrast.contrast_stats_reconstructed")

    # M2 is the centered sum of squares over independent replicates (units,
    # or blocks for a shared schedule).  The replicate-level sample variance
    # is M2/(n-1), so the SE of its mean is sqrt(M2 / ((n-1)*n)); divide
    # sequentially to avoid integer overflow.
    dof = float(replicates - 1)
    standard_error = math.sqrt(m2_delta) / math.sqrt(dof) / math.sqrt(replicates)
    if not math.isfinite(standard_error):
        _raise("estimation.contrast.contrast_stats_standard")

    alpha_eff = procedure.alpha if procedure.alternative == "two-sided" else 2.0 * procedure.alpha
    if not 0.0 < procedure.alpha < 1.0:
        _raise("estimation.contrast.procedure_alpha", procedure=procedure.alpha)
    if alpha_eff >= 1.0:
        _raise(
            "estimation.contrast.one_sided_alpha",
            alpha_eff=alpha_eff,
            procedure=procedure.alpha,
        )
    # Pass the tail itself, never `1 - alpha_eff/2`: that complement rounds to 1.0 for valid
    # alpha (1e-20 under a family correction), making the quantile inf.
    level = math.fsum((1.0, -alpha_eff))
    lower = upper = p_value = side = None
    interval_available = standard_error > 0.0
    if center is not None:
        if interval_available:
            critical = tail_isf(student_t_isf, alpha_eff / 2, dof, what="fixed-count t reference")
            lower, upper, p_value, side = _fixed_count_t_test(
                center,
                standard_error,
                dof,
                critical,
                null_abs=procedure.null_abs,
                alternative=procedure.alternative,
            )
    else:
        if shared:
            critical = tail_isf(
                student_t_isf, alpha_eff / 2.0, dof, what="fixed block-t critical value"
            )
            half_width = critical * standard_error
        else:
            half_width, _ = _unit_t_reference(
                point,
                standard_error,
                dof,
                alpha=procedure.alpha,
                alternative=procedure.alternative,
                null_abs=procedure.null_abs,
            )
            half_width = float(half_width)
        if not math.isfinite(half_width):
            _raise("estimation.contrast.contrast_interval_half")
        if interval_available:
            lower, upper = point - half_width, point + half_width
    estimate = Estimate(
        value=point,
        lb=lower,
        ub=upper,
        level=level if interval_available else None,
        # level rounds to exactly 1.0 for a small but valid alpha, which Estimate
        # refuses on its own precisely because the level would then misstate the
        # interval; alpha carries the requested rate through instead.
        alpha=alpha_eff if interval_available else None,
    )
    estimand = (
        "retained_window_total_difference"
        if stats.aggregation == "sum"
        else "retained_window_conversion_difference"
    )
    return ContrastResult(
        **_percent_lift_fields(
            metric=stats.metric,
            control_group=stats.control_group,
            alternative=procedure.alternative,
            alpha=procedure.alpha,
            point=point,
            control=_control_state(stats, replicates),
            no_test_reason="zero_standard_error" if standard_error == 0.0 else None,
        ),
        metric=stats.metric,
        control_group=stats.control_group,
        treatment_group=stats.treatment_group,
        method="switchback_block_t" if shared else "switchback_unit_t_approximation",
        reference="block_t" if shared else "unit_t_approximation",
        role=procedure.role,
        estimand=estimand,
        aggregation=stats.aggregation,
        multi_arm_comparison=stats.multi_arm_comparison,
        probability_ct=stats.probability_ct,
        periods_per_cycle=stats.periods_per_cycle,
        treated_periods=stats.treated_periods,
        treatment_probability=stats.treatment_probability,
        randomization_law=stats.randomization_law,
        independence_grain=stats.independence_grain,
        carryover_order=stats.carryover_order,
        observation_steps=stats.observation_steps,
        retained_steps=stats.retained_steps,
        identifying_assumption=stats.identifying_assumption,
        estimate=estimate,
        standard_error=standard_error,
        alternative=procedure.alternative,
        preferred_direction=procedure.preferred_direction,
        null_abs=procedure.null_abs,
        alpha=procedure.alpha,
        n_units=n_units,
        n_cycles=stats.n_cycles,
        n_blocks=stats.n_blocks,
        ct_cycles=stats.ct_cycles,
        tc_cycles=stats.tc_cycles,
        dof=dof,
        reference_spec=procedure.reference,
        residual_p_value=p_value,
        residual_side=side,
        washout_steps=stats.washout_steps,
        mean_slope=stats.mean_slope,
        minimum_cycles_per_unit=stats.minimum_cycles_per_unit,
        maximum_cycles_per_unit=stats.maximum_cycles_per_unit,
    )


@dataclass(frozen=True, slots=True)
class _ControlState:
    """Exact control-arm moments behind a percent-lift Fieller set."""

    level: float
    df: float | None
    var_a: Fraction
    var_c: Fraction
    cov_ac: Fraction


def _control_state(stats: ContrastStats, replicates: int) -> _ControlState | None:
    """The control level and replicate moments, or None when they are not recorded."""
    if (
        stats.reference_control is None
        or stats.mean_control_residual is None
        or stats.m2_control is None
        or stats.c2_delta_control is None
    ):
        return None
    try:
        level = math.fsum((stats.reference_control, stats.mean_control_residual))
    except OverflowError:
        return None
    if not math.isfinite(level):
        return None
    pairs = replicates * (replicates - 1)
    return _ControlState(
        level=level,
        df=float(replicates - 1),
        var_a=Fraction(stats.m2_delta) / pairs,
        var_c=Fraction(stats.m2_control) / pairs,
        cov_ac=Fraction(stats.c2_delta_control) / pairs,
    )


def _row_construction(stats: _MetricDesign) -> PercentLiftConstruction | None:
    if stats.aggregation == "ratio":
        return "ratio"
    if stats.forecast_column is not None:
        return "forecast_adjusted"
    return None


def _percent_row(
    metric: str,
    reason: str,
    *,
    lift: Estimate | None = None,
    mean_control: float | None = None,
    arm: str | None = None,
    construction: PercentLiftConstruction | None = None,
) -> dict[str, Any]:
    context: dict[str, object] = {"metric": metric, "reason": reason}
    if arm is not None:
        context["arm"] = arm
    if construction is not None:
        context["construction"] = construction
    return {
        "lift": lift,
        "mean_control": mean_control,
        "relative_confidence_set": None,
        "relative_unavailable_reason": reason,
        "relative_error_code": PERCENT_LIFT_UNAVAILABLE,
        "relative_error_context": context,
    }


_WINDOW_NO_POINT_REASONS = frozenset({"insufficient_replicates", "numeric_range"})


def _no_point_reason(failure: DecisionFailure | None) -> str:
    """The additive row's reason when no point was estimated."""
    reason = None if failure is None else failure.context.get("reason")
    if isinstance(reason, str) and reason in _WINDOW_NO_POINT_REASONS:
        return reason
    return "unobserved_response"


def _percent_lift_fields(
    *,
    metric: str,
    control_group: str,
    alternative: str,
    alpha: float,
    point: float | None,
    no_point_reason: str = "unobserved_response",
    construction: PercentLiftConstruction | None = None,
    control: _ControlState | None = None,
    no_test_reason: str | None = None,
) -> dict[str, Any]:
    """Percent-lift fields for one row: a Fieller set, a point, or the reason for neither."""
    if construction is not None:
        return _percent_row(metric, "unsupported_construction", construction=construction)
    if point is None:
        return _percent_row(metric, no_point_reason)
    if control is None:
        return _percent_row(metric, "control_level_unrecorded")
    level = control.level
    if level == 0.0:
        return _percent_row(metric, "zero_denominator", mean_control=0.0, arm=control_group)
    if level < 0.0:
        return _percent_row(metric, "nonpositive_arm_mean", mean_control=level, arm=control_group)
    try:
        value = float(Fraction(point) / Fraction(level))
    except OverflowError:
        return _percent_row(metric, "relative_unrepresentable", mean_control=level)
    lift = Estimate(value=value)
    if no_test_reason is not None:
        return _percent_row(metric, no_test_reason, lift=lift, mean_control=level)
    if control.var_a > 0 and control.var_c == 0:
        return _percent_row(
            metric, "zero_variance", lift=lift, mean_control=level, arm=control_group
        )
    assert control.df is not None
    reference, reason = _joint_reference_from_exact(
        a=point,
        c=level,
        var_a=control.var_a,
        var_c=control.var_c,
        cov_ac=control.cov_ac,
        kind="t",
        df=control.df,
    )
    if reference is None:
        assert reason is not None
        return _percent_row(metric, reason, lift=lift, mean_control=level)
    relative = relative_confidence_set(reference, alpha=alpha, alternative=alternative)
    kept = relative.estimate()
    if kept is None or relative.geometry in ("empty", "unavailable"):
        return _percent_row(metric, "relative_unrepresentable", mean_control=level)
    return {
        "lift": kept,
        "mean_control": level,
        "relative_confidence_set": relative,
        "relative_unavailable_reason": None,
        "relative_error_code": None,
        "relative_error_context": None,
    }


def _window_control(stats: _MetricDesign, fit: SwitchbackMetricFit) -> _ControlState | None:
    """The window difference's control level and moments; None for other constructions."""
    if not isinstance(stats, WindowContrastStats) or fit.point is None:
        return None
    if _row_construction(stats) is not None:
        return None
    mean_c, var_a, var_c, cov_ac = window_control_moments(stats.series)
    return _ControlState(level=float(mean_c), df=fit.dof, var_a=var_a, var_c=var_c, cov_ac=cov_ac)


def _metric_row(
    stats: _MetricDesign,
    procedure: ContrastDecisionProcedure,
    estimate: Estimate | None,
    *,
    se: float | None = None,
    dof: float | None = None,
    residual_p_value: float | None = None,
    residual_side: RejectionSide | None = None,
    failure: DecisionFailure | None = None,
    control: _ControlState | None = None,
    no_test_reason: str | None = None,
) -> ContrastResult:
    method, reference, estimand = _contrast_identity(
        stats.randomization_law,
        stats.aggregation,
        stats.forecast_column,
        stats.independence_grain,
        procedure.reference,
        procedure.alternative,
    )
    return ContrastResult(
        **_percent_lift_fields(
            metric=stats.metric,
            control_group=stats.control_group,
            alternative=procedure.alternative,
            alpha=procedure.alpha,
            point=None if estimate is None else estimate.value,
            no_point_reason=_no_point_reason(failure),
            construction=_row_construction(stats),
            control=control,
            no_test_reason=no_test_reason
            or ("zero_standard_error" if control is not None and control.var_a == 0 else None),
        ),
        **stats.model_dump(include=set(_MetricDesign.model_fields)),
        method=method,
        reference=reference,
        estimand=estimand,
        reference_spec=procedure.reference,
        role=procedure.role,
        alternative=procedure.alternative,
        null_abs=procedure.null_abs,
        preferred_direction=procedure.preferred_direction,
        alpha=procedure.alpha,
        estimate=estimate,
        standard_error=se,
        dof=dof,
        residual_p_value=residual_p_value,
        residual_side=residual_side,
        failure_code=None if failure is None else failure.code,
        failure_context=None if failure is None else failure.context,
    )


def unavailable_contrast(
    stats: SwitchbackMetricStats | WindowContrastStats | UnavailableContrastStats,
    procedure: ContrastDecisionProcedure,
    failure: DecisionFailure,
) -> ContrastResult:
    """Project a requested cell whose estimator returned no point."""
    return _metric_row(stats, procedure, None, failure=failure)


def _metric_interval(
    fit: SwitchbackMetricFit, procedure: ContrastDecisionProcedure
) -> Estimate | None:
    """Enclose only the required endpoints, without rounding the fitted center."""
    assert (
        fit.point is not None
        and fit.center is not None
        and fit.se is not None
        and fit.dof is not None
    )
    tail = procedure.alpha / 2 if procedure.alternative == "two-sided" else procedure.alpha
    try:
        critical = student_t_isf(tail, fit.dof)
        if not math.isfinite(critical) or critical <= 0:
            return None
        half = Fraction(critical) * Fraction(fit.se)
        lower = (
            None
            if procedure.alternative == "less"
            else _fraction_endpoint(fit.center - half, upper=False)
        )
        upper = (
            None
            if procedure.alternative == "greater"
            else _fraction_endpoint(fit.center + half, upper=True)
        )
    except ArithmeticError:
        return None
    return Estimate(
        value=fit.point,
        lb=lower,
        ub=upper,
        open_side="upper" if upper is None else "lower" if lower is None else None,
        alpha=procedure.alpha,
        level=math.fsum((1.0, -procedure.alpha)),
    )


def _window_fit(
    stats: WindowContrastStats, procedure: ContrastDecisionProcedure
) -> SwitchbackMetricFit:
    if stats.aggregation == "ratio":
        return window_ratio(stats.series, alpha=procedure.alpha)
    if stats.forecast_column is None:
        return window_difference(stats.series)
    windows = stats.window_rows
    return window_forecast_adjusted(
        [[arm for arm, _, _ in series] for series in windows],
        [[y for _, y, _ in series] for series in windows],
        [[f for _, _, f in series] for series in windows],
    )


def _metric_computation(
    stats: SwitchbackMetricStats | WindowContrastStats | UnavailableContrastStats,
    procedure: ContrastDecisionProcedure,
) -> DecisionComputation[ContrastResult]:
    key = ContrastHypothesisKey(stats.metric, stats.control_group, stats.treatment_group)
    if isinstance(stats, UnavailableContrastStats):
        failure = DecisionFailure(key, stats.failure_code, stats.failure_context)
        return DecisionComputation(results=(), evidence={}, failures={key: failure})
    fit = (
        _window_fit(stats, procedure)
        if isinstance(stats, WindowContrastStats)
        else switchback_ratio(stats.ratio_components, alpha=procedure.alpha)
        if stats.aggregation == "ratio"
        else switchback_cuped(stats.cuped_outcomes, stats.cuped_predictors)
    )
    if fit.reason is None:
        estimate = _metric_interval(fit, procedure)
        if estimate is not None:
            assert fit.center is not None and fit.se is not None and fit.dof is not None
            p, side = _centered_t_tail(
                fit.center,
                fit.se,
                fit.dof,
                null_abs=procedure.null_abs,
                alternative=procedure.alternative,
            )
            row = _metric_row(
                stats,
                procedure,
                estimate,
                se=fit.se,
                dof=fit.dof,
                residual_p_value=p,
                residual_side=side,
                control=_window_control(stats, fit),
            )
            evidence = PValueEvidence(key, row.method, p, row.reference)
            return DecisionComputation(results=(row,), evidence={key: evidence}, failures={})
        fit = SwitchbackMetricFit(point=fit.point, reason="numeric_range")
    control = _window_control(stats, fit)
    context: dict[str, object] = {"reason": fit.reason, "metric": stats.metric}
    if fit.arm is not None:
        context["arm"] = stats.treatment_group if fit.arm == "treatment" else stats.control_group
    failure = DecisionFailure(key, "evidence.p_value.unavailable", context)
    row_se = fit.se if fit.reason == "zero_standard_error" else None
    rows = (
        ()
        if fit.point is None
        else (
            _metric_row(
                stats,
                procedure,
                Estimate(value=fit.point),
                se=row_se,
                failure=failure,
                control=control,
                no_test_reason="numeric_range" if fit.reason == "numeric_range" else None,
            ),
        )
    )
    return DecisionComputation(results=rows, evidence={}, failures={key: failure})


def estimate_contrast(
    stats: ContrastEvidenceStats, procedure: ContrastDecisionProcedure
) -> DecisionComputation[ContrastResult]:
    """Estimate one contrast and retain its typed decision evidence."""
    from scipy.stats import t as _t

    stats, procedure = _validated_inputs(stats, procedure)
    assert not isinstance(stats, (SwitchbackArmComparisons, WindowArmComparisons))
    if not isinstance(stats, ContrastStats):
        return _metric_computation(stats, procedure)
    if isinstance(procedure.reference, UnitCycleVarianceEnvelope):
        result = _envelope_result(stats, procedure, procedure.reference)
    else:
        result = _t_reference_result(
            stats, procedure, shared=stats.independence_grain == "shared_block"
        )
    hypothesis = ContrastHypothesisKey(result.metric, result.control_group, result.treatment_group)

    if not contrast_evidence_available(result):
        failure = DecisionFailure(
            hypothesis,
            "evidence.p_value.unavailable",
            {"metric": result.metric, "reason": "zero_standard_error"},
        )
        result = result.model_copy(
            update={"failure_code": failure.code, "failure_context": failure.context}
        )
        return DecisionComputation(results=(result,), evidence={}, failures={hypothesis: failure})
    if (residual_p := _contrast_residual_p_value(result)) is not None:
        evidence = PValueEvidence(hypothesis, result.method, residual_p, result.reference)
        return DecisionComputation(results=(result,), evidence={hypothesis: evidence}, failures={})
    assert result.standard_error is not None and result.dof is not None
    assert result.estimate is not None
    statistic = (result.estimate.value - result.null_abs) / result.standard_error
    if result.independence_grain == "unit_cycle":
        _, p_value = _unit_t_reference(
            result.estimate.value,
            result.standard_error,
            result.dof,
            alpha=result.alpha,
            alternative=result.alternative,
            null_abs=result.null_abs,
        )
        p_value = float(p_value)
    elif result.alternative == "greater":
        p_value = float(_t.sf(statistic, result.dof))
    elif result.alternative == "less":
        p_value = float(_t.cdf(statistic, result.dof))
    else:
        p_value = float(2.0 * _t.sf(abs(statistic), result.dof))
    evidence = PValueEvidence(
        hypothesis,
        result.method,
        p_value,
        result.reference,
    )
    return DecisionComputation(results=(result,), evidence={hypothesis: evidence}, failures={})


compute_contrast = estimate_contrast


__all__ = [
    "ContrastPartition",
    "compute_contrast",
    "contrast_evidence_available",
    "contrast_rejection_side",
    "contrast_stat_sig",
    "contrast_runtime_support",
    "estimate_contrast",
    "reduce_contrast_partitions",
]
