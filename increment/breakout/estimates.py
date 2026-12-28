"""Per-segment and per-day estimation, thin wrappers over `estimate_lift`.

`estimate_lift` iterates every `(metric, group_id)` row in whatever frame it
is given, keyed only by metric name in its control-arm lookup. Passing it
rows from more than one segment or day at once corrupts that lookup: it
keeps only the last control arm it sees for a metric, and compares every
treatment arm against that one regardless of which segment or day it
actually belongs to. `run_breakout` and `run_daily_lift` own the segment
and day partitioning, so `estimate_lift` itself never sees a mixed slice.

`run_daily` never calls `estimate_lift` at all - it just reduces each
already-one-row-per-day moment directly, so it has no such hazard.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import replace
from datetime import date, datetime
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Literal,
    NamedTuple,
    SupportsIndex,
    cast,
    overload,
)

import narwhals as nw
from narwhals.typing import IntoDataFrame
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_serializer,
    field_validator,
    model_validator,
)

from increment._evidence_refusals import refuse_winsorized_day_axis
from increment._evidence_types import unit_frame_covariate_columns
from increment._frame_validation import SCALAR_COVARIATE_REFUSALS
from increment._literals import (
    Alternative,
    Backend,
    Correction,
    MetricType,
    PreferredDirection,
    Role,
    RowRole,
    ValueScale,
    default_frame_backend,
)
from increment._moment_plan import OPTIONAL_SLOTS, SLOTS, X_SLOT_ROLES
from increment._policy_alpha import resolve_cell_alpha
from increment.compatibility import _conservative_divide
from increment.errors import (
    CapabilityError,
    CodedError,
    CodedModel,
    IncrementWarning,
    InvalidRequestError,
    RefusalSpec,
    UnsupportedRequestError,
    WarningSpec,
    raiser,
    refusals,
    warn,
)
from increment.estimation._readout_refusals import READOUT_REFUSALS
from increment.estimation.armstats import ArmStats
from increment.estimation.conversion_route import fcr_route_tail
from increment.estimation.cuped import BreakoutCell, BreakoutIdentity
from increment.estimation.diagnostics import ESTIMATION_DIAGNOSTICS_ALPHA
from increment.estimation.encouragement import (
    ESTIMANDS,
    estimate_encouragement,
    suppressed_late_rows,
)
from increment.estimation.engine import (
    CELL_ESTIMATION_GUARD_CODES,
    UNBOUNDED_RETENTION_DAILY_REMEDY,
    Method,
    _cuped_linear_unavailable_row,
    _estimate_lift,
    _is_unadjusted_method,
    _validate_methods,
    reintervalize_cuped_decision,
    reject_unbounded_retention,
)
from increment.estimation.engine import (
    merge_decision_computations as _merge_decision_computations,
)
from increment.estimation.family import decision_cells, family_discovery, select_family
from increment.estimation.inference import LiftGuardError
from increment.estimation.meta import ESTIMATION_META_ALPHA_TOO_SMALL
from increment.estimation.multiplicity import (
    DESIGN_EXCLUSIONS,
    design_excluded,
    stamp_multiplicity_status,
)
from increment.estimation.priors import Prior
from increment.estimation.readout_types import (
    CellKey,
    cell_advisories,
    collect_advisories,
    register_collection_types,
)
from increment.estimation.results import (
    DEFAULT_RELIABILITY_FLOOR,
    BinomialConfidenceSet,
    DeltaConversionEvidence,
    Estimate,
    LiftEstimate,
    RejectionSide,
    RelativeConfidenceSet,
    RelativeUnavailableReason,
    _fcr_alpha_for,
    _infer_reference_from_legacy_dof,
    _RowIdentity,
    _sequential_display_parts,
    _StoredPrior,
    _validate_absolute_reference_fields,
    _validate_delta_evidence,
    _validate_joint_relative_row,
    _validate_reference_fields,
    carry_nominal_evidence,
    conversion_route_label,
    display_estimate,
    metric_rejection_side,
    open_bound_from_two_sided_at_target,
    require_selected_widening,
    row_construction_cause,
    row_control_sign,
    row_decision_available,
    row_p_value,
    row_rejection_side,
    row_stat_sig,
)
from increment.estimation.sequential import (
    SEQUENTIAL_POLICIES,
    AlwaysValid,
    AsymptoticMean,
    MixedFamily,
)
from increment.estimation.sequential_result import SequentialResult
from increment.estimation.variance import VARIANCE_MODELS, log_mean_interval
from increment.semantics.design import Encouragement, Observational, Randomized
from increment.semantics.models import Metric, RetentionMetric
from increment.semantics.sequential import ASYMPTOTIC_LAWS
from increment.sequential_state import SequentialSnapshot, require_public_laws, sequential_refuse

if TYPE_CHECKING:
    from increment.decision import AdvisoryKey, CompiledDecisionPlan, DecisionComputation
    from increment.estimation.advisory import ReadoutAdvisory
    from increment.estimation.readout_types import ReadoutMetadata
    from increment.result_envelope import ResultCell

Renderer = Callable[..., str]


_REFUSALS = refusals(
    InvalidRequestError,
    {
        "breakout.retention.daily": "{fn_name}: RetentionMetric(s) {names!r} have no valid independent-per-day snapshot; 'returned within the observation band' is not a property of a single day. Use the as-of view (run_asof/run_asof_lift, calendar axis) or the cohort view (run_daily/run_daily_lift on a retention metric, indexed by exposure date), or pass metrics= to exclude it.",
        "breakout.quantile": RefusalSpec(
            "breakout.quantile",
            CapabilityError,
            template="quantile metric(s) {names!r} have no moments representation, so {method} cannot serve them; {reason}. {remedy}",
        ),
        "breakout.retention.encouragement": RefusalSpec(
            "breakout.retention.encouragement",
            CapabilityError,
            template="{fn_name}: retention metric(s) {names!r} are not supported under an encouragement design; its maturity gate changes the first-stage population by outcome metric",
        ),
        "readout.inference.disjoint_slices": RefusalSpec(
            "readout.inference.disjoint_slices",
            UnsupportedRequestError,
            template="run_daily_lift: per-day/per-cohort slices are disjoint, so a sequential guarantee ({inference}) cannot apply to them; an always-valid sequence does apply to the cumulative as-of view, so pass view='asof' (View.asof() with run()), or drop inference for per-slice fixed-horizon intervals (each valid for one planned analysis, not repeated looks)",
            keys=frozenset({"view"}),
        ),
        "breakout.breakout.exactly_one_lift": RefusalSpec(
            "breakout.breakout.exactly_one_lift",
            InvalidRequestError,
            lambda *, reason="exactly one of lift or excluded must be set": reason,
        ),
        "breakout.breakout.point_unavailable": "a finite point estimate is unavailable for this breakout row",
        "breakout.daily_metric.exactly_one_value": "exactly one of value or unavailable must be set",
        "breakout.daily_metric.interval_reason_mismatch": "interval_unavailable_reason must be the not-representable code exactly when a present value has no interval bounds, and None otherwise",
        "breakout.daily_lift.exactly_one_unavailable": "exactly one of lift or unavailable must be set",
        "breakout.daily_lift.point_unavailable": "a finite point estimate is unavailable for this daily lift row",
        "breakout.run_breakout_duplicate": "run_breakout: duplicate summary row for segment {dimension}={value!r}, metric={metric!r}, group_id={group_id!r}; each (segment, metric, arm) cell's moments must arrive as one pre-aggregated row; duplicates would silently discard one row's units (duplicate control: last row wins the control lookup) or double-count the segment downstream (duplicate treatment: two output rows for one cell inflate segment_heterogeneity's k).",
        "breakout.metric_found_group": "Metric(s) {unknown_metrics} found in group_summary but not in the metrics list. Declared metrics: {declared_names}",
        "breakout.run_breakout_correction": "run_breakout: correction must be 'none', 'bonferroni', or 'bh', got {correction!r}",
        "breakout.run_breakout_methods": "run_breakout: methods=[] requests zero estimation methods; every declared (metric, arm) pair would then be reported as unestimable with a misleading 'no data' warning, when the real reason is that no method was asked for. Pass methods=None for the default ([Method(name='unadjusted')]) or a non-empty list of Methods.",
        "breakout.run_breakout_dimension": "run_breakout: dimension column {dimension!r} not found in summary. Available columns: {columns}",
        "breakout.run_breakout_group": "run_breakout: group_summary missing required columns: {missing}",
        "breakout.coerce_type_datetime": "cannot coerce {v!r} (type {type_name}) to datetime.date",
        "breakout.daily_group_summary": "daily_group_summary missing required columns: {missing}",
        "breakout.run_daily_lift": "run_daily_lift: correction must be 'none' or 'bonferroni', got {correction!r}",
        "breakout.unknown_estimand_supported": "unknown estimand(s) {unknown_estimands}; supported: {supported}",
        "breakout.compliance_late_view": "compliance and late require view='asof' with an encouragement design",
        "breakout.run_daily_lift_ds_column_found": "run_daily_lift: 'ds' column not found in summary. Available columns: {columns}",
        "breakout.run_daily_lift_dimension_found": "run_daily_lift: dimension column {dimension!r} not found in summary. Available columns: {columns}",
        "breakout.run_daily_lift_metric_declared": "Metric(s) {unknown} found in group_summary but not in the metrics list. Declared metrics: {declared}",
        "breakout.run_daily_lift_plan_missing_procedures": "run_daily_lift: compiled plan is missing procedure(s) for {missing_procedures!r}",
    },
)

_REFUSALS["breakout.retention.unbounded"] = READOUT_REFUSALS["breakout.retention.unbounded"]
_REFUSALS["breakout.retention.completion"] = READOUT_REFUSALS["breakout.retention.completion"]
_REFUSALS["estimation.meta.alpha_too_small"] = ESTIMATION_META_ALPHA_TOO_SMALL
_REFUSALS["estimation.diagnostics.alpha"] = ESTIMATION_DIAGNOSTICS_ALPHA
_refuse = raiser(_REFUSALS)


_WARNINGS: dict[str, WarningSpec] = {}


def _register_warning(
    code: str, warning_type: type[IncrementWarning], render: Renderer
) -> WarningSpec:
    spec = WarningSpec(code, warning_type, render)
    _WARNINGS[code] = spec
    return spec


def _warn(code: str, /, *, stacklevel: int = 2, **context: object) -> None:
    warn(_WARNINGS[code], stacklevel=stacklevel + 1, context=context)


_register_warning(
    "breakout.estimates.row_few_units",
    IncrementWarning,
    lambda *, label, metric, group_id, n: (
        f"{label} metric={metric!r} group_id={group_id!r} "
        f"has fewer than 2 units (n={n}); a ddof=1 variance is "
        "undefined, skipped."
    ),
)
_register_warning(
    "breakout.estimates.row_nonpositive_mean",
    IncrementWarning,
    lambda *, label, metric, group_id, mean: (
        f"{label} metric={metric!r} group_id={group_id!r} "
        f"has a non-positive mean (mean={mean}); log(mean) is "
        "undefined for a non-positive mean, skipped."
    ),
)
_register_warning(
    "breakout.estimates.row_nonpositive_denominator_mean",
    IncrementWarning,
    lambda *, label, metric, group_id, den_desc: (
        f"{label} metric={metric!r} group_id={group_id!r} "
        f"has a non-positive denominator mean (denominator mean={den_desc})"
        "; log(mean) is undefined for a non-positive denominator, skipped."
    ),
)
_register_warning(
    "breakout.estimates.lost_control_metric",
    IncrementWarning,
    lambda *, label, metric_name: (
        f"{label} metric={metric_name!r} lost its control arm to the "
        "per-row estimability gate above; that metric's cells for this "
        "slice come back as unavailable rows excluded for the control's "
        "reason: 'no_control_arm' for fewer than 2 units, "
        "'nonpositive_mean' for a non-positive numerator/denominator mean, "
        "or 'missing_metric_observations' when no control unit has a value. "
        "An arm whose own row was also dropped above keeps its own reason."
    ),
)
_register_warning(
    "breakout.estimates.slice_no_live_control_dropped",
    IncrementWarning,
    lambda *, warning_label, control_group: (
        f"{warning_label} has no usable '{control_group}' control arm remaining for "
        f"any metric (dropped by the estimability gate above); skipped."
    ),
)
_register_warning(
    "breakout.estimates.slice_no_control_arm",
    IncrementWarning,
    lambda *, warning_label, control_group: (
        f"{warning_label} has no '{control_group}' control arm for any metric; skipped."
    ),
)
_register_warning(
    "breakout.estimates.metric_guarded_excluded",
    IncrementWarning,
    lambda *, dimension, segment_value, metric_name, skip_reason: (
        f"run_breakout: segment {dimension}={segment_value!r} "
        f"metric={metric_name!r}; {skip_reason}; excluded."
    ),
)
_register_warning(
    "breakout.estimates.route2_no_live_control_row",
    IncrementWarning,
    lambda *, dimension, segment_value, metric_name, control_group, group_id: (
        f"run_breakout: segment {dimension}={segment_value!r} "
        f"metric={metric_name!r} has no live '{control_group}' control "
        f"row in this segment to compare group_id={group_id!r} against; "
        "no comparison possible, excluded."
    ),
)
_register_warning(
    "breakout.estimates.no_row_for_group_metric",
    IncrementWarning,
    lambda *, dimension, segment_value, group_id, metric_name: (
        f"run_breakout: segment {dimension}={segment_value!r} has no "
        f"'{group_id}' row for metric={metric_name!r} at all; no comparison "
        "possible, excluded."
    ),
)
_register_warning(
    "breakout.estimates.daily_partial_guarded_arms",
    IncrementWarning,
    lambda *, metric_name: (
        f"run_daily_lift: metric={metric_name!r} retained "
        "estimable arms while excluding guarded arms"
    ),
)


def reject_retention_metrics(
    metrics: Sequence[Metric], fn_name: str, *, view: DayAxisView = "daily"
) -> None:
    """Raise ``ValueError`` for a `RetentionMetric` this *view* cannot report.

    An unbounded band (no ``threshold_days`` upper bound) has no completion
    date, so ``view="daily"``/``"cohort"`` would read it as a lower bound
    that worsens the less a unit has been observed. ``view="daily"`` also
    rejects every retention metric outright: a single day has no retention
    reading at all, bounded or not. Only ``view="asof"`` accepts both band
    shapes - its cumulative series has an honest reading either way.
    """
    if view != "asof":
        reject_unbounded_retention(
            metrics, fn_name, remedy=UNBOUNDED_RETENTION_DAILY_REMEDY, supported_view="asof"
        )

    if view != "daily":
        return

    names = [m.name for m in metrics if isinstance(m, RetentionMetric)]
    if names:
        _refuse("breakout.retention.daily", fn_name=fn_name, names=names)


def reject_winsorized_day_axis(
    metrics: Sequence[Metric], method: str, *, grain: Literal["daily", "asof"]
) -> None:
    refuse_winsorized_day_axis(metrics, constructor=method, grain=grain)


def reject_quantile_metrics(
    metrics: Sequence[Metric], method: str, *, reason: str, remedy: str = "Use run()."
) -> None:
    """A quantile has no moments representation, so only ``run()`` (from
    retained per-unit rows) can serve it. ``remedy`` overrides the default
    ``run()`` pointer for a caller that already is ``run()``.
    """
    names = [metric.name for metric in metrics if metric.type == "quantile"]
    if names:
        _refuse(
            "breakout.quantile",
            names=names,
            method=method,
            reason=reason,
            remedy=remedy,
        )


def reject_retention_under_encouragement(metrics: Sequence[Metric], fn_name: str) -> None:
    """Raise when a `RetentionMetric` is used under an ``Encouragement``
    design: retention's maturity gate changes the first-stage population
    by outcome metric, which this function's contract does not support."""
    retention = [m.name for m in metrics if isinstance(m, RetentionMetric)]
    if retention:
        _refuse(
            "breakout.retention.encouragement",
            fn_name=fn_name,
            names=retention,
        )


ExclusionReason = Literal[
    "few_units",
    "no_control_arm",
    "no_treatment_arm",
    "nonpositive_mean",
    "missing_metric_observations",
    "zero_variance",
    "extreme_ratio",
    "estimation_failed",
    "prior_grid_truncated",
    "reference_not_normal",
]
_LIFT_GUARD_EXCLUSION_REASONS: Mapping[str, ExclusionReason] = {
    "non_positive_mean": "nonpositive_mean",
    "zero_variance": "zero_variance",
    "nonfinite_se": "extreme_ratio",
    "delta_method_unreliable": "extreme_ratio",
}


def _failure_exclusion_reason(failure: Any) -> ExclusionReason:
    """Exclude lift-guard failures by their stable reason; preserve other failures."""
    if failure.code != "estimation.engine.lift_guard":
        return "estimation_failed"
    return _LIFT_GUARD_EXCLUSION_REASONS[str(failure.context["reason"])]


"""Why a (segment, metric, method, arm) cell in a breakout came back as unavailable.

``few_units`` (n < 2, no ddof=1 variance), ``no_control_arm`` (nothing to
compare against -- the control row is missing, has fewer than 2 units, or the
pair never appeared in this segment's raw data at all), and ``no_treatment_arm``
(the control row is live but the treatment row is missing) are DESIGN-based:
they condition on arm counts, ancillary to the outcome, and are safe to keep in
an analysis. A control row dropped for an outcome-based reason passes that
reason to its treatment cells.
``nonpositive_mean`` (log(mean) undefined), ``zero_variance`` (both arms
degenerate), and ``extreme_ratio`` (log ratio too extreme for the delta
method) are OUTCOME-based: they truncate a tail and would bias a downstream
``tau^2``/``I^2`` estimate over segments if not accounted for (D7).
``estimation_failed`` marks a computation failure unrelated to a lift guard;
the original coded failure is retained by the decision computation.

``zero_variance`` is also reused, at a different granularity, by
:func:`increment.breakout.heterogeneity.segment_heterogeneity`: there it
tags a LIVE segment (``excluded is None`` here) whose sufficient
statistic or variance is simply unusable on ONE scale (relative or
absolute) of that function's own math, not a claim that both arms are
degenerate at the ``run_breakout`` level.

``prior_grid_truncated`` remains in the schema for existing serialized rows.
Posterior integration no longer has a fixed grid ceiling. A numerical
integration failure withholds ``shrunken`` rows as ``estimation_failed``;
the raw sibling rows stay live.

``reference_not_normal`` is likewise only ever produced by
:func:`~increment.breakout.heterogeneity.segment_heterogeneity`. On the
absolute scale it tags a withheld row this scale's interval cannot be
rebuilt for -- a one-sided row, a sequential row whose width is not a
critical value times a standard error, or a row whose additive sidecar
claims a t reference without the degrees of freedom to cut it at. A
sidecar that does carry its own Welch df is rebuilt on that reference,
not on a Normal one. A misrepresented row on the relative scale instead
raises, since its own stored interval could be reused verbatim once a
matching alpha is supplied.

On EITHER scale, it also tags a row whose sufficient statistics were
re-estimated by a BH/FCR family-selection correction, when the
requested alpha differs from that row's own corrected alpha:
rebuilding it at the requested, uncorrected alpha would silently undo
the correction. A family-corrected row whose own alpha already matches
the requested one needs no such withhold on that account -- it reuses
its stored interval verbatim on the relative scale, or, absent any
other ``reference_not_normal`` condition (e.g. being one-sided), is
built fresh at the (already-matching) requested alpha on the absolute
scale.
"""


def _validate_flat_binomial_row(row: Any, *, refusal_code: str) -> None:
    """Keep a flattened row's displayed interval and exact evidence coherent."""
    bset = row.binomial_set
    if row.reference_kind != "binomial":
        if bset is not None:
            _refuse(
                refusal_code,
                reason="binomial_set is present on a non-binomial reference row",
            )
        return
    if bset is None:
        _refuse(
            refusal_code,
            reason="reference_kind='binomial' row is missing its sufficient-count set",
        )
    expected_geometry = {
        "two-sided": "central",
        "greater": "lower_bound",
        "less": "upper_bound",
    }.get(row.alternative)
    if expected_geometry is not None and bset.geometry != expected_geometry:
        _refuse(
            refusal_code,
            reason=(
                f"alternative={row.alternative!r} implies geometry="
                f"{expected_geometry!r}, got {bset.geometry!r}"
            ),
        )
    if row.lift is None:
        if bset.point_available:
            _refuse(
                refusal_code,
                reason="binomial_set claims a point-available count pair with lift=None",
            )
        return
    if not bset.point_available:
        _refuse(
            refusal_code,
            reason="lift is finite but binomial_set has no available point (x_c == 0)",
        )
    from increment.estimation.binomial_rr import point_lift

    expected_value = point_lift(bset.x_c, bset.n_c, bset.x_t, bset.n_t)
    if expected_value is None or not math.isclose(
        row.lift.value, expected_value, rel_tol=0.0, abs_tol=1e-9
    ):
        _refuse(
            refusal_code,
            reason=(
                f"lift.value={row.lift.value!r} does not match the persisted counts' "
                f"empirical ratio ({expected_value!r})"
            ),
        )
    if row.lift.alpha != bset.alpha or row.lift.level != bset.level:
        _refuse(
            refusal_code,
            reason=(
                f"lift alpha/level ({row.lift.alpha!r}/{row.lift.level!r}) does not "
                f"match binomial_set ({bset.alpha!r}/{bset.level!r})"
            ),
        )
    if row.lift.lb != bset.lower or row.lift.ub != bset.upper:
        _refuse(
            refusal_code,
            reason=(
                f"lift bounds ({row.lift.lb!r}, {row.lift.ub!r}) do not match "
                f"binomial_set bounds ({bset.lower!r}, {bset.upper!r})"
            ),
        )


def _reject_sequential_mixed_authority(row: Any) -> None:
    """Reject fixed/joint sidecars on a checkpoint-backed sequential view."""
    fields = (
        "relative_confidence_set",
        "relative_unavailable_reason",
        "null_abs",
        "abs_diff",
        "abs_se",
        "abs_lb",
        "abs_ub",
        "abs_reference_kind",
        "abs_reference_df",
        "abs_alpha",
    )
    if any(getattr(row, field) is not None for field in fields):
        sequential_refuse(
            "source.invalid",
            "sequential view cannot carry fixed or joint authoritative fields",
        )


#: The persisted state a ``BreakoutEstimate`` shares with the ``LiftEstimate`` it was cut from.
_FAMILY_VIEW_FIELDS = (
    "metric",
    "group_id",
    "method",
    "method_role",
    "inference",
    "alternative",
    "preferred_direction",
    "null_lift",
    "null_abs",
    "dof",
    "reference_kind",
    "reference_df",
    "lift",
    "relative_confidence_set",
    "relative_unavailable_reason",
    "binomial_set",
    "delta_evidence",
    "estimand",
    "value_scale",
    "note",
    "abs_diff",
    "abs_se",
    "abs_lb",
    "abs_ub",
    "abs_reference_kind",
    "abs_reference_df",
    "abs_alpha",
    "absolute_error_code",
    "absolute_error_context",
    "relative_error_code",
    "relative_error_context",
    "prior_shrunk",
    "sampling_available",
    "sampling_reason_code",
    "sampling_reason_context",
    "posterior_available",
    "posterior_reason_code",
    "posterior_reason_context",
    "posterior_prob_favorable_reason_code",
    "posterior_model",
    "posterior_scale",
    "posterior_relative_model",
    "posterior_student_t_state",
    "posterior_estimate",
    "posterior_lb",
    "posterior_ub",
    "posterior_level",
    "posterior_alpha",
    "posterior_latent_mean",
    "posterior_latent_sd",
    "posterior_prob_favorable",
    "posterior_components",
    "prior_spec",
    "failure_code",
    "failure_context",
    "source_snapshot_id",
    "metric_type",
    "decision_scope_complete",
    "decision_scope_reason_code",
    "decision_scope_reason_context",
    "family_id",
    "multiplicity_status",
    "weight_diagnostics_available",
    "weight_diagnostics_reason_code",
    "weight_diagnostics_reason_context",
    "weight_definition",
    "weight_grain",
    "control_weight_ess",
    "treatment_weight_ess",
    "control_weight_max_share",
    "treatment_weight_max_share",
    "control_weight_n",
    "n_control",
    "n_treat",
    "mean_control",
    "mean_treat",
    "treatment_weight_n",
)


class BreakoutEstimate(_RowIdentity):
    """A lift estimate for ONE segment (dimension value) of a breakout.

    Carries the same identity fields as ``LiftEstimate`` (via
    ``_RowIdentity``) plus ``dimension``/``dimension_value`` to identify
    the segment and ``source`` to disambiguate the rare same-name,
    different-source case.

    ``reference_kind``/``reference_df`` preserve the source row's sampling
    reference through serialization. A Welch t reference can have ``dof=None``;
    it must not be reconstructed as a Normal interval.

    ``run_breakout`` returns one row per (segment, metric, method,
    non-control arm) cell, dense - an unestimable cell still gets a row,
    with ``lift=None`` and ``excluded`` naming why (see
    :data:`ExclusionReason`).

    ``low_reliability`` flags a real estimate whose control or
    treatment arm has fewer than ``reliability_floor`` units: a caveat on
    an approximate interval's coverage that leaves its verdict unchanged.

    Call ``.to_frame()`` on the :class:`BreakoutEstimates` this returns
    rather than constructing a plain ``list[BreakoutEstimate]``.
    """

    analysis_population: Literal["assigned", "triggered"] = "assigned"

    null_lift: float = Field(default=0.0, allow_inf_nan=False)
    preferred_direction: PreferredDirection | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    dof: float | None = None
    reference_kind: Literal["normal", "t", "sequential", "binomial"] = "normal"
    reference_df: float | None = None
    # Persisted sampling reference; dof remains for compatibility.
    family_axes: tuple[str, ...] | None = None
    family_q: float | None = None
    family_threshold: float | None = None
    family_procedure: Literal["e_bh", "bonferroni", "bh"] | None = None
    # Canonical procedure used by the retained family; absent in older payloads.
    # Which family corrected this row, at what FDR level, and that family's
    # own realized cutoff before capping at the nominal alpha. Mirrors
    # LiftEstimate's fields of the same name; see there for the cap.
    family_guarantee: Literal["finite_sample", "asymptotic_sequential"] | None = None
    family_nominal_alpha: float | None = None
    # Mirrors LiftEstimate: a sequential family's regime and nominal alpha.
    family_size: int | None = Field(default=None, ge=1)
    # Hypotheses in the correcting family (BH's m) where the family records it; None otherwise.
    dimension: str  # the breakout column name, e.g. "country"
    dimension_value: str  # the segment, e.g. "US"
    null_abs: float | None = Field(default=None, allow_inf_nan=False)
    source: str | None = None  # resolved FactSource name, when known
    lift: Estimate | None
    relative_confidence_set: RelativeConfidenceSet | None = None
    relative_unavailable_reason: RelativeUnavailableReason | None = None
    # None either for a genuinely excluded/unestimable cell (`excluded`
    # set) or for an admitted `reference_kind="binomial"` row with an
    # observed zero control count (`binomial_set` set, point unavailable
    # per `binomial_set.point_available`); see `_lift_or_excluded`.
    sequential_result: SequentialResult | None = None
    binomial_set: BinomialConfidenceSet | None = None
    # The count evidence of every conversion row the count rule routed to the delta method
    # (see LiftEstimate.delta_evidence); None for every other row.
    delta_evidence: DeltaConversionEvidence | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    estimand: str = "itt"
    value_scale: ValueScale = "relative"  # mirrors LiftEstimate.value_scale
    note: str | None = None  # guard fallbacks / suppression reasons / caveats
    abs_diff: float | None = Field(default=None, allow_inf_nan=False)
    abs_se: float | None = Field(default=None, allow_inf_nan=False)
    abs_lb: float | None = Field(default=None, allow_inf_nan=False)
    abs_ub: float | None = Field(default=None, allow_inf_nan=False)
    abs_reference_kind: Literal["normal", "t", "score"] | None = None
    abs_reference_df: float | None = Field(default=None, allow_inf_nan=False, gt=0)
    abs_alpha: float | None = Field(default=None, gt=0.0, lt=1.0, allow_inf_nan=False)
    # Mirrors LiftEstimate.abs_alpha: the central-equivalent alpha of abs_lb/abs_ub.
    excluded: ExclusionReason | None = None
    # Original declaration, separate from the updated posterior state.
    prior_spec: _StoredPrior = None
    # Historical prior-present marker; modern sampling/posterior availability fields
    # determine which inference products are available.
    prior_shrunk: bool = False
    # Mirrors LiftEstimate.population: the observed-only population of a ``missing="skip"``
    # metric; None = the segment's whole analysis population.
    population: str | None = Field(default=None, exclude_if=lambda v: v is None)

    @model_validator(mode="after")
    def _lift_or_excluded(self):
        """Exactly one of three states: excluded (neither lift nor a set),
        point-backed (lift set, no excluded), or -- exclusively for an
        admitted ``reference_kind="binomial"`` zero-control-count row --
        set-only (neither lift nor excluded, a typed ``binomial_set``
        with no available point). Never a bare lift=None/excluded=None
        claiming full-space availability, and never a set attached to a
        genuinely excluded row.
        """
        if self.sequential_result is not None and self.reference_kind != "sequential":
            from increment.sequential_state import sequential_refuse

            sequential_refuse("source.invalid", "fixed view cannot carry sequential evidence")
        if self.reference_kind == "sequential":
            _reject_sequential_mixed_authority(self)
            from increment.sequential_state import sequential_refuse

            if self.sequential_result is None:
                sequential_refuse(
                    "continuation.legacy", "sequential view lost its exact checkpoint"
                )
            require_public_laws(
                (self.sequential_result.checkpoint.model,), "BreakoutEstimate replay"
            )
            if self.lift != display_estimate(self.sequential_result):
                sequential_refuse(
                    "source.invalid", "view point or interval differs from its stopped state"
                )
            require_selected_widening(
                self.sequential_result,
                discovery=self.discovery,
                family_threshold=self.family_threshold,
                family_nominal_alpha=self.family_nominal_alpha,
            )
            cp = self.sequential_result.checkpoint
            if (cp.model.law in ASYMPTOTIC_LAWS) != (self.inference == "asymptotic_mean"):
                sequential_refuse(
                    "source.invalid", "displayed validity regime differs from its checkpoint"
                )
            if (self.metric, self.group_id, self.estimand, self.alternative, self.null_lift) != (
                cp.cell.metric,
                cp.cell.group_id,
                cp.cell.estimand,
                cp.cell.alternative,
                float(cp.cell.null_lift),
            ):
                sequential_refuse(
                    "source.invalid", "view hypothesis differs from its certified checkpoint"
                )
            if self.excluded is not None or self.binomial_set is not None:
                sequential_refuse(
                    "source.invalid",
                    "certified sequential abstention belongs in its confidence geometry",
                )
            if cp.cell.segment != ((self.dimension, self.dimension_value),):
                sequential_refuse(
                    "source.invalid", "breakout segment differs from its certified checkpoint"
                )
            return self
        if self.excluded is not None:
            if (
                self.lift is not None
                or self.binomial_set is not None
                or self.relative_confidence_set is not None
                or self.relative_unavailable_reason is not None
            ):
                _refuse(
                    "breakout.breakout.exactly_one_lift",
                    reason="excluded is set; lift and binomial_set must both be None",
                )
            return self
        if _validate_joint_relative_row(self):
            return self
        if self.lift is None:
            if self.reference_kind != "binomial" or self.binomial_set is None:
                _refuse(
                    "breakout.breakout.exactly_one_lift",
                    reason="lift is None outside a retained confidence-set or binomial point-unavailable case",
                )
            if self.binomial_set.point_available:
                _refuse(
                    "breakout.breakout.exactly_one_lift",
                    reason="binomial_set claims a point-available count pair with lift=None",
                )
        elif self.reference_kind == "binomial" and self.binomial_set is None:
            _refuse(
                "breakout.breakout.exactly_one_lift",
                reason="reference_kind='binomial' row is missing its sufficient-count set",
            )
        _validate_flat_binomial_row(
            self,
            refusal_code="breakout.breakout.exactly_one_lift",
        )
        _validate_delta_evidence(self)
        return self

    def require_lift(self) -> Estimate:
        """Return the finite point estimate or refuse for excluded/set-only rows."""
        if self.lift is None:
            _refuse("breakout.breakout.point_unavailable")
        return self.lift

    def stat_sig(self) -> bool | None:
        """Whether this cell's own interval excludes its own null; ``None`` for an
        excluded or failed cell. Sequential cells use their retained confidence-sequence
        verdict. The same verdict ``LiftEstimate.stat_sig()`` and the readout frame report."""
        return row_stat_sig(self)

    def decision_available(self, *, verdict: bool | None = None) -> bool:
        """Whether this cell carries a usable decision construction; see
        :func:`row_decision_available`."""
        return row_decision_available(self, verdict=verdict)

    def construction_cause(self) -> str | None:
        """The recorded reason this cell has no decision construction, if any; see
        :func:`row_construction_cause`."""
        return row_construction_cause(self)

    def rejection_side(self) -> RejectionSide | None:
        """The side of its null this cell's significant result lies on; ``None``
        exactly when ``stat_sig()`` is not True. The same rule as
        ``LiftEstimate.rejection_side()``."""
        return row_rejection_side(self)

    def metric_rejection_side(self) -> RejectionSide | None:
        """The side of this cell's rejection in the metric's preference order, for
        direction; see ``LiftEstimate.metric_rejection_side()``."""
        return metric_rejection_side(self)

    def control_sign(self) -> Literal[-1, 0, 1] | None:
        """The ratio control sign that orients this cell's rejection; see
        ``LiftEstimate.control_sign()``."""
        return row_control_sign(self)

    def p_value(self) -> float | None:
        """This cell's prior-free sampling p-value against its own null, or
        ``None`` for an excluded or failed cell; see ``LiftEstimate.p_value()``."""
        return row_p_value(self)

    def _family_view(self) -> LiftEstimate | None:
        """The ``LiftEstimate`` this cell was cut from, which exploratory-family evidence and
        FCR reissue read; ``None`` for an excluded cell, which carries no estimate."""
        if self.excluded is not None:
            return None
        joint = (
            self.relative_confidence_set is not None or self.relative_unavailable_reason is not None
        )
        scalar_wald = self.reference_kind in ("normal", "t") and not joint
        return LiftEstimate(
            **{name: getattr(self, name) for name in _FAMILY_VIEW_FIELDS},
            scale="log" if scalar_wald else "linear",
        )

    low_reliability: bool = False
    n_treat: float | None = None
    n_control: float | None = None
    winsor_lower_percentile: float | None = None
    winsor_upper_percentile: float | None = None
    winsor_lower_bound: float | None = None
    winsor_upper_bound: float | None = None
    winsor_control_n: int | None = None
    winsor_control_n_lower: int | None = None
    winsor_control_n_upper: int | None = None
    winsor_treatment_n: int | None = None
    winsor_treatment_n_lower: int | None = None
    winsor_treatment_n_upper: int | None = None
    role: str | None = None
    # Always "exploratory" from run_breakout()/readouts.breakout(): plan roles are not
    # meaningful per segment. Optional for compatibility with rows built without a role.
    discovery: bool | None = None
    # Whether this (metric, arm, segment) cell survived the call-wide BH/e-BH selection
    # (`correction="bh"`); None for "none"/"bonferroni" rows and untested excluded cells. This is
    # family selection, not stat_sig: select_family's `fcr_alpha = min(realized, nominal_alpha)`
    # cap can leave a selected cell's interval containing the null.
    policy_name: Literal["compiled_plan", "default_exploratory"] = "default_exploratory"
    # Which policy source produced this row. Standalone calls use the named
    # lightweight default; readouts.breakout stamps its compiled-plan boundary.

    _infer_reference: ClassVar[Any] = model_validator(mode="before")(
        _infer_reference_from_legacy_dof
    )
    _check_reference: ClassVar[Any] = model_validator(mode="after")(_validate_reference_fields)

    _check_absolute_reference: ClassVar[Any] = model_validator(mode="after")(
        _validate_absolute_reference_fields
    )

    def __repr__(self) -> str:
        """Compact display for a breakout cell, retaining its segment and interval."""
        from increment.estimation.results import _selection_qualification

        if self.sequential_result is not None:
            value = "unavailable" if self.lift is None else f"{self.lift.value:+.4g}"
            interval = ", ".join(
                _sequential_display_parts(
                    self.sequential_result, point_available=self.lift is not None
                )
            )
        elif self.relative_confidence_set is not None:
            region = self.relative_confidence_set
            value = "unavailable" if self.lift is None else f"{self.lift.value:+.4g}"
            interval = f"relative_set={region.geometry}:{region.intervals!r}"
            if region.reason is not None:
                interval += f", confidence_set_reason={region.reason!r}"
            if self.lift is None and region.point_unavailable_reason is not None:
                interval += f", point_unavailable_reason={region.point_unavailable_reason!r}"
        elif self.binomial_set is not None:
            bounds = self.binomial_set
            value = "unavailable" if self.lift is None else f"{self.lift.value:+.4g}"
            interval = (
                f"interval=({bounds.lower:+.4g}, "
                f"{'+inf' if bounds.upper is None else f'{bounds.upper:+.4g}'})"
            )
        elif self.lift is None:
            value = "unavailable"
            interval = "interval=unavailable"
        else:
            value = f"{self.lift.value:+.4g}"
            lower = (
                "-inf"
                if self.lift.open_side == "lower"
                else ("unavailable" if self.lift.lb is None else f"{self.lift.lb:+.4g}")
            )
            upper = (
                "+inf"
                if self.lift.open_side == "upper"
                else ("unavailable" if self.lift.ub is None else f"{self.lift.ub:+.4g}")
            )
            interval = f"interval=({lower}, {upper})"

        details = [
            f"metric={self.metric!r}",
            f"dimension={self.dimension!r}",
            f"dimension_value={self.dimension_value!r}",
            f"group={self.group_id!r}",
            f"method={self.method!r}",
            f"role={self.method_role!r}",
            f"population={self.analysis_population!r}",
            f"estimand={self.estimand!r}",
            f"scale={self.value_scale!r}",
            f"inference={self.inference!r}",
            f"value={value} ({self.value_scale})",
            interval,
        ]
        route = conversion_route_label(self)
        if route is not None:
            details.append(f"route={route!r}")
        if self.relative_unavailable_reason is not None:
            details.append(f"relative_unavailable_reason={self.relative_unavailable_reason!r}")
        if self.abs_diff is not None:
            details.append(f"abs_diff={self.abs_diff:+.4g}")
        if self.abs_lb is not None or self.abs_ub is not None:
            lower = "-inf" if self.abs_lb is None else f"{self.abs_lb:+.4g}"
            upper = "+inf" if self.abs_ub is None else f"{self.abs_ub:+.4g}"
            details.append(f"abs_interval=({lower}, {upper})")
        if self.failure_code is not None:
            details.append(f"failure={self.failure_code!r}")
            if self.reason is not None:
                details.append(f"reason={self.reason!r}")
        elif self.excluded is not None:
            details.append(f"unavailable={self.excluded!r}")
        if self.discovery is not None:
            details.append(f"discovery={self.discovery!r}")
        qualification = _selection_qualification(self)
        if qualification is not None:
            details.append(f"selection_qualification={qualification!r}")

        if self.low_reliability:
            details.append("low_reliability=True")
        return f"BreakoutEstimate({', '.join(details)})"

    __str__ = __repr__

    def __repr_args__(self) -> list[tuple[str, object]]:
        """Give Rich a compact row summary instead of the full persisted model."""
        return [
            ("metric", self.metric),
            ("dimension", self.dimension),
            ("dimension_value", self.dimension_value),
            ("group", self.group_id),
            ("population", self.analysis_population),
            ("scale", self.value_scale),
            ("summary", self.__repr__()),
        ]

    @property
    def winsor_control_fraction_lower(self) -> float | None:
        if self.winsor_control_n is None or self.winsor_control_n_lower is None:
            return None
        return self.winsor_control_n_lower / self.winsor_control_n

    @property
    def winsor_control_fraction_upper(self) -> float | None:
        if self.winsor_control_n is None or self.winsor_control_n_upper is None:
            return None
        return self.winsor_control_n_upper / self.winsor_control_n

    @property
    def winsor_treatment_fraction_lower(self) -> float | None:
        if self.winsor_treatment_n is None or self.winsor_treatment_n_lower is None:
            return None
        return self.winsor_treatment_n_lower / self.winsor_treatment_n

    @property
    def winsor_treatment_fraction_upper(self) -> float | None:
        if self.winsor_treatment_n is None or self.winsor_treatment_n_upper is None:
            return None
        return self.winsor_treatment_n_upper / self.winsor_treatment_n


# Which day-axis view produced the moments passed to run_daily/
# run_daily_lift; governs the retention guard and emitted ds_basis.
DayAxisView = Literal["daily", "asof", "cohort"]


def _copy_common_fields(source: LiftEstimate, /, **overrides: Any) -> dict[str, Any]:
    """Extract the `_RowIdentity` fields plus every other field
    BreakoutEstimate/DailyLiftEstimate mirror from a LiftEstimate-shaped
    source, as a kwargs dict ready for the target model's constructor.
    `overrides` wins over the copied value for any key present in both,
    and may also add keys `_copy_common_fields` itself doesn't copy
    (e.g. BreakoutEstimate's winsor_* sidecar).
    """
    copied = {
        "metric": source.metric,
        "group_id": source.group_id,
        "method": source.method,
        "method_role": source.method_role,
        "inference": source.inference,
        "alternative": source.alternative,
        "preferred_direction": source.preferred_direction,
        "null_lift": source.null_lift,
        "dof": source.dof,
        "reference_kind": source.reference_kind,
        "reference_df": source.reference_df,
        "family_axes": source.family_axes,
        "family_q": source.family_q,
        "family_threshold": source.family_threshold,
        "family_procedure": source.family_procedure,
        "family_guarantee": source.family_guarantee,
        "family_nominal_alpha": source.family_nominal_alpha,
        "null_abs": source.null_abs,
        "lift": source.lift,
        "relative_confidence_set": source.relative_confidence_set,
        "relative_unavailable_reason": source.relative_unavailable_reason,
        "sequential_result": source.sequential_result,
        "binomial_set": source.binomial_set,
        "prior_spec": source.prior_spec,
        "posterior_components": source.posterior_components,
        "estimand": source.estimand,
        "value_scale": source.value_scale,
        "note": source.note,
        "abs_diff": source.abs_diff,
        "abs_se": source.abs_se,
        "abs_lb": source.abs_lb,
        "abs_ub": source.abs_ub,
        "abs_reference_kind": source.abs_reference_kind,
        "abs_reference_df": source.abs_reference_df,
        "abs_alpha": source.abs_alpha,
        "delta_evidence": source.delta_evidence,
    }
    copied.update({name: getattr(source, name) for name in _RowIdentity.model_fields})
    copied["analysis_population"] = source.analysis_population
    copied.update(overrides)
    return copied


class EstimateList[M: BaseModel](list[M]):
    """A ``list`` subclass that carries its element model as a class
    attribute (``_model``), so :meth:`to_frame` resolves the right schema
    even when the instance holds zero elements.

    Slicing and concatenation (``results[1:3]``, ``results + other``)
    preserve the subclass; a list comprehension over the results does
    not - use :func:`to_frame` directly with an explicit ``model=`` for
    that case.

    Scope metadata is bound at construction and cannot be replaced or removed.
    """

    _model: ClassVar[type[BaseModel]]
    _summary_columns: ClassVar[tuple[str, ...] | None] = None
    _default_backend: Backend | None

    def __init__(
        self,
        rows=(),
        *,
        metadata: ReadoutMetadata | None = None,
        source=None,
        sequential_snapshot=None,
        default_backend: Backend | None = None,
        envelope_view: Literal["daily", "asof"] | None = None,
        completion_policy: bool = False,
    ):
        from increment.estimation.readout_types import validate_collection

        super().__init__(rows)
        metadata = self._current_metadata(metadata)
        self._metadata = metadata
        self.source = source
        self.sequential_snapshot = sequential_snapshot
        self._default_backend = default_backend
        self._envelope_view = envelope_view
        self._envelope_completion_policy = completion_policy
        self._persisted_cells = None
        validate_collection(self, metadata)

    def _current_metadata(self, metadata: ReadoutMetadata | None) -> ReadoutMetadata | None:
        """``metadata`` with any earlier key of a row's cell replaced by its current key."""
        return metadata

    @property
    def metadata(self) -> ReadoutMetadata | None:
        return self._metadata

    @metadata.setter
    def metadata(self, value) -> None:
        self._mutation("metadata_set")

    @metadata.deleter
    def metadata(self) -> None:
        self._mutation("metadata_delete")

    def __reduce_ex__(self, protocol):
        from increment.estimation.readout_types import _restore_collection

        return _restore_collection, (
            type(self),
            tuple(self),
            self.metadata,
            self.source,
            self.sequential_snapshot,
            self._default_backend,
            self._envelope_view,
            self._envelope_completion_policy,
            self._persisted_cells,
        )

    def model_dump_json(self):
        from increment.estimation.readout_types import dump_collection

        return dump_collection(self)

    def filter(self, predicate):
        from increment.estimation.readout_types import partial_metadata

        persisted = self._persisted_cells
        rows = []
        selected_cells = [] if persisted is not None else None
        for index, row in enumerate(self):
            if predicate(row):
                rows.append(row)
                if persisted is not None and selected_cells is not None:
                    selected_cells.append(persisted[index])
        collection = type(self)(
            rows,
            metadata=partial_metadata(self.metadata, rows, "filter"),
            source=self.source,
            sequential_snapshot=self.sequential_snapshot,
            default_backend=self._default_backend,
            envelope_view=self._envelope_view,
            completion_policy=self._envelope_completion_policy,
        )
        if selected_cells is not None:
            collection._persisted_cells = tuple(selected_cells)
        return collection

    def concat(self, other):
        from increment.estimation.readout_types import concat_collection

        return concat_collection(self, other)

    def _has_readout_cells(self) -> bool:
        return self._model in (LiftEstimate, BreakoutEstimate, DailyMetricValue, DailyLiftEstimate)

    def __repr__(self) -> str:
        from increment._interpretation import interpret_readout, render_readout_text

        if self.metadata is None or not self._has_readout_cells():
            return super().__repr__()
        return render_readout_text(interpret_readout(self, self.metadata))

    __str__ = __repr__

    def to_frame(
        self,
        backend: Backend | None = None,
        columns: Sequence[str] | Literal["summary"] | None = None,
    ) -> IntoDataFrame:
        """Convert this list to a native frame; defaulting to its input backend."""
        backend = default_frame_backend(backend or getattr(self, "_default_backend", None))

        from increment.breakout.projection import summary_columns, to_frame, with_readout_evidence

        selected_columns = summary_columns(self._model) if columns == "summary" else columns

        native = to_frame(self, model=self._model, backend=backend, columns=selected_columns)
        if selected_columns is not None:
            selected_columns = nw.from_native(native, eager_only=True).columns
        if not self._has_readout_cells():
            frame = nw.from_native(native, eager_only=True).with_columns(
                nw.lit(None if self.metadata is None else self.metadata.partial).alias(
                    "view_partial"
                )
            )
            result = cast(Any, frame.to_native())
            if backend == "pandas":
                import pandas as pd

                result["view_partial"] = pd.array(
                    [None if self.metadata is None else self.metadata.partial] * len(result),
                    dtype="boolean",
                )
            return result
        native = cast(Any, with_readout_evidence(native, self, self.metadata, backend=backend))
        if selected_columns is not None:
            selected = [*selected_columns, "view_partial"]
            if backend == "pandas":
                return native.loc[:, selected]
            return nw.from_native(native, eager_only=True).select(selected).to_native()
        return native

    @overload
    def __getitem__(self, key: SupportsIndex) -> M: ...
    @overload
    def __getitem__(self, key: slice) -> EstimateList[M]: ...
    def __getitem__(self, key: SupportsIndex | slice) -> M | EstimateList[M]:
        result = super().__getitem__(key)
        if isinstance(key, slice):
            from increment.estimation.readout_types import partial_metadata

            collection = type(self)(
                result,
                metadata=partial_metadata(self.metadata, result, "slice"),
                source=self.source,
                sequential_snapshot=self.sequential_snapshot,
                default_backend=self._default_backend,
                envelope_view=self._envelope_view,
                completion_policy=self._envelope_completion_policy,
            )
            if self._persisted_cells is not None:
                collection._persisted_cells = tuple(
                    self._persisted_cells[index] for index in range(*key.indices(len(self)))
                )
            return collection
        return cast("M", result)

    def __add__(self, other):
        return self.concat(other)

    def _mutation(self, operation):
        from increment.estimation.readout_types import refuse_readout

        refuse_readout(
            "readout.collection.mutation_unsupported",
            operation=operation,
            model=type(self).__name__,
        )

    def append(self, value):
        self._mutation("append")

    def extend(self, values):
        self._mutation("extend")

    def insert(self, index, value):
        self._mutation("insert")

    def pop(self, index=-1):
        self._mutation("pop")

    def remove(self, value):
        self._mutation("remove")

    def clear(self):
        self._mutation("clear")

    def reverse(self):
        self._mutation("reverse")

    def sort(self, *args, **kwargs):
        self._mutation("sort")

    def __setitem__(self, key, value):
        self._mutation("item_set")

    def __delitem__(self, key):
        self._mutation("item_delete")

    def __iadd__(self, value):
        self._mutation("iadd")

    def __imul__(self, value):
        self._mutation("imul")


def _unavailable_interval_reason(value: Estimate | None) -> str | None:
    """The refusal code for a present mean whose log-scale interval is unrepresentable."""
    if value is None or value.lb is not None or value.ub is not None:
        return None
    return "readout.cell.interval_not_representable"


class DailyMetricValue(CodedModel, BaseModel):
    """One arm's absolute metric mean (with CI) for ONE day.

    The time-series counterpart to a plain arm-level mean - what plots
    on a per-day chart of the raw value, as opposed to the *relative*
    lift between arms (see :class:`DailyLiftEstimate`). Produced by
    :func:`run_daily` directly from one ``daily_group_summary`` row.

    ``dimension``/``dimension_value``/``source`` are populated together
    when :func:`run_daily` is given a ``dimension``, and ``None``
    otherwise.

    ``ds_basis`` says what ``ds`` indexes: ``"calendar"`` (default) is
    an observation date; ``"cohort"`` means ``ds`` is the unit's own
    exposure date, how a retention series is conventionally indexed.

    Call ``.to_frame()`` on the :class:`DailyMetricValues` this function
    returns rather than constructing a plain list.
    """

    model_config = ConfigDict(frozen=True)

    analysis_population: Literal["assigned", "triggered"] = "assigned"
    source_snapshot_id: str | None = None
    #: The declared ``Metric.type`` behind ``metric``; None when unknown (see ``LiftEstimate``).
    metric_type: MetricType | None = Field(default=None, exclude_if=lambda value: value is None)
    decision_scope_complete: bool | None = None
    decision_scope_reason_code: str | None = None
    decision_scope_reason_context: Mapping[str, object] | None = None
    ds: date
    metric: str
    group_id: str
    value: Estimate | None  # absolute mean; CI: exp of the log-scale Wald interval
    value_scale: Literal["absolute"] = "absolute"
    unavailable: ExclusionReason | None = None
    n: int
    ds_basis: Literal["calendar", "cohort"] = "calendar"
    dimension: str | None = None  # the breakout column name, e.g. "country"
    dimension_value: str | None = None  # the segment, e.g. "US"
    source: str | None = None  # resolved FactSource name, when known
    #: The refusal code for a present mean whose log-scale interval has no bounds.
    interval_unavailable_reason: Literal["readout.cell.interval_not_representable"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def _value_or_unavailable(self):
        if (self.value is None) == (self.unavailable is None):
            _refuse("breakout.daily_metric.exactly_one_value")
        if self.decision_scope_reason_context is not None:
            from increment._canonical import canonical_json_bytes
            from increment._immutable import _FrozenMapping

            def freeze(value):
                if isinstance(value, Mapping):
                    frozen = _FrozenMapping({key: freeze(item) for key, item in value.items()})
                    canonical_json_bytes(dict(frozen))
                    return frozen
                if isinstance(value, (tuple, list)):
                    return tuple(freeze(item) for item in value)
                return value

            object.__setattr__(
                self, "decision_scope_reason_context", freeze(self.decision_scope_reason_context)
            )
        if self.interval_unavailable_reason != _unavailable_interval_reason(self.value):
            _refuse("breakout.daily_metric.interval_reason_mismatch")
        return self

    def __setstate__(self, state: dict[str, object]) -> None:
        # A value pickled before ``value_scale`` or the interval reason was a field has no entry.
        dict_state = cast("dict[str, object]", state["__dict__"])
        dict_state.setdefault("value_scale", "absolute")
        dict_state.setdefault(
            "interval_unavailable_reason",
            _unavailable_interval_reason(cast("Estimate | None", dict_state.get("value"))),
        )
        super().__setstate__(state)


class DailyLiftEstimate(_RowIdentity):
    """A relative lift estimate for ONE day of a daily time series.

    Carries the same identity fields as :class:`BreakoutEstimate` and
    :class:`~increment.estimation.results.LiftEstimate` (via
    ``_RowIdentity``) plus ``ds`` to identify which day's slice of
    moments produced it.

    ``estimand``/``value_scale``/``note`` mirror :class:`BreakoutEstimate`'s
    fields of the same name.
    ``ds`` retains calendar dates, numeric day indices, or structured string
    labels for as-of frame readouts.
    ``low_reliability`` marks a real estimate whose control or
    treatment arm has fewer than ``reliability_floor`` units that day; it is
    a caveat and leaves the verdict unchanged.

    ``dimension``/``dimension_value``/``source`` are populated together
    when :func:`run_daily_lift` is given a ``dimension``, and ``None``
    otherwise. ``ds_basis`` - see :class:`DailyMetricValue`.
    """

    analysis_population: Literal["assigned", "triggered"] = "assigned"
    prior_spec: _StoredPrior = None
    dof: float | None = None
    reference_kind: Literal["normal", "t", "sequential", "binomial"] = "normal"
    reference_df: float | None = None
    ds: date | datetime | str | int | float
    lift: Estimate | None
    relative_confidence_set: RelativeConfidenceSet | None = None
    relative_unavailable_reason: RelativeUnavailableReason | None = None
    unavailable: ExclusionReason | None = None
    # None either for a genuinely unavailable cell (`unavailable` set) or
    # for an admitted `reference_kind="binomial"` row with an observed
    # zero control count (`binomial_set` set, point unavailable per
    # `binomial_set.point_available`); see `_lift_or_unavailable`.
    sequential_result: SequentialResult | None = None
    binomial_set: BinomialConfidenceSet | None = None
    # The count evidence of every conversion row the count rule routed to the delta method
    # (see LiftEstimate.delta_evidence); None for every other row.
    delta_evidence: DeltaConversionEvidence | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    # Sufficient counts/method for every exact-binomial-estimated row
    # (point-backed or not); None for every other row.
    estimand: str = "itt"  # "itt" | "compliance" | "late" (mirrors LiftEstimate)
    preferred_direction: PreferredDirection | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    value_scale: ValueScale = "relative"  # mirrors LiftEstimate.value_scale
    note: str | None = None  # guard fallbacks / suppression reasons / caveats
    ds_basis: Literal["calendar", "cohort"] = "calendar"
    dimension: str | None = None  # the breakout column name, e.g. "country"
    dimension_value: str | None = None  # the segment, e.g. "US"
    source: str | None = None  # resolved FactSource name, when known
    low_reliability: bool = False
    role: RowRole | None = None
    # The declared-plan role this day/as-of cell was estimated under (drives the per-cell
    # alpha split), or "exploratory" for an added metric. None when no plan was declared.
    null_lift: float = Field(default=0.0, allow_inf_nan=False)
    null_abs: float | None = Field(default=None, allow_inf_nan=False)
    # The shifted null carried by the procedure that produced this row. Exactly
    # one axis is meaningful for a given procedure; unavailable rows retain it.
    abs_diff: float | None = Field(default=None, allow_inf_nan=False)
    abs_se: float | None = Field(default=None, allow_inf_nan=False)
    abs_lb: float | None = Field(default=None, allow_inf_nan=False)
    abs_ub: float | None = Field(default=None, allow_inf_nan=False)
    abs_reference_kind: Literal["normal", "t", "score"] | None = None
    abs_reference_df: float | None = Field(default=None, allow_inf_nan=False, gt=0)
    abs_alpha: float | None = Field(default=None, gt=0.0, lt=1.0, allow_inf_nan=False)
    # Mirrors LiftEstimate.abs_alpha: the central-equivalent alpha of abs_lb/abs_ub.
    # Additive evidence for null_abs decisions. None when that sidecar is
    # unavailable; never reconstructed from the relative interval.
    policy_name: Literal["compiled_plan", "default_exploratory"] = "default_exploratory"
    # Output provenance for the lightweight standalone default versus the
    # compiled policy an experiment run supplies.

    n_treat: int | None = None
    n_control: int | None = None
    discovery: bool | None = None
    family_axes: tuple[str, ...] | None = None
    family_q: float | None = None
    family_procedure: Literal["e_bh", "bonferroni", "bh"] | None = None
    family_threshold: float | None = None
    family_guarantee: Literal["finite_sample", "asymptotic_sequential"] | None = None
    family_nominal_alpha: float | None = None
    # Hypotheses in the row's registered family where the family records it; None otherwise,
    # and then left out of saved rows, as rows saved before the field were.
    family_size: int | None = Field(default=None, ge=1, exclude_if=lambda v: v is None)
    # Mirrors LiftEstimate.population: the observed-only population of a ``missing="skip"``
    # metric; None = the slice's whole analysis population.
    population: str | None = Field(default=None, exclude_if=lambda v: v is None)

    @field_serializer("ds", when_used="json")
    def _serialize_day_axis(self, value: date | datetime | str | int | float) -> object:
        if isinstance(value, datetime):
            return {"datetime": value.isoformat()}
        if isinstance(value, str):
            return {"label": value}
        return value

    @field_validator("ds", mode="before")
    @classmethod
    def _deserialize_day_axis(cls, value: Any, info: ValidationInfo) -> Any:
        if isinstance(value, Mapping):
            if set(value) == {"label"} and isinstance(value["label"], str):
                return value["label"]
            if set(value) == {"datetime"} and isinstance(value["datetime"], str):
                return datetime.fromisoformat(value["datetime"])
        if info.mode == "json" and isinstance(value, str):
            return date.fromisoformat(value)
        return value

    _infer_reference: ClassVar[Any] = model_validator(mode="before")(
        _infer_reference_from_legacy_dof
    )
    _check_reference: ClassVar[Any] = model_validator(mode="after")(_validate_reference_fields)
    _check_absolute_reference: ClassVar[Any] = model_validator(mode="after")(
        _validate_absolute_reference_fields
    )

    @model_validator(mode="after")
    def _lift_or_unavailable(self):
        if self.sequential_result is not None and self.reference_kind != "sequential":
            from increment.sequential_state import sequential_refuse

            sequential_refuse("source.invalid", "fixed view cannot carry sequential evidence")
        if self.reference_kind == "sequential":
            from increment.sequential_state import sequential_refuse

            if (
                self.sequential_result is None
                and self.analysis_population == "triggered"
                and self.failure_code == "readout.cell.unsupported_request"
                and (self.failure_context or {}).get("reason")
                in ("triggered_chain_uncommitted", "triggered_uptake_unsupported")
                and self.sampling_available is False
                and self.lift is None
                and self.decision_scope_complete is False
            ):
                return self

            if self.sequential_result is None:
                sequential_refuse(
                    "continuation.legacy", "sequential view lost its exact checkpoint"
                )
            require_public_laws(
                (self.sequential_result.checkpoint.model,), "DailyLiftEstimate replay"
            )
            if self.analysis_population != self.sequential_result.checkpoint.population:
                sequential_refuse("source.invalid", "view and checkpoint populations disagree")
            if self.lift != display_estimate(self.sequential_result):
                sequential_refuse(
                    "source.invalid", "view point or interval differs from its stopped state"
                )
            require_selected_widening(
                self.sequential_result,
                discovery=self.discovery,
                family_threshold=self.family_threshold,
                family_nominal_alpha=self.family_nominal_alpha,
            )
            _reject_sequential_mixed_authority(self)
            cp = self.sequential_result.checkpoint
            if (cp.model.law in ASYMPTOTIC_LAWS) != (self.inference == "asymptotic_mean"):
                sequential_refuse(
                    "source.invalid", "displayed validity regime differs from its checkpoint"
                )
            if (self.metric, self.group_id, self.estimand, self.alternative, self.null_lift) != (
                cp.cell.metric,
                cp.cell.group_id,
                cp.cell.estimand,
                cp.cell.alternative,
                float(cp.cell.null_lift),
            ):
                sequential_refuse(
                    "source.invalid", "view hypothesis differs from its certified checkpoint"
                )
            if self.unavailable is not None or self.binomial_set is not None:
                sequential_refuse(
                    "source.invalid",
                    "certified sequential abstention belongs in its confidence geometry",
                )
            return self
        if self.unavailable is not None:
            if (
                self.lift is not None
                or self.relative_confidence_set is not None
                or self.binomial_set is not None
                or self.relative_unavailable_reason is not None
            ):
                _refuse("breakout.daily_lift.exactly_one_unavailable")
            return self
        if _validate_joint_relative_row(self):
            return self
        if self.lift is None:
            if (
                self.reference_kind != "binomial"
                or self.binomial_set is None
                or self.binomial_set.point_available
            ):
                _refuse("breakout.daily_lift.exactly_one_unavailable")
        _validate_flat_binomial_row(
            self,
            refusal_code="breakout.daily_lift.exactly_one_unavailable",
        )
        _validate_delta_evidence(self)
        return self

    def __setstate__(self, state: dict[str, object]) -> None:
        # A day row pickled before ``family_size`` was a field has no entry for it.
        cast("dict[str, object]", state["__dict__"]).setdefault("family_size", None)
        super().__setstate__(state)

    def require_lift(self) -> Estimate:
        """Return the finite point estimate or refuse for an unavailable row."""
        if self.lift is None:
            _refuse("breakout.daily_lift.point_unavailable")
        return self.lift

    def _require_sampling_marker(self) -> None:
        """A live fixed-horizon day cell that never recorded whether its sampling
        reference was persisted is refused rather than guessed."""
        if (
            self.failure_code is None
            and self.sequential_result is None
            and self.sampling_available is None
        ):
            from increment.estimation.readout_types import refuse_legacy_sampling

            refuse_legacy_sampling(self)

    def stat_sig(self) -> bool | None:
        """Whether this day's own interval excludes its own null; ``None`` for a
        cell with no usable sampling evidence. The same verdict
        ``LiftEstimate.stat_sig()`` and the readout frame report."""
        self._require_sampling_marker()
        return row_stat_sig(self)

    def decision_available(self, *, verdict: bool | None = None) -> bool:
        """Whether this day carries a usable decision construction; see
        :func:`row_decision_available`."""
        self._require_sampling_marker()
        return row_decision_available(self, verdict=verdict)

    def construction_cause(self) -> str | None:
        """The recorded reason this day has no decision construction, if any; see
        :func:`row_construction_cause`."""
        self._require_sampling_marker()
        return row_construction_cause(self)

    def rejection_side(self) -> RejectionSide | None:
        """The side of its null this day's significant result lies on; ``None``
        exactly when ``stat_sig()`` is not True. The same rule as
        ``LiftEstimate.rejection_side()``."""
        self._require_sampling_marker()
        return row_rejection_side(self)

    def metric_rejection_side(self) -> RejectionSide | None:
        """The side of this day's rejection in the metric's preference order, for
        direction; see ``LiftEstimate.metric_rejection_side()``."""
        self._require_sampling_marker()
        return metric_rejection_side(self)

    def control_sign(self) -> Literal[-1, 0, 1] | None:
        """The ratio control sign that orients this day's rejection; see
        ``LiftEstimate.control_sign()``."""
        self._require_sampling_marker()
        return row_control_sign(self)

    def p_value(self) -> float | None:
        """This day's prior-free sampling p-value against its own null, or
        ``None`` with no usable sampling evidence; see ``LiftEstimate.p_value()``."""
        self._require_sampling_marker()
        return row_p_value(self)

    def _interval_display_parts(self) -> list[str]:
        from increment._display import format_coverage, format_interval

        parts: list[str] = []
        if self.sequential_result is not None:
            parts.extend(
                _sequential_display_parts(
                    self.sequential_result, point_available=self.lift is not None
                )
            )
        elif self.relative_confidence_set is not None:
            confidence_set = self.relative_confidence_set
            if confidence_set.geometry == "unavailable":
                parts.append("interval=unavailable relative")
                parts.append(f"geometry={confidence_set.geometry!r}")
                if confidence_set.reason is not None:
                    parts.append(f"reason={confidence_set.reason!r}")
            else:
                geometry = (
                    " ∪ ".join(
                        format_interval(lower, upper) for lower, upper in confidence_set.intervals
                    )
                    or "∅"
                )
                parts.append(f"interval={geometry} relative")
                parts.append(f"geometry={confidence_set.geometry!r}")
            if self.lift is None and confidence_set.point_unavailable_reason is not None:
                parts.append(f"point_reason={confidence_set.point_unavailable_reason!r}")
            parts.append(
                f"confidence={format_coverage(1 - confidence_set.alpha, confidence_set.alpha)}"
            )
        elif self.binomial_set is not None:
            bounds = self.binomial_set
            parts.append(f"interval={format_interval(bounds.lower, bounds.upper)} relative")
            parts.append(f"confidence={format_coverage(bounds.level, bounds.alpha)}")
        elif self.lift is not None and (self.lift.lb is not None or self.lift.ub is not None):
            parts.append(
                f"interval={format_interval(self.lift.lb, self.lift.ub)} "
                f"{'absolute' if self.value_scale == 'absolute' else 'relative'}"
            )
            if self.lift.level is not None:
                parts.append(f"confidence={format_coverage(self.lift.level, self.lift.alpha)}")
        else:
            parts.append("interval=unavailable")
        return parts

    def __repr__(self) -> str:

        parts = [
            f"metric={self.metric!r}",
            f"group={self.group_id!r}",
            f"method={self.method!r}",
            f"role={self.method_role!r}",
            f"date={self.ds!s}",
            f"estimand={self.estimand!r}",
            f"population={self.analysis_population!r}",
            f"inference={self.inference!r}",
            f"alternative={self.alternative!r}",
            f"scale={self.value_scale!r}",
            f"decision_scope={self.decision_scope_complete!r}",
        ]
        if self.dimension is not None:
            parts.append(f"{self.dimension}={self.dimension_value!r}")
        if self.lift is not None:
            parts.append(f"estimate={self.lift.value:.4g}")
        else:
            parts.append("estimate=unavailable")

        parts.extend(self._interval_display_parts())
        route = conversion_route_label(self)
        if route is not None:
            parts.append(f"route={route!r}")

        if self.unavailable is not None:
            parts.append(f"unavailable={self.unavailable!r}")
        if self.relative_unavailable_reason is not None:
            parts.append(f"relative_unavailable={self.relative_unavailable_reason!r}")
        if self.failure_code is not None:
            parts.append(f"failure={self.failure_code!r}")
            if self.failure_context is not None:
                reason = self.failure_context.get("reason")
                if reason is not None:
                    parts.append(f"reason={reason!r}")
        if self.sequential_result is None:
            if self.unavailable is not None:
                status = "unavailable"
            elif self.failure_code is not None:
                status = "failed"
            elif self.sampling_available is False:
                status = "unavailable"
            elif self.lift is None:
                status = "point unavailable"
            else:
                status = "available"
            parts.append(f"status={status!r}")
        if self.sampling_available is False:
            parts.append("sampling=unavailable")
            if (
                self.failure_code is None
                and self.unavailable is None
                and self.sampling_reason_code is not None
            ):
                parts.append(f"sampling_reason={self.sampling_reason_code!r}")
        if self.low_reliability:
            parts.append("low_reliability=True")
        return f"DailyLiftEstimate({', '.join(parts)})"

    __str__ = __repr__

    def __repr_args__(self) -> list[tuple[str, object]]:
        args: list[tuple[str, object]] = [
            ("metric", self.metric),
            ("group", self.group_id),
            ("method", self.method),
            ("role", self.method_role),
            ("date", self.ds),
            ("estimand", self.estimand),
            ("population", self.analysis_population),
        ]
        if self.dimension is not None:
            args.extend((("dimension", self.dimension), ("dimension_value", self.dimension_value)))
        args.append(("value_scale", self.value_scale))
        args.append(("estimate", None if self.lift is None else self.lift.value))

        args.append(("interval", ", ".join(self._interval_display_parts())))
        if self.unavailable is not None:
            args.append(("unavailable", self.unavailable))
        if self.relative_unavailable_reason is not None:
            args.append(("relative_unavailable", self.relative_unavailable_reason))
        if self.failure_code is not None:
            args.append(("failure", self.failure_code))
        if self.failure_context is not None and self.failure_context.get("reason") is not None:
            args.append(("reason", self.failure_context["reason"]))
        return args


class LiftEstimates(EstimateList[LiftEstimate]):
    """``list[LiftEstimate]`` with ``.to_frame()``: the whole-window lift rows of a run."""

    _model = LiftEstimate
    _summary_columns = (
        "metric",
        "group_id",
        "method",
        "role",
        "analysis_population",
        "population",
        "stat_sig",
        "p_value",
        "p_value_reason_code",
        "posterior_prob_favorable_reason_code",
        "n_control",
        "n_treat",
        "mean_control",
        "mean_treat",
        "lift",
        "lb",
        "ub",
        "set_lower",
        "set_upper",
        "set_level",
        "set_numerical_qualification",
        "discovery",
        "failure_code",
        "estimand",
        "value_scale",
        "decision_scope_complete",
        "multiplicity_status",
        "relative_unavailable_reason",
    )

    def as_cells(self, *, created_at: datetime | None = None) -> list[ResultCell]:
        """Convert this pilot run's rows with one shared creation timestamp."""

        stamp = created_at or datetime.now().astimezone()
        persisted = getattr(self, "_persisted_cells", None)
        if persisted is not None:
            return list(persisted)
        return [cell for row in self for cell in row.as_cells(self.metadata, created_at=stamp)]


def _collection_envelope_view(collection) -> Literal["daily", "asof"]:
    view = getattr(collection, "_envelope_view", None)
    if view in {"daily", "asof"}:
        return view
    metadata = getattr(collection, "metadata", None)
    if metadata is not None:
        views = {family.view for family in metadata.scope.families}
        if len(views) == 1:
            inferred = next(iter(views))
            if inferred in {"daily", "asof"}:
                return inferred
    return "daily"


def _envelope_identity(
    row: BaseModel,
    view: Literal["breakout", "daily", "asof"],
    *,
    completed_windows_only: bool = False,
):
    from importlib import import_module

    contracts = import_module("increment.kernel.contracts")

    key = contracts.CellIdentity.from_row(row)
    dimension = getattr(row, "dimension", None)
    source = getattr(row, "source", None)
    segment = (BreakoutIdentity(dimension, source),) if dimension is not None else ()
    ds = getattr(row, "ds", None)
    through_day = ds.date() if isinstance(ds, datetime) else ds
    updates = {
        "scope": contracts.View(
            view=view,
            grain="total" if view == "breakout" else view,
            values=view in {"daily", "asof"} and isinstance(row, DailyMetricValue),
            through_day=through_day if view == "asof" and isinstance(through_day, date) else None,
            population=getattr(row, "analysis_population", "assigned"),
            time_basis=getattr(row, "ds_basis", "calendar"),
            completion_policy=completed_windows_only,
            segment=segment,
        )
    }
    return key.model_copy(update=updates)


class BreakoutEstimates(EstimateList[BreakoutEstimate]):
    """``list[BreakoutEstimate]`` with ``.to_frame()`` - :func:`run_breakout`'s
    return type."""

    _model = BreakoutEstimate
    _summary_columns = (
        "metric",
        "group_id",
        "method",
        "role",
        "analysis_population",
        "population",
        "dimension",
        "dimension_value",
        "stat_sig",
        "p_value",
        "p_value_reason_code",
        "posterior_prob_favorable_reason_code",
        "n_control",
        "n_treat",
        "mean_control",
        "mean_treat",
        "lift",
        "lb",
        "ub",
        "set_lower",
        "set_upper",
        "set_level",
        "set_numerical_qualification",
        "discovery",
        "estimand",
        "value_scale",
        "decision_scope_complete",
        "multiplicity_status",
        "relative_unavailable_reason",
        "excluded",
        "failure_code",
    )

    def as_cells(self, *, created_at: datetime | None = None):
        from importlib import import_module

        ResultCell = import_module("increment.result_envelope").ResultCell

        stamp = created_at or datetime.now().astimezone()
        return [
            ResultCell.from_report_payload(
                row_kind="breakout",
                identity=_envelope_identity(row, "breakout"),
                label=row.method,
                row=row,
                family=(
                    None
                    if self.metadata is None
                    else self.metadata.family_of(
                        row.source_snapshot_id, _envelope_identity(row, "breakout").key
                    )
                ),
                source_snapshot_id=row.source_snapshot_id,
                created_at=stamp,
            )
            for row in self
        ]


class DailyMetricValues(EstimateList[DailyMetricValue]):
    """``list[DailyMetricValue]`` with ``.to_frame()`` - :func:`run_daily`'s
    return type."""

    _model = DailyMetricValue
    _envelope_view: Literal["daily", "asof"] | None = None

    def _current_metadata(self, metadata: ReadoutMetadata | None) -> ReadoutMetadata | None:
        return _with_value_row_keys(metadata)

    def as_cells(self, *, created_at: datetime | None = None):
        from importlib import import_module

        ResultCell = import_module("increment.result_envelope").ResultCell

        view = _collection_envelope_view(self)
        stamp = created_at or datetime.now().astimezone()
        return [
            ResultCell.from_report_payload(
                row_kind=f"{view}_metric",
                identity=_envelope_identity(
                    row,
                    view,
                    completed_windows_only=getattr(self, "_envelope_completion_policy", False),
                ),
                label="daily metric value",
                row=row,
                source_snapshot_id=row.source_snapshot_id,
                created_at=stamp,
            )
            for row in self
        ]


def _with_value_row_keys(metadata: ReadoutMetadata | None) -> ReadoutMetadata | None:
    """Metadata saved before a value row recorded ``value_scale`` keys every daily value cell,
    shown or filtered out, with no scale; that key names the cell's absolute value.

    Only keys with a value row's full shape are renamed: a day, an arm or segment, and no
    method, estimand or test. Every other key keeps its saved scale, and so does a key whose
    source or family already holds its absolute key; another snapshot's absolute key does
    not block it.
    """
    from increment.estimation.readout_types import rekeyed_metadata

    if metadata is None:
        return None
    scope = metadata.scope
    recorded = {*scope.cells, *(key for family in scope.families for key in family.members)}
    keys = {
        key: key.model_copy(update={"value_scale": "absolute"})
        for key in recorded
        if key.value_scale is None
        and key.kind != "contrast"
        and key.ds is not None
        and key.ds_basis is not None
        and key.method is None
        and key.method_role is None
        and key.estimand is None
        and key.inference is None
        and key.alternative is None
    }
    owners = [
        *(set(source.cells) for source in scope.by_source.values()),
        *(set(family.members) for family in scope.families),
    ]
    keys = {
        legacy: current
        for legacy, current in keys.items()
        if not any(legacy in owner and current in owner for owner in owners)
    }
    return rekeyed_metadata(metadata, keys) if keys else metadata


class DailyLiftEstimates(EstimateList[DailyLiftEstimate]):
    """``list[DailyLiftEstimate]`` with ``.to_frame()`` - :func:`run_daily_lift`'s
    return type."""

    _model = DailyLiftEstimate
    _envelope_view: Literal["daily", "asof"] | None = None
    _summary_columns = (
        "metric",
        "group_id",
        "method",
        "role",
        "analysis_population",
        "population",
        "ds",
        "stat_sig",
        "p_value",
        "p_value_reason_code",
        "posterior_prob_favorable_reason_code",
        "n_control",
        "n_treat",
        "mean_control",
        "mean_treat",
        "lift",
        "lb",
        "ub",
        "set_lower",
        "set_upper",
        "set_level",
        "set_numerical_qualification",
        "discovery",
        "dimension",
        "dimension_value",
        "estimand",
        "value_scale",
        "decision_scope_complete",
        "multiplicity_status",
        "unavailable",
        "relative_unavailable_reason",
        "failure_code",
    )

    def as_cells(self, *, created_at: datetime | None = None):
        from importlib import import_module

        ResultCell = import_module("increment.result_envelope").ResultCell

        view = _collection_envelope_view(self)
        stamp = created_at or datetime.now().astimezone()
        return [
            ResultCell.from_report_payload(
                row_kind=f"{view}_lift",
                identity=identity,
                label=row.method,
                row=row,
                family=(
                    None
                    if self.metadata is None
                    else self.metadata.family_of(row.source_snapshot_id, identity.key)
                ),
                source_snapshot_id=row.source_snapshot_id,
                created_at=stamp,
            )
            for row in self
            for identity in (
                _envelope_identity(
                    row,
                    view,
                    completed_windows_only=getattr(self, "_envelope_completion_policy", False),
                ),
            )
        ]


def daily_sequential_projection(
    rows: Sequence[LiftEstimate],
    *,
    correction: Correction,
    source_by_dimension: Mapping[str, str | None] | None = None,
) -> DailyLiftEstimates:
    """Project checkpoint rows onto the as-of view, keeping unavailable cells as such."""
    output = []
    for row in rows:
        if row.ds is None:
            sequential_refuse("source.invalid", "as-of checkpoint has no reveal label")
        result = row.sequential_result
        cell = None if result is None else result.checkpoint.cell
        if cell is not None and len(cell.segment) > 1:
            sequential_refuse(
                "route.unsupported", "as-of daily projection supports one registered dimension"
            )
        dimension, dimension_value = (
            (None, None) if cell is None or not cell.segment else cell.segment[0]
        )
        if result is None and row.failure_code is None:
            sequential_refuse("source.invalid", "as-of row lacks its sequential checkpoint")
        output.append(
            DailyLiftEstimate(
                ds=row.ds,
                metric=row.metric,
                group_id=row.group_id,
                dimension=dimension,
                source=(
                    None if source_by_dimension is None else source_by_dimension.get(dimension)
                ),
                dimension_value=dimension_value,
                method=row.method,
                method_role=row.method_role,
                inference=row.inference,
                alternative=row.alternative,
                null_lift=row.null_lift,
                role=row.role,
                policy_name="compiled_plan",
                reference_kind="sequential",
                lift=row.lift,
                sequential_result=result,
                estimand=row.estimand,
                analysis_population=row.analysis_population,
                note=row.note,
                n_treat=None if result is None else result.checkpoint.treatment.n,
                n_control=None if result is None else result.checkpoint.control.n,
                discovery=row.discovery,
                family_axes=row.family_axes,
                family_q=row.family_q,
                family_threshold=row.family_threshold,
                family_procedure=row.family_procedure,
                family_guarantee=row.family_guarantee,
                family_nominal_alpha=row.family_nominal_alpha,
                family_size=row.family_size,
                failure_code=row.failure_code,
                failure_context=row.failure_context,
                sampling_available=row.sampling_available,
                sampling_reason_code=row.sampling_reason_code,
                sampling_reason_context=row.sampling_reason_context,
                decision_scope_complete=row.decision_scope_complete,
                decision_scope_reason_code=row.decision_scope_reason_code,
                decision_scope_reason_context=row.decision_scope_reason_context,
            )
        )
    return DailyLiftEstimates(stamp_multiplicity_status(output, correction=correction))


def _relative_meta_moments(row: BreakoutEstimate) -> tuple[float | None, float | None]:
    """Return log-risk-ratio moments for downstream Gaussian meta models.

    Exact binomial rows deliberately do not present a Normal standard error
    as part of their primary inference. Downstream heterogeneity and rollout
    models are themselves Gaussian approximations, however, so they may use
    the ordinary independent-binomial delta variance when both event counts
    are positive. Boundary rows remain unavailable to those models.
    """
    if row.value_scale != "relative":
        return None, None
    lift = row.lift
    if lift is None:
        return None, None
    if row.reference_kind != "binomial":
        return lift.log_mean, lift.log_se
    bset = row.binomial_set
    if bset is None or bset.x_c == 0 or bset.x_t == 0:
        return None, None
    log_mean = math.fsum(
        (math.log(bset.x_t), -math.log(bset.n_t), -math.log(bset.x_c), math.log(bset.n_c))
    )
    variance = math.fsum((1.0 / bset.x_t, -1.0 / bset.n_t, 1.0 / bset.x_c, -1.0 / bset.n_c))
    if not (variance > 0.0 and math.isfinite(variance)):
        return None, None
    return log_mean, math.sqrt(variance)


# Columns run_breakout reads directly once past the dimension check
# below; a missing one would otherwise surface as a bare KeyError.
_REQUIRED_BREAKOUT_COLUMNS = ["metric", "n", "ref_y", "cy1"]


class _DroppedRow(NamedTuple):
    """One row excluded before ``estimate_lift`` ever sees it, with why."""

    row: Mapping[str, Any]
    reason: ExclusionReason  # "few_units" | "nonpositive_mean"


class _MeanPartition(NamedTuple):
    """How a slice's rows split on the per-row estimability guard.

    Pure data - no policy. ``run_breakout`` turns this into warnings and
    a typed :data:`ExclusionReason`; ``run_daily_lift`` retains the dense
    row with ``lift=None`` and the explicit ``unavailable`` reason.
    """

    live: list[Mapping[str, Any]]
    dropped: list[_DroppedRow]
    lost_control_metrics: set[str]
    live_control_metrics: set[str]


def _mean_y(row: Mapping[str, Any]) -> float:
    """The row's outcome mean ``ref_y + cy1 / n``. Required on every row, so
    a missing/``None`` reference here is a malformed row, not an absent family.
    """
    return float(row["ref_y"]) + float(row["cy1"]) / float(row["n"])


def _mean_den(row: Mapping[str, Any]) -> float | None:
    """The row's ratio-denominator mean ``ref_den + cden1 / n``, or ``None``
    when the family is absent - as it is on every non-ratio row.
    """
    ref_den = row.get("ref_den")
    if ref_den is None:
        return None
    cden1 = row.get("cden1")
    return float(ref_den) + (0.0 if cden1 is None else float(cden1)) / float(row["n"])


def _is_absent(value: Any) -> bool:
    """Use dataframe-null semantics for every optional summary field."""
    if value is None or type(value).__name__ in {"NAType", "NaTType"}:
        return True
    try:
        return bool(value != value)
    except (TypeError, ValueError):
        return False


def _binomial_gate_exempt_metrics(
    metrics: Sequence[Metric],
    *,
    methods: list[Method] | None,
    methods_by_metric: Mapping[str, list[Method]] | None,
    inference: AsymptoticMean | AlwaysValid | MixedFamily | None = None,
    prior: Prior | None = None,
    prior_by_metric: Mapping[str, Prior | None] | None = None,
) -> frozenset[str]:
    """Conversion/retention metrics exempt from the ddof/positive-mean gate
    when an unadjusted method can use the finite-sample binomial route, which
    admits ``n=1`` and zero treatment/control means. An informative prior
    retains this exemption only for ``conversion_inference="auto"``; the
    explicit finite-sample route still refuses a prior. The log-Normal delta
    method needs a ddof=1 variance and a positive mean.

    This mirrors ``estimation.engine._binomial_eligible`` at this
    row-partitioning layer, which decides only whether the count rule may route a
    row: ``estimate_lift`` sends every row with a zero or sparse arm to the
    finite-sample method and only rows whose four counts are all dense, hence
    with a positive mean and variance, to the delta method. Mixed requests are
    exempt when an unadjusted method can use that path; adjusted methods are
    partitioned per method.
    """
    exempt: set[str] = set()
    for metric in metrics:
        if metric.type not in ("conversion", "retention") or inference is not None:
            continue
        metric_prior = (prior_by_metric or {}).get(metric.name, prior)
        configured = (methods_by_metric or {}).get(metric.name, methods)
        configured = configured or [Method(name="unadjusted")]
        if any(
            method.variance_reduction != "cuped"
            and (metric_prior is None or method.conversion_inference == "auto")
            for method in configured
        ):
            exempt.add(metric.name)
    return frozenset(exempt)


def _row_x_slot_is_covariate(row: Mapping[str, Any]) -> bool:
    """Whether a row's materialized x slot is a CUPED covariate: a present ``x_role`` decides;
    a frame predating the column implied one only without the legacy clustered ``cxden``."""
    if _opt(row.get("ref_x")) is None:
        return False
    raw_role = row.get("x_role")
    role = None if _is_absent(raw_role) else raw_role
    if role == X_SLOT_ROLES["x"]:
        return True
    return "x_role" not in row and _opt(row.get("cxden")) is None


def _row_has_independent_binomial_family(row: Mapping[str, Any]) -> bool:
    """Whether a summary row lacks denominator or dependent-cluster coordinates."""
    if _opt(row.get("ref_den")) is not None:
        return False
    return _opt(row.get("ref_x")) is None or _row_x_slot_is_covariate(row)


def _partition_nonpositive_mean_rows(
    rows: list[Mapping[str, Any]],
    *,
    control_group: str,
    metric_types: Mapping[str, str],
    binomial_gate_exempt_metrics: frozenset[str],
    nonpositive_mean_exempt_metrics: frozenset[str] = frozenset(),
) -> _MeanPartition:
    """Split *rows* on a per-row, family-dependent estimability gate.

    Rows with no usable metric observations are retained as a distinct unavailable reason;
    other rows with ``n < 2`` are dropped. Nonpositive outcome means are admitted
    for absolute hypotheses with an additive reference; ratio denominators must
    remain positive. Exact binomial rows remain eligible at ``n=1`` and with zero means.
    Mixed adjusted/unadjusted requests receive a method-specific partition.

    ``lost_control_metrics`` is every metric with a control row among
    *rows* but not among ``live``; ``live_control_metrics`` is every
    metric that still has one.
    """
    live: list[Mapping[str, Any]] = []
    dropped: list[_DroppedRow] = []
    for row in rows:
        metric_name = str(row["metric"])
        if int(row["n"]) == 0:
            dropped.append(_DroppedRow(row, "missing_metric_observations"))
            continue
        if metric_name in binomial_gate_exempt_metrics and _row_has_independent_binomial_family(
            row
        ):
            live.append(row)
            continue
        if int(row["n"]) < 2:
            dropped.append(_DroppedRow(row, "few_units"))
            continue
        if metric_name not in nonpositive_mean_exempt_metrics and _mean_y(row) <= 0.0:
            dropped.append(_DroppedRow(row, "nonpositive_mean"))
            continue
        if metric_types.get(metric_name) == "ratio":
            mean_den = _mean_den(row)
            if mean_den is None or mean_den <= 0.0:
                dropped.append(_DroppedRow(row, "nonpositive_mean"))
                continue
        live.append(row)

    original_control_metrics = {
        str(row["metric"]) for row in rows if str(row.get("group_id")) == control_group
    }
    live_control_metrics = {
        str(row["metric"]) for row in live if str(row.get("group_id")) == control_group
    }
    return _MeanPartition(
        live=live,
        dropped=dropped,
        lost_control_metrics=original_control_metrics - live_control_metrics,
        live_control_metrics=live_control_metrics,
    )


def linear_fit_arms(
    rows: Iterable[Mapping[str, Any]], *, control_group: str, metric: Metric
) -> frozenset[str]:
    """The arms of one segment that a mixed-covariate fit takes, by their counts alone.

    All arms share one fit, so leaving one out moves the others' estimates: an arm
    whose own relative row is unavailable for its outcome mean still belongs to it. A
    ratio arm without a positive denominator does not; the estimator withholds it too.
    """
    live = _partition_nonpositive_mean_rows(
        list(rows),
        control_group=control_group,
        metric_types={metric.name: metric.type},
        binomial_gate_exempt_metrics=frozenset(),
        nonpositive_mean_exempt_metrics=frozenset({metric.name}),
    ).live
    return frozenset(str(row["group_id"]) for row in live)


def _narrowed(
    computation: DecisionComputation[LiftEstimate],
    *,
    results: Iterable[LiftEstimate],
    evidence: Mapping[Any, Any],
    failures: Mapping[Any, Any],
) -> DecisionComputation[LiftEstimate]:
    """*computation* with only these cells: an advisory of any other one goes with it."""
    from increment.decision import ArmHypothesisKey

    kept = tuple(results)
    represented = {
        *evidence,
        *failures,
        *(ArmHypothesisKey(row.metric, row.group_id, row.estimand) for row in kept),
    }
    return replace(
        computation,
        results=kept,
        evidence=evidence,
        failures=failures,
        advisories={
            key: items
            for key, items in computation.advisories.items()
            if getattr(key, "hypothesis", key) in represented
        },
    )


def _for_arms(
    computation: DecisionComputation[LiftEstimate], arms: Collection[str]
) -> DecisionComputation[LiftEstimate]:
    """*computation* without the cells of any arm outside *arms*."""

    def kept[V](entries: Mapping[Any, V]) -> dict[Any, V]:
        return {key: value for key, value in entries.items() if key.group_id in arms}

    return _narrowed(
        computation,
        results=(row for row in computation.results if row.group_id in arms),
        evidence=kept(computation.evidence),
        failures=kept(computation.failures),
    )


def _warn_nonpositive_mean_partition(part: _MeanPartition, *, label: str) -> None:
    """Emit ``run_breakout``'s per-row and per-metric drop warnings.

    Called only by ``run_breakout``; ``run_daily_lift`` stays silent
    and returns unavailable rows instead. ``stacklevel=4`` points at
    user's own call site.
    """
    for dropped in part.dropped:
        row = dropped.row
        if dropped.reason == "missing_metric_observations":
            continue
        if dropped.reason == "few_units":
            _warn(
                "breakout.estimates.row_few_units",
                label=label,
                metric=row.get("metric"),
                group_id=row.get("group_id"),
                n=int(row["n"]),
                stacklevel=4,
            )
        elif _mean_y(row) <= 0.0:
            _warn(
                "breakout.estimates.row_nonpositive_mean",
                label=label,
                metric=row.get("metric"),
                group_id=row.get("group_id"),
                mean=_mean_y(row),
                stacklevel=4,
            )
        else:
            # Only reachable via the ratio-metric denominator guard: the
            # outcome mean is fine, so name the denominator mean instead.
            mean_den = _mean_den(row)
            den_desc = "missing/None" if mean_den is None else str(mean_den)
            _warn(
                "breakout.estimates.row_nonpositive_denominator_mean",
                label=label,
                metric=row.get("metric"),
                group_id=row.get("group_id"),
                den_desc=den_desc,
                stacklevel=4,
            )
    if part.live_control_metrics:
        # Only accurate when the caller proceeds to call estimate_lift on
        # `live`; an empty live_control_metrics skips the slice instead.
        for metric_name in sorted(part.lost_control_metrics):
            _warn(
                "breakout.estimates.lost_control_metric",
                label=label,
                metric_name=metric_name,
                stacklevel=4,
            )


def _estimate_lift_or_reason(
    *,
    metrics: Sequence[Metric],
    summary: list[Mapping[str, Any]],
    control_group: str,
    methods: list[Method] | None,
    prior: Prior | None,
    alpha: float,
    alternative: str = "two-sided",
    null_lift: float = 0.0,
    null_abs: float | None = None,
    inference: AsymptoticMean | AlwaysValid | MixedFamily | None = None,
    method_roles: Mapping[str, Literal["decision", "sensitivity"]] | None = None,
    route_tail: float | None = None,
) -> tuple[
    list[LiftEstimate] | None,
    str | None,
    Mapping[Any, Any],
    Mapping[Any, tuple[ReadoutAdvisory, ...]],
]:
    """Call ``estimate_lift`` and retain keyed failures and advisories for dense callers.

    Catches lift guards and returns their keyed failures rather than dropping
    otherwise estimable sibling arms. ``route_tail`` is the tail a selected cell's corrected
    pass routes conversion counts at (`conversion_route.fcr_route_tail`).
    """

    try:
        metrics_by_name = {m.name: m for m in metrics}
        computation = _estimate_lift(
            metrics=metrics,
            summary=summary,
            control_group=control_group,
            methods=methods,
            prior=prior,
            alpha=alpha,
            alternative=alternative,
            null_lift=null_lift,
            null_abs=null_abs,
            inference=inference,
            method_roles=method_roles,
            route_tail=route_tail,
        )
        results = [
            r.model_copy(
                update={
                    "preferred_direction": metrics_by_name[r.metric].declared_preferred_direction
                }
            )
            for r in computation.results
        ]
        if computation.failures and not results:
            reason = next(iter(computation.failures.values())).display()
            return None, reason, computation.failures, computation.advisories
        return results, None, computation.failures, computation.advisories
    except LiftGuardError as exc:
        from increment.decision import ArmHypothesisKey, DecisionFailure

        failures: dict[Any, Any] = {}
        groups = {str(row["group_id"]) for row in summary if str(row["group_id"]) != control_group}
        for metric in metrics:
            for group_id in groups:
                hypothesis = ArmHypothesisKey(metric.name, group_id, "itt")
                failures[hypothesis] = DecisionFailure(
                    hypothesis,
                    "estimation.engine.lift_guard",
                    {
                        "metric": metric.name,
                        "group_id": group_id,
                        "reason": exc.reason,
                        "display": str(exc),
                    },
                )
        return None, str(exc), failures, {}


def _rekey_segment_computation(
    bundle: DecisionComputation[LiftEstimate],
    *,
    dimension: str,
    dimension_value: str,
) -> DecisionComputation[LiftEstimate]:
    from increment.decision import (
        DecisionComputation,
        MethodHypothesisKey,
        SegmentHypothesisKey,
    )

    def key_for(hypothesis: Any) -> SegmentHypothesisKey:
        return SegmentHypothesisKey(
            hypothesis.metric,
            hypothesis.group_id,
            hypothesis.estimand,
            dimension,
            dimension_value,
        )

    def advisory_key_for(key: Any) -> Any:
        if isinstance(key, MethodHypothesisKey):
            return MethodHypothesisKey(key_for(key.hypothesis), key.method)
        return key_for(key)

    evidence: dict[Any, Any] = {}
    for value in bundle.evidence.values():
        hypothesis = key_for(value.hypothesis)
        evidence[hypothesis] = replace(value, hypothesis=hypothesis)
    failures: dict[Any, Any] = {
        key_for(value.hypothesis): type(value)(key_for(value.hypothesis), value.code, value.context)
        for value in bundle.failures.values()
    }
    results = tuple(
        result.model_copy(update={"dimension": dimension, "dimension_value": dimension_value})
        for result in bundle.results
    )
    advisories = {
        advisory_key_for(key): values for key, values in bundle.advisories.items() if values
    }
    return DecisionComputation[LiftEstimate](
        results=cast(Sequence[LiftEstimate], results),
        evidence=evidence,
        failures=failures,
        sequential_snapshot=bundle.sequential_snapshot,
        advisories=cast(Any, advisories),
    )


def _estimate_lift_computation_or_reason(  # noqa: PLR0913, PLR0915
    *,
    metric: Metric,
    summary: list[Mapping[str, Any]],
    control_group: str,
    methods: list[Method] | None,
    prior: Prior | None,
    alpha: float,
    alternative: str,
    inference: AsymptoticMean | AlwaysValid | MixedFamily | None,
    method_roles: Mapping[str, Literal["decision", "sensitivity"]] | None,
    unit_frame: Any | None = None,
    fit_arms: Collection[str] = (),
    covariates: Sequence[Any] = (),
    method_fit_answers: Sequence[Any] = (),
    breakout_cell: Any | None = None,
    family_member: bool = False,
    null_lift: float = 0.0,
    null_abs: float | None = None,
) -> tuple[DecisionComputation[LiftEstimate] | None, str | None]:
    from increment.decision import ArmHypothesisKey, DecisionComputation, DecisionFailure
    from increment.errors import CodedError

    linear_methods = [
        method for method in methods or () if method.variance_reduction == "cuped_multicovariate"
    ]
    if linear_methods:
        from increment.estimation.cuped import prepare_multicovariate_fit
        from increment.estimation.engine import (
            estimate_cuped_linear,
            estimate_cuped_linear_fit,
        )

        reported = {str(row["group_id"]) for row in summary if str(row["metric"]) == metric.name}
        if unit_frame is not None:
            unit_frame = (
                nw.from_native(unit_frame, eager_only=True)
                .filter(nw.col("group_id").cast(nw.String).is_in(sorted(fit_arms)))
                .to_native()
            )
        results: list[LiftEstimate] = []
        failures: dict[Any, Any] = {}
        evidence: dict[Any, Any] = {}
        advisories: dict[Any, Any] = {}
        cache: dict[str, tuple[Any | None, CodedError | None]] = {}
        for method in linear_methods:
            role = (method_roles or {}).get(method.name, "decision")
            cache_key = method.model_dump_json(exclude={"name"})
            try:
                prepared = prepare_multicovariate_fit(
                    method, method_fit_answers, cell=breakout_cell
                )
                if prepared.failure is not None:
                    raise prepared.failure
                cached = cache.get(cache_key)
                if cached is not None and cached[1] is None:
                    bundle, _ = cached
                    assert bundle is not None
                    bundle = DecisionComputation(
                        results=tuple(
                            row.model_copy(
                                update={
                                    "method": method.name,
                                    "method_role": role,
                                }
                            )
                            for row in bundle.results
                        ),
                        evidence=bundle.evidence if role == "decision" else {},
                        failures={
                            key: DecisionFailure(
                                key,
                                failure.code,
                                {
                                    **failure.context,
                                    "method": method.name,
                                },
                            )
                            for key, failure in bundle.failures.items()
                        },
                        advisories=bundle.advisories,
                    )
                else:
                    if prepared.origin in {"warehouse", "retained_fitted"}:
                        warehouse_fit = prepared.envelope
                        assert warehouse_fit is not None
                        bundle = estimate_cuped_linear_fit(
                            metric,
                            warehouse_fit,
                            arm_order=warehouse_fit.arm_order,
                            control_group=control_group,
                            method=method,
                            method_role=role,
                            alpha=alpha,
                            alternative=alternative,
                            prior=prior,
                        )
                    elif prepared.origin == "retained_categorical":
                        from increment.estimation.engine import estimate_cuped_linear_cells

                        bundle = estimate_cuped_linear_cells(
                            metric,
                            prepared.cells,
                            control_group=control_group,
                            method=method,
                            method_role=role,
                            alpha=alpha,
                            alternative=alternative,
                            prior=prior,
                        )
                    else:
                        if unit_frame is None:
                            return None, "per-unit evidence is unavailable for this breakout cell"
                        bundle = estimate_cuped_linear(
                            metric,
                            unit_frame,
                            control_group=control_group,
                            method=method,
                            method_role=role,
                            covariates=method.covariates or covariates,
                            covariate_columns=unit_frame_covariate_columns(
                                tuple(item.name for item in covariates)
                            ),
                            alpha=alpha,
                            alternative=alternative,
                            prior=prior,
                        )
                    bundle = _for_arms(bundle, reported)
                    cache[cache_key] = (bundle, None)
                results.extend(bundle.results)
                evidence.update(bundle.evidence)
                collect_advisories(advisories, bundle.advisories, (method.name,))
                failures.update(bundle.failures)
            except CodedError as exc:
                if exc.code not in CELL_ESTIMATION_GUARD_CODES:
                    raise
                for group_id in sorted(reported - {control_group}):
                    results.append(
                        _cuped_linear_unavailable_row(
                            metric,
                            group_id,
                            method,
                            role,
                            alternative=alternative,
                            null_lift=null_lift,
                            null_abs=null_abs,
                            prior=prior,
                            code=exc.code,
                            context=exc.context,
                        ).model_copy(
                            update={
                                "sampling_available": False,
                                "sampling_reason_code": exc.code,
                                "sampling_reason_context": exc.context,
                            }
                        )
                    )
        return DecisionComputation[LiftEstimate](
            results=tuple(results),
            evidence=evidence,
            failures=failures,
            advisories=advisories,
        ), None
    try:
        computation = _estimate_lift(
            metrics=[metric],
            summary=summary,
            control_group=control_group,
            methods=methods,
            prior=prior,
            alpha=alpha,
            alternative=alternative,
            null_lift=null_lift,
            null_abs=null_abs,
            inference=inference,
            method_roles=method_roles,
            family_member=family_member,
        )
    except LiftGuardError as exc:
        guard_failures: dict[Any, Any] = {}
        groups = {str(row["group_id"]) for row in summary if str(row["group_id"]) != control_group}
        for group_id in groups:
            hypothesis = ArmHypothesisKey(metric.name, group_id, "itt")
            guard_failures[hypothesis] = DecisionFailure(
                hypothesis,
                "estimation.engine.lift_guard",
                {
                    "metric": metric.name,
                    "group_id": group_id,
                    "reason": exc.reason,
                    "display": str(exc),
                },
            )
        return DecisionComputation(results=(), evidence={}, failures=guard_failures), str(exc)
    except CodedError as exc:
        if exc.code not in CELL_ESTIMATION_GUARD_CODES:
            raise
        if methods is not None and len(methods) > 1:
            # The refusal is local to one method's construction: estimate each
            # method on its own so its siblings keep their cells.
            parts = []
            for method in methods:
                part, reason = _estimate_lift_computation_or_reason(
                    metric=metric,
                    summary=summary,
                    control_group=control_group,
                    methods=[method],
                    prior=prior,
                    alpha=alpha,
                    alternative=alternative,
                    null_lift=null_lift,
                    null_abs=null_abs,
                    inference=inference,
                    method_roles=method_roles,
                    unit_frame=unit_frame,
                    covariates=covariates,
                    family_member=family_member,
                )
                if reason is not None:
                    return part, reason
                assert part is not None
                # Bound here, a part without rows keeps its advisories on its own method.
                bound: dict[AdvisoryKey, tuple[ReadoutAdvisory, ...]] = {}
                collect_advisories(bound, part.advisories, (method.name,))
                parts.append(replace(part, advisories=bound))
            return _merge_decision_computations(parts), None
        method = methods[0] if methods else Method(name="unadjusted")
        role = (method_roles or {}).get(method.name, "decision")
        groups = {str(row["group_id"]) for row in summary if str(row["group_id"]) != control_group}
        rows = []
        for group_id in sorted(groups):
            failure_context = {
                **exc.context,
                "metric": metric.name,
                "group_id": group_id,
                "method": method.name,
            }
            rows.append(
                LiftEstimate(
                    metric=metric.name,
                    group_id=group_id,
                    method=method.name,
                    method_role=role,
                    estimand="itt",
                    alternative=alternative,
                    null_lift=null_lift,
                    null_abs=null_abs,
                    preferred_direction=metric.declared_preferred_direction,
                    failure_code=exc.code,
                    failure_context=failure_context,
                    # A declared prior has no sampling statistics to compose from
                    # on a refused cell: the cell's own refusal is its reason.
                    posterior_available=False if prior is not None else None,
                    posterior_reason_code=exc.code if prior is not None else None,
                    posterior_reason_context=failure_context if prior is not None else None,
                )
            )
        return DecisionComputation(results=rows, evidence={}, failures={}), None
    rows = tuple(
        result.model_copy(update={"preferred_direction": metric.declared_preferred_direction})
        for result in computation.results
    )
    return DecisionComputation(
        results=rows,
        evidence=computation.evidence,
        failures=computation.failures,
        advisories=computation.advisories,
    ), None


def _estimate_encouragement_or_reason(
    *,
    metrics: Sequence[Metric],
    summary: list[Mapping[str, Any]],
    design: Encouragement,
    estimands: Sequence[str],
    methods: list[Method] | None,
    prior: Prior | None,
    alpha: float,
    alternative: str = "two-sided",
    inference: AsymptoticMean | AlwaysValid | MixedFamily | None = None,
    method_roles: Mapping[str, Literal["decision", "sensitivity"]] | None = None,
) -> tuple[list[LiftEstimate], Mapping[Any, tuple[ReadoutAdvisory, ...]], str | None]:
    """Call ``estimate_encouragement`` for *estimands*, reporting why a
    slice's compliance/late row(s) came back missing.

    A weak or negative first stage returns each method's ``late`` cell as an
    unavailable row carrying its failure. This helper only catches the case
    where the whole slice lacks *design.control_group* entirely. Every other
    ``ValueError`` propagates unchanged.

    Returns
    -------
    tuple[list[LiftEstimate], Mapping[Any, tuple[ReadoutAdvisory, ...]], str | None]
        ``(results, advisories, None)`` on success, or ``([], {}, reason)`` when the
        control arm is missing.
    """
    try:
        computation = estimate_encouragement(
            metrics,
            summary,
            design,
            estimands=estimands,
            methods=methods,
            prior=prior,
            alpha=alpha,
            alternative=alternative,
            inference=inference,
            method_roles=method_roles,
        )
    except InvalidRequestError as exc:
        if exc.code != "estimation.encouragement.control.missing":
            raise
        return [], {}, str(exc)
    suppressed = suppressed_late_rows(
        computation,
        methods=methods,
        method_roles=method_roles,
        alternative=alternative,
        prior=prior,
    )
    return [*computation.results, *suppressed], computation.advisories, None


# Cohesive encouragement row assembly; splitting this path is deferred.
def _encouragement_rows_for_slice(  # noqa: PLR0913
    day_rows: list[Mapping[str, Any]],
    *,
    metric: Metric,
    design: Encouragement,
    estimands: Sequence[str],
    methods: list[Method] | None,
    prior: Prior | None,
    policy: _ReadoutCellPolicy,
    ds_value: date | datetime | str | int | float,
    ds_basis: Literal["calendar", "cohort"],
    dimension: str | None,
    dim_value: str | None,
    source: str | None,
    inference: AsymptoticMean | AlwaysValid | MixedFamily | None,
    reliability_floor: int,
    method_roles: Mapping[str, Literal["decision", "sensitivity"]] | None = None,
) -> tuple[list[DailyLiftEstimate], dict[CellKey, tuple[ReadoutAdvisory, ...]]]:
    """One day-slice's compliance/LATE rows for one outcome metric, and their advisories."""
    if methods == [] or not estimands:
        return [], {}
    estimates, advisories, _ = _estimate_encouragement_or_reason(
        metrics=[metric],
        summary=day_rows,
        design=design,
        estimands=estimands,
        methods=methods,
        prior=prior,
        alpha=policy.alpha,
        alternative=policy.alternative,
        inference=inference,
        method_roles=method_roles,
    )
    control_n = next(
        (float(row["n"]) for row in day_rows if str(row["group_id"]) == design.control_group),
        None,
    )
    arm_n = {str(row["group_id"]): float(row["n"]) for row in day_rows}
    rows: list[DailyLiftEstimate] = []
    for estimate in estimates:
        treatment_n = arm_n.get(estimate.group_id)
        below_floor = (treatment_n is not None and treatment_n < reliability_floor) or (
            control_n is not None and control_n < reliability_floor
        )
        result_metric = (
            f"{metric.name}_uptake" if estimate.estimand == "compliance" else estimate.metric
        )
        rows.append(
            DailyLiftEstimate(
                **_copy_common_fields(
                    estimate,
                    metric=result_metric,
                    reference_kind=_slice_reference_kind(estimate),
                    role=policy.role,
                    null_lift=policy.null_lift,
                    null_abs=policy.null_abs,
                    policy_name=policy.policy_name,
                    ds=ds_value,
                    ds_basis=ds_basis,
                    dimension=dimension,
                    dimension_value=dim_value,
                    source=source,
                    low_reliability=below_floor,
                    unavailable=(
                        "estimation_failed"
                        if estimate.failure_code is not None and estimate.lift is None
                        else None
                    ),
                    # The encouragement estimation pass produces no
                    # sequential checkpoint or family-correction metadata.
                    sequential_result=None,
                    binomial_set=None,
                    family_axes=None,
                    family_q=None,
                    family_threshold=None,
                    family_guarantee=None,
                    family_nominal_alpha=None,
                )
            )
        )
    return rows, cell_advisories(rows, advisories)


def _slice_reference_kind(
    estimate: LiftEstimate,
) -> Literal["normal", "t", "sequential", "binomial"]:
    if estimate.reference_kind == "confidence_set":
        from increment.winsor import winsor_refuse

        winsor_refuse(
            "design_unsupported", "Pooled winsor confidence sets require the complete unsplit pool."
        )
    return estimate.reference_kind


def _breakout_estimate_row(
    lift_estimate: LiftEstimate,
    *,
    dimension: str,
    dimension_value: str,
    source: str | None,
    n_treat: float | None,
    n_control: float | None,
    low_reliability: bool,
    role: str | None = "exploratory",
    discovery: bool | None = None,
    family_axes: tuple[str, ...] | None = None,
    family_q: float | None = None,
    family_threshold: float | None = None,
) -> BreakoutEstimate:
    """Build one real ``BreakoutEstimate`` row from a
    ``LiftEstimate`` plus this call's breakout-specific context (which
    never changes between passes for the same cell). Shared by
    ``run_breakout``'s nominal per-segment pass, its ``"bh"`` branch's
    FCR re-estimation pass, and readouts' encouragement branch, so every
    real row carries exactly the same field set. ``estimand``/
    ``value_scale``/``note`` and a registered sequential family's
    ``family_guarantee``/``family_nominal_alpha``/``family_size`` come from the
    ``LiftEstimate`` itself (model defaults ``"itt"``/``"relative"``/``None``
    on the randomized path, which never sets them).
    """
    return BreakoutEstimate(
        **_copy_common_fields(
            lift_estimate,
            reference_kind=_slice_reference_kind(lift_estimate),
            dimension=dimension,
            dimension_value=dimension_value,
            source=source,
            excluded=(
                "estimation_failed"
                if lift_estimate.failure_code is not None and lift_estimate.lift is None
                else None
            ),
            prior_shrunk=lift_estimate.prior_shrunk or lift_estimate.prior_spec is not None,
            # Sidecars _copy_common_fields doesn't carry: DailyLiftEstimate has no
            # winsor_* fields, and its per-day passes record no family size.
            winsor_lower_percentile=lift_estimate.winsor_lower_percentile,
            winsor_upper_percentile=lift_estimate.winsor_upper_percentile,
            winsor_lower_bound=lift_estimate.winsor_lower_bound,
            winsor_upper_bound=lift_estimate.winsor_upper_bound,
            winsor_control_n=lift_estimate.winsor_control_n,
            winsor_control_n_lower=lift_estimate.winsor_control_n_lower,
            winsor_control_n_upper=lift_estimate.winsor_control_n_upper,
            winsor_treatment_n=lift_estimate.winsor_treatment_n,
            winsor_treatment_n_lower=lift_estimate.winsor_treatment_n_lower,
            winsor_treatment_n_upper=lift_estimate.winsor_treatment_n_upper,
            family_size=lift_estimate.family_size,
            low_reliability=low_reliability,
            n_treat=n_treat,
            n_control=n_control,
            role=role,
            discovery=discovery,
            family_axes=family_axes,
            family_q=family_q,
            family_threshold=family_threshold,
        )
    )


def _derive_method_roles(
    methods: Sequence[Method] | None,
    roles: Mapping[str, Literal["decision", "sensitivity"]] | None,
) -> dict[str, Literal["decision", "sensitivity"]]:
    from increment.estimation.engine import resolve_method_roles

    return resolve_method_roles(list(methods or [Method(name="unadjusted")]), override=roles)


def _configured_methods_for_metric(
    metric_name: str,
    *,
    methods: list[Method] | None,
    methods_by_metric: Mapping[str, list[Method]] | None,
) -> list[Method]:
    if methods_by_metric is not None:
        return list(methods_by_metric.get(metric_name, []))
    return list(methods or [Method(name="unadjusted")])


def _mixed_binomial_method_groups(
    metric: Metric,
    configured: list[Method],
    *,
    inference: AsymptoticMean | AlwaysValid | MixedFamily | None,
    prior: Prior | None,
) -> tuple[list[Method], list[Method], list[Method]] | None:
    """Separate exact binomial, linear CUPED and legacy scalar-CUPED lanes."""
    if metric.type not in ("conversion", "retention"):
        return None
    if inference is not None or prior is not None:
        return None
    exact = [
        method
        for method in configured
        if method.variance_reduction not in ("cuped", "cuped_multicovariate")
    ]
    linear = [
        method for method in configured if method.variance_reduction == "cuped_multicovariate"
    ]
    legacy = [method for method in configured if method.variance_reduction == "cuped"]
    if legacy and (exact or linear):
        return exact, linear, legacy
    return None


_BINOMIAL_UNUSED_ADJUSTMENT_FIELDS = frozenset(
    {"ref_x", "cx1", "cx2", "cxy", "x_role", "cxden", "cxd"}
)

#: Slots a per-day metric value reads: the unmasked families. The uptake
#: mask is an encouragement first-stage input, never a per-day value.
_DAY_VALUE_SLOTS = tuple(slot for slot in OPTIONAL_SLOTS if SLOTS[slot].mask is None)


def _unadjusted_binomial_rows(
    rows: Sequence[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    """Project mixed-request rows onto the unadjusted Bernoulli family."""
    projected: list[Mapping[str, Any]] = []
    for row in rows:
        if _row_x_slot_is_covariate(row):
            projected.append(
                {
                    key: value
                    for key, value in row.items()
                    if key not in _BINOMIAL_UNUSED_ADJUSTMENT_FIELDS
                }
            )
        else:
            projected.append(row)
    return projected


class _PreparedLiftSlice(NamedTuple):
    live_rows: list[Mapping[str, Any]]
    control_n: dict[str, float]
    arm_n: dict[tuple[str, str], float]
    unestimable: dict[tuple[str, str], ExclusionReason]
    route2_pairs: set[tuple[str, str]]
    part: _MeanPartition


class _EstimatedCell(NamedTuple):
    metric: str
    group_id: str
    estimate: LiftEstimate


class _PosteriorUnavailable(NamedTuple):
    """A declared prior's exact unavailability, carried off a failed estimator row."""

    reason_code: str | None
    reason_context: Mapping[str, object] | None


class _UnavailableCell(NamedTuple):
    metric: str
    group_id: str
    method: Method
    method_role: Literal["decision", "sensitivity"]
    reason: ExclusionReason
    failure: Any | None = None
    posterior: _PosteriorUnavailable | None = None


_BreakoutCellOutcome = _EstimatedCell | _UnavailableCell


class _BreakoutMetricPass(NamedTuple):
    outcomes: tuple[_BreakoutCellOutcome, ...]
    computations: dict[tuple[str, str], DecisionComputation]
    metric_rows: dict[tuple[str, str], list[Mapping[str, Any]]]
    # Every estimator invocation's advisories in this segment, bound to its methods.
    advisories: dict[AdvisoryKey, tuple[ReadoutAdvisory, ...]]


class _BreakoutContext(NamedTuple):
    metrics: Sequence[Metric]
    correction: Correction
    segment_value: str
    dimension: str
    control_group: str
    source: str | None
    methods: list[Method] | None
    methods_by_metric: Mapping[str, list[Method]] | None
    prior: Prior | None
    prior_by_metric: Mapping[str, Prior | None] | None
    # Each metric's complete hypothesis at its count-eligible per-cell level.
    policy_by_metric: Mapping[str, _ReadoutCellPolicy]
    inference: AsymptoticMean | AlwaysValid | MixedFamily | None
    method_roles: Mapping[str, Literal["decision", "sensitivity"]] | None
    method_roles_by_metric: Mapping[str, Mapping[str, Literal["decision", "sensitivity"]]] | None
    warned_open_ended: set[str]
    rewarn_registry: dict[Any, int]
    all_pairs: set[tuple[str, str]]
    reliability_floor: int
    resolved_methods: list[Method]
    unit_frames_by_metric: Mapping[str, Mapping[str, Any]] | None
    covariates_by_metric: Mapping[str, Sequence[Any]] | None
    # Whether the cells form a ``correction="bh"`` family, whose decision rows are read below
    # their own level and so report the composite conversion p-value.
    family_member: bool
    method_evidence: Mapping[str, Any] | None = None


class _BreakoutRowsPass(NamedTuple):
    rows: list[BreakoutEstimate]
    family_entries: list[tuple[str, LiftEstimate, int]]


def _partition_breakout_summary(
    rows: Iterable[Mapping[str, Any]],
    *,
    dimension: str,
    control_group: str,
    methods_by_metric: Mapping[str, list[Method]] | None,
) -> tuple[dict[str, list[Mapping[str, Any]]], set[tuple[str, str]]]:
    """Partition breakout rows and validate each segment/metric/arm cell."""
    segments: dict[str, list[Mapping[str, Any]]] = {}
    all_pairs: set[tuple[str, str]] = set()
    seen_cells: set[tuple[str, str, str]] = set()
    for row in rows:
        value = str(row[dimension])
        segments.setdefault(value, []).append(row)
        group_id = str(row.get("group_id"))
        cell = (value, str(row["metric"]), group_id)
        if cell in seen_cells:
            _refuse(
                "breakout.run_breakout_duplicate",
                dimension=dimension,
                value=value,
                metric=row["metric"],
                group_id=group_id,
            )
        seen_cells.add(cell)
        if group_id != control_group and (
            methods_by_metric is None or methods_by_metric.get(str(row["metric"]), [])
        ):
            all_pairs.add((str(row["metric"]), group_id))
    return segments, all_pairs


def _prepare_lift_slice(
    rows: list[Mapping[str, Any]],
    *,
    control_group: str,
    metric_types: Mapping[str, str],
    binomial_gate_exempt_metrics: frozenset[str],
    nonpositive_mean_exempt_metrics: frozenset[str] = frozenset(),
    warning_label: str | None = None,
    unobserved_control_missing: bool = False,
) -> _PreparedLiftSlice:
    """Apply shared row/control-arm gates for one breakout or day slice.

    A metric whose control row was dropped for an outcome-based reason passes that reason to
    its treatment cells; ``no_control_arm`` is kept for an absent control row or one with fewer
    than two units. With ``unobserved_control_missing`` (breakout segments, where a zero-count
    row is an arm whose units had no value), a control row with no observations likewise makes
    its contrasts missing observations, as a zero-count treatment row already does."""
    part = _partition_nonpositive_mean_rows(
        rows,
        control_group=control_group,
        metric_types=metric_types,
        binomial_gate_exempt_metrics=binomial_gate_exempt_metrics,
        nonpositive_mean_exempt_metrics=nonpositive_mean_exempt_metrics,
    )
    if warning_label is not None:
        _warn_nonpositive_mean_partition(part, label=warning_label)
    control_n: dict[str, float] = {}
    arm_n: dict[tuple[str, str], float] = {}
    for row in part.live:
        row_metric = str(row["metric"])
        row_group = str(row.get("group_id"))
        arm_n[(row_metric, row_group)] = float(row["n"])
        if row_group == control_group:
            control_n[row_metric] = float(row["n"])
    unestimable: dict[tuple[str, str], ExclusionReason] = {}
    # Count eligibility comes first: a missing or one-unit control makes every contrast of its
    # metric count-excluded, whatever outcome reason its treatment row was dropped for.
    count_ineligible_control = {
        str(row["metric"]) for row in rows if str(row.get("group_id")) != control_group
    } - {str(row["metric"]) for row in rows if str(row.get("group_id")) == control_group} | {
        str(dropped.row["metric"])
        for dropped in part.dropped
        if str(dropped.row.get("group_id")) == control_group and dropped.reason == "few_units"
    }
    for dropped in part.dropped:
        group_id = str(dropped.row.get("group_id"))
        if group_id != control_group:
            metric_name = str(dropped.row["metric"])
            unestimable[(metric_name, group_id)] = (
                "no_control_arm"
                if dropped.reason != "few_units" and metric_name in count_ineligible_control
                else dropped.reason
            )
    control_drop_reason: dict[str, ExclusionReason] = {
        str(dropped.row["metric"]): dropped.reason
        for dropped in part.dropped
        if str(dropped.row.get("group_id")) == control_group
        and (
            dropped.reason == "nonpositive_mean"
            or (unobserved_control_missing and dropped.reason == "missing_metric_observations")
        )
    }
    route2_pairs: set[tuple[str, str]] = set()
    for row in rows:
        group_id = str(row.get("group_id"))
        metric_name = str(row["metric"])
        if group_id != control_group and metric_name not in part.live_control_metrics:
            pair = (metric_name, group_id)
            if pair not in unestimable and metric_name not in part.lost_control_metrics:
                route2_pairs.add(pair)
            unestimable.setdefault(pair, control_drop_reason.get(metric_name, "no_control_arm"))
    if not part.live_control_metrics and warning_label is not None:
        _warn(
            "breakout.estimates.slice_no_live_control_dropped"
            if part.lost_control_metrics
            else "breakout.estimates.slice_no_control_arm",
            warning_label=warning_label,
            control_group=control_group,
            stacklevel=3,
        )
    return _PreparedLiftSlice(part.live, control_n, arm_n, unestimable, route2_pairs, part)


def _adjusted_decision_metrics(
    metrics: Sequence[Metric],
    *,
    methods: list[Method] | None,
    methods_by_metric: Mapping[str, list[Method]] | None,
    method_roles: Mapping[str, Literal["decision", "sensitivity"]] | None,
    method_roles_by_metric: Mapping[str, Mapping[str, Literal["decision", "sensitivity"]]] | None,
) -> frozenset[str]:
    """Fixed-horizon metrics whose decision method adjusts by covariates: the shared gate may
    admit a one-unit binary arm for an unadjusted sibling, and the decision's own gate
    (``_gate_adjusted_rows``) leaves it out."""
    adjusted: set[str] = set()
    for metric in metrics:
        configured = _configured_methods_for_metric(
            metric.name, methods=methods, methods_by_metric=methods_by_metric
        )
        roles = _derive_method_roles(
            configured, (method_roles_by_metric or {}).get(metric.name, method_roles)
        )
        if any(
            method.variance_reduction in ("cuped", "cuped_multicovariate")
            and roles.get(method.name) == "decision"
            for method in configured
        ):
            adjusted.add(metric.name)
    return frozenset(adjusted)


def _count_estimable_cells(
    segments: Mapping[str, Sequence[Mapping[str, Any]]],
    prepared_by_segment: Mapping[str, _PreparedLiftSlice],
    all_pairs: set[tuple[str, str]],
    *,
    control_group: str,
    metric_types: Mapping[str, str],
    adjusted_decisions: frozenset[str],
    nonpositive_mean_exempt_metrics: frozenset[str] = frozenset(),
) -> dict[str, int]:
    """Per metric, how many (treatment arm, segment) cells its decision method's arm counts
    can estimate: that metric's Bonferroni ``k``, known before any outcome is read, and the
    size of its family. The cells it leaves out are the design-excluded ones a fixed-horizon
    BH family leaves out; a sensitivity method never changes them."""
    counts: dict[str, int] = {}
    for value, prepared in prepared_by_segment.items():
        rows = segments[value]
        regated = (
            _prepare_lift_slice(
                [row for row in rows if str(row["metric"]) in adjusted_decisions],
                control_group=control_group,
                metric_types=metric_types,
                binomial_gate_exempt_metrics=frozenset(),
                nonpositive_mean_exempt_metrics=nonpositive_mean_exempt_metrics,
                unobserved_control_missing=True,
            ).unestimable
            if adjusted_decisions
            else {}
        )
        present = {(str(row["metric"]), str(row.get("group_id"))) for row in rows}
        for metric_name, group_id in all_pairs & present:
            unestimable = regated if metric_name in adjusted_decisions else prepared.unestimable
            if unestimable.get((metric_name, group_id)) not in DESIGN_EXCLUSIONS:
                counts[metric_name] = counts.get(metric_name, 0) + 1
    return counts


def _finalize_breakout_metric_warnings(
    caught: Sequence[warnings.WarningMessage],
    skip_reasons: Mapping[str, str],
    skip_failures: Mapping[str, Any],
    prepared: _PreparedLiftSlice,
    context: _BreakoutContext,
    unestimable: dict[tuple[str, str], ExclusionReason],
    failures: dict[tuple[str, str], Any],
) -> dict[tuple[str, str], ExclusionReason]:
    """Replay metric warnings and map guarded metrics to exclusions."""
    for warning in caught:
        message = str(warning.message)
        if message.startswith("metric '") and "is open-ended" in message:
            metric_name = message.split("'", 2)[1]
            if metric_name in context.warned_open_ended:
                continue
            context.warned_open_ended.add(metric_name)
        warnings.warn_explicit(
            warning.message,
            warning.category,
            warning.filename,
            warning.lineno,
            registry=context.rewarn_registry,
        )
    for metric_name in sorted(skip_reasons):
        skip_reason = skip_reasons[metric_name]
        _warn(
            "breakout.estimates.metric_guarded_excluded",
            dimension=context.dimension,
            segment_value=context.segment_value,
            metric_name=metric_name,
            skip_reason=skip_reason,
            stacklevel=4,
        )
        failure = skip_failures.get(metric_name)
        reason = _failure_exclusion_reason(failure) if failure is not None else "estimation_failed"
        for row in prepared.live_rows:
            group_id = str(row.get("group_id"))
            if group_id != context.control_group and str(row["metric"]) == metric_name:
                pair = (metric_name, group_id)
                unestimable.setdefault(pair, reason)
                if failure is not None and failure.code != "estimation.engine.lift_guard":
                    failures.setdefault(pair, failure)
    return unestimable


def _failed_pairs(failures: Mapping[Any, Any]) -> list[tuple[tuple[str, str], Any]]:
    """(metric, arm) pair of each failure, taken from its hypothesis key; failure
    contexts come from the raising estimator and need not name the pair."""
    return [
        ((str(hypothesis.metric), str(hypothesis.group_id)), failure)
        for hypothesis, failure in failures.items()
    ]


def _record_failed_pairs(
    failures: Mapping[Any, Any], unestimable: dict[tuple[str, str], ExclusionReason]
) -> None:
    """Label each failed (metric, arm) pair even when other arms of the metric estimated."""
    for pair, failure in _failed_pairs(failures):
        unestimable.setdefault(pair, _failure_exclusion_reason(failure))


def _record_method_exclusions(
    excluded: Mapping[tuple[str, str], ExclusionReason],
    methods: Sequence[Method],
    roles: Mapping[str, Literal["decision", "sensitivity"]],
    method_unestimable: dict[tuple[str, str, str], ExclusionReason],
    unestimable: dict[tuple[str, str], ExclusionReason],
) -> None:
    """Keep each method's exclusion and only the decision method's family reason."""
    for pair, reason in excluded.items():
        for method in methods:
            method_unestimable[(*pair, method.name)] = reason
            if roles[method.name] == "decision":
                unestimable.setdefault(pair, reason)


def _keep_non_guard_failures(failures: Mapping[Any, Any], kept: dict[tuple[str, str], Any]) -> None:
    """Record failures that are not lift guards so the breakout computation reports
    them under their own code instead of an exclusion label."""
    for pair, failure in _failed_pairs(failures):
        if failure.code != "estimation.engine.lift_guard":
            kept.setdefault(pair, failure)


def _breakout_unavailable_computation(
    unestimable: Mapping[tuple[str, str], ExclusionReason],
    context: _BreakoutContext,
    original_failures: Mapping[tuple[str, str], Any] | None = None,
) -> DecisionComputation:
    from increment.decision import DecisionComputation, DecisionFailure, SegmentHypothesisKey

    failures: dict[Any, Any] = {}
    for (metric_name, group_id), reason in sorted(unestimable.items()):
        hypothesis = SegmentHypothesisKey(
            metric_name, group_id, "itt", context.dimension, context.segment_value
        )
        original = (original_failures or {}).get((metric_name, group_id))
        if original is not None:
            failure_context = dict(original.context)
            failure_context.update(
                {
                    "metric": metric_name,
                    "group_id": group_id,
                    "dimension": context.dimension,
                    "dimension_value": context.segment_value,
                }
            )
            failures[hypothesis] = DecisionFailure(hypothesis, original.code, failure_context)
        else:
            code = (
                "readout.cell.missing_metric_observations"
                if reason == "missing_metric_observations"
                else f"breakout.{reason}"
            )
            failures[hypothesis] = DecisionFailure(
                hypothesis,
                code,
                {
                    "metric": metric_name,
                    "group_id": group_id,
                    "dimension": context.dimension,
                    "dimension_value": context.segment_value,
                    "reason": reason,
                },
            )
    return DecisionComputation(results=(), evidence={}, failures=failures)


def _breakout_cell_outcomes(
    estimates: Sequence[LiftEstimate],
    unestimable: Mapping[tuple[str, str], ExclusionReason],
    method_unestimable: Mapping[tuple[str, str, str], ExclusionReason],
    context: _BreakoutContext,
    method_failures: Mapping[tuple[str, str, str], Any],
    original_failures: Mapping[tuple[str, str], Any],
    method_posteriors: Mapping[tuple[str, str, str], _PosteriorUnavailable],
) -> tuple[_BreakoutCellOutcome, ...]:
    """Create one immutable result-or-reason outcome for every requested cell."""
    successful = {(estimate.metric, estimate.group_id, estimate.method) for estimate in estimates}
    outcomes: list[_BreakoutCellOutcome] = [
        _EstimatedCell(estimate.metric, estimate.group_id, estimate) for estimate in estimates
    ]
    for (metric_name, group_id, method_name), reason in sorted(method_unestimable.items()):
        configured = _configured_methods_for_metric(
            metric_name,
            methods=context.methods,
            methods_by_metric=context.methods_by_metric,
        )
        roles = (context.method_roles_by_metric or {}).get(metric_name, context.method_roles)
        role_map = _derive_method_roles(configured, roles)
        method = next(method for method in configured if method.name == method_name)
        if (metric_name, group_id, method_name) not in successful:
            outcomes.append(
                _UnavailableCell(
                    metric_name,
                    group_id,
                    method,
                    role_map.get(method_name, "decision"),
                    reason,
                    method_failures.get((metric_name, group_id, method_name)),
                    method_posteriors.get((metric_name, group_id, method_name)),
                )
            )
    for (metric_name, group_id), reason in sorted(unestimable.items()):
        configured = _configured_methods_for_metric(
            metric_name,
            methods=context.methods,
            methods_by_metric=context.methods_by_metric,
        )
        roles = (context.method_roles_by_metric or {}).get(metric_name, context.method_roles)
        role_map = _derive_method_roles(configured, roles)
        outcomes.extend(
            _UnavailableCell(
                metric_name,
                group_id,
                method,
                role_map.get(method.name, "decision"),
                reason,
                method_failures.get(
                    (metric_name, group_id, method.name),
                    original_failures.get((metric_name, group_id)),
                ),
            )
            for method in configured
            # A method-specific exclusion already produced this method's row.
            if (metric_name, group_id, method.name) not in successful
            and (metric_name, group_id, method.name) not in method_unestimable
        )
    return tuple(outcomes)


def _warn_breakout_route2_pairs(
    prepared: _PreparedLiftSlice,
    context: _BreakoutContext,
) -> None:
    """Warn for live treatment rows lacking a metric's control row."""
    if not prepared.part.live_control_metrics:
        return
    for metric_name, group_id in sorted(prepared.route2_pairs):
        _warn(
            "breakout.estimates.route2_no_live_control_row",
            dimension=context.dimension,
            segment_value=context.segment_value,
            metric_name=metric_name,
            control_group=context.control_group,
            group_id=group_id,
            stacklevel=4,
        )


def _record_failed_method_rows(
    projected_results: Sequence[LiftEstimate],
    *,
    metric_name: str,
    method_group: Sequence[Method],
    resolved_roles: Mapping[str, Literal["decision", "sensitivity"]],
    method_unestimable: dict[tuple[str, str, str], ExclusionReason],
    method_failures: dict[tuple[str, str, str], Any],
    method_posteriors: dict[tuple[str, str, str], _PosteriorUnavailable],
    decision_failures: dict[Any, Any],
) -> set[tuple[str, str]]:
    """Record every pointless row as its method's own cell failure.

    A coded refusal on any method, or a withheld relative projection on a
    linear one (breakouts decide relatively), fails that ``(arm, method)``
    cell with the row's exact reason and the requested posterior's
    unavailability; a decision row's failure also enters the family.
    """
    from increment.decision import ArmHypothesisKey, DecisionFailure

    linear_names = {
        method.name
        for method in method_group
        if method.variance_reduction == "cuped_multicovariate"
    }
    failed = {
        (result.group_id, result.method)
        for result in projected_results
        if result.lift is None
        and (
            result.failure_code is not None
            or (result.method in linear_names and result.relative_unavailable_reason is not None)
        )
    }
    for group_id, method_name in failed:
        method_unestimable[(metric_name, group_id, method_name)] = "estimation_failed"
        failed_row = next(
            result
            for result in projected_results
            if result.group_id == group_id and result.method == method_name
        )
        failure_code, failure_context = (
            (failed_row.failure_code, failed_row.failure_context)
            if failed_row.failure_code is not None
            else (failed_row.relative_error_code, failed_row.relative_error_context)
        )
        assert failure_code is not None and failure_context is not None
        failure = DecisionFailure(
            ArmHypothesisKey(metric_name, group_id, "itt"), failure_code, failure_context
        )
        method_failures[(metric_name, group_id, method_name)] = failure
        if failed_row.posterior_available is False:
            method_posteriors[(metric_name, group_id, method_name)] = _PosteriorUnavailable(
                failed_row.posterior_reason_code, failed_row.posterior_reason_context
            )
        if resolved_roles.get(method_name, "decision") == "decision":
            decision_failures[failure.hypothesis] = failure
    return failed


def _without_failed_cells(
    computation: DecisionComputation,
    projected_results: list[LiftEstimate],
    *,
    metric_name: str,
    decision_failures: dict[Any, Any],
    failed_method_results: set[tuple[str, str]],
    resolved_roles: Mapping[str, Literal["decision", "sensitivity"]],
) -> DecisionComputation:
    """*computation* over its projected rows, without the evidence of its failed cells.

    It is returned as is when no row, failure or method cell changed.
    """
    if (
        projected_results == list(computation.results)
        and len(decision_failures) == len(computation.failures)
        and not failed_method_results
    ):
        return computation
    failed_hypotheses = {
        hypothesis
        for hypothesis, failure in computation.failures.items()
        if failure.context.get("projection") != "absolute"
    }
    failed_groups = {
        group_id
        for group_id, method_name in failed_method_results
        if resolved_roles.get(method_name, "decision") == "decision"
    }
    failed_hypotheses.update(
        key
        for key in computation.evidence
        if getattr(key, "metric", None) == metric_name
        and getattr(key, "group_id", None) in failed_groups
    )
    return _narrowed(
        computation,
        results=(
            result
            for result in projected_results
            if result.lift is not None
            or (result.group_id, result.method) not in failed_method_results
        ),
        evidence={
            key: value
            for key, value in computation.evidence.items()
            if key not in failed_hypotheses
        },
        failures=decision_failures,
    )


def _settled_computation(
    computation: DecisionComputation[LiftEstimate],
    *,
    metric_name: str,
    method_group: Sequence[Method],
    resolved_roles: Mapping[str, Literal["decision", "sensitivity"]],
    method_unestimable: dict[tuple[str, str, str], ExclusionReason],
    method_failures: dict[tuple[str, str, str], Any],
    method_posteriors: dict[tuple[str, str, str], _PosteriorUnavailable],
) -> DecisionComputation[LiftEstimate]:
    """*computation* with each failure on the cell it belongs to.

    Every failure is recorded for its own method; only the decision method's remain as
    failures of the family.
    """
    from increment.decision import ArmHypothesisKey

    decision_failures: dict[Any, Any] = {}
    projected_results = list(computation.results)
    for hypothesis, failure in computation.failures.items():
        if not isinstance(hypothesis, ArmHypothesisKey):
            continue
        method_name = failure.context.get(
            "method", method_group[0].name if len(method_group) == 1 else None
        )
        if method_name is not None:
            method_failures[(metric_name, str(hypothesis.group_id), str(method_name))] = failure
        if failure.context.get("projection") == "absolute":
            projected_results = [
                result.model_copy(
                    update={
                        "failure_code": failure.code,
                        "failure_context": dict(failure.context),
                    }
                )
                if result.metric == metric_name
                and result.group_id == str(hypothesis.group_id)
                and (method_name is None or result.method == method_name)
                else result
                for result in projected_results
            ]
        elif resolved_roles.get(method_name, "decision") == "sensitivity":
            method_unestimable[(metric_name, str(hypothesis.group_id), str(method_name))] = (
                "estimation_failed"
            )
        else:
            decision_failures[hypothesis] = failure
    failed_method_results = _record_failed_method_rows(
        projected_results,
        metric_name=metric_name,
        method_group=method_group,
        resolved_roles=resolved_roles,
        method_unestimable=method_unestimable,
        method_failures=method_failures,
        method_posteriors=method_posteriors,
        decision_failures=decision_failures,
    )
    return _without_failed_cells(
        computation,
        projected_results,
        metric_name=metric_name,
        decision_failures=decision_failures,
        failed_method_results=failed_method_results,
        resolved_roles=resolved_roles,
    )


def _method_input_groups(
    configured: Sequence[Method],
    mixed_groups: Sequence[list[Method]] | None,
    *,
    method_scoped: bool,
) -> list[list[Method]]:
    groups = (
        (
            [
                method
                for method in configured
                if method.variance_reduction != "cuped_multicovariate"
            ],
            [
                method
                for method in configured
                if method.variance_reduction == "cuped_multicovariate"
            ],
        )
        if mixed_groups is None
        else mixed_groups
    )
    result = []
    for group in groups:
        if method_scoped and any(method.variance_reduction == "cuped" for method in group):
            result.extend([method] for method in group)
        elif group:
            result.append(group)
    return result


def _gate_adjusted_rows(
    method_rows: Sequence[Mapping[str, Any]],
    method: Method,
    metric: Metric,
    prepared: _PreparedLiftSlice,
    context: _BreakoutContext,
    *,
    warning_label: str | None,
) -> _PreparedLiftSlice:
    """Gate the arms of one adjusted method's rows by what that method needs of them.

    The shared gate answers for every method at once: it admits one-unit binary arms for
    an exact sibling and has not read this method's rows. A mixed-covariate fit also takes
    the arms that gate dropped for their outcome mean, since all arms share it.
    """
    linear = method.variance_reduction == "cuped_multicovariate"
    dropped = [
        dropped.row
        for dropped in prepared.part.dropped
        if linear and str(dropped.row["metric"]) == metric.name
    ]
    absolute = context.policy_by_metric[metric.name].null_abs is not None
    return _prepare_lift_slice(
        [*method_rows, *dropped],
        control_group=context.control_group,
        metric_types={metric.name: metric.type},
        binomial_gate_exempt_metrics=frozenset(),
        nonpositive_mean_exempt_metrics=(
            frozenset({metric.name})
            if linear or (absolute and metric.type != "ratio")
            else frozenset()
        ),
        warning_label=warning_label,
        unobserved_control_missing=True,
    )


def _scalar_breakout_input(
    evidence: Any,
    method: Method,
    rows: Sequence[Mapping[str, Any]],
    context: _BreakoutContext,
    metric_name: str,
    method_role: Literal["decision", "sensitivity"],
):
    """Retain a scalar input or its own immutable cell failure evidence."""
    from increment.decision import ArmHypothesisKey, DecisionComputation, DecisionFailure

    try:
        return (
            list(
                evidence.rows_for_method(
                    method,
                    dimension=context.dimension,
                    dimension_value=context.segment_value,
                )
            ),
            {},
            None,
        )
    except CodedError as exc:
        if exc.code not in SCALAR_COVARIATE_REFUSALS:
            raise
        failures = {
            (metric_name, str(row["group_id"]), method.name): DecisionFailure(
                ArmHypothesisKey(metric_name, str(row["group_id"]), "itt"),
                exc.code,
                exc.context,
            )
            for row in rows
            if str(row["group_id"]) != context.control_group
        }
    computation = (
        _rekey_segment_computation(
            DecisionComputation(
                results=(),
                evidence={},
                failures={failure.hypothesis: failure for failure in failures.values()},
            ),
            dimension=context.dimension,
            dimension_value=context.segment_value,
        )
        if method_role == "decision"
        else None
    )
    return None, failures, computation


def _estimate_breakout_slice_metrics(  # noqa: PLR0915
    prepared: _PreparedLiftSlice,
    context: _BreakoutContext,
) -> _BreakoutMetricPass:
    """Estimate each live breakout metric and retain immutable cell outcomes."""

    declared_names = {m.name for m in context.metrics}
    unknown_metrics = {str(r["metric"]) for r in prepared.live_rows} - declared_names
    if unknown_metrics:
        _refuse(
            "breakout.metric_found_group",
            unknown_metrics=sorted(unknown_metrics),
            declared_names=sorted(declared_names),
        )
    unestimable = dict(prepared.unestimable)
    _warn_breakout_route2_pairs(prepared, context)
    estimates: list[LiftEstimate] = []
    method_unestimable: dict[tuple[str, str, str], ExclusionReason] = {}
    method_failures: dict[tuple[str, str, str], Any] = {}
    method_posteriors: dict[tuple[str, str, str], _PosteriorUnavailable] = {}
    computations: dict[tuple[str, str], DecisionComputation] = {}
    metric_rows: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    skip_reason_by_metric: dict[str, str] = {}
    skip_failure_by_metric: dict[str, Any] = {}
    original_failures: dict[tuple[str, str], Any] = {}
    advisories: dict[AdvisoryKey, tuple[ReadoutAdvisory, ...]] = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for metric in context.metrics:
            if context.methods_by_metric is not None and not context.methods_by_metric.get(
                metric.name, []
            ):
                continue
            if metric.name not in prepared.part.live_control_metrics:
                continue
            rows = [r for r in prepared.live_rows if str(r["metric"]) == metric.name]
            if not rows:
                continue
            policy = context.policy_by_metric[metric.name]
            configured = _configured_methods_for_metric(
                metric.name,
                methods=context.methods,
                methods_by_metric=context.methods_by_metric,
            )
            requested_roles = (context.method_roles_by_metric or {}).get(
                metric.name, context.method_roles
            )
            resolved_roles = _derive_method_roles(configured, requested_roles)
            metric_prior = (context.prior_by_metric or {}).get(metric.name, context.prior)
            mixed_groups = _mixed_binomial_method_groups(
                metric,
                configured,
                inference=context.inference,
                prior=metric_prior,
            )
            metric_evidence = (context.method_evidence or {}).get(metric.name)
            absolute_ratio = metric.type == "ratio" and policy.null_abs is not None
            groups = _method_input_groups(
                configured,
                mixed_groups,
                method_scoped=metric_evidence is not None or absolute_ratio,
            )
            for method_group in groups:
                legacy_lane = method_group[0].variance_reduction == "cuped"
                linear_lane = method_group[0].variance_reduction == "cuped_multicovariate"
                method_rows = rows
                fit_arms: frozenset[str] = frozenset()
                if metric_evidence is not None and legacy_lane:
                    method_rows, failed_inputs, failed_computation = _scalar_breakout_input(
                        metric_evidence,
                        method_group[0],
                        rows,
                        context,
                        metric.name,
                        resolved_roles[method_group[0].name],
                    )
                    method_failures.update(failed_inputs)
                    method_unestimable.update(dict.fromkeys(failed_inputs, "estimation_failed"))
                    method_posteriors.update(
                        {
                            key: _PosteriorUnavailable(failure.code, failure.context)
                            for key, failure in failed_inputs.items()
                        }
                        if metric_prior is not None
                        else {}
                    )
                    if failed_computation is not None:
                        computations[(context.segment_value, metric.name)] = failed_computation
                        _record_failed_pairs(failed_computation.failures, unestimable)
                        _keep_non_guard_failures(failed_computation.failures, original_failures)
                    if method_rows is None:
                        continue
                if legacy_lane or linear_lane:
                    regated = legacy_lane and (mixed_groups is not None or absolute_ratio)
                    gated = _gate_adjusted_rows(
                        method_rows,
                        method_group[0],
                        metric,
                        prepared,
                        context,
                        warning_label=(
                            f"run_breakout: segment {context.dimension}="
                            f"{context.segment_value!r} method={method_group[0].name!r}"
                            if regated
                            else None
                        ),
                    )
                    _record_method_exclusions(
                        {
                            pair: reason
                            for pair, reason in gated.unestimable.items()
                            if regated or pair not in prepared.unestimable
                        },
                        method_group,
                        resolved_roles,
                        method_unestimable,
                        unestimable,
                    )
                    if not gated.part.live_control_metrics:
                        continue
                    fit_arms = frozenset(str(row["group_id"]) for row in gated.live_rows)
                    method_rows = [row for row in method_rows if str(row["group_id"]) in fit_arms]
                elif mixed_groups is not None:
                    method_rows = _unadjusted_binomial_rows(rows)
                if any(resolved_roles[method.name] == "decision" for method in method_group):
                    # What the decision was estimated from; a selected cell is estimated again
                    # from the same rows.
                    metric_rows[(context.segment_value, metric.name)] = list(method_rows)
                computation, skip_reason = _estimate_lift_computation_or_reason(
                    metric=metric,
                    summary=method_rows,
                    control_group=context.control_group,
                    prior=metric_prior,
                    alpha=policy.alpha,
                    alternative=policy.alternative,
                    null_lift=policy.null_lift,
                    null_abs=policy.null_abs,
                    methods=method_group,
                    inference=context.inference,
                    method_roles={
                        method.name: resolved_roles[method.name] for method in method_group
                    },
                    unit_frame=(
                        context.unit_frames_by_metric.get(metric.name, {}).get(
                            context.segment_value
                        )
                        if context.unit_frames_by_metric is not None
                        else None
                    ),
                    fit_arms=fit_arms,
                    covariates=(context.covariates_by_metric or {}).get(metric.name, ()),
                    method_fit_answers=(
                        cast(Any, metric_evidence).method_fit_answers
                        if metric_evidence is not None
                        else ()
                    ),
                    breakout_cell=BreakoutCell(
                        breakout=BreakoutIdentity(context.dimension, context.source),
                        value=None
                        if context.segment_value == "__null__"
                        else context.segment_value,
                        is_null=context.segment_value == "__null__",
                    ),
                    family_member=context.family_member,
                )
                if computation is not None:
                    collect_advisories(
                        advisories,
                        computation.advisories,
                        (method.name for method in method_group),
                    )
                    computation = _settled_computation(
                        computation,
                        metric_name=metric.name,
                        method_group=method_group,
                        resolved_roles=resolved_roles,
                        method_unestimable=method_unestimable,
                        method_failures=method_failures,
                        method_posteriors=method_posteriors,
                    )
                if computation is not None and computation.failures:
                    _keep_non_guard_failures(computation.failures, original_failures)
                    _record_failed_pairs(computation.failures, unestimable)
                    if not computation.results:
                        failure = next(iter(computation.failures.values()))
                        skip_reason = failure.display()
                        skip_failure_by_metric[metric.name] = failure
                if computation is not None and (
                    (context.segment_value, metric.name) not in computations
                    or any(result.method_role == "decision" for result in computation.results)
                ):
                    computations[(context.segment_value, metric.name)] = _rekey_segment_computation(
                        computation,
                        dimension=context.dimension,
                        dimension_value=context.segment_value,
                    )
                if skip_reason is not None:
                    skip_reason_by_metric[metric.name] = skip_reason
                elif computation is not None:
                    estimates.extend(computation.results)
    unestimable = _finalize_breakout_metric_warnings(
        caught,
        skip_reason_by_metric,
        skip_failure_by_metric,
        prepared,
        context,
        unestimable,
        original_failures,
    )
    produced = {(estimate.metric, estimate.group_id) for estimate in estimates}
    for pair in context.all_pairs - produced:
        if pair not in unestimable:
            metric_name, group_id = pair
            if prepared.part.live_control_metrics:
                _warn(
                    "breakout.estimates.no_row_for_group_metric",
                    dimension=context.dimension,
                    segment_value=context.segment_value,
                    group_id=group_id,
                    metric_name=metric_name,
                    stacklevel=3,
                )
            unestimable[pair] = (
                "no_treatment_arm"
                if metric_name in prepared.part.live_control_metrics
                else "no_control_arm"
            )
    if unestimable:
        computations[(context.segment_value, "__unavailable__")] = (
            _breakout_unavailable_computation(unestimable, context, original_failures)
        )
    return _BreakoutMetricPass(
        _breakout_cell_outcomes(
            estimates,
            unestimable,
            method_unestimable,
            context,
            method_failures,
            original_failures,
            method_posteriors,
        ),
        computations,
        metric_rows,
        advisories,
    )


def _append_breakout_slice_rows(
    prepared: _PreparedLiftSlice,
    context: _BreakoutContext,
    metric_pass: _BreakoutMetricPass,
    result_start: int,
) -> _BreakoutRowsPass:
    """Project immutable cell outcomes into one segment's output rows."""
    rows: list[BreakoutEstimate] = []
    family_entries: list[tuple[str, LiftEstimate, int]] = []
    for outcome in metric_pass.outcomes:
        if isinstance(outcome, _EstimatedCell):
            estimate = outcome.estimate
            treatment_n = prepared.arm_n.get((estimate.metric, estimate.group_id))
            control_n = prepared.control_n.get(estimate.metric)
            estimate = estimate.model_copy(
                update={
                    "family_procedure": context.correction
                    if context.correction in ("bh", "bonferroni")
                    else None
                }
            )
            rows.append(
                _breakout_estimate_row(
                    estimate,
                    dimension=context.dimension,
                    dimension_value=context.segment_value,
                    source=context.source,
                    n_treat=treatment_n,
                    n_control=control_n,
                    low_reliability=(
                        treatment_n is not None and treatment_n < context.reliability_floor
                    )
                    or (control_n is not None and control_n < context.reliability_floor),
                )
            )
            if context.correction == "bh":
                family_entries.append(
                    (context.segment_value, estimate, result_start + len(rows) - 1)
                )
            continue
        failure_code = (
            "readout.cell.missing_metric_observations"
            if outcome.reason == "missing_metric_observations"
            else None
        )
        failure_context = (
            {
                "metric": outcome.metric,
                "group_id": outcome.group_id,
                "dimension": context.dimension,
                "dimension_value": context.segment_value,
                "reason": outcome.reason,
            }
            if failure_code is not None
            else None
        )
        family = (
            {
                "excluded": outcome.reason,
                "role": "exploratory",
                "failure_code": failure_code,
                "failure_context": failure_context,
                "sampling_available": False,
                "sampling_reason_code": failure_code,
                "sampling_reason_context": failure_context,
            }
            if outcome.reason == "missing_metric_observations"
            else {}
        )
        rows.append(
            _unavailable_breakout_row(
                outcome,
                dimension=context.dimension,
                dimension_value=context.segment_value,
                source=context.source,
                policy=context.policy_by_metric[outcome.metric],
                lift=None,
                **family,
            )
        )
    return _BreakoutRowsPass(rows, family_entries)


def _unavailable_breakout_row(
    outcome: _UnavailableCell,
    *,
    dimension: str,
    dimension_value: str,
    source: str | None,
    policy: _ReadoutCellPolicy,
    **family: Any,
) -> BreakoutEstimate:
    """One identity-preserving unavailable row with its exact reason, and the
    requested posterior's unavailability when the failed estimator row stated it."""
    fields: dict[str, Any] = {
        "metric": outcome.metric,
        "group_id": outcome.group_id,
        "method": outcome.method.name,
        "method_role": outcome.method_role,
        "dimension": dimension,
        "dimension_value": dimension_value,
        "source": source,
        "alternative": policy.alternative,
        "null_lift": policy.null_lift,
        "null_abs": policy.null_abs,
        "policy_name": policy.policy_name,
        "lift": None,
        "excluded": outcome.reason,
        "failure_code": None if outcome.failure is None else outcome.failure.code,
        "failure_context": None if outcome.failure is None else outcome.failure.context,
        "sampling_available": False,
        "sampling_reason_code": (
            f"breakout.{outcome.reason}" if outcome.failure is None else outcome.failure.code
        ),
        "sampling_reason_context": (
            {"reason": outcome.reason} if outcome.failure is None else outcome.failure.context
        ),
        "posterior_available": None if outcome.posterior is None else False,
        "posterior_reason_code": (
            None if outcome.posterior is None else outcome.posterior.reason_code
        ),
        "posterior_reason_context": (
            None if outcome.posterior is None else outcome.posterior.reason_context
        ),
        "role": "exploratory",
    }
    fields.update(family)
    return BreakoutEstimate(**fields)


class _BreakoutFamilyContext(NamedTuple):
    segments: dict[str, list[Mapping[str, Any]]]
    all_pairs: set[tuple[str, str]]
    family_entries: list[tuple[str, LiftEstimate, int]]
    metric_rows_by_segment_metric: dict[tuple[str, str], list[Mapping[str, Any]]]
    segment_computations: dict[tuple[str, str], DecisionComputation[LiftEstimate]]
    metrics: Sequence[Metric]
    correction: Correction
    q: float
    inference: AsymptoticMean | AlwaysValid | MixedFamily | None
    alpha: float
    control_group: str
    dimension: str
    methods: list[Method] | None
    methods_by_metric: Mapping[str, list[Method]] | None
    prior: Prior | None
    prior_by_metric: Mapping[str, Prior | None] | None
    policy_by_metric: Mapping[str, _ReadoutCellPolicy]
    method_roles: Mapping[str, Literal["decision", "sensitivity"]] | None
    method_roles_by_metric: Mapping[str, Mapping[str, Literal["decision", "sensitivity"]]] | None


def _breakout_family_cells(
    segments: Mapping[str, Sequence[Mapping[str, Any]]], all_pairs: set[tuple[str, str]]
) -> list[tuple[str, str, str]]:
    """``(segment value, metric, arm)`` of every hypothesis a ``correction="bh"`` family
    tests: each treatment arm of each metric, in each segment that carries the metric."""
    return [
        (segment_value, metric_name, group_id)
        for segment_value in sorted(segments)
        for metric_name, group_id in sorted(all_pairs)
        if metric_name in {str(row["metric"]) for row in segments[segment_value]}
    ]


def _apply_breakout_family_correction(  # noqa: PLR0915
    results: list[BreakoutEstimate],
    context: _BreakoutFamilyContext,
) -> list[BreakoutEstimate]:
    """Select the flat breakout family and re-estimate selected cells."""
    segments = context.segments
    all_pairs = context.all_pairs
    family_entries = context.family_entries
    metric_rows_by_segment_metric = context.metric_rows_by_segment_metric
    segment_computations = context.segment_computations
    metrics = context.metrics
    correction = context.correction
    q = context.q
    inference = context.inference
    alpha = context.alpha
    control_group = context.control_group
    dimension = context.dimension
    methods = context.methods
    methods_by_metric = context.methods_by_metric
    prior = context.prior
    prior_by_metric = context.prior_by_metric
    method_roles = context.method_roles
    method_roles_by_metric = context.method_roles_by_metric
    from increment.decision import DecisionFailure, SegmentHypothesisKey

    if correction != "bh":
        return results
    count_excluded = {
        (row.dimension_value, row.metric, row.group_id)
        for row in results
        if row.method_role == "decision" and design_excluded(row)
    }
    family_keys = [
        SegmentHypothesisKey(metric_name, group_id, "itt", dimension, segment_value)
        for segment_value, metric_name, group_id in _breakout_family_cells(segments, all_pairs)
        if (segment_value, metric_name, group_id) not in count_excluded
    ]
    if not family_keys:
        return results
    canonical_rows = {
        (segment_value, estimate.metric, estimate.group_id): estimate
        for segment_value, estimate, _idx in family_entries
        if estimate.method_role == "decision"
    }
    family_cells = [
        (key, canonical_rows.get((key.dimension_value, key.metric, key.group_id)))
        for key in family_keys
    ]
    outcome = select_family(
        decision_cells(family_cells),
        q,
        inference,
        alpha,
        computation=_merge_decision_computations(tuple(segment_computations.values())),
    )
    family_record = {
        "family_axes": ("metric", "arm", "segment"),
        "family_q": outcome.q,
        "family_threshold": outcome.realized_threshold,
        "family_size": outcome.n_family,
    }
    for index, row in enumerate(results):
        if row.method_role != "decision" or row.lift is not None:
            continue
        key = SegmentHypothesisKey(row.metric, row.group_id, "itt", dimension, row.dimension_value)
        if key not in outcome.canonical_method:
            continue
        results[index] = row.model_copy(
            update={
                **family_record,
                "family_procedure": "bh",
                "discovery": family_discovery(outcome, key),
                "family_nominal_alpha": (alpha if family_discovery(outcome, key) else None),
            }
        )
    selected_keys = outcome.selected
    if outcome.fcr_alpha is None:
        for segment_value, estimate, idx in family_entries:
            key = SegmentHypothesisKey(
                estimate.metric, estimate.group_id, "itt", dimension, segment_value
            )
            results[idx] = results[idx].model_copy(
                update={
                    "role": "exploratory",
                    "discovery": (
                        family_discovery(outcome, key)
                        if estimate.method_role == "decision"
                        else None
                    ),
                    "family_axes": family_record["family_axes"]
                    if estimate.method_role == "decision"
                    else None,
                    "family_q": family_record["family_q"]
                    if estimate.method_role == "decision"
                    else None,
                    "family_threshold": family_record["family_threshold"]
                    if estimate.method_role == "decision"
                    else None,
                    "family_size": family_record["family_size"]
                    if estimate.method_role == "decision"
                    else None,
                    "family_nominal_alpha": (
                        alpha
                        if estimate.method_role == "decision" and family_discovery(outcome, key)
                        else None
                    ),
                    "family_procedure": "bh" if estimate.method_role == "decision" else None,
                }
            )
        return results
    metrics_by_name = {metric.name: metric for metric in metrics}
    selected_segment_metrics = {(key.dimension_value, key.metric) for key in selected_keys}
    reestimated: dict[tuple[str, str], list[LiftEstimate]] = {}
    decision_method_by_metric: dict[str, Method] = {}
    for segment_value, metric_name in selected_segment_metrics:
        policy = context.policy_by_metric[metric_name]
        metric_rows = metric_rows_by_segment_metric[(segment_value, metric_name)]
        metric_methods = (methods_by_metric or {}).get(metric_name, methods) or [
            Method(name="unadjusted")
        ]
        requested_roles = (method_roles_by_metric or {}).get(metric_name, method_roles)
        metric_roles = _derive_method_roles(metric_methods, requested_roles)
        decision_name = next(name for name, role in metric_roles.items() if role == "decision")
        decision_method = next(
            (method for method in metric_methods if method.name == decision_name),
            metric_methods[0] if metric_methods else Method(name="unadjusted"),
        )
        decision_method_by_metric[metric_name] = decision_method
        if decision_method.variance_reduction == "cuped_multicovariate":
            # Only a selected cell is rebuilt at the FCR level; an unselected
            # sibling keeps its nominal row, so its wider interval is never built.
            selected_alpha = _fcr_alpha_for(policy.alternative, outcome.fcr_alpha)
            reestimated[(segment_value, metric_name)] = [
                open_bound_from_two_sided_at_target(
                    reintervalize_cuped_decision(
                        row,
                        selected_alpha,
                        alternative=policy.alternative,
                        metric=metrics_by_name[metric_name],
                        method=decision_method,
                        prior=(prior_by_metric or {}).get(metric_name, prior),
                    )
                )
                for (cell_segment, cell_metric, group_id), row in canonical_rows.items()
                if cell_segment == segment_value
                and cell_metric == metric_name
                and SegmentHypothesisKey(cell_metric, group_id, "itt", dimension, cell_segment)
                in selected_keys
            ]
            continue
        re_estimates, _reason, _failures, _advisories = _estimate_lift_or_reason(
            metrics=[metrics_by_name[metric_name]],
            summary=metric_rows,
            control_group=control_group,
            prior=(prior_by_metric or {}).get(metric_name, prior),
            alpha=_fcr_alpha_for(policy.alternative, outcome.fcr_alpha),
            methods=[decision_method],
            alternative=policy.alternative,
            null_lift=policy.null_lift,
            null_abs=policy.null_abs,
            inference=None,
            method_roles={decision_name: "decision"},
            route_tail=fcr_route_tail(policy.alternative, outcome.fcr_alpha),
        )
        if re_estimates:
            reestimated[(segment_value, metric_name)] = [
                open_bound_from_two_sided_at_target(r) for r in re_estimates
            ]
    for segment_value, estimate, idx in family_entries:
        key = SegmentHypothesisKey(
            estimate.metric, estimate.group_id, "itt", dimension, segment_value
        )
        if key not in selected_keys:
            results[idx] = results[idx].model_copy(
                update={
                    "role": "exploratory",
                    "discovery": (
                        family_discovery(outcome, key)
                        if estimate.method_role == "decision"
                        else None
                    ),
                    "family_axes": family_record["family_axes"]
                    if estimate.method_role == "decision"
                    else None,
                    "family_q": family_record["family_q"]
                    if estimate.method_role == "decision"
                    else None,
                    "family_threshold": family_record["family_threshold"]
                    if estimate.method_role == "decision"
                    else None,
                    "family_size": family_record["family_size"]
                    if estimate.method_role == "decision"
                    else None,
                    "family_nominal_alpha": (
                        alpha
                        if estimate.method_role == "decision" and family_discovery(outcome, key)
                        else None
                    ),
                    "family_procedure": "bh" if estimate.method_role == "decision" else None,
                }
            )
            continue
        if estimate.method_role != "decision":
            results[idx] = results[idx].model_copy(
                update={
                    "role": "exploratory",
                    "discovery": None,
                    "family_axes": None,
                    "family_q": None,
                    "family_procedure": None,
                    "family_threshold": None,
                }
            )
            continue
        candidates = reestimated.get((segment_value, estimate.metric), [])
        match = next(
            (
                candidate
                for candidate in candidates
                if candidate.group_id == estimate.group_id and candidate.method == estimate.method
            ),
            None,
        )
        if match is None:
            raise AssertionError(
                f"run_breakout: selected cell {key!r} has no matching "
                "FCR re-estimate; pass-2 estimation diverged from "
                "pass-1 for the same retained moments"
            )
        original = results[idx]
        family_fields = {
            "discovery": family_discovery(outcome, key),
            "family_axes": ("metric", "arm", "segment"),
            "family_q": outcome.q,
            "family_threshold": outcome.realized_threshold,
        }
        if match.failure_code is not None:
            # The selected linear cell could not be rebuilt at the FCR level;
            # it stays an identity-preserving unavailable row with the refusal.
            results[idx] = _unavailable_breakout_row(
                _UnavailableCell(
                    match.metric,
                    match.group_id,
                    decision_method_by_metric[match.metric],
                    "decision",
                    "estimation_failed",
                    DecisionFailure(key, match.failure_code, match.failure_context or {}),
                    (
                        _PosteriorUnavailable(
                            match.posterior_reason_code, match.posterior_reason_context
                        )
                        if match.posterior_available is False
                        else None
                    ),
                ),
                dimension=dimension,
                dimension_value=segment_value,
                source=original.source,
                policy=context.policy_by_metric[match.metric],
                n_treat=original.n_treat,
                n_control=original.n_control,
                low_reliability=original.low_reliability,
                family_procedure="bh",
                family_nominal_alpha=alpha,
                family_size=outcome.n_family,
                **family_fields,
            )
            continue
        results[idx] = _breakout_estimate_row(
            carry_nominal_evidence(estimate, match),
            dimension=dimension,
            dimension_value=segment_value,
            source=original.source,
            n_treat=original.n_treat,
            n_control=original.n_control,
            low_reliability=original.low_reliability,
            role="exploratory",
            **family_fields,
        ).model_copy(
            update={
                "family_procedure": "bh",
                "family_nominal_alpha": alpha,
                "family_size": outcome.n_family,
            }
        )
    return results


class _SequentialBreakoutRequest(NamedTuple):
    control_group: str
    dimension: str
    alpha: float
    alternative: Alternative
    correction: Correction
    q: float
    source: str | None
    reliability_floor: int


def _snapshot_breakout(
    snapshot: SequentialSnapshot,
    metrics: Sequence[Metric],
    inference: AsymptoticMean | AlwaysValid | MixedFamily,
    request: _SequentialBreakoutRequest,
    advisories: dict[CellKey, tuple[ReadoutAdvisory, ...]] | None,
) -> BreakoutEstimates:
    from increment.estimation.sequential_runtime import (
        selected_snapshot_results,
        validate_engine_request,
    )
    from increment.sequential_source import validate_breakout_registration

    reg = inference.registration
    validate_engine_request(snapshot, metrics, alpha=None, alternative=request.alternative)
    validate_breakout_registration(
        reg,
        control_group=request.control_group,
        dimension=request.dimension,
        correction=request.correction,
        q=request.q,
        alpha_by_metric={m.metric: request.alpha for m in reg.models},
    )
    rows, row_advisories = selected_snapshot_results(
        snapshot, inference, nominal_alpha=request.alpha
    )
    output = []
    for row in rows:
        cp = row.require_sequential_result().checkpoint
        output.append(
            _breakout_estimate_row(
                row.model_copy(update={"role": "exploratory"}),
                dimension=request.dimension,
                dimension_value=cp.cell.segment[0][1],
                source=request.source,
                n_treat=cp.treatment.n,
                n_control=cp.control.n,
                low_reliability=min(cp.treatment.n, cp.control.n) < request.reliability_floor,
                discovery=row.discovery,
                family_axes=row.family_axes,
                family_q=row.family_q,
                family_threshold=row.family_threshold,
            )
        )
    if advisories is not None:
        advisories.update(cell_advisories(output, row_advisories))
    return BreakoutEstimates(stamp_multiplicity_status(output, correction=request.correction))


def run_breakout(  # noqa: PLR0913
    summary: SequentialSnapshot | IntoDataFrame | Iterable[Mapping[str, Any]] | None,
    metrics: Sequence[Metric],
    *,
    control_group: str,
    dimension: str,
    source: str | None = None,
    methods: list[Method] | None = None,
    prior: Prior | None = None,
    alpha: float = 0.05,
    alternative: Alternative = "two-sided",
    correction: Correction = "none",
    q: float = 0.10,
    inference: AsymptoticMean | AlwaysValid | MixedFamily | None = None,
    reliability_floor: int = DEFAULT_RELIABILITY_FLOOR,
    method_roles: Mapping[str, Literal["decision", "sensitivity"]] | None = None,
    method_roles_by_metric: Mapping[str, Mapping[str, Literal["decision", "sensitivity"]]]
    | None = None,
    methods_by_metric: Mapping[str, list[Method]] | None = None,
    _prior_by_metric: Mapping[str, Prior | None] | None = None,
    _method_evidence_by_metric: Mapping[str, Any] | None = None,
    unit_frames_by_metric: Mapping[str, Mapping[str, Any]] | None = None,
    covariates_by_metric: Mapping[str, Sequence[Any]] | None = None,
    policy_name: Literal["compiled_plan", "default_exploratory"] = "default_exploratory",
    _cell_advisories: dict[CellKey, tuple[ReadoutAdvisory, ...]] | None = None,
) -> BreakoutEstimates:
    """Estimate lift for every distinct value of a dimension. Partitions
    ``summary`` on ``dimension`` before calling ``estimate_lift`` once
    per value - mixing segments in one call would corrupt results (see
    the module docstring).

    Parameters
    ----------
    summary : SequentialSnapshot | IntoDataFrame | Iterable[Mapping[str, Any]] | None
        ``group_summary`` rows with an extra ``dimension`` column, or a retained
        sequential snapshot. May be ``None`` when method-scoped evidence is supplied.
    metrics, control_group, methods, prior, alternative
        Forwarded to ``estimate_lift`` unchanged, once per segment.
        ``methods`` defaults to unadjusted; an explicit ``[]`` raises.
    dimension : str
        The column to split on, e.g. ``"country"``.
    source : str | None
        Resolved ``FactSource`` name, stamped onto every result.
    alpha : float
        Per-segment level, Bonferroni-adjusted if requested; the nominal
        (pass-1) level under ``correction="bh"``.
    correction : Correction
        ``"bonferroni"`` divides *alpha*, per metric, by that metric's
        (treatment arm, segment) cells that its decision method does not
        design-exclude (below).
        ``"bh"`` selects a flat family and reinverts selected intervals at
        min(q*R/m, nominal alpha). Sequential inputs use the predeclared full
        roster and current/frozen likelihood, including missing cells with
        log evidence -infinity. A fixed-horizon family is every present cell
        except design-excluded ones (a missing arm, or an arm with fewer than
        2 units under a method that estimates its variance; an exact-binomial
        conversion or retention cell stays eligible at 1 unit): those come back
        as unavailable rows outside the family, and the family's
        ``family_size`` counts the rest. Outcome-excluded cells count there and
        are never selected, at any ``q``. Every row is
        exploratory. Informative priors remain separate from the sampling
        evidence used for selection.
    q : float
        FDR level for ``correction="bh"``'s family selection. Unused
        otherwise.
    inference : AsymptoticMean | AlwaysValid | MixedFamily | None
        Registered sequential evidence for the full predeclared roster.
    reliability_floor : int
        Per-arm floor flagging ``low_reliability=True`` (default 50), a caveat
        that leaves the row's verdict and family membership unchanged.
    _prior_by_metric : Mapping[str, Prior | None] | None
        Internal per-metric prior override used by compiled-plan callers.
    unit_frames_by_metric : Mapping[str, Mapping[str, Any]] | None
        Optional per-unit evidence for CUPED metrics, already split by segment
        label (``"__null__"`` for a missing value) and holding only declared
        covariates alongside the unit outcome columns.
    covariates_by_metric : Mapping[str, Sequence[Any]] | None
        Declared covariates corresponding to ``unit_frames_by_metric``.
    _method_evidence_by_metric : Mapping[str, Any] | None
        Method-scoped moments and cell refusals. Each scalar fit, including selected
        interval reinversion, selects its own input through ``rows_for_method``.
    _cell_advisories : dict[CellKey, tuple[ReadoutAdvisory, ...]] | None
        Internal: filled with the estimators' typed advisories, keyed by the full
        identity of each returned cell they qualify.

    Raises
    ------
    ValueError
        Invalid ``correction``, or an explicit ``methods=[]``.
    CapabilityError
        Under ``correction="bh"``, missing or invalid typed family evidence, or a
        failure that is neither design-based nor an outcome-based non-rejection
        (code ``family.evidence.incomplete``). Outcome-based unavailable cells
        remain in the family as non-rejections, with their original coded
        failure retained.

    Returns
    -------
    BreakoutEstimates
        One row per (segment, metric, method, arm) cell, dense: an
        excluded cell gets ``lift=None`` (see :data:`ExclusionReason`).
    """
    if correction not in ("none", "bonferroni", "bh"):
        _refuse("breakout.run_breakout_correction", correction=correction)
    if methods is not None and not methods:
        _refuse("breakout.run_breakout_methods")
    if inference is not None:
        declared_methods = [
            *(methods or ()),
            *(m for group in (methods_by_metric or {}).values() for m in group),
        ]
        if prior is not None or any(not _is_unadjusted_method(m) for m in declared_methods):
            sequential_refuse(
                "route.unsupported", "certified breakout requires raw unadjusted observations"
            )
        if not isinstance(summary, SequentialSnapshot):
            sequential_refuse(
                "source.invalid", "certified breakout requires a finalized exact snapshot"
            )
        return _snapshot_breakout(
            summary,
            metrics,
            inference,
            _SequentialBreakoutRequest(
                control_group,
                dimension,
                alpha,
                alternative,
                correction,
                q,
                source,
                reliability_floor,
            ),
            _cell_advisories,
        )
    if isinstance(summary, SequentialSnapshot):
        sequential_refuse(
            "source.invalid", "exact breakout snapshot requires its registered runtime"
        )
    return _run_fixed_breakout(
        summary,
        metrics,
        control_group=control_group,
        dimension=dimension,
        source=source,
        methods=methods,
        prior=prior,
        correction=correction,
        q=q,
        policy_by_metric={
            metric.name: _ReadoutCellPolicy(alpha, alternative, 0.0, None, None, policy_name)
            for metric in metrics
        },
        reliability_floor=reliability_floor,
        method_roles=method_roles,
        method_roles_by_metric=method_roles_by_metric,
        methods_by_metric=methods_by_metric,
        _prior_by_metric=_prior_by_metric,
        _method_evidence_by_metric=_method_evidence_by_metric,
        unit_frames_by_metric=unit_frames_by_metric,
        covariates_by_metric=covariates_by_metric,
        _cell_advisories=_cell_advisories,
    )


def _run_fixed_breakout(  # noqa: PLR0913
    summary: IntoDataFrame | Iterable[Mapping[str, Any]] | None,
    metrics: Sequence[Metric],
    *,
    control_group: str,
    dimension: str,
    policy_by_metric: Mapping[str, _ReadoutCellPolicy],
    correction: Correction,
    q: float,
    source: str | None = None,
    methods: list[Method] | None = None,
    prior: Prior | None = None,
    reliability_floor: int = DEFAULT_RELIABILITY_FLOOR,
    method_roles: Mapping[str, Literal["decision", "sensitivity"]] | None = None,
    method_roles_by_metric: Mapping[str, Mapping[str, Literal["decision", "sensitivity"]]]
    | None = None,
    methods_by_metric: Mapping[str, list[Method]] | None = None,
    _prior_by_metric: Mapping[str, Prior | None] | None = None,
    _method_evidence_by_metric: Mapping[str, Any] | None = None,
    unit_frames_by_metric: Mapping[str, Mapping[str, Any]] | None = None,
    covariates_by_metric: Mapping[str, Sequence[Any]] | None = None,
    _cell_advisories: dict[CellKey, tuple[ReadoutAdvisory, ...]] | None = None,
) -> BreakoutEstimates:
    """Estimate acquired fixed-horizon segment evidence under complete hypotheses."""
    inference = None
    resolved_methods = methods if methods is not None else [Method(name="unadjusted")]
    _validate_methods(resolved_methods)
    binomial_gate_exempt_metrics = _binomial_gate_exempt_metrics(
        metrics,
        methods=methods,
        methods_by_metric=methods_by_metric,
        inference=inference,
        prior=prior,
        prior_by_metric=_prior_by_metric,
    )
    if summary is None:
        assert _method_evidence_by_metric is not None
        rows: Iterable[Mapping[str, Any]] = (
            row for metric in metrics for row in _method_evidence_by_metric[metric.name].rows
        )
    else:
        frame = nw.from_native(summary, eager_only=True, pass_through=True)
        if isinstance(frame, nw.DataFrame):
            if dimension not in frame.columns:
                _refuse(
                    "breakout.run_breakout_dimension", dimension=dimension, columns=frame.columns
                )
            missing = [c for c in _REQUIRED_BREAKOUT_COLUMNS if c not in frame.columns]
            if missing:
                _refuse("breakout.run_breakout_group", missing=missing)
            rows = frame.iter_rows(named=True)
        else:
            rows = cast("Iterable[Mapping[str, Any]]", summary)
    segments, all_pairs = _partition_breakout_summary(
        rows,
        dimension=dimension,
        control_group=control_group,
        methods_by_metric=methods_by_metric,
    )
    nonpositive_mean_exempt_metrics = frozenset(
        metric.name for metric in metrics if policy_by_metric[metric.name].null_abs is not None
    )
    prepared_by_segment: dict[str, _PreparedLiftSlice] = {}
    for value in sorted(segments):
        prepared_by_segment[value] = _prepare_lift_slice(
            segments[value],
            control_group=control_group,
            metric_types={m.name: m.type for m in metrics},
            binomial_gate_exempt_metrics=binomial_gate_exempt_metrics,
            nonpositive_mean_exempt_metrics=nonpositive_mean_exempt_metrics,
            warning_label=f"run_breakout: segment {dimension}={value!r}",
            unobserved_control_missing=True,
        )
    estimable = (
        _count_estimable_cells(
            segments,
            prepared_by_segment,
            all_pairs,
            control_group=control_group,
            metric_types={m.name: m.type for m in metrics},
            nonpositive_mean_exempt_metrics=nonpositive_mean_exempt_metrics,
            adjusted_decisions=_adjusted_decision_metrics(
                metrics,
                methods=methods,
                methods_by_metric=methods_by_metric,
                method_roles=method_roles,
                method_roles_by_metric=method_roles_by_metric,
            ),
        )
        if correction == "bonferroni"
        else {}
    )
    cell_policies = {
        metric.name: policy_by_metric[metric.name]._replace(
            alpha=_conservative_divide(
                policy_by_metric[metric.name].alpha, max(estimable.get(metric.name, 0), 1)
            )
        )
        for metric in metrics
    }
    results: list[BreakoutEstimate] = []
    segment_computations: dict[tuple[str, str], DecisionComputation[LiftEstimate]] = {}
    warned_open_ended: set[str] = set()
    rewarn_registry: dict[Any, int] = {}
    family_entries: list[tuple[str, LiftEstimate, int]] = []
    metric_rows_by_segment_metric: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for value, prepared in prepared_by_segment.items():
        context = _BreakoutContext(
            metrics,
            correction,
            value,
            dimension,
            control_group,
            source,
            methods,
            methods_by_metric,
            prior,
            _prior_by_metric,
            cell_policies,
            inference,
            method_roles,
            method_roles_by_metric,
            warned_open_ended,
            rewarn_registry,
            all_pairs,
            reliability_floor,
            resolved_methods,
            unit_frames_by_metric,
            covariates_by_metric,
            correction == "bh",
            _method_evidence_by_metric,
        )
        pass_result = _estimate_breakout_slice_metrics(prepared, context)
        segment_computations.update(pass_result.computations)
        metric_rows_by_segment_metric.update(pass_result.metric_rows)
        row_pass = _append_breakout_slice_rows(prepared, context, pass_result, len(results))
        if _cell_advisories is not None:
            _cell_advisories.update(cell_advisories(row_pass.rows, pass_result.advisories))
        results.extend(row_pass.rows)
        family_entries.extend(row_pass.family_entries)
    family_context = _BreakoutFamilyContext(
        segments,
        all_pairs,
        family_entries,
        metric_rows_by_segment_metric,
        segment_computations,
        metrics,
        correction,
        q,
        inference,
        next(iter(policy_by_metric.values())).alpha if policy_by_metric else 0.05,
        control_group,
        dimension,
        methods,
        methods_by_metric,
        prior,
        _prior_by_metric,
        policy_by_metric,
        method_roles,
        method_roles_by_metric,
    )
    results = _apply_breakout_family_correction(results, family_context)
    results = [
        row.model_copy(update={"policy_name": policy_by_metric[row.metric].policy_name})
        for row in results
    ]

    output = BreakoutEstimates(stamp_multiplicity_status(results, correction=correction))
    return output


def _opt(v: Any) -> float | None:
    """Convert None/NaN to None for optional float columns - mirrors
    ``increment.estimation.engine._opt`` (pandas has no float NULL, so
    an unmaterialised optional moment arrives as NaN)."""
    if _is_absent(v):
        return None
    return float(v)


def _calendar_day(v: Any) -> date | None:
    """The ``datetime.date`` a ``ds`` cell names, or ``None`` when it names no calendar day.

    Its concrete Python type depends on the native frame that carried
    it: pyarrow decodes to ``date`` already, pandas commonly carries a
    ``Timestamp``/``datetime`` (always midnight-truncated). ``datetime``
    is checked before ``date`` since it is a subclass of ``date``.
    String timestamps are day labels only when naive and at midnight.
    """
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    if not isinstance(v, str):
        return None
    try:
        return date.fromisoformat(v)
    except ValueError:
        pass
    try:
        timestamp = datetime.fromisoformat(v)
    except ValueError:
        return None
    if timestamp.tzinfo is None and timestamp.time().isoformat() == "00:00:00":
        return timestamp.date()
    return None


def _coerce_date(v: Any) -> date:
    """Coerce a ``ds`` cell to the calendar day it names; refuse when it names none."""
    day = _calendar_day(v)
    if day is None:
        _refuse("breakout.coerce_type_datetime", v=v, type_name=type(v).__name__)
    return day


# daily_group_summary's columns run_daily actually reads (plus `ds`,
# which group_summary doesn't need).
_REQUIRED_DAILY_COLUMNS = [
    "ds",
    "experiment_id",
    "metric",
    "group_id",
    "n",
    "ref_y",
    "cy1",
    "cy2",
]


def run_daily(
    summary: IntoDataFrame | Iterable[Mapping[str, Any]],
    metrics: Sequence[Metric],
    *,
    alpha: float = 0.05,
    dimension: str | None = None,
    source: str | None = None,
    view: DayAxisView = "daily",
) -> DailyMetricValues:
    """Reduce per-day moments to absolute per-arm metric values with CIs.

    Unlike :func:`run_breakout`/:func:`run_daily_lift`, this does not
    call ``estimate_lift`` - it is a per-row moment reduction, not a
    relative-lift computation. Each row of *summary* is already exactly
    one ``(ds, metric, group_id)`` group, so no grouping is needed.

    Routes each row through the same ``VARIANCE_MODELS`` dispatch
    ``estimate_lift`` uses (by the row's declared ``Metric.type``), so a
    ratio metric's value is ``mean(y) / mean(den)``, not the raw
    numerator mean.

    Parameters
    ----------
    summary : IntoDataFrame | Iterable[Mapping[str, Any]]
        ``daily_group_summary`` rows (one per ``(ds, metric,
        group_id)``).
    metrics : Sequence[Metric]
        Declared metric definitions.
    alpha : float
        Two-sided CI size (default 0.05 -> 95% CI), on the log scale.
    dimension : str | None
        When given, stamps each result with the named segment column,
        mirroring :func:`run_breakout`'s string-coercion convention.
        Does not partition *summary* - only changes what gets stamped.
    source : str | None
        Resolved ``FactSource`` name backing *dimension*.
    view : Literal["daily", "asof", "cohort"]
        Which day-axis view produced *summary*; governs the retention
        guard and the emitted ``ds_basis``.

    Returns
    -------
    DailyMetricValues
        One per ``(ds, metric, group_id)`` row, always - never drops a
        row. A row with ``n < 2`` or a non-positive mean is unestimable
        and comes back with ``value=None``, ``unavailable`` naming the
        reason, and its real ``n``, rather than being dropped or raising.
    """
    reject_retention_metrics(metrics, "run_daily", view=view)
    ds_basis: Literal["calendar", "cohort"] = "cohort" if view == "cohort" else "calendar"
    frame = nw.from_native(summary, eager_only=True, pass_through=True)
    if isinstance(frame, nw.DataFrame):
        required = (
            [*_REQUIRED_DAILY_COLUMNS, dimension]
            if dimension is not None
            else _REQUIRED_DAILY_COLUMNS
        )
        missing = [c for c in required if c not in frame.columns]
        if missing:
            _refuse("breakout.daily_group_summary", missing=missing)
        rows: Iterable[Mapping[str, Any]] = frame.iter_rows(named=True)
    else:
        rows = cast("Iterable[Mapping[str, Any]]", summary)

    metric_types = {m.name: m.type for m in metrics}
    if not 0.0 < alpha < 1.0:
        _refuse("estimation.diagnostics.alpha", alpha=alpha)
    if alpha / 2.0 == 0.0:
        _refuse("estimation.meta.alpha_too_small")
    from scipy.stats import norm as _norm

    z = _norm.isf(alpha / 2.0)

    results: list[DailyMetricValue] = []
    for row in rows:
        n = int(row["n"])
        metric = str(row["metric"])
        group_id = str(row["group_id"])
        mean_y = _mean_y(row) if n > 0 else 0.0
        mean_den = _mean_den(row) if n > 0 and metric_types.get(metric) == "ratio" else None
        unavailable: ExclusionReason | None = (
            "few_units"
            if n < 2
            else "nonpositive_mean"
            if mean_y <= 0.0
            or (metric_types.get(metric) == "ratio" and (mean_den is None or mean_den <= 0.0))
            else None
        )
        if unavailable is not None:
            results.append(
                DailyMetricValue(
                    ds=_coerce_date(row["ds"]),
                    metric=metric,
                    group_id=group_id,
                    value=None,
                    unavailable=unavailable,
                    n=n,
                    ds_basis=ds_basis,
                    dimension=dimension,
                    dimension_value=str(row[dimension]) if dimension is not None else None,
                    source=source,
                )
            )
            continue

        arm = ArmStats.model_validate(
            {
                "study_id": str(row["experiment_id"]),
                "metric": metric,
                "group_id": group_id,
                "n": n,
                "ref_y": float(row["ref_y"]),
                "cy1": float(row["cy1"]),
                "cy2": float(row["cy2"]),
                "x_role": X_SLOT_ROLES["x"] if _opt(row.get("ref_x")) is not None else None,
                **{slot: _opt(row.get(slot)) for slot in _DAY_VALUE_SLOTS},
            }
        )
        metric_type = metric_types[metric]
        variance_model = VARIANCE_MODELS.get(metric_type)
        log_mean, se = variance_model.log_mean_se(arm)
        interval = log_mean_interval(log_mean, se, z)
        if interval is None:
            estimate = Estimate(value=math.exp(log_mean), lb=None, ub=None, level=None, alpha=None)
            interval_reason = "readout.cell.interval_not_representable"
        else:
            estimate = Estimate(
                value=math.exp(log_mean),
                lb=interval[0],
                ub=interval[1],
                level=math.fsum((1.0, -alpha)),
                alpha=alpha,
            )
            interval_reason = None
        results.append(
            DailyMetricValue(
                ds=_coerce_date(row["ds"]),
                metric=metric,
                group_id=group_id,
                value=estimate,
                n=n,
                ds_basis=ds_basis,
                interval_unavailable_reason=interval_reason,
                dimension=dimension,
                dimension_value=str(row[dimension]) if dimension is not None else None,
                source=source,
            )
        )
    return DailyMetricValues(results)


# Cohesive unavailable-row assembly; splitting this path is deferred.
def _nan_lift_rows(  # noqa: PLR0913
    unestimable: Mapping[tuple[str, str], ExclusionReason],
    *,
    methods: list[Method] | None,
    ds_value: date | datetime | str | int | float,
    ds_basis: Literal["calendar", "cohort"],
    dimension: str | None,
    dim_value: str | None,
    source: str | None,
    inference: str = "fixed",
    alternative: str = "two-sided",
    method_roles: Mapping[str, Literal["decision", "sensitivity"]] | None = None,
    methods_by_metric: Mapping[str, list[Method]] | None = None,
    method_roles_by_metric: Mapping[str, Mapping[str, Literal["decision", "sensitivity"]]]
    | None = None,
    unavailable_methods: Mapping[tuple[str, str], set[str]] | None = None,
    policy_by_metric: Mapping[str, _ReadoutCellPolicy] | None = None,
) -> list[DailyLiftEstimate]:
    """One unavailable ``DailyLiftEstimate`` per (metric, arm) x method.

    The reason mapping is deduplicated by the caller, since the same pair
    can be reached by more than one route. Full policy provenance remains
    present even when no numerical estimate is available.
    """
    resolved = methods if methods is not None else [Method(name="unadjusted")]
    role_map = _derive_method_roles(resolved, method_roles)
    rows: list[DailyLiftEstimate] = []
    for (metric, group_id), reason in sorted(unestimable.items()):
        policy = (policy_by_metric or {}).get(
            metric,
            _ReadoutCellPolicy(0.05, alternative, 0.0, None, None, "default_exploratory"),
        )
        for method in (methods_by_metric or {}).get(metric, resolved):
            if unavailable_methods is not None and method.name not in unavailable_methods.get(
                (metric, group_id), {method.name}
            ):
                continue
            rows.append(
                DailyLiftEstimate(
                    metric=metric,
                    group_id=group_id,
                    method=method.name,
                    method_role=(method_roles_by_metric or {})
                    .get(metric, role_map)
                    .get(method.name, "decision"),
                    inference=inference,
                    reference_kind="sequential" if inference != "fixed" else "normal",
                    sampling_available=False,
                    alternative=policy.alternative,
                    null_lift=policy.null_lift,
                    null_abs=policy.null_abs,
                    policy_name=policy.policy_name,
                    role=policy.role,
                    ds=ds_value,
                    lift=None,
                    unavailable=reason,
                    ds_basis=ds_basis,
                    dimension=dimension,
                    dimension_value=dim_value,
                    source=source,
                )
            )
    return rows


def _asof_monitoring_note(
    note: str | None,
    *,
    estimand: str,
    inference: AsymptoticMean | AlwaysValid | MixedFamily | None,
    design: Randomized | Encouragement | Observational | None,
    secondary_fixed_horizon: bool = False,
) -> str | None:
    """Append the as-of monitoring caveats this row's inference/design
    combination warrants, without duplicating text already present.

    Fixed-alpha rows get the repeated-looks caveat; unwindowed
    encouragement uptake rows get the complier-drift caveat.
    ``secondary_fixed_horizon=True`` additionally appends the disclosure
    that a fixed-horizon secondary's `discovery` verdict is never stamped
    on this per-date view - `readouts.asof_lift` never runs BH/FCR family
    selection across dates or cells, only `readouts.run` does.
    """
    from increment._interpretation import REPEATED_LOOKS_NOTE

    notes = [note] if note else []
    if inference is None:
        notes.append(REPEATED_LOOKS_NOTE)
    if (
        estimand in ("compliance", "late")
        and isinstance(design, Encouragement)
        and design.uptake.window_days is None
    ):
        notes.append("uptake unwindowed: complier definition drifts as the window grows")
    if secondary_fixed_horizon:
        notes.append("family verdicts at run()")
    return "; ".join(dict.fromkeys(notes)) or None


class _ReadoutCellPolicy(NamedTuple):
    """Complete decision policy for one metric in one date/segment slice."""

    alpha: float
    alternative: str
    null_lift: float
    null_abs: float | None
    role: Role | None
    policy_name: Literal["compiled_plan", "default_exploratory"]


class _DailyLiftContext(NamedTuple):
    control_group: str
    methods: list[Method] | None
    prior: Prior | None
    alpha: float
    alternative: Alternative
    design: Randomized | Encouragement | Observational | None
    inference: AsymptoticMean | AlwaysValid | MixedFamily | None
    inference_label: str
    view: DayAxisView
    dimension: str | None
    source: str | None
    ds_basis: Literal["calendar", "cohort"]
    reliability_floor: int
    methods_by_metric: Mapping[str, list[Method]] | None
    prior_by_metric: Mapping[str, Prior | None] | None
    method_roles: Mapping[str, Literal["decision", "sensitivity"]] | None
    method_roles_by_metric: Mapping[str, Mapping[str, Literal["decision", "sensitivity"]]] | None
    plan: CompiledDecisionPlan | None = None
    segment_count_by_metric: Mapping[str, int] | None = None
    #: Each metric's treatment arms: the design's declared arms and any observed anywhere
    #: in the summary; a day slice without one of them reports that arm unavailable.
    treatment_arms_by_metric: Mapping[str, frozenset[str]] | None = None


class _DailyMetricPass(NamedTuple):
    estimates: list[LiftEstimate]
    unestimable: dict[tuple[str, str], ExclusionReason]
    unavailable_methods: dict[tuple[str, str], set[str]]
    # Every estimator invocation's advisories in this slice, bound to its methods.
    advisories: dict[AdvisoryKey, tuple[ReadoutAdvisory, ...]]


def _plan_daily_lift_slices(
    raw_rows: list[Mapping[str, Any]],
    *,
    dimension: str | None,
    per_metric_correction: bool,
    preserve_day_axis: bool = False,
) -> dict[tuple[Any, str | None, str | None], list[Mapping[str, Any]]]:
    """Partition daily moments before any estimation call."""
    slices: dict[tuple[Any, str | None, str | None], list[Mapping[str, Any]]] = {}
    for row in raw_rows:
        ds_value = row["ds"] if preserve_day_axis else _coerce_date(row["ds"])
        dim_value = str(row[dimension]) if dimension is not None else None
        metric_name = str(row["metric"]) if per_metric_correction else None
        slices.setdefault((ds_value, dim_value, metric_name), []).append(row)
    return slices


def _estimate_itt_slice_or_unavailable(
    day_rows: list[Mapping[str, Any]],
    slice_metrics: Sequence[Metric],
    prepared: _PreparedLiftSlice,
    context: _DailyLiftContext,
    policy_by_metric: Mapping[str, _ReadoutCellPolicy],
) -> _DailyMetricPass:
    """Estimate ITT cells and track method-specific unavailable cells."""
    unestimable = dict(prepared.unestimable)
    unavailable_methods: dict[tuple[str, str], set[str]] = {}
    estimates: list[LiftEstimate] = []
    advisories: dict[AdvisoryKey, tuple[ReadoutAdvisory, ...]] = {}
    for metric in slice_metrics:
        metric_rows = [row for row in prepared.live_rows if str(row["metric"]) == metric.name]
        policy = policy_by_metric[metric.name]
        if not any(str(row.get("group_id")) == context.control_group for row in metric_rows):
            continue
        configured = _configured_methods_for_metric(
            metric.name,
            methods=context.methods,
            methods_by_metric=context.methods_by_metric,
        )
        requested_roles = (context.method_roles_by_metric or {}).get(
            metric.name, context.method_roles
        )
        resolved_roles = _derive_method_roles(configured, requested_roles)
        metric_prior = (context.prior_by_metric or {}).get(metric.name, context.prior)
        mixed_groups = _mixed_binomial_method_groups(
            metric,
            configured,
            inference=context.inference,
            prior=metric_prior,
        )
        groups = list(mixed_groups) if mixed_groups is not None else [configured]
        for group_index, method_group in enumerate(groups):
            group_rows = metric_rows
            if mixed_groups is not None and group_index == 0:
                group_rows = _unadjusted_binomial_rows(metric_rows)
            elif mixed_groups is not None:
                legacy_prepared = _prepare_lift_slice(
                    metric_rows,
                    control_group=context.control_group,
                    metric_types={metric.name: metric.type},
                    binomial_gate_exempt_metrics=frozenset(),
                )
                group_rows = legacy_prepared.live_rows
                for pair, reason in legacy_prepared.unestimable.items():
                    unestimable.setdefault(pair, reason)
                    unavailable_methods.setdefault(pair, set()).update(
                        method.name for method in method_group
                    )
                if not legacy_prepared.part.live_control_metrics:
                    continue
            metric_estimates, metric_skip, metric_failures, metric_advisories = (
                _estimate_lift_or_reason(
                    metrics=[metric],
                    summary=group_rows,
                    control_group=context.control_group,
                    methods=method_group,
                    prior=metric_prior,
                    alpha=policy.alpha,
                    alternative=policy.alternative,
                    null_lift=policy.null_lift,
                    null_abs=policy.null_abs,
                    inference=context.inference,
                    method_roles=resolved_roles,
                )
            )
            collect_advisories(
                advisories, metric_advisories, (method.name for method in method_group)
            )
            if metric_failures and metric_estimates and context.view == "daily":
                _warn(
                    "breakout.estimates.daily_partial_guarded_arms",
                    metric_name=metric.name,
                    stacklevel=3,
                )
            for hypothesis, failure in metric_failures.items():
                reason: ExclusionReason = _failure_exclusion_reason(failure)
                pair = (str(hypothesis.metric), str(hypothesis.group_id))
                unestimable.setdefault(pair, reason)
                method_name = failure.context.get("method")
                if isinstance(method_name, str):
                    unavailable_methods.setdefault(pair, set()).add(method_name)
            if metric_skip is not None:
                reason = _failure_exclusion_reason(metric_failures[next(iter(metric_failures))])
                for row in day_rows:
                    group_id = str(row.get("group_id"))
                    if str(row["metric"]) == metric.name and group_id != context.control_group:
                        pair = (metric.name, group_id)
                        unestimable.setdefault(pair, reason)
                        unavailable_methods.setdefault(pair, set()).update(
                            method.name for method in method_group
                        )
            else:
                estimates.extend(metric_estimates or [])
    successful_methods = {
        (estimate.metric, estimate.group_id, estimate.method) for estimate in estimates
    }
    declared_names = {metric.name for metric in slice_metrics}
    for row in day_rows:
        metric_name = str(row["metric"])
        group_id = str(row.get("group_id"))
        if metric_name not in declared_names or group_id == context.control_group:
            continue
        pair = (metric_name, group_id)
        configured = _configured_methods_for_metric(
            metric_name,
            methods=context.methods,
            methods_by_metric=context.methods_by_metric,
        )
        missing = {
            method.name
            for method in configured
            if (metric_name, group_id, method.name) not in successful_methods
        }
        if missing:
            unestimable.setdefault(pair, "zero_variance")
            unavailable_methods.setdefault(pair, set()).update(missing)
    for metric_name, group_id in unestimable:
        configured = _configured_methods_for_metric(
            metric_name,
            methods=context.methods,
            methods_by_metric=context.methods_by_metric,
        )
        unavailable_methods.setdefault((metric_name, group_id), set()).update(
            method.name
            for method in configured
            if (metric_name, group_id, method.name) not in successful_methods
        )
    return _DailyMetricPass(estimates, unestimable, unavailable_methods, advisories)


def _daily_lift_rows_for_slice(
    day_rows: list[Mapping[str, Any]],
    prepared: _PreparedLiftSlice,
    metric_pass: _DailyMetricPass,
    *,
    ds_value: date | datetime | str | int | float,
    dim_value: str | None,
    context: _DailyLiftContext,
    policy_by_metric: Mapping[str, _ReadoutCellPolicy],
) -> list[DailyLiftEstimate]:
    """Project estimated and unavailable ITT cells for one day slice."""
    rows: list[DailyLiftEstimate] = []
    for estimate in metric_pass.estimates:
        treatment_n = prepared.arm_n.get((estimate.metric, estimate.group_id))
        control_n = prepared.control_n.get(estimate.metric)
        rows.append(
            DailyLiftEstimate(
                **_copy_common_fields(
                    estimate,
                    role=policy_by_metric[estimate.metric].role,
                    null_lift=policy_by_metric[estimate.metric].null_lift,
                    null_abs=policy_by_metric[estimate.metric].null_abs,
                    policy_name=policy_by_metric[estimate.metric].policy_name,
                    reference_kind=_slice_reference_kind(estimate),
                    ds=ds_value,
                    ds_basis=context.ds_basis,
                    dimension=context.dimension,
                    dimension_value=dim_value,
                    source=context.source,
                    low_reliability=(
                        treatment_n is not None and treatment_n < context.reliability_floor
                    )
                    or (control_n is not None and control_n < context.reliability_floor),
                    # The per-day ITT estimation pass produces no
                    # family-correction metadata.
                    family_axes=None,
                    family_q=None,
                    family_threshold=None,
                    family_guarantee=None,
                    family_nominal_alpha=None,
                )
            )
        )
    # A treatment arm with no row on this day is a requested cell with no units.
    unestimable = dict(metric_pass.unestimable)
    present = {(str(row["metric"]), str(row.get("group_id"))) for row in day_rows}
    for metric_name in sorted({metric for metric, _group_id in present}):
        for group_id in (context.treatment_arms_by_metric or {}).get(metric_name, ()):
            if (metric_name, group_id) not in present:
                unestimable.setdefault((metric_name, group_id), "no_treatment_arm")
    rows.extend(
        _nan_lift_rows(
            unestimable,
            unavailable_methods=metric_pass.unavailable_methods,
            methods=context.methods,
            methods_by_metric=context.methods_by_metric,
            method_roles_by_metric=context.method_roles_by_metric,
            policy_by_metric=policy_by_metric,
            ds_value=ds_value,
            ds_basis=context.ds_basis,
            dimension=context.dimension,
            dim_value=dim_value,
            source=context.source,
            inference=context.inference_label,
            alternative=context.alternative,
            method_roles=context.method_roles,
        )
    )
    return rows


def _stamp_asof_monitoring_notes(
    results: list[DailyLiftEstimate],
    *,
    view: DayAxisView,
    inference: AsymptoticMean | AlwaysValid | MixedFamily | None,
    design: Randomized | Encouragement | Observational | None,
) -> list[DailyLiftEstimate]:
    """Append monitoring caveats to as-of rows."""
    if view != "asof":
        return results
    return [
        row.model_copy(
            update={
                "note": _asof_monitoring_note(
                    row.note, estimand=row.estimand, inference=inference, design=design
                )
            }
        )
        for row in results
    ]


def _append_daily_encouragement_rows(
    results: list[DailyLiftEstimate],
    advisories: dict[CellKey, tuple[ReadoutAdvisory, ...]],
    day_rows: list[Mapping[str, Any]],
    slice_metrics: Sequence[Metric],
    estimands: Sequence[str],
    context: _DailyLiftContext,
    policy_by_metric: Mapping[str, _ReadoutCellPolicy],
    *,
    ds_value: date | datetime | str | int | float,
    dim_value: str | None,
) -> None:
    """Append as-of encouragement estimates for the current day slice, and their advisories."""
    for metric in slice_metrics:
        metric_rows = [row for row in day_rows if str(row["metric"]) == metric.name]
        rows, row_advisories = _encouragement_rows_for_slice(
            metric_rows,
            metric=metric,
            design=cast(Encouragement, context.design),
            estimands=estimands,
            methods=(context.methods_by_metric or {}).get(metric.name, context.methods),
            prior=(context.prior_by_metric or {}).get(metric.name, context.prior),
            policy=policy_by_metric[metric.name],
            ds_value=ds_value,
            ds_basis=context.ds_basis,
            dimension=context.dimension,
            dim_value=dim_value,
            source=context.source,
            inference=context.inference,
            reliability_floor=context.reliability_floor,
            method_roles=(context.method_roles_by_metric or {}).get(
                metric.name, context.method_roles
            ),
        )
        results.extend(rows)
        advisories.update(row_advisories)


def _validate_daily_lift_request(
    metrics: Sequence[Metric],
    *,
    correction: Literal["none", "bonferroni"],
    view: DayAxisView,
    inference: AsymptoticMean | AlwaysValid | MixedFamily | None,
    design: Randomized | Encouragement | Observational | None,
    estimands: Sequence[str] | None,
) -> tuple[str, bool, tuple[str, ...]]:
    """Validate daily-lift policy and resolve requested estimands."""
    if correction not in ("none", "bonferroni"):
        _refuse("breakout.run_daily_lift", correction=correction)
    reject_retention_metrics(metrics, "run_daily_lift", view=view)
    if inference is not None and view != "asof":
        _refuse("readout.inference.disjoint_slices", view=view, inference=type(inference).__name__)
    encouragement_asof = view == "asof" and isinstance(design, Encouragement)
    requested_estimands = tuple(
        estimands if estimands is not None else (ESTIMANDS if encouragement_asof else ("itt",))
    )
    unknown_estimands = set(requested_estimands) - set(ESTIMANDS)
    if unknown_estimands:
        _refuse(
            "breakout.unknown_estimand_supported",
            unknown_estimands=sorted(unknown_estimands),
            supported=ESTIMANDS,
        )
    if not encouragement_asof and requested_estimands != ("itt",):
        _refuse("breakout.compliance_late_view")
    return (
        inference.label if inference is not None else "fixed",
        encouragement_asof,
        requested_estimands,
    )


def resolve_daily_cell_policy(
    metric: Metric,
    metric_rows: Sequence[Mapping[str, Any]],
    *,
    control_group: str,
    alpha: float,
    alternative: Alternative,
    design: Randomized | Encouragement | Observational | None,
    view: DayAxisView,
    plan: CompiledDecisionPlan | None,
    segment_count_by_metric: Mapping[str, int] | None,
) -> _ReadoutCellPolicy:
    """Resolve a metric's compiled policy for one date/segment slice."""
    if plan is None:
        return _ReadoutCellPolicy(alpha, alternative, 0.0, None, None, "default_exploratory")
    procedure = plan.procedures[metric.name]
    n_arms = len({str(row["group_id"]) for row in metric_rows} - {str(control_group)})
    n_segments = (segment_count_by_metric or {}).get(metric.name, 1)
    resolver_view: Literal["asof"] | None = "asof" if view == "asof" else None
    cell_alpha = resolve_cell_alpha(
        plan,
        procedure,
        n_arms=n_arms,
        n_segments=n_segments,
        view=resolver_view,
        mechanism=getattr(design, "mechanism", None),
    )
    return _ReadoutCellPolicy(
        alpha=cell_alpha,
        alternative=procedure.alternative,
        null_lift=float(getattr(procedure, "null_lift", 0.0)),
        null_abs=getattr(procedure, "null_abs", None),
        role=procedure.role if plan.declared else None,
        policy_name="compiled_plan",
    )


def _resolve_daily_cell_policy(
    context: _DailyLiftContext,
    metric: Metric,
    metric_rows: Sequence[Mapping[str, Any]],
) -> _ReadoutCellPolicy:
    """Resolve the complete policy for one metric/date/segment slice.

    Arm cardinality is date-local: a later arm must not spend an earlier date's
    alpha. Segment cardinality stays readout-wide, because every segment belongs
    to the same predeclared view family even when one date has sparse rows.
    """
    return resolve_daily_cell_policy(
        metric,
        metric_rows,
        control_group=context.control_group,
        alpha=context.alpha,
        alternative=context.alternative,
        design=context.design,
        view=context.view,
        plan=context.plan,
        segment_count_by_metric=context.segment_count_by_metric,
    )


def _snapshot_daily_lift(
    summary,
    metrics,
    requested_estimands,
    context: _DailyLiftContext,
    *,
    correction: Correction,
    advisories: dict[CellKey, tuple[ReadoutAdvisory, ...]] | None,
) -> DailyLiftEstimates:
    assert isinstance(context.inference, SEQUENTIAL_POLICIES)
    from increment.estimation.sequential_runtime import (
        selected_snapshot_results,
        validate_engine_request,
    )
    from increment.sequential_source import validate_sequential_plan
    from increment.sequential_state import validate_sequential_methods

    if (
        "late" in requested_estimands
        or isinstance(context.design, Observational)
        or context.prior is not None
        or any(p is not None for p in (context.prior_by_metric or {}).values())
    ):
        sequential_refuse(
            "route.unsupported",
            "current sequential as-of requires ITT or Bernoulli uptake without observational priors",
        )
    registration = context.inference.registration
    roster = registration.roster
    if context.dimension is None:
        if any(cell.segment for cell in roster):
            sequential_refuse("source.invalid", "as-of request omitted its registered dimension")
    elif any(len(cell.segment) != 1 or cell.segment[0][0] != context.dimension for cell in roster):
        sequential_refuse(
            "source.invalid", "as-of dimension differs from the retained registration"
        )
    registration = context.inference.registration
    for metric in metrics:
        validate_sequential_methods(
            registration,
            metric.name,
            (context.methods_by_metric or {}).get(metric.name, context.methods or ()),
        )
    if not isinstance(summary, SequentialSnapshot) or summary.reveal_cursor is None:
        sequential_refuse(
            "source.invalid", "as-of likelihood requires a labeled finalized exact snapshot"
        )
    if summary.registration.control_group != context.control_group:
        sequential_refuse("source.invalid", "as-of request differs from the retained registration")
    if any(c.estimand not in requested_estimands for c in summary.registration.roster):
        sequential_refuse("source.invalid", "as-of estimands differ from the retained roster")
    if (
        isinstance(context.design, Encouragement)
        and context.design.one_sided
        and "compliance" in requested_estimands
    ):
        sequential_refuse(
            "route.unsupported",
            "structural-zero uptake is a rate target; use fixed-horizon compliance "
            "(valid for one planned analysis, not repeated looks)",
        )
    if context.plan is not None:
        if context.plan.inference != context.inference:
            sequential_refuse("source.invalid", "as-of compiled and runtime policies differ")
        validate_sequential_plan(context.plan, metrics, context.design)
    validate_engine_request(
        summary,
        metrics if "itt" in requested_estimands else (),
        alpha=context.alpha if context.plan is None else None,
        alternative=context.alternative if context.plan is None else None,
    )
    results, row_advisories = selected_snapshot_results(
        summary,
        context.inference,
        nominal_alpha=context.alpha if context.plan is None else context.plan.alpha,
    )
    projected = daily_sequential_projection(
        [row.model_copy(update={"ds": summary.reveal_cursor}) for row in results],
        correction=correction,
        source_by_dimension=(
            {} if context.dimension is None else {context.dimension: context.source}
        ),
    )
    if advisories is not None:
        advisories.update(cell_advisories(projected, row_advisories))
    return projected


def _daily_rosters(
    rows: Sequence[Mapping[str, Any]],
    *,
    control_group: str,
    dimension: str | None,
    segment_roster_by_metric: Mapping[str, Sequence[str]] | None,
    treatment_arms: Sequence[str],
) -> tuple[dict[str, int], dict[str, frozenset[str]]]:
    """Per metric, over the whole daily summary: the segment count (when broken out by
    ``dimension``) and the treatment arms, declared or observed."""
    segments: dict[str, set[str]] = {
        name: set(values) for name, values in (segment_roster_by_metric or {}).items()
    }
    declared = set(treatment_arms) - {control_group}
    arms: dict[str, set[str]] = {}
    for row in rows:
        metric_name = str(row["metric"])
        group_id = str(row.get("group_id"))
        metric_arms = arms.setdefault(metric_name, set(declared))
        if group_id != control_group:
            metric_arms.add(group_id)
        if dimension is not None:
            segments.setdefault(metric_name, set()).add(str(row[dimension]))
    segment_counts = (
        {name: max(len(values), 1) for name, values in segments.items()}
        if dimension is not None
        else {}
    )
    return segment_counts, {name: frozenset(groups) for name, groups in arms.items()}


def run_daily_lift(  # noqa: PLR0913
    summary: SequentialSnapshot | IntoDataFrame | Iterable[Mapping[str, Any]],
    metrics: Sequence[Metric],
    *,
    control_group: str,
    dimension: str | None = None,
    source: str | None = None,
    methods: list[Method] | None = None,
    prior: Prior | None = None,
    alpha: float = 0.05,
    correction: Literal["none", "bonferroni"] = "none",
    alternative: Alternative = "two-sided",
    design: Randomized | Encouragement | Observational | None = None,
    view: DayAxisView = "daily",
    inference: AsymptoticMean | AlwaysValid | MixedFamily | None = None,
    estimands: Sequence[str] | None = None,
    reliability_floor: int = DEFAULT_RELIABILITY_FLOOR,
    method_roles: Mapping[str, Literal["decision", "sensitivity"]] | None = None,
    methods_by_metric: Mapping[str, list[Method]] | None = None,
    prior_by_metric: Mapping[str, Prior | None] | None = None,
    method_roles_by_metric: Mapping[str, Mapping[str, Literal["decision", "sensitivity"]]]
    | None = None,
    segment_roster_by_metric: Mapping[str, Sequence[str]] | None = None,
    treatment_arms: Sequence[str] = (),
    _policy_by_cell: Mapping[tuple[date, str, str | None], Mapping[str, _ReadoutCellPolicy]]
    | None = None,
    plan: CompiledDecisionPlan | None = None,
    _cell_advisories: dict[CellKey, tuple[ReadoutAdvisory, ...]] | None = None,
) -> DailyLiftEstimates:
    """Estimate relative lift separately per day slice -
    ``run_breakout``'s day-axis twin. Partitions ``summary`` on ``ds``
    alone, or on each (day, dimension value) pair when ``dimension`` is
    set, calling ``estimate_lift`` once per metric within each slice.

    When ``plan`` is supplied, each metric/date slice uses that compiled
    procedure's alpha, alternative, shifted null, and role. On
    ``view="asof"``, the plan's as-of view policy additionally owns segment
    correction. Plan-driven daily/cohort slices apply no compiled segment
    correction. Call-wide ``alpha``, ``alternative``, and ``correction`` are
    the lightweight standalone policy only when ``plan=None``; there,
    ``correction="bonferroni"`` with a dimension divides each metric's alpha
    by its readout-wide segment count.

    Parameters
    ----------
    summary : IntoDataFrame | Iterable[Mapping[str, Any]]
        ``daily_group_summary`` rows carrying a ``ds`` column.
    metrics, control_group, methods, prior
        Runtime metric/estimator inputs applied once per day.
    alpha, alternative, correction
        Standalone exploratory policy used only when ``plan=None``.
    plan : CompiledDecisionPlan | None
        Compiled per-metric policy. Takes precedence over call-wide policy
        scalars and records ``policy_name="compiled_plan"`` on every row.
    design : Randomized | Encouragement | Observational | None
        Under an asof ``Encouragement`` design, additionally estimates
        ``"late"`` rows alongside ``itt``.
    view : Literal["daily", "asof", "cohort"]
        Which day-axis view produced *summary*; governs the retention
        guard and the emitted ``ds_basis``.
    inference : AsymptoticMean | AlwaysValid | MixedFamily | None
        Meaningful only on ``view="asof"``.
    estimands : Sequence[str] | None
        Defaults to ``("itt", "compliance", "late")`` under asof
        encouragement, else ``("itt",)``.
    reliability_floor : int
        Per-arm floor flagging ``low_reliability=True`` (default 50), a caveat
        that leaves the row's verdict unchanged.
    segment_roster_by_metric : Mapping[str, Sequence[str]] | None
        Optional full dimension-value roster per metric, used when empty cells have
        been removed from ``summary`` before fitting.
    treatment_arms : Sequence[str]
        The design's declared treatment arms. Each one, and each arm observed for a
        metric anywhere in *summary*, is a cell on every day slice of that metric.
    _policy_by_cell : Mapping[tuple[date, str, str | None], Mapping[str, _ReadoutCellPolicy]] | None
        Internal compiled per-day, per-metric cell policy supplied by plan execution.
    _cell_advisories : dict[CellKey, tuple[ReadoutAdvisory, ...]] | None
        Internal: filled with the estimators' typed advisories, keyed by the full
        identity of each returned day cell they qualify.
    Raises
    ------
    ValueError
        Invalid *correction* or *estimands*, retention metric or incompatible
        design request, invalid methods, or a missing ``ds``/dimension column
        in *summary*.
    NotImplementedError
        *inference* outside ``view="asof"`` (code
        ``readout.inference.disjoint_slices``).
    Returns
    -------
    DailyLiftEstimates
        Dense over ITT cells: an unestimable (day, metric, method, arm)
        gets ``lift=None`` plus an ``unavailable`` reason rather than
        being dropped. A treatment arm (see *treatment_arms*) with no row
        in a day slice is ``no_treatment_arm`` there. A slice that keeps
        some estimable arms while
        excluding guarded arms emits a per-metric ``UserWarning``;
        pre-estimation drops (too few units, non-positive means) stay
        silent and surface only as unavailable rows. A weak encouragement
        first stage returns each requested ``late`` row unavailable with
        its failure reason, beside the explanatory ``compliance`` row when
        ``compliance`` is requested.
    """
    effective_correction = correction if plan is None else "none"
    if plan is not None and view == "asof":
        from increment._analysis_config import normalize_display_correction

        asof_policy = plan.view_policies.for_view(
            "asof",
            mechanism=getattr(design, "mechanism", None),
            segmented=dimension is not None,
        )
        effective_correction = normalize_display_correction(asof_policy.correction)
    inference_label, encouragement_asof, requested_estimands = _validate_daily_lift_request(
        metrics,
        correction=correction,
        view=view,
        inference=inference,
        design=design,
        estimands=estimands,
    )
    if inference is not None:
        context = _DailyLiftContext(
            control_group,
            methods,
            prior,
            alpha,
            alternative,
            design,
            inference,
            inference_label,
            view,
            dimension,
            source,
            "calendar",
            reliability_floor,
            methods_by_metric,
            prior_by_metric,
            method_roles,
            method_roles_by_metric,
            plan,
        )
        return _snapshot_daily_lift(
            summary,
            metrics,
            requested_estimands,
            context,
            correction=effective_correction,
            advisories=_cell_advisories,
        )
    if isinstance(summary, SequentialSnapshot):
        sequential_refuse("source.invalid", "as-of exact snapshot requires its registered policy")
    _validate_methods(methods if methods is not None else [Method(name="unadjusted")])
    metric_types = {metric.name: metric.type for metric in metrics}
    binomial_gate_exempt_metrics = _binomial_gate_exempt_metrics(
        metrics,
        methods=methods,
        methods_by_metric=methods_by_metric,
        inference=inference,
        prior=prior,
        prior_by_metric=prior_by_metric,
    )
    ds_basis: Literal["calendar", "cohort"] = "cohort" if view == "cohort" else "calendar"
    frame = nw.from_native(summary, eager_only=True, pass_through=True)
    if isinstance(frame, nw.DataFrame):
        if "ds" not in frame.columns:
            _refuse("breakout.run_daily_lift_ds_column_found", columns=frame.columns)
        if dimension is not None and dimension not in frame.columns:
            _refuse(
                "breakout.run_daily_lift_dimension_found",
                dimension=dimension,
                columns=frame.columns,
            )
        rows: Iterable[Mapping[str, Any]] = frame.iter_rows(named=True)
    else:
        rows = cast("Iterable[Mapping[str, Any]]", summary)
    raw_rows = list(rows)
    metric_by_name = {metric.name: metric for metric in metrics}
    unknown = {str(row["metric"]) for row in raw_rows} - metric_by_name.keys()
    if unknown:
        _refuse(
            "breakout.run_daily_lift_metric_declared",
            unknown=sorted(unknown),
            declared=sorted(metric_by_name),
        )
    if plan is not None:
        missing_procedures = sorted(metric_by_name.keys() - plan.procedures.keys())
        if missing_procedures:
            _refuse(
                "breakout.run_daily_lift_plan_missing_procedures",
                missing_procedures=missing_procedures,
            )
    segment_count_by_metric, treatment_arms_by_metric = _daily_rosters(
        raw_rows,
        control_group=control_group,
        dimension=dimension,
        segment_roster_by_metric=segment_roster_by_metric,
        treatment_arms=treatment_arms,
    )
    # A compiled plan makes the resolver own the full per-cell composition;
    # direct plan-less callers retain the standalone call-wide correction.
    # per_metric_correction's own unknown-metric check is unreachable: `unknown`
    # (computed unconditionally above) already refused before this point.
    per_metric_correction = correction == "bonferroni" and dimension is not None and plan is None
    alpha_by_metric: dict[str, float] = {}
    if per_metric_correction:
        alpha_by_metric = {
            name: _conservative_divide(alpha, count)
            for name, count in segment_count_by_metric.items()
        }
    slices = _plan_daily_lift_slices(
        raw_rows,
        dimension=dimension,
        per_metric_correction=per_metric_correction,
        preserve_day_axis=view == "asof",
    )
    results: list[DailyLiftEstimate] = []
    advisories = {} if _cell_advisories is None else _cell_advisories
    for (ds_value, dim_value, slice_metric_name), day_rows in slices.items():
        slice_metrics = (
            [metric_by_name[slice_metric_name]] if slice_metric_name is not None else metrics
        )
        alpha_segment = (
            alpha_by_metric[slice_metric_name] if slice_metric_name is not None else alpha
        )
        context = _DailyLiftContext(
            control_group,
            methods,
            prior,
            alpha_segment,
            alternative,
            design,
            inference,
            inference_label,
            view,
            dimension,
            source,
            ds_basis,
            reliability_floor,
            methods_by_metric,
            prior_by_metric,
            method_roles,
            method_roles_by_metric,
            plan,
            segment_count_by_metric,
            treatment_arms_by_metric,
        )
        policy_day = ds_value.date() if isinstance(ds_value, datetime) else ds_value
        policy_by_metric = {
            metric.name: (
                (_policy_by_cell or {})
                .get((policy_day, metric.name, dim_value), {})
                .get(metric.name)
                or _resolve_daily_cell_policy(
                    context,
                    metric,
                    [row for row in day_rows if str(row["metric"]) == metric.name],
                )
            )
            for metric in slice_metrics
        }
        encouragement_estimands = tuple(
            name for name in requested_estimands if name in ("compliance", "late")
        )
        if encouragement_asof and encouragement_estimands:
            _append_daily_encouragement_rows(
                results,
                advisories,
                day_rows,
                slice_metrics,
                encouragement_estimands,
                context,
                policy_by_metric,
                ds_value=ds_value,
                dim_value=dim_value,
            )
        if "itt" not in requested_estimands:
            continue
        prepared = _prepare_lift_slice(
            day_rows,
            control_group=control_group,
            metric_types=metric_types,
            binomial_gate_exempt_metrics=binomial_gate_exempt_metrics,
        )
        if prepared.part.live_control_metrics:
            metric_pass = _estimate_itt_slice_or_unavailable(
                day_rows, slice_metrics, prepared, context, policy_by_metric
            )
        else:
            metric_pass = _DailyMetricPass([], dict(prepared.unestimable), {}, {})
        slice_rows = _daily_lift_rows_for_slice(
            day_rows,
            prepared,
            metric_pass,
            ds_value=ds_value,
            dim_value=dim_value,
            context=context,
            policy_by_metric=policy_by_metric,
        )
        advisories.update(cell_advisories(slice_rows, metric_pass.advisories))
        results.extend(slice_rows)
    return DailyLiftEstimates(
        stamp_multiplicity_status(
            _stamp_asof_monitoring_notes(results, view=view, inference=inference, design=design),
            correction=effective_correction,
        )
    )


register_collection_types(
    BreakoutEstimates,
    DailyLiftEstimates,
    DailyMetricValues,
    LiftEstimates,
)


def _stamp_exploratory_rows(rows: LiftEstimates) -> LiftEstimates:
    from increment.estimation.multiplicity import multiplicity_status
    from increment.estimation.readout_types import (
        CellKey,
        FamilyScope,
        ReadoutMetadata,
        ReadoutScope,
        cell_order,
        family_identity,
    )

    metadata = rows.metadata
    source_rows = list(rows)
    updated = [
        row.model_copy(
            update={
                "role": "exploratory",
                "multiplicity_status": multiplicity_status("exploratory", None),
            }
        )
        for row in source_rows
    ]
    if metadata is None:
        return LiftEstimates(updated, source=rows.source, default_backend=rows._default_backend)

    moved = {(row.source_snapshot_id, CellKey.from_row(row)) for row in source_rows}
    families: list[FamilyScope] = []
    for declared_family in metadata.scope.families:
        family = FamilyScope.model_validate(declared_family)
        assert isinstance(family, FamilyScope)
        retained = tuple(
            cell for cell in family.members if (family.source_snapshot_id, cell) not in moved
        )
        if retained:
            retained_family = family.model_copy(update={"members": retained})
            assert isinstance(retained_family, FamilyScope)
            families.append(retained_family)

    family_ids = {}
    by_family = {}
    for row in source_rows:
        key = (row.source_snapshot_id, row.analysis_population)
        by_family.setdefault(key, []).append(CellKey.from_row(row))
    for (source_id, population), members in by_family.items():
        family_id = family_identity(source_id, population, "run", None, None, "exploratory")
        families.append(
            FamilyScope(
                family_id=family_id,
                analysis_population=population,
                source_snapshot_id=source_id,
                view="run",
                dimension=None,
                source=None,
                name="exploratory",
                family=None,
                members=tuple(sorted(set(members), key=cell_order)),
                complete=True,
            )
        )
        family_ids[(source_id, population)] = family_id
    updated = [
        row.model_copy(
            update={"family_id": family_ids[(row.source_snapshot_id, row.analysis_population)]}
        )
        for row in updated
    ]
    scope = ReadoutScope(
        snapshot_id=metadata.scope.snapshot_id,
        cells=metadata.scope.cells,
        decision_cells=metadata.scope.decision_cells,
        populations=metadata.scope.populations,
        families=tuple(
            sorted(
                families,
                key=lambda family: (
                    family.family_id
                    if isinstance(family, FamilyScope)
                    else str(family["family_id"])
                ),
            )
        ),
        by_source=metadata.scope.by_source,
    )
    metadata = ReadoutMetadata(
        scope=scope,
        cells=metadata.cells,
        partial=metadata.partial,
        partial_reason=metadata.partial_reason,
        source_content_digest_unavailable_reason=metadata.source_content_digest_unavailable_reason,
        source_content_digest=metadata.source_content_digest,
        artifact_manifest_sha256=metadata.artifact_manifest_sha256,
        artifact_relation_digests=metadata.artifact_relation_digests,
        coherence=metadata.coherence,
        effective_modes=metadata.effective_modes,
        captures=metadata.captures,
    )
    return LiftEstimates(
        updated,
        metadata=metadata,
        source=rows.source,
        sequential_snapshot=rows.sequential_snapshot,
        default_backend=rows._default_backend,
    )
