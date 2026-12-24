"""CoefTable renderers for experiment readouts, calendar metric trends and combined results.

Requires the tables extra (``coeftable`` and ``pandas``).

``readout_table`` accepts a scoped estimate collection, a narwhals-supported
native frame (pandas, polars, pyarrow, ...), or a list of row dicts. Its
``trend=`` option accepts a raw ``Sequence[DailyLiftEstimate]``, converted
internally via ``increment.breakout.projection.to_frame`` and renamed to the
main table's ``segment`` column convention (``dimension_value`` -> ``segment``;
``method`` already matches). Other per-day result lists convert via that same
function directly instead.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from datetime import UTC, datetime
from functools import cache
from html import escape as escape_html
from typing import TYPE_CHECKING, Any, Literal, cast

from increment._display import (
    _readout_interval,
    format_coverage,
    format_effect,
    format_interval,
    interval_text,
)
from increment._interpretation import (
    _readout_cell_labels,
    interpret_readout,
    readout_evidence_columns,
    render_effect_interpretation,
)
from increment._optional import require_tables
from increment._posterior_projection import _PosteriorQueryProjection, _project_posterior_query
from increment._readout_html import _evidence_label, _metadata_context, readout_header
from increment._replication_evidence import (
    RUN_NOT_ADDED,
    SUMMARY_MISSING,
    SUMMARY_NOT_ADJUSTED,
    EvidenceReason,
    _held,
    removed_run_of,
)
from increment.breakout.estimates import BreakoutEstimate, DailyLiftEstimate, DailyMetricValue
from increment.breakout.projection import to_frame
from increment.errors import InvalidRequestError, RefusalSpec, raiser, refusals
from increment.estimation._tails import resolvable_expm1
from increment.estimation.contrast import contrast_stat_sig
from increment.estimation.contrast_results import ContrastResult
from increment.estimation.results import (
    DECIDABLE_SEQUENTIAL_STATUSES,
    LiftEstimate,
    _outward,
    _selection_qualification,
    conversion_route_label,
    row_decision_available,
    row_decision_scale,
    row_favorable_side,
)

if TYPE_CHECKING:
    from datetime import date
    from types import ModuleType

    from coeftable import CoefTable, Theme
    from narwhals.typing import IntoDataFrame

    from increment._run import RunResult
    from increment.breakout.estimates import EstimateList
    from increment.estimation.contrast_results import ContrastResults
    from increment.estimation.results import (
        BinomialConfidenceSet,
        DeltaConversionEvidence,
        RelativeConfidenceSet,
    )
    from increment.portfolio.track_record import ShippedImpact, TrackRecord
    from increment.result_envelope import AnalysisEnvelope
    from increment.synthesis import SynthesisResult, _ComponentQualification
    from increment.winsor import WinsorConfidenceSet


type ReadoutValue = (
    str
    | int
    | float
    | bool
    | date
    | datetime
    | Mapping[str, object]
    | Sequence[str | Mapping[str, object]]
    | RelativeConfidenceSet
    | WinsorConfidenceSet
    | BinomialConfidenceSet
    | DeltaConversionEvidence
    | None
)
"""One cell of a readout row: a scalar or date, a coded context or retained JSON spec,
family axes or sequential components, or a retained confidence set or count evidence."""


_REFUSALS = refusals(
    InvalidRequestError,
    {
        "tables.readout_table_trend": "readout_table(trend=...) is missing the 'ds' column needed for the sparkline's x-axis; got columns {columns}.",
        "tables.readout_table_trend_ds_all_null": "readout_table(trend=...): every row's 'ds' is null; these estimates carry no per-date axis (a whole-window run() result?). Build the trend from readouts.asof_lift or run_daily_lift output, whose rows each carry their own day.",
        "tables.readout_table_trend_mixed_ds_basis": "readout_table(trend=...) mixes ds_basis values {bases}{affected}: a cohort-indexed series (ds is each unit's own exposure date) cannot share an x-axis with a calendar-indexed series. Plot the cohort view separately, or use the metric's as-of view (run_asof/run_asof_lift), which is calendar-indexed.",
        "tables.readout_table_trend_missing_key_columns": "readout_table(trend=...) is missing column(s) {missing} required by nest_by={nest_by!r} to align each trend row with the main table's metric/nest/split keys ({key_columns}).",
        "tables.readout_table_trend_duplicate_rows": RefusalSpec(
            "tables.readout_table_trend_duplicate_rows",
            InvalidRequestError,
            lambda *, rows, key, varying, key_columns: (
                f"readout_table(trend=...) has {rows} rows for "
                f"{key}; expected one. Filter by the varying columns {varying} "
                "so each (metric, "
                + ", ".join(key_columns[1:])
                + ", ds) identifies one row before passing it to readout_table."
            ),
        ),
        "tables.readout_table_nest": "readout_table(nest_by='segment') needs a single method in data; filter the 'method' column to one value so segment and arm can each use a table axis.",
        "tables.readout_table_ambiguous": "readout_table has ambiguous duplicate row keys {key}; {route}.",
        "tables.readout_table_duplicate": "readout_table has duplicate visible row keys after disambiguation; include distinct metric, estimand, value_scale, nest, split, or analysis_population values.",
        "tables.trend_table_missing": "trend_table is missing required column(s) {missing}; pass MetricTrend.to_frame() output",
        "tables.trend_table_supports": "trend_table supports at most one dimension column; got {dims}",
    },
)
_raise = raiser(_REFUSALS)
_SEGMENT_ROUTE = 'pass nest_by="segment", on rows of one method, so each segment gets its own row'
_POPULATION_ROUTE = (
    "provide distinct analysis_population values (for example 'assigned' and 'triggered')"
)


@dataclass(frozen=True)
class _ReadoutCaveat:
    kind: Literal["note", "reliability", "numerical"]
    summary: str
    detail: str | None = None


# LiftEstimate -> readout DataFrame adapter


def _has_additive_interval(estimate: Any) -> bool:
    if (
        getattr(estimate, "abs_lb", None) is not None
        or getattr(estimate, "abs_ub", None) is not None
    ):
        return True
    additive = getattr(getattr(estimate, "confidence_set", None), "additive", None)
    if additive is None:
        return False
    return all(
        getattr(endpoint, "status", None) in {"finite", "unbounded"}
        for endpoint in (additive.lower, additive.upper)
    )


def _base_liftestimate_to_row(
    est: LiftEstimate | BreakoutEstimate | DailyLiftEstimate,
) -> dict[str, ReadoutValue]:
    """Preserve points, canonical confidence evidence, and actual decision metadata."""
    verdict = est.stat_sig()
    lift = est.lift
    region = getattr(est, "confidence_set", None)
    relative = getattr(est, "relative_confidence_set", None)
    binomial = getattr(est, "binomial_set", None)
    open_side = lift.open_side if lift is not None else None
    if region is not None:
        lower, higher, level = region.lower, region.upper, region.level
    elif lift is not None:
        lower, higher, level = lift.lb, lift.ub, lift.level
    elif binomial is not None:
        lower, higher, level = binomial.lower, binomial.upper, binomial.level
    else:
        lower = higher = level = None
    row: dict[str, ReadoutValue] = {
        "metric": est.metric,
        "method": est.method,
        "method_role": getattr(est, "method_role", "decision"),
        "lift": lift.value if lift is not None else None,
        "lower": lower,
        "higher": higher,
        "open_side": open_side,
        "level": level,
        "stat_sig": verdict,
        "decision_scale": row_decision_scale(est),
        "decision_available": row_decision_available(est, verdict=verdict),
        "alternative": getattr(est, "alternative", "two-sided"),
        "null_lift": getattr(est, "null_lift", 0.0),
        "null_abs": getattr(est, "null_abs", None),
        "abs_diff": getattr(est, "abs_diff", None),
        "abs_lb": getattr(est, "abs_lb", None),
        "abs_ub": getattr(est, "abs_ub", None),
        "abs_interval_available": _has_additive_interval(est),
        "relative_confidence_set": relative,
        "relative_unavailable_reason": getattr(est, "relative_unavailable_reason", None),
        "confidence_set": region,
        "binomial_set": binomial,
        "conversion_route": conversion_route_label(est),
        "delta_evidence": getattr(est, "delta_evidence", None),
        "abs_reference_kind": getattr(est, "abs_reference_kind", None),
        "abs_reference_df": getattr(est, "abs_reference_df", None),
        "abs_alpha": getattr(est, "abs_alpha", None),
        "absolute_error_code": getattr(est, "absolute_error_code", None),
        "absolute_error_context": getattr(est, "absolute_error_context", None),
        "relative_error_code": getattr(est, "relative_error_code", None),
        "relative_error_context": getattr(est, "relative_error_context", None),
        "estimand": getattr(est, "estimand", "itt"),
        "value_scale": getattr(est, "value_scale", "relative"),
        "preferred_direction": getattr(est, "preferred_direction", None),
        "note": getattr(est, "note", None),
        "inference": getattr(est, "inference", "fixed"),
        "analysis_population": getattr(est, "analysis_population", "assigned"),
        "role": getattr(est, "role", None),
        "discovery": getattr(est, "discovery", None),
        "selection_qualification": _selection_qualification(est),
        "effect_interpretation": render_effect_interpretation(est),
        "family_axes": getattr(est, "family_axes", None),
        "family_q": getattr(est, "family_q", None),
        "family_threshold": getattr(est, "family_threshold", None),
        "family_procedure": getattr(est, "family_procedure", None),
        "family_guarantee": getattr(est, "family_guarantee", None),
        "family_nominal_alpha": getattr(est, "family_nominal_alpha", None),
        "family_size": getattr(est, "family_size", None),
        "group_id": est.group_id,
    }
    components = getattr(est, "posterior_components", None)
    if components is None:
        components_json = None
    else:
        from increment._canonical import canonical_json_bytes

        components_json = canonical_json_bytes(components.model_dump(mode="json")).decode()
    row.update(
        sampling_available=getattr(est, "sampling_available", None),
        sampling_reason_code=getattr(est, "sampling_reason_code", None),
        sampling_reason_context=getattr(est, "sampling_reason_context", None),
        posterior_available=getattr(est, "posterior_available", None),
        posterior_reason_code=getattr(est, "posterior_reason_code", None),
        posterior_reason_context=getattr(est, "posterior_reason_context", None),
        posterior_model=getattr(est, "posterior_model", None),
        posterior_scale=getattr(est, "posterior_scale", None),
        posterior_estimate=getattr(est, "posterior_estimate", None),
        posterior_lb=getattr(est, "posterior_lb", None),
        posterior_ub=getattr(est, "posterior_ub", None),
        posterior_level=getattr(est, "posterior_level", None),
        posterior_alpha=getattr(est, "posterior_alpha", None),
        posterior_latent_mean=getattr(est, "posterior_latent_mean", None),
        posterior_latent_sd=getattr(est, "posterior_latent_sd", None),
        posterior_prob_favorable=getattr(est, "posterior_prob_favorable", None),
        posterior_prob_favorable_reason_code=getattr(
            est, "posterior_prob_favorable_reason_code", None
        ),
        posterior_components=components_json,
        posterior_relative_model=_posterior_state_json(est.posterior_relative_model),
        posterior_student_t_state=_posterior_state_json(est.posterior_student_t_state),
        failure_code=getattr(est, "failure_code", None),
        failure_context=getattr(est, "failure_context", None),
        source_snapshot_id=getattr(est, "source_snapshot_id", None),
        metric_type=getattr(est, "metric_type", None),
        decision_scope_complete=getattr(est, "decision_scope_complete", None),
        decision_scope_reason_code=getattr(est, "decision_scope_reason_code", None),
        decision_scope_reason_context=getattr(est, "decision_scope_reason_context", None),
        family_id=getattr(est, "family_id", None),
        multiplicity_status=getattr(est, "multiplicity_status", None),
        weight_diagnostics_available=getattr(est, "weight_diagnostics_available", None),
        weight_diagnostics_reason_code=getattr(est, "weight_diagnostics_reason_code", None),
        weight_diagnostics_reason_context=getattr(est, "weight_diagnostics_reason_context", None),
        weight_definition=getattr(est, "weight_definition", None),
        weight_grain=getattr(est, "weight_grain", None),
        control_weight_ess=getattr(est, "control_weight_ess", None),
        treatment_weight_ess=getattr(est, "treatment_weight_ess", None),
        control_weight_max_share=getattr(est, "control_weight_max_share", None),
        treatment_weight_max_share=getattr(est, "treatment_weight_max_share", None),
        control_weight_n=getattr(est, "control_weight_n", None),
        treatment_weight_n=getattr(est, "treatment_weight_n", None),
    )
    if region is not None:
        row.update(
            reference_kind="confidence_set",
            inference_method=region.method,
            null_kind=region.null_kind,
            lower_status=region.relative.lower.status,
            higher_status=region.relative.upper.status,
            lower_reason=region.relative.lower.reason,
            higher_reason=region.relative.upper.reason,
            abs_lower_status=region.additive.lower.status,
            abs_higher_status=region.additive.upper.status,
            abs_lower_reason=region.additive.lower.reason,
            abs_higher_reason=region.additive.upper.reason,
        )
    return row


def _liftestimate_to_row(
    est: LiftEstimate | BreakoutEstimate | DailyLiftEstimate,
) -> dict[str, ReadoutValue]:
    row = _base_liftestimate_to_row(est)
    result = est.sequential_result
    if result is not None:
        from increment.estimation.sequential_result import SequentialInferenceResult

        row.update(
            lower=_outward(result.bounds.lower, lower=True),
            higher=_outward(result.bounds.upper, lower=False),
            level=1.0 - float(result.bounds.alpha),
            sequential_alpha=float(result.bounds.alpha),
            sequential_status=result.bounds.status,
            sequential_log_e=float(result.log_e)
            if isinstance(result, SequentialInferenceResult)
            else None,
            sequential_validity_regime=getattr(result, "validity_regime", "finite_sample"),
            sequential_components=(
                None
                if isinstance(result, SequentialInferenceResult)
                else [component.model_dump(mode="json") for component in result.bounds.components]
            ),
            sequential_point_reason=result.point_reason,
            sequential_result=result.model_dump_json(),
        )
    return row


def _posterior_state_json(value) -> str | None:
    from increment._canonical import canonical_json_bytes

    return None if value is None else canonical_json_bytes(value.model_dump(mode="json")).decode()


def _posterior_query_columns(
    queries: Sequence[_PosteriorQueryProjection],
) -> dict[str, ReadoutValue]:
    from increment._canonical import canonical_json_bytes

    if not queries:
        return {}
    columns: dict[str, ReadoutValue] = {
        "posterior_queries": canonical_json_bytes(
            [query.model_dump(mode="json") for query in queries]
        ).decode()
    }
    for index, query in enumerate(queries):
        prefix = f"posterior_query_{index}"
        payload = query.model_dump(mode="json")
        columns.update(
            {
                f"{prefix}_value": query.value,
                f"{prefix}_operation": query.operation,
                f"{prefix}_parameters": canonical_json_bytes(payload["parameters"]).decode(),
                f"{prefix}_code": query.code,
                f"{prefix}_context": canonical_json_bytes(payload["context"]).decode(),
            }
        )
    return columns


def _decision_stat_columns(
    est: LiftEstimate | BreakoutEstimate | DailyLiftEstimate,
) -> dict[str, ReadoutValue]:
    """Project probability and loss independently on the declared favorable side."""
    if est.sequential_result is not None or est.posterior_available is not True:
        return {"posterior_chance_to_beat": None, "posterior_risk_if_shipped": None}
    favorable = row_favorable_side(est) is not None
    queries = tuple(
        _project_posterior_query(
            est, operation=f"{operation}_favorable" if favorable else operation, parameters={}
        )
        for operation in ("chance_to_beat", "risk_if_shipped")
    )
    columns = _posterior_query_columns(queries)
    for name, query in zip(("chance_to_beat", "risk_if_shipped"), queries, strict=True):
        columns[f"posterior_{name}"] = query.value
        columns[f"posterior_{name}_reason_code"] = query.code
        columns[f"posterior_{name}_reason_context"] = query.context
    return columns


def contrast_results_to_readout(
    results: Sequence[ContrastResult],
) -> list[dict[str, ReadoutValue]]:
    """Convert fixed switchback contrasts to readout-table row dictionaries."""
    rows: list[dict[str, ReadoutValue]] = []
    for result in results:
        estimate = result.estimate
        stat_sig = contrast_stat_sig(result)
        rows.append(
            {
                "metric": result.metric,
                "method": result.method,
                "method_role": result.method_role,
                "lift": estimate.value,
                "lower": estimate.lb,
                "higher": estimate.ub,
                "level": estimate.level,
                "stat_sig": stat_sig,
                "group_id": result.treatment_group,
                "control_group": result.control_group,
                "treatment_group": result.treatment_group,
                "null_lift": 0.0,
                "null_abs": result.null_abs,
                "abs_lb": estimate.lb,
                "abs_ub": estimate.ub,
                "estimand": result.estimand,
                "value_scale": "absolute",
                "preferred_direction": result.preferred_direction,
                "note": result.identifying_assumption,
                "identifying_assumption": result.identifying_assumption,
                "effect_interpretation": render_effect_interpretation(result),
                "inference": result.inference,
                "analysis_population": "assigned",
                "role": result.role,
                "assignment": result.assignment,
                "randomization_law": result.randomization_law,
                "independence_grain": result.independence_grain,
                "carryover_order": result.carryover_order,
                "observation_steps": result.observation_steps,
                "retained_steps": result.retained_steps,
                "reference": result.reference,
                "aggregation": result.aggregation,
                "probability_ct": result.probability_ct,
                "standard_error": result.standard_error,
                "n_units": result.n_units,
                "n_cycles": result.n_cycles,
                "n_blocks": result.n_blocks,
                "ct_cycles": result.ct_cycles,
                "tc_cycles": result.tc_cycles,
                "dof": result.dof,
                "alternative": result.alternative,
                "alpha": result.alpha,
                "coverage_alpha": estimate.alpha,
                "open_side": estimate.open_side,
                "dof_unavailable_reason": result.dof_unavailable_reason,
                "standard_error_unavailable_reason": result.standard_error_unavailable_reason,
                "mean_slope": result.mean_slope,
                "minimum_cycles_per_unit": result.minimum_cycles_per_unit,
                "maximum_cycles_per_unit": result.maximum_cycles_per_unit,
                "washout_steps": result.washout_steps,
                "effective_alpha": result.effective_alpha,
                "source_snapshot_id": result.source_snapshot_id,
                "metric_type": result.metric_type,
                "decision_scope_complete": result.decision_scope_complete,
                "decision_scope_reason_code": result.decision_scope_reason_code,
                "decision_scope_reason_context": result.decision_scope_reason_context,
                "refusal_probability_upper": result.refusal_probability_upper,
                "residual_cutoff": result.residual_cutoff,
                "residual_p_value": result.residual_p_value,
                "residual_side": result.residual_side,
                "response_meaning": result.response_meaning,
                "reference_spec": (
                    result.reference_spec.model_dump(mode="json")
                    if result.reference_spec is not None
                    else None
                ),
                "provenance": (
                    result.provenance.model_dump(mode="json")
                    if result.provenance is not None
                    else None
                ),
                "discovery": None,
                "family_axes": None,
                "family_q": None,
                "family_procedure": None,
                "family_threshold": None,
                "family_size": None,
            }
        )
    return rows


def _report_projection_to_readout(est: Any) -> dict[str, ReadoutValue]:
    from increment._interpretation import project_effect

    qualification = None
    if isinstance(est, DailyMetricValue):
        value = est.value
        point = None if value is None else value.value
        lower = None if value is None else value.lb
        upper = None if value is None else value.ub
        alpha = None if value is None else value.alpha
        level = None if value is None else value.level
        scale = "absolute"
        reason = est.unavailable
    else:
        effect = project_effect(est)
        point, lower, upper, alpha = effect.point, effect.lower, effect.upper, effect.alpha
        level = None if alpha is None else 1.0 - alpha
        scale = effect.value_scale
        reason = (
            effect.reason or getattr(est, "excluded", None) or getattr(est, "unavailable", None)
        )
        qualification = effect.qualification
    return {
        "metric": est.metric,
        "source_snapshot_id": getattr(est, "source_snapshot_id", None),
        "method": getattr(est, "method", None) or "report",
        "method_role": getattr(est, "method_role", "decision"),
        "lift": point,
        "lower": lower,
        "higher": upper,
        "level": level,
        "coverage_alpha": alpha,
        "stat_sig": None,
        "decision_scale": scale,
        "decision_available": point is not None,
        "estimand": getattr(est, "estimand", "itt"),
        "value_scale": scale,
        "analysis_population": getattr(est, "analysis_population", "assigned"),
        "group_id": getattr(est, "group_id", None) or "reported",
        "ds": getattr(est, "ds", None),
        "ds_basis": getattr(est, "ds_basis", None),
        "segment": getattr(est, "dimension_value", None),
        "dimension": getattr(est, "dimension", None),
        "source": getattr(est, "source", None),
        "note": getattr(est, "note", None) or reason or qualification,
        "unavailable": reason,
        "relative_unavailable_reason": reason,
        "sampling_available": False,
        "sampling_reason_code": None,
        "sampling_reason_context": None,
        "posterior_available": None,
        "posterior_chance_to_beat": None,
        "posterior_risk_if_shipped": None,
        "posterior_prob_favorable": None,
        "posterior_prob_favorable_reason_code": None,
    }


def estimates_to_readout(
    estimates: Sequence[
        LiftEstimate | BreakoutEstimate | DailyLiftEstimate | DailyMetricValue | ContrastResult
    ],
) -> list[dict[str, ReadoutValue]]:
    """Convert estimates into readout rows with explicitly posterior-qualified values.

    Rows from a scoped collection also carry ``view_partial`` from their
    source metadata; filtered views remain explicitly partial. Plain lists
    leave that scope status unknown.
    """
    metadata = getattr(estimates, "metadata", None)
    view_partial = None if metadata is None else metadata.partial
    interpretation = interpret_readout(estimates, metadata) if metadata is not None else None
    rows: list[dict[str, ReadoutValue]] = []
    for est in estimates:
        if isinstance(est, ContrastResult):
            row = contrast_results_to_readout([est])[0]
            row["view_partial"] = view_partial
            row["posterior_chance_to_beat"] = None
            row["posterior_risk_if_shipped"] = None
            row["posterior_prob_favorable"] = None
            row["posterior_prob_favorable_reason_code"] = None
        elif isinstance(est, DailyMetricValue) or not hasattr(est, "stat_sig"):
            row = _report_projection_to_readout(est)
            row["view_partial"] = view_partial
        else:
            row = _liftestimate_to_row(est)
            row["view_partial"] = view_partial
            if isinstance(est, (BreakoutEstimate, DailyLiftEstimate)):
                row["segment"] = est.dimension_value
                row["dimension"] = est.dimension
                source = getattr(est, "source", None)
                if source is not None:
                    row["source"] = source
                if isinstance(est, BreakoutEstimate):
                    row["excluded"] = est.excluded
                else:
                    row["unavailable"] = est.unavailable
                row["low_reliability"] = getattr(est, "low_reliability", False)
            ds = getattr(est, "ds", None)
            if ds is not None:
                row["ds"] = ds
            row.update(_decision_stat_columns(est))
        if row.get("note") is None:
            reason = row.get("excluded") or row.get("unavailable")
            if reason is not None:
                row["note"] = str(reason)
        if interpretation is not None:
            row.update(
                readout_evidence_columns(
                    interpretation, est, source_snapshot_id=getattr(est, "source_snapshot_id", None)
                )
            )
        row["coverage_alpha"] = _retained_coverage_alpha(est)
        rows.append(row)
    return rows


# Tables - coeftable readout table


def _resolve_trend_frame(
    trend: Any,
    *,
    nest_by: Literal["arm", "method", "segment"],
    nest_column: str,
    split_column: str,
    split_columns: str | None,
    identity_labels: dict[tuple[object, ...], str],
) -> Any:
    """Align trend metric/nest/split keys with the resolved headline identities.
    Reject missing keys, all-null dates, mixed date bases and repeated
    identities at one date; layout requirements match ``readout_table``.
    """
    import narwhals as nw

    if isinstance(trend, Sequence):
        trend_estimates = list(cast("Sequence[Any]", trend))
        # Infer the model from the first element so an as-of LiftEstimate
        # series renders like a DailyLiftEstimate series; empty input keeps the daily schema.
        trend_native = to_frame(
            trend_estimates, model=DailyLiftEstimate if not trend_estimates else None
        )
    else:
        trend_native = trend
    frame = nw.from_native(trend_native, eager_only=True)

    # `method` already matches the main table's column name; only
    # `dimension_value` (a segment's own name in a dimensioned trend row)
    # needs renaming to line up with `readout_table`'s `segment` column.
    rename_map = {
        old: new for old, new in (("dimension_value", "segment"),) if old in frame.columns
    }
    if rename_map:
        frame = frame.rename(rename_map)

    if "ds" not in frame.columns:
        _raise("tables.readout_table_trend", columns=frame.columns)
    if len(frame) > 0 and bool(frame["ds"].is_null().all()):
        _raise("tables.readout_table_trend_ds_all_null")

    # `ds` means a different date depending on ds_basis (observation date
    # vs. each unit's own exposure date); refuse a frame that mixes bases.
    if "ds_basis" in frame.columns:
        bases = sorted(b for b in frame["ds_basis"].unique().to_list() if b is not None)
        if len(bases) > 1:
            if "metric" in frame.columns:
                per_basis = "; ".join(
                    f"{basis}: "
                    f"{sorted(frame.filter(nw.col('ds_basis') == basis)['metric'].unique().to_list())}"
                    for basis in bases
                )
                affected = f" (metrics by basis; {per_basis})"
            else:
                affected = ""
            _raise("tables.readout_table_trend_mixed_ds_basis", bases=bases, affected=affected)

    key_columns = ["metric", nest_column]
    if split_columns is not None:
        key_columns.append(split_column)

    missing = [c for c in key_columns if c not in frame.columns]
    if missing:
        _raise(
            "tables.readout_table_trend_missing_key_columns",
            missing=missing,
            nest_by=nest_by,
            key_columns=key_columns,
        )
    if nest_column == "segment":
        frame = _literal_segments(frame)

    metrics = frame["metric"].to_list()
    estimands = (
        frame["estimand"].to_list() if "estimand" in frame.columns else ["itt"] * len(metrics)
    )
    relabeled = [
        f"{metric} ({estimand})" if isinstance(estimand, str) and estimand != "itt" else metric
        for metric, estimand in zip(metrics, estimands, strict=True)
    ]
    scales = (
        frame["value_scale"].to_list()
        if "value_scale" in frame.columns
        else ["relative"] * len(metrics)
    )
    nests = frame[nest_column].to_list()
    splits = frame[split_column].to_list() if split_columns is not None else [None] * len(metrics)
    populations = (
        frame["analysis_population"].to_list()
        if "analysis_population" in frame.columns
        else ["assigned"] * len(metrics)
    )
    labels = [
        identity_labels.get(
            (
                metric,
                estimand,
                "relative" if _is_missing(scale) else scale,
                nest,
                split,
                "assigned" if _is_missing(population) else population,
            ),
            base_label,
        )
        for metric, estimand, scale, nest, split, population, base_label in zip(
            metrics,
            estimands,
            scales,
            nests,
            splits,
            populations,
            relabeled,
            strict=True,
        )
    ]
    frame = frame.with_columns(
        nw.new_series("metric", labels, backend=nw.get_native_namespace(frame))
    )

    group_keys = [*key_columns, "ds"]
    counts = frame.group_by(group_keys).agg(nw.len().alias("__n"))
    duplicated = counts.filter(nw.col("__n") > 1)
    if len(duplicated) > 0:
        key_tuple = {k: v for k, v in duplicated.rows(named=True)[0].items() if k != "__n"}
        condition = nw.all_horizontal(
            *(nw.col(column) == value for column, value in key_tuple.items()),
            ignore_nulls=True,
        )
        matching_rows = frame.filter(condition)
        other_columns = [c for c in frame.columns if c not in group_keys]
        varying = [c for c in other_columns if matching_rows[c].n_unique() > 1]
        _raise(
            "tables.readout_table_trend_duplicate_rows",
            rows=len(matching_rows),
            key=key_tuple,
            varying=varying,
            key_columns=key_columns,
        )

    return frame


# Rendered decision / metadata columns


def _is_missing(value: Any) -> bool:
    """``None``, a float NaN (pandas' fill for keys absent in a mixed row
    list), or ``pd.NA``/``NaT`` - every shape "no value" takes in a readout
    frame. Missing markers are the values unequal to themselves; ``pd.NA``
    compares to an ambiguous ``NA`` instead, so that also reads as missing."""
    if value is None:
        return True
    try:
        return bool(value != value)
    except TypeError:
        return True


def _column_values(frame: Any, column: str) -> list[Any] | None:
    return frame[column].to_list() if column in frame.columns else None


def _format_level(level: float, alpha: float | None = None) -> str:
    """Format a coverage label with the shared compact precision and retained budget."""
    return format_coverage(level, alpha)


def _format_coverage_levels(levels: list[float], alphas: list[float | None]) -> list[str]:
    """Disambiguate different captured coverages that would otherwise share a rounded label."""
    labels = [_format_level(level, alpha) for level, alpha in zip(levels, alphas, strict=True)]
    identities_by_label: dict[str, set[tuple[float, float | None]]] = {}
    for identity, label in zip(zip(levels, alphas, strict=True), labels, strict=True):
        identities_by_label.setdefault(label, set()).add(identity)
    for index, (level, alpha, label) in enumerate(zip(levels, alphas, labels, strict=True)):
        if len(identities_by_label[label]) > 1:
            exact = f"{level * 100:.15g}%"
            if 0 < level < 1 and exact in ("0%", "100%"):
                exact = format_coverage(level)
            labels[index] = exact if alpha is None else f"{exact} (α={alpha!r})"
    return labels


def _format_metadata_stat(value: Any, *, percentage: bool) -> str:
    """Format a rendered decision statistic in its row's display units."""
    if _is_missing(value):
        return ""
    if percentage:
        return f"{value * 100:.1f}%"
    return f"{value:+.2f}"


_FAILURE_DISPLAY_LIMIT = 72


def _failure_disclosure(
    code: Any, context: Any, *, limit: int | None = _FAILURE_DISPLAY_LIMIT
) -> str:
    if _is_missing(code):
        return ""
    details = []
    if isinstance(context, Mapping):
        reason = context.get("reason")
        if not _is_missing(reason):
            details.append(str(reason))
        else:
            details.extend(f"{key}={value!r}" for key, value in sorted(context.items()))
    code_text = str(code)
    context_text = ", ".join(details)
    if not context_text:
        return code_text
    if limit is not None:
        remaining = limit - len(code_text) - 2
        if remaining <= 0:
            return code_text
        if len(context_text) > remaining:
            context_text = context_text[: remaining - 1] + "…"
    return f"{code_text}: {context_text}"


def _interval_level_note(
    frame: Any, *, show_interval_level: bool, has_confidence_sets: bool
) -> str | None:
    """Header disclosure when every row shares one non-default retained coverage."""
    if not show_interval_level:
        return None
    levels = _column_values(frame, "__interval_level") or _column_values(frame, "level")
    if levels is None:
        return None
    alpha_values = (
        _column_values(frame, "__interval_alpha")
        or _column_values(frame, "coverage_alpha")
        or [None] * len(levels)
    )
    sides = _column_values(frame, "__interval_one_sided") or [False] * len(levels)
    coverages = {
        (float(level), None if _is_missing(alpha) else cast(float, alpha), one_sided)
        for level, alpha, one_sided in zip(levels, alpha_values, sides, strict=True)
        if not _is_missing(level)
    }
    if len(coverages) != 1:
        return None
    level, alpha, one_sided = next(iter(coverages))
    if not one_sided and math.isclose(level, 0.95) and (alpha is None or math.isclose(alpha, 0.05)):
        return None
    scope = "display intervals" if has_confidence_sets else "all intervals"
    if any(_column_values(frame, "__abs_interval_one_sided") or []):
        scope = "lift intervals"
    label = _format_coverage_levels([level], [alpha])[0]
    if one_sided:
        label += " one-sided"
    return f"{scope} {label}"


_MULTIPLICITY_STATUS_LABELS = {
    "declared_plan": "Declared plan",
    "undeclared_plan": "Unadjusted for multiplicity (no declared plan)",
    "unassigned_in_plan": "Unadjusted for multiplicity (unassigned in plan)",
    "exploratory_unadjusted": "Exploratory, unadjusted for multiplicity",
    "exploratory_family": "Exploratory family",
}
_MULTIPLICITY_MARKERS = ("¹", "²", "³", "⁴")


def _multiplicity_markers(statuses: Sequence[Any]) -> dict[str, str]:
    unique = tuple(
        dict.fromkeys(
            value
            for value in statuses
            if not _is_missing(value)
            and (value == "declared_plan" or value in _MULTIPLICITY_STATUS_LABELS)
        )
    )
    if not unique:
        return {}
    has_unrecognized = any(
        _is_missing(value)
        or (value != "declared_plan" and value not in _MULTIPLICITY_STATUS_LABELS)
        for value in statuses
    )
    if len(unique) == 1 and not has_unrecognized:
        return {}
    non_declared = tuple(status for status in unique if status != "declared_plan")
    marked = non_declared or unique
    return dict(zip(marked, _MULTIPLICITY_MARKERS, strict=False))


def _row_availability_columns(frame: Any) -> dict[str, list[str]]:
    posterior = _column_values(frame, "posterior_available")
    if posterior is None or not any(
        not _is_missing(value) and not bool(value) for value in posterior
    ):
        return {}
    return {
        "Posterior availability": [
            "" if _is_missing(available) or bool(available) else "Unavailable"
            for available in posterior
        ]
    }


def _rendered_metadata_columns(
    frame: Any,
    *,
    advisory: bool,
    show_interval_level: bool,
    result_markers: Sequence[str] | None = None,
) -> dict[str, list[str]]:
    """Pre-render the decision-layer and row-metadata display strings
    ``readout_table`` attaches as coeftable passthrough columns.

    Returns ``{column label: per-row strings}``; a column is included only
    when its source column exists and has at least one real value, so a
    minimal hand-built frame renders unchanged.
    ``Posterior chance to beat``, ``Posterior risk if shipped``, and
    ``Posterior P(favorable)`` are explicit model-qualified values and render
    only when ``advisory`` is set. ``Result`` combines the applicable family
    selection or row-level inference into one concise status; raw verdicts,
    qualifications, and confidence geometry remain available in other details.
    ``Interval`` renders per-row confidence levels only when they differ across
    rows; one shared level is a header note instead.
    """
    n = len(frame)
    columns: dict[str, list[str]] = {}
    failure_codes = _column_values(frame, "failure_code")
    if failure_codes is not None and any(not _is_missing(value) for value in failure_codes):
        failure_contexts = _column_values(frame, "failure_context") or [None] * n
        failure_messages = _column_values(frame, "failure_message") or [None] * n
        columns["Failure"] = [
            str(message) if not _is_missing(message) else _failure_disclosure(code, context)
            for code, context, message in zip(
                failure_codes, failure_contexts, failure_messages, strict=True
            )
        ]

    null_lift = _column_values(frame, "null_lift") or [None] * n
    null_abs = _column_values(frame, "null_abs") or [None] * n
    row_scales = _column_values(frame, "value_scale") or ["relative"] * n

    if advisory:
        for base, label in (
            ("posterior_chance_to_beat", "Posterior chance to beat"),
            ("posterior_risk_if_shipped", "Posterior risk if shipped"),
        ):
            values = _column_values(frame, base)
            if values is not None and any(not _is_missing(v) for v in values):
                columns[label] = [
                    _format_metadata_stat(
                        value,
                        percentage=base == "posterior_chance_to_beat" or scale != "absolute",
                    )
                    for value, scale in zip(values, row_scales, strict=True)
                ]
        prob = _column_values(frame, "posterior_prob_favorable")
        any_shifted_null = any(not _is_missing(v) and v != 0.0 for v in null_lift) or any(
            not _is_missing(v) for v in null_abs
        )
        if prob is not None and any_shifted_null and any(not _is_missing(v) for v in prob):
            columns["Posterior P(favorable)"] = [
                "" if _is_missing(v) else f"{v * 100:.1f}%" for v in prob
            ]

    results = _column_values(frame, "__result_label") or [
        _result_presentation(row)[1] for row in frame.iter_rows(named=True)
    ]
    if result_markers is not None:
        results = [
            f"{result}{marker}" for result, marker in zip(results, result_markers, strict=True)
        ]
    columns["Result"] = results
    columns.update(_row_availability_columns(frame))
    levels = _column_values(frame, "__interval_level") or _column_values(frame, "level")
    if show_interval_level and levels is not None:
        alpha_values = (
            _column_values(frame, "__interval_alpha")
            or _column_values(frame, "coverage_alpha")
            or [None] * n
        )
        sides = _column_values(frame, "__interval_one_sided") or [False] * n
        identities = [
            (float(level), None if _is_missing(alpha) else cast(float, alpha), one_sided)
            for level, alpha, one_sided in zip(levels, alpha_values, sides, strict=True)
            if not _is_missing(level)
        ]
        if len(set(identities)) > 1:
            labels = _format_coverage_levels(
                [float(level) for level in levels if not _is_missing(level)],
                [
                    None if _is_missing(alpha) else cast(float, alpha)
                    for level, alpha in zip(levels, alpha_values, strict=True)
                    if not _is_missing(level)
                ],
            )
            iterator = iter(labels)
            columns["Interval"] = [
                ""
                if _is_missing(level)
                else f"{next(iterator)}{' one-sided' if one_sided else ''} CI"
                for level, one_sided in zip(levels, sides, strict=True)
            ]

    if any(
        name in frame.columns
        for name in (
            "confidence_set",
            "relative_confidence_set",
            "binomial_set",
            "relative_unavailable_reason",
        )
    ):
        set_text = [_display_confidence_set(row) for row in frame.iter_rows(named=True)]
        if any(set_text):
            columns["Confidence set"] = set_text
    return {
        label: [escape_html(_markdown_literal(value), quote=True) for value in values]
        for label, values in columns.items()
    }


# ``>`` is left out: every caller HTML-escapes it to ``&gt;``, which Markdown
# already reads as text, and ``\&gt;`` would render the entity literally.
_MARKDOWN_SPECIAL = frozenset("\\`*_{}[]()#+-.!|~")


def _markdown_literal(value: Any) -> str:
    """``value`` as Markdown source that renders as the text itself once HTML-escaped."""
    return "".join(
        f"\\{character}" if character in _MARKDOWN_SPECIAL else character
        for character in str(value)
    )


def _distinct_segments(segments: list[Any] | None) -> set[Any]:
    return set() if segments is None else {value for value in segments if not _is_missing(value)}


def _default_nest_by(frame: Any) -> Literal["arm", "segment"]:
    """Nest by segment when one method's rows span more than one, else by arm."""
    spans_segments = len(_distinct_segments(_column_values(frame, "segment"))) > 1
    return "segment" if spans_segments and frame["method"].n_unique() <= 1 else "arm"


def _segment_label(value: Any) -> str:
    if _is_missing(value):
        return ""
    text = str(value)
    if not text:
        return '""'
    # Spellings that read like the empty-segment marker (backslashes, then two quote
    # characters) gain one leading backslash, so distinct segments keep distinct labels.
    if text.lstrip("\\") == '""':
        text = f"\\{text}"
    return _markdown_literal(text)


def _literal_segments(frame: Any) -> Any:
    """Key each segment by the label its nest cell shows, so the row checks see
    what the table shows. A segment reads as written, an empty-string segment
    reads ``""``, a segment written as ``""`` reads ``\\""``, and a row without a
    segment, such as a whole-window row, shows none."""
    import narwhals as nw

    return frame.with_columns(
        nw.new_series(
            "segment",
            [_segment_label(value) for value in frame["segment"].to_list()],
            backend=nw.get_native_namespace(frame),
        )
    )


def _binomial_qualification_disclosure(value: Any, *, technical: bool = True) -> str:
    if _is_missing(value):
        return ""
    qualification = (
        value.get("numerical_qualification")
        if isinstance(value, Mapping)
        else getattr(value, "numerical_qualification", None)
    )
    if qualification == "scipy_special_function_error_model_conditional_v1":
        return (
            "Computed enclosure conditional on deployed SciPy/Boost special-function error model"
            if technical
            else "The numerical guarantee depends on assumptions about the math software's calculation errors."
        )
    if qualification == "legacy_unrecorded_v1":
        return (
            "Numerical qualification not recorded in legacy result"
            if technical
            else "The numerical guarantee was not recorded for this result."
        )
    return "No numerical qualification claim"


def _row_caveats(
    row: Mapping[str, Any], *, include_method_assumptions: bool = True
) -> tuple[_ReadoutCaveat, ...]:
    caveats: list[_ReadoutCaveat] = []
    note = row.get("note")
    if not _is_missing(note) and str(note):
        caveats.append(_ReadoutCaveat("note", str(note)))
    low_reliability = row.get("low_reliability")
    if not _is_missing(low_reliability) and bool(low_reliability):
        caveats.append(
            _ReadoutCaveat("reliability", "Small sample; interpret this estimate cautiously.")
        )

    qualification = row.get("numerical_qualification")
    binomial_set = row.get("binomial_set")
    typed_qualification = (
        binomial_set.get("numerical_qualification")
        if isinstance(binomial_set, Mapping)
        else getattr(binomial_set, "numerical_qualification", None)
    )
    if _is_missing(qualification) or (isinstance(qualification, str) and not qualification):
        if _is_missing(typed_qualification):
            return tuple(caveats)
        qualification_code = typed_qualification
        detail = (
            _binomial_qualification_disclosure(binomial_set)
            if isinstance(qualification_code, str)
            and qualification_code
            in {
                "scipy_special_function_error_model_conditional_v1",
                "legacy_unrecorded_v1",
            }
            else str(qualification_code)
        )
    else:
        qualification_code = (
            qualification
            if isinstance(qualification, str)
            and qualification
            in {
                "scipy_special_function_error_model_conditional_v1",
                "legacy_unrecorded_v1",
            }
            else None
        )
        detail = (
            _binomial_qualification_disclosure({"numerical_qualification": qualification})
            if isinstance(qualification, str)
            and qualification
            in {
                "scipy_special_function_error_model_conditional_v1",
                "legacy_unrecorded_v1",
            }
            else str(qualification)
        )

    if qualification_code == "scipy_special_function_error_model_conditional_v1":
        if not include_method_assumptions:
            return tuple(caveats)
        summary = "Numerical accuracy assumptions"
    elif qualification_code == "legacy_unrecorded_v1":
        summary = "Numerical qualification not recorded"
    else:
        summary = "This result carries a numerical qualification."
    caveats.append(_ReadoutCaveat("numerical", summary, detail))
    return tuple(dict.fromkeys(caveats))


_SUPERSCRIPT_DIGITS = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def _superscript_number(number: int) -> str:
    return str(number).translate(_SUPERSCRIPT_DIGITS)


def _number_readout_caveats(
    rows: Sequence[Mapping[str, Any]], reserved_markers: Sequence[str]
) -> tuple[list[str], list[str]]:
    row_caveats = [_row_caveats(row, include_method_assumptions=False) for row in rows]
    unique_caveats = dict.fromkeys(caveat for caveats in row_caveats for caveat in caveats)

    used = set(reserved_markers)
    markers: dict[_ReadoutCaveat, str] = {}
    candidate = 1
    for caveat in unique_caveats:
        marker = _superscript_number(candidate)
        while marker in used:
            candidate += 1
            marker = _superscript_number(candidate)
        markers[caveat] = marker
        used.add(marker)
        candidate += 1

    row_markers = [", ".join(markers[caveat] for caveat in caveats) for caveats in row_caveats]
    source_notes = []
    for caveat in unique_caveats:
        marker = markers[caveat]
        summary = (
            f"<sup>{marker}</sup> "
            f'<span style="overflow-wrap:anywhere;white-space:normal">{escape_html(caveat.summary)}</span>'
        )
        if caveat.kind == "numerical":
            expanded = ""
            if caveat.detail:
                expanded += f"<p>Technical detail: {escape_html(caveat.detail)}</p>"
            summary = f"<details><summary>{summary}</summary>{expanded}</details>"
        else:
            summary += " "
        source_notes.append(summary)
    return row_markers, source_notes


type _ResultTone = Literal["favorable", "unfavorable", "detected", "inconclusive", "neutral"]


def _result_presentation(row: Mapping[str, Any]) -> tuple[_ResultTone, str]:
    """Return the semantic tone and concise headline result for one row."""

    family_fields = (
        "family_axes",
        "family_q",
        "family_threshold",
        "family_procedure",
        "family_guarantee",
        "family_nominal_alpha",
        "family_size",
    )
    # Fixed-horizon Bonferroni corrects each interval without a separate selection verdict.
    family_procedure = row.get("family_procedure")
    inference = row.get("inference", "fixed")
    interval_correction = (
        not _is_missing(family_procedure)
        and family_procedure == "bonferroni"
        and not _is_missing(inference)
        and inference == "fixed"
    )
    family_applies = not _is_missing(row.get("discovery")) or (
        not interval_correction and any(not _is_missing(row.get(field)) for field in family_fields)
    )
    sampling_available = row.get("sampling_available")
    if (
        (not _is_missing(sampling_available) and not bool(sampling_available))
        or not _is_missing(row.get("failure_code"))
        or not _decision_available(row)
    ):
        return "neutral", "Unavailable"

    if family_applies:
        selected = row.get("discovery")
        if _is_missing(selected):
            return "neutral", "Unavailable"
        if not selected:
            return "inconclusive", "Inconclusive"
    elif _is_missing(row.get("stat_sig")):
        return "neutral", "Unavailable"
    elif not bool(row.get("stat_sig")):
        return "inconclusive", "Inconclusive"

    decision_scale = row.get("decision_scale")
    relative_set = row.get("relative_confidence_set")
    sequential_status = row.get("sequential_status")
    relative_disconnected = (
        relative_set is not None
        and not _is_missing(relative_set)
        and relative_set.geometry == "disconnected"
    )
    sequential_disconnected = (
        not _is_missing(sequential_status) and sequential_status == "disconnected"
    )
    if (_is_missing(decision_scale) or decision_scale != "absolute") and (
        relative_disconnected or sequential_disconnected
    ):
        return "detected", "Difference detected"

    preferred = row.get("preferred_direction")
    if _is_missing(preferred) or preferred not in ("increase", "decrease"):
        return "detected", "Difference detected"

    favorable_alternative = "greater" if preferred == "increase" else "less"
    alternative = row.get("alternative", "two-sided")
    if _is_missing(alternative):
        alternative = "two-sided"

    decision_margin = row.get("null_abs")
    if _is_missing(decision_margin):
        decision_margin = row.get("null_lift", 0.0)
    role = row.get("role")
    is_guardrail = not _is_missing(role) and role == "guardrail"
    if alternative == favorable_alternative and (
        is_guardrail
        or (
            not _is_missing(decision_margin)
            and (
                cast(float, decision_margin) < 0.0
                if preferred == "increase"
                else cast(float, decision_margin) > 0.0
            )
        )
    ):
        return "favorable", "Guardrail passed"

    rejection_side = row.get("residual_side")
    if not _is_missing(rejection_side) and rejection_side in ("greater", "less"):
        is_favorable = rejection_side == favorable_alternative
    elif alternative in ("greater", "less"):
        is_favorable = alternative == favorable_alternative
    else:
        value_scale = row.get("value_scale")
        sidecar = (_is_missing(value_scale) or value_scale != "absolute") and (
            (not _is_missing(decision_scale) and decision_scale == "absolute")
            or not _is_missing(row.get("null_abs"))
        )
        null = decision_margin
        effect = row.get("abs_diff") if sidecar else row.get("lift")
        lower = row.get("abs_lb") if sidecar else row.get("lower")
        higher = row.get("abs_ub") if sidecar else row.get("higher")
        null = 0.0 if _is_missing(null) else cast(float, null)
        if not _is_missing(lower) and cast(float, lower) > null:
            is_favorable = preferred == "increase"
        elif not _is_missing(higher) and cast(float, higher) < null:
            is_favorable = preferred == "decrease"
        elif not _is_missing(effect) and effect != null:
            is_favorable = (cast(float, effect) > null) == (preferred == "increase")
        else:
            return "detected", "Difference detected"

    if not _is_missing(decision_margin) and decision_margin != 0.0:
        above = is_favorable == (preferred == "increase")
        return (
            "favorable" if is_favorable else "unfavorable",
            "Above threshold" if above else "Below threshold",
        )

    return (
        ("favorable", "Improvement detected")
        if is_favorable
        else ("unfavorable", "Decline detected")
    )


def _result_color_role(
    tone: _ResultTone,
) -> Literal["favorable", "unfavorable", "inconclusive", "neutral"]:
    """Map result semantics onto the plot theme's existing color roles."""
    if tone == "detected":
        return "neutral"
    if tone == "neutral":
        return "inconclusive"
    return tone


def _decision_available(row: Mapping[str, Any]) -> bool:
    """Distinguish a non-rejecting confidence procedure from unavailable inference.

    A row the adapter built carries ``decision_available`` from
    :func:`increment.estimation.results.row_decision_available`, the one rule
    every row type shares; the field-by-field reading below serves only frames
    assembled without that column."""
    available = row.get("decision_available")
    if not _is_missing(available):
        return bool(available)
    status = row.get("sequential_status")
    if not _is_missing(status):
        return status in DECIDABLE_SEQUENTIAL_STATUSES
    stat_sig = row.get("stat_sig")
    if not _is_missing(stat_sig) and bool(stat_sig):
        return True
    absolute = not _is_missing(row.get("null_abs"))
    region = row.get("confidence_set")
    value_scale = row.get("value_scale")
    if region is not None and not _is_missing(region):
        interval = (
            region.additive
            if absolute or (not _is_missing(value_scale) and value_scale == "absolute")
            else region.relative
        )
        return all(endpoint.status != "undefined" for endpoint in (interval.lower, interval.upper))
    if absolute:
        lower = not _is_missing(row.get("abs_lb"))
        higher = not _is_missing(row.get("abs_ub"))
        alternative = row.get("alternative")
        return (
            (lower and higher)
            or (lower and not _is_missing(alternative) and alternative == "greater")
            or (higher and not _is_missing(alternative) and alternative == "less")
        )
    relative = row.get("relative_confidence_set")
    if relative is not None and not _is_missing(relative):
        return relative.geometry not in ("empty", "unavailable")
    if not _is_missing(row.get("binomial_set")):
        return True
    lower = not _is_missing(row.get("lower"))
    higher = not _is_missing(row.get("higher"))
    open_side = row.get("open_side")
    return (
        (lower and higher)
        or (lower and not _is_missing(open_side) and open_side == "upper")
        or (higher and not _is_missing(open_side) and open_side == "lower")
    )


def _retained_coverage_alpha(estimate: Any) -> float | None:
    """Return the noncoverage budget for the representation supplying the displayed level."""
    sequential = getattr(estimate, "sequential_result", None)
    if sequential is not None:
        return float(sequential.bounds.alpha)
    confidence_set = getattr(estimate, "confidence_set", None)
    if confidence_set is not None:
        return confidence_set.alpha
    lift = getattr(estimate, "lift", None)
    if lift is not None:
        return lift.alpha
    binomial = getattr(estimate, "binomial_set", None)
    if binomial is not None:
        return binomial.alpha
    relative = getattr(estimate, "relative_confidence_set", None)
    if relative is not None:
        return relative.alpha
    interval = getattr(estimate, "estimate", None)
    if interval is not None:
        return interval.alpha
    value = getattr(estimate, "value", None)
    return None if value is None else value.alpha


def _format_confidence_set(
    value: Any,
    *,
    relative: Any,
    binomial: Any,
    unavailable: Any,
    scale: str,
    lift: Any,
) -> str:
    """Render typed sets only where the point-dependent interval cannot represent them."""

    def number(endpoint: float | None) -> str | None:
        if endpoint is None:
            return None
        return f"{endpoint:+.1%}" if scale == "relative" else f"{endpoint:+,.4g}"

    if not _is_missing(relative):
        geometry, intervals, reason = relative.geometry, relative.intervals, relative.reason
        if not _is_missing(lift) and geometry == "bounded":
            return ""
        if geometry in ("unavailable", "empty"):
            return f"{geometry}: {reason}" if reason else geometry
    elif not _is_missing(binomial):
        if not _is_missing(lift) and binomial.upper is not None:
            return ""
        geometry = binomial.geometry
        intervals = ((binomial.lower, binomial.upper),)
    elif not _is_missing(value):
        interval = value.relative if scale == "relative" else value.additive
        endpoints = (interval.lower, interval.upper)
        if any(endpoint.status == "undefined" for endpoint in endpoints):
            return "; ".join(
                f"{label}: undefined ({endpoint.reason})"
                if endpoint.status == "undefined"
                else f"{label}: {number(endpoint.value) or ('−∞' if label == 'lower' else '∞')}"
                for label, endpoint in zip(("lower", "upper"), endpoints, strict=True)
            )
        unbounded = any(endpoint.status == "unbounded" for endpoint in endpoints)
        if not _is_missing(lift) and not unbounded:
            return ""
        geometry = "unbounded" if unbounded else "bounded"
        intervals = ((interval.lower.value, interval.upper.value),)
    elif not _is_missing(unavailable):
        return f"unavailable: {unavailable}"
    else:
        return ""
    text = " ∪ ".join(interval_text(number(lower), number(upper)) for lower, upper in intervals)
    rendered = text if geometry == "bounded" else f"{geometry.replace('_', '-')}: {text}"
    if not _is_missing(relative):
        coverage = format_coverage(math.fsum((1.0, -relative.alpha)), relative.alpha)
        return f"{coverage} {rendered}"
    if not _is_missing(binomial):
        level, alpha = binomial.level, binomial.alpha
        if geometry in ("lower_bound", "upper_bound"):
            alpha = binomial.decision_alpha
            level = math.fsum((1.0, -alpha))
        return f"{format_coverage(level, alpha)} {rendered}"
    if not _is_missing(value):
        return f"{format_coverage(value.level, value.alpha)} {rendered}"
    return rendered


def _display_confidence_set(row: Mapping[str, Any]) -> str:
    """Describe a displayable guardrail ray while retaining other confidence geometries."""
    scale = str(row.get("value_scale", "relative"))
    retained = _format_confidence_set(
        row.get("confidence_set"),
        relative=row.get("relative_confidence_set"),
        binomial=row.get("binomial_set"),
        unavailable=row.get("relative_unavailable_reason"),
        scale=scale,
        lift=row.get("lift"),
    )
    interval = _readout_interval(row)
    if not retained or not interval.one_sided or interval.level is None:
        return retained

    def number(endpoint: float | None) -> str | None:
        if endpoint is None:
            return None
        return f"{endpoint:+.1%}" if scale == "relative" else f"{endpoint:+,.4g}"

    coverage = format_coverage(interval.level, interval.alpha)
    bounds = interval_text(number(interval.lower), number(interval.upper))
    return f"{coverage} one-sided: {bounds}"


# Role-based group disclosure - concise section labels keyed by declared-plan
# role. The values are the text readers see as each section header.
_ROLE_GROUP_LABELS: dict[str | None, str] = {
    None: "Design-level",
    "primary": "Primary",
    "secondary": "Secondaries",
    "guardrail": "Guardrails",
    "unassigned": "Unassigned",
    "exploratory": "Exploratory",
}


def _group_disclosure_column(frame: Any) -> list[str] | None:
    """Return concise role labels for coeftable's ``groups=`` column.

    ``None`` is returned when the frame has no ``role`` column or every role
    is missing, preserving ungrouped rendering for tables without a plan.
    Mixed planned/unplanned rows use the ``Design-level`` section.
    """
    raw_roles = _column_values(frame, "role")
    if raw_roles is None:
        return None
    roles: list[str | None] = [None if _is_missing(role) else role for role in raw_roles]
    if not any(role is not None for role in roles):
        return None
    return [_ROLE_GROUP_LABELS.get(role, str(role)) for role in roles]


def _readout_labels(
    frame: Any,
    nest_column: str,
    split_column: str,
    split_columns: str | None,
) -> tuple[list[Any], list[Any], dict[tuple[object, ...], str]]:
    """Resolve visible row labels and the equivalent trend identity mapping."""
    metrics = frame["metric"].to_list()
    estimands = (
        frame["estimand"].to_list() if "estimand" in frame.columns else ["itt"] * len(metrics)
    )
    scales = (
        frame["value_scale"].to_list()
        if "value_scale" in frame.columns
        else ["relative"] * len(metrics)
    )
    labels = [
        f"{metric} ({estimand})" if isinstance(estimand, str) and estimand != "itt" else metric
        for metric, estimand in zip(metrics, estimands, strict=True)
    ]
    if "ds" in frame.columns:
        dates = frame["ds"].to_list()
        labels = [
            f"{label} ({day})" if not _is_missing(day) else label
            for label, day in zip(labels, dates, strict=True)
        ]
    nests = frame[nest_column].to_list()
    splits = frame[split_column].to_list() if split_columns else [None] * len(labels)
    keys = list(zip(labels, nests, splits, strict=True))
    collided = {key for key, count in Counter(keys).items() if count > 1}

    if "value_scale" in frame.columns:
        for key in collided:
            indexes = [index for index, candidate in enumerate(keys) if candidate == key]
            distinct_scales = {
                scale for scale in (scales[index] for index in indexes) if not _is_missing(scale)
            }
            if len(distinct_scales) > 1:
                for index in indexes:
                    labels[index] = f"{labels[index]} ({scales[index]})"

    # Assigned and triggered estimates usually collide on every visible axis.
    # Preserve their identity in the row label; ambiguous collisions are refused.
    keys = list(zip(labels, nests, splits, strict=True))
    collided = {key for key, count in Counter(keys).items() if count > 1}
    populations = (
        frame["analysis_population"].to_list()
        if "analysis_population" in frame.columns
        else [None] * len(labels)
    )
    # Rows that differ only by segment are separated by nesting on it.
    segments = _column_values(frame, "segment") if nest_column != "segment" else None
    if collided:
        for key in collided:
            indexes = [index for index, candidate in enumerate(keys) if candidate == key]
            values = [populations[index] for index in indexes]
            distinct = {value for value in values if not _is_missing(value)}
            if len(distinct) != len(values) or len(distinct) < 2:
                by_segment = segments is not None and (
                    len(_distinct_segments([segments[index] for index in indexes])) > 1
                )
                _raise(
                    "tables.readout_table_ambiguous",
                    key=key,
                    route=_SEGMENT_ROUTE if by_segment else _POPULATION_ROUTE,
                )
            for index in indexes:
                labels[index] = f"{labels[index]} ({populations[index]})"

    final_keys = list(zip(labels, nests, splits, strict=True))
    if len(set(final_keys)) != len(final_keys):
        _raise("tables.readout_table_duplicate")

    statuses = _column_values(frame, "multiplicity_status")
    if statuses is not None:
        markers = _multiplicity_markers(statuses)
        if markers:
            labels = [
                f"{label}{markers.get(status, '')}"
                for label, status in zip(labels, statuses, strict=True)
            ]
            decorated = list(zip(labels, nests, splits, strict=True))
            marker_collisions = {key for key, count in Counter(decorated).items() if count > 1}
            for key in marker_collisions:
                indexes = [index for index, candidate in enumerate(decorated) if candidate == key]
                for index in indexes:
                    suffix = _MULTIPLICITY_STATUS_LABELS.get(
                        statuses[index], "Unknown multiplicity status"
                    )
                    labels[index] = f"{labels[index]} ({suffix})"
            decorated = list(zip(labels, nests, splits, strict=True))
            marker_collisions = {key for key, count in Counter(decorated).items() if count > 1}
            for key in marker_collisions:
                indexes = [index for index, candidate in enumerate(decorated) if candidate == key]
                for index in indexes:
                    labels[index] = f"{labels[index]} [row {index + 1}]"
            final_keys = list(zip(labels, nests, splits, strict=True))
            if len(set(final_keys)) != len(final_keys):
                _raise("tables.readout_table_duplicate")

    identity_labels: dict[tuple[object, ...], str] = {
        (
            metric,
            estimand,
            "relative" if _is_missing(scale) else scale,
            nest,
            split,
            "assigned" if _is_missing(population) else population,
        ): label
        for metric, estimand, scale, nest, split, population, label in zip(
            metrics,
            estimands,
            scales,
            nests,
            splits,
            populations,
            labels,
            strict=True,
        )
    }
    return labels, scales, identity_labels


def _prepare_readout_frame(
    frame: Any, labels: list[Any], scales: list[Any]
) -> tuple[Any, frozenset[int], bool]:
    """Apply plot labels and route intervals/values to renderable columns."""
    import narwhals as nw

    outcomes = [_result_presentation(row) for row in frame.iter_rows(named=True)]
    frame = frame.with_columns(
        *(
            nw.new_series(
                name,
                [outcome[index] for outcome in outcomes],
                dtype=nw.String,
                backend=nw.get_native_namespace(frame),
            )
            for index, name in enumerate(("__result_tone", "__result_label"))
        )
    )
    intervals = [_readout_interval(row) for row in frame.iter_rows(named=True)]
    additive = [_readout_interval(row, absolute=True) for row in frame.iter_rows(named=True)]
    backend = nw.get_native_namespace(frame)
    frame = frame.with_columns(
        *(
            nw.new_series(
                name,
                [getattr(interval, attribute) for interval in values],
                dtype=dtype,
                backend=backend,
            )
            for name, attribute, values, dtype in (
                ("__interval_lower", "lower", intervals, nw.Float64),
                ("__interval_higher", "upper", intervals, nw.Float64),
                ("__interval_level", "level", intervals, nw.Float64),
                ("__interval_alpha", "alpha", intervals, nw.Float64),
                ("__interval_one_sided", "one_sided", intervals, nw.Boolean),
                ("__abs_interval_lower", "lower", additive, nw.Float64),
                ("__abs_interval_higher", "upper", additive, nw.Float64),
                ("__abs_interval_level", "level", additive, nw.Float64),
                ("__abs_interval_alpha", "alpha", additive, nw.Float64),
                ("__abs_interval_one_sided", "one_sided", additive, nw.Boolean),
            )
        )
    )
    frame = frame.with_columns(
        nw.new_series("metric", labels, backend=nw.get_native_namespace(frame))
    )
    unplottable_intervals = frozenset(
        index
        for index, (region, relative, sequential_status, decision_scale, scale) in enumerate(
            zip(
                frame["confidence_set"].to_list()
                if "confidence_set" in frame.columns
                else [None] * len(frame),
                frame["relative_confidence_set"].to_list()
                if "relative_confidence_set" in frame.columns
                else [None] * len(frame),
                frame["sequential_status"].to_list()
                if "sequential_status" in frame.columns
                else [None] * len(frame),
                frame["decision_scale"].to_list()
                if "decision_scale" in frame.columns
                else [None] * len(frame),
                scales,
                strict=True,
            )
        )
        if (
            relative is not None
            and not _is_missing(relative)
            and relative.geometry == "disconnected"
        )
        or (
            (_is_missing(decision_scale) or decision_scale != "absolute")
            and not _is_missing(sequential_status)
            and sequential_status == "disconnected"
        )
        or (
            region is not None
            and not _is_missing(region)
            and (
                (region.additive if scale == "absolute" else region.relative).lower.status
                == "undefined"
                or (region.additive if scale == "absolute" else region.relative).upper.status
                == "undefined"
            )
        )
    )
    if unplottable_intervals:
        # CoefTable cannot draw undefined or disconnected intervals.
        # The typed set column retains their endpoints, geometry, and reasons.
        frame = frame.with_columns(
            *(
                nw.new_series(
                    column,
                    [
                        None if index in unplottable_intervals else value
                        for index, value in enumerate(frame[column].to_list())
                    ],
                    backend=nw.get_native_namespace(frame),
                )
                for column in ("__interval_lower", "__interval_higher")
            )
        )

    has_absolute_rows = any(scale == "absolute" for scale in scales)
    if has_absolute_rows:
        nan = float("nan")
        is_absolute = [scale == "absolute" for scale in scales]
        backend = nw.get_native_namespace(frame)
        routed = []
        for column in ("lift", "__interval_lower", "__interval_higher"):
            values = frame[column].to_list()
            routed.append(
                nw.new_series(
                    column,
                    [
                        nan if absolute else value
                        for value, absolute in zip(values, is_absolute, strict=True)
                    ],
                    backend=backend,
                )
            )
            routed.append(
                nw.new_series(
                    f"{column}_absolute",
                    [
                        value if absolute else nan
                        for value, absolute in zip(values, is_absolute, strict=True)
                    ],
                    backend=backend,
                )
            )
        frame = frame.with_columns(*routed)
    return frame, unplottable_intervals, has_absolute_rows


def _prepare_readout_metadata(
    frame: Any,
    scales: list[Any],
    *,
    advisory: bool,
    show_interval_level: bool,
    result_markers: Sequence[str],
) -> tuple[Any, dict[str, list[str]], str, list[str] | None]:
    """Add display-only metadata columns and return their render selectors."""
    import narwhals as nw

    display_columns = _rendered_metadata_columns(
        frame,
        advisory=advisory,
        show_interval_level=show_interval_level,
        result_markers=result_markers,
    )
    if display_columns:
        display_backend = nw.get_native_namespace(frame)
        frame = frame.with_columns(
            nw.new_series("__result_markers", list(result_markers), backend=display_backend),
            *(
                nw.new_series(f"__display_{index}", values, backend=display_backend)
                for index, values in enumerate(display_columns.values())
            ),
        )

    shifted_null_lift = "__shifted_null_lift"
    null_lifts = (
        frame["null_lift"].to_list() if "null_lift" in frame.columns else [None] * len(frame)
    )
    shifted_null_values: list[float | None] = []
    for value, row_scale in zip(null_lifts, scales, strict=True):
        if value is None or _is_missing(value) or row_scale == "absolute":
            shifted_null_values.append(None)
            continue
        null = float(value)
        shifted_null_values.append(null if math.isfinite(null) and null != 0.0 else None)
    frame = frame.with_columns(
        nw.new_series(
            shifted_null_lift,
            shifted_null_values,
            backend=nw.get_native_namespace(frame),
        )
    )

    group_column = _group_disclosure_column(frame)
    if group_column is not None:
        frame = frame.with_columns(
            nw.new_series(
                "__group_disclosure", group_column, backend=nw.get_native_namespace(frame)
            )
        )
    return frame, display_columns, shifted_null_lift, group_column


class _EnvelopeReadoutRows(list):
    def __init__(self, rows, metadata, cells):
        super().__init__(rows)
        self.metadata = metadata
        self.cells = tuple(cells)


def _posterior_query_disclosure(rows: Sequence[Mapping[str, object]]) -> str:
    items = []
    for row in rows:
        encoded = row.get("posterior_queries")
        if not isinstance(encoded, str):
            continue
        queries = tuple(
            _PosteriorQueryProjection.model_validate(query) for query in json.loads(encoded)
        )
        if not row.get("posterior_queries_recorded") and not any(query.code for query in queries):
            continue
        label = row.get("posterior_queries_label") or _evidence_label(row)
        details = _metadata_context(
            [query.model_dump(mode="json") for query in queries], encoded=False
        )
        items.append(f"<li><b>{escape_html(str(label))}</b>{details}</li>")
    if not items:
        return ""
    return "<details><summary>Posterior queries</summary><ul>" + "".join(items) + "</ul></details>"


def _readout_input_frame(data: Any, nw: Any, pd: Any) -> tuple[Any, list[dict[str, Any]]]:
    """Keep source-qualified evidence separate from the plot's display labels."""
    metadata = getattr(data, "metadata", None)
    interpretation = None
    if isinstance(data, _EnvelopeReadoutRows):
        if metadata is not None:
            interpretation = interpret_readout(data, metadata)
        row_data = estimates_to_readout(list(data))
        labels = (
            _readout_cell_labels(data.cells, interpretation or interpret_readout(data, metadata))
            if any(cell.posterior_queries for cell in data.cells)
            else ("",) * len(data)
        )
        for projected, estimate, cell, label in zip(
            row_data, data, data.cells, labels, strict=True
        ):
            if cell.posterior_queries:
                for name in tuple(projected):
                    if name.startswith("posterior_query_"):
                        projected.pop(name)
                projected.update(_posterior_query_columns(cell.posterior_queries))
                projected["posterior_queries_recorded"] = True
                projected["posterior_queries_label"] = label
            if interpretation is not None:
                projected["view_partial"] = interpretation.partial
                projected.update(
                    readout_evidence_columns(
                        interpretation, estimate, source_snapshot_id=estimate.source_snapshot_id
                    )
                )
        data = row_data
    elif hasattr(data, "metadata") and callable(getattr(data, "to_frame", None)):
        if metadata is not None:
            interpretation = interpret_readout(data, metadata)
        data = estimates_to_readout(data)
    if isinstance(data, list):
        native = pd.DataFrame(data)
        for name in native.columns:
            if name.startswith("posterior_query_") and name.endswith("_value"):
                native[name] = pd.array(native[name], dtype="Float64")
        frame = nw.from_native(native, eager_only=True)
    else:
        frame = nw.from_native(data, eager_only=True)
    evidence_rows = [
        {key: None if _is_missing(value) else value for key, value in row.items()}
        for row in frame.iter_rows(named=True)
    ]
    for row in evidence_rows:
        qualification = _binomial_qualification_disclosure(row.get("binomial_set"))
        recorded = row.get("numerical_qualification")
        if qualification and (_is_missing(recorded) or recorded == ""):
            row["numerical_qualification"] = qualification
    if interpretation is not None:
        visible_groups = {
            (
                row.get("source_snapshot_id"),
                row.get("analysis_population"),
                row.get("control_group"),
                row.get("treatment_group"),
            )
            for row in evidence_rows
        }
        for group in interpretation.groups:
            identity = (
                group.source_snapshot_id,
                group.population,
                group.control_group,
                group.treatment_group,
            )
            if identity not in visible_groups and group.source_cells:
                evidence_rows.append(
                    readout_evidence_columns(
                        interpretation,
                        group.source_cells[0].key,
                        source_snapshot_id=group.source_snapshot_id,
                    )
                )
        for row in evidence_rows:
            row["independently_captured"] = interpretation.independently_captured
    if not len(frame):
        for name in ("metric", "method", "lift", "lower", "higher", "stat_sig", "group_id"):
            if name not in frame.columns:
                frame = frame.with_columns(
                    nw.new_series(name, [], dtype=nw.String, backend=nw.get_native_namespace(frame))
                )
    return frame, evidence_rows


def _readout_envelope_rows(data: Any) -> Any:
    from importlib import import_module

    envelope_module = import_module("increment.result_envelope")
    RunResult = import_module("increment._run").RunResult
    if isinstance(data, RunResult):
        return _EnvelopeReadoutRows(
            envelope_module.result_rows(data.cells, data.live_rows), data.metadata, data.cells
        )
    if isinstance(data, envelope_module.AnalysisEnvelope):
        return _EnvelopeReadoutRows(
            envelope_module.result_rows(data.cells), data.metadata, data.cells
        )
    persisted_cells = getattr(data, "_persisted_cells", None)
    if persisted_cells is not None:
        return _EnvelopeReadoutRows(data, data.metadata, persisted_cells)
    return data


def _color_result_columns(table: Any, frame: Any) -> None:
    """Keep forest and trend colors aligned with each row's displayed result."""
    import coeftable as ct

    result_tones = frame["__result_tone"].to_list()

    def colored(column: Any) -> Any:
        base = type(column)

        class ResultColoredColumn(base):
            def cell(self, ctx: Any) -> str:
                tone = result_tones[ctx.index]

                def color_rule(*_: Any) -> str:
                    return _result_color_role(tone)

                return super().cell(replace(ctx, color_rule=color_rule))

        return ResultColoredColumn(
            **{field.name: getattr(column, field.name) for field in fields(column)}
        )

    table.columns = tuple(
        colored(column) if isinstance(column, (ct.Forest, ct.Sparkline)) else column
        for column in table.columns
    )


@cache
def _readout_coef_table_type(base_type: type[Any]) -> type[Any]:
    class ReadoutCoefTable(base_type):
        def __init__(self, data: Any, *, source_notes: Sequence[str] = (), **settings: Any):
            self._source_notes = tuple(source_notes)
            super().__init__(data, **settings)

        def _with(self, **changes: Any) -> Any:
            base = super()._with(**changes)
            return ReadoutCoefTable(
                base.data,
                rows=base.rows,
                nest=base.nest,
                groups=base.groups,
                split_columns=base.split_columns,
                columns=base.columns,
                direction=base.direction,
                color_rule=base.color_rule,
                theme=base.theme,
                title=base.title,
                subtitle=base.subtitle,
                sort_rows=base.sort_rows,
                collapsible_groups=base.collapsible_groups,
                source_notes=self._source_notes,
            )

        def gt(self) -> Any:
            from great_tables import html as gt_html
            from great_tables import loc, style

            rendered = super().gt()
            for source_note in self._source_notes:
                literal_note = source_note.replace("{", "&#123;").replace("}", "&#125;")
                rendered = rendered.tab_source_note(gt_html(literal_note))
            if self._source_notes:
                rendered = rendered.tab_options(
                    source_notes_background_color="transparent"
                ).tab_style(style.text(color=self.theme.text), locations=loc.source_notes())
            return rendered

    return ReadoutCoefTable


def _defined_interval_forest(ct: ModuleType, unplottable: frozenset[int]) -> type:
    """``ct.Forest``, drawing an empty cell for each row index in ``unplottable``."""
    if not unplottable:
        return ct.Forest

    class DefinedIntervalForest(ct.Forest):
        def cell(self, ctx: Any) -> str:
            return "" if ctx.index in unplottable else super().cell(ctx)

    return DefinedIntervalForest


# Keep trend labels aligned with ``_resolve_trend_frame``. Row dicts may hold any cell type
# pandas accepts; ``V`` keeps caller-typed rows assignable to the invariant ``list``.
def readout_table[V](
    data: IntoDataFrame
    | list[dict[str, V]]
    | EstimateList[LiftEstimate]
    | EstimateList[BreakoutEstimate]
    | EstimateList[DailyLiftEstimate]
    | EstimateList[DailyMetricValue]
    | ContrastResults
    | AnalysisEnvelope
    | RunResult,
    *,
    title: str = "Experiment Readout",
    subtitle: str = "",
    theme: Theme | None = None,
    nest_by: Literal["arm", "method", "segment"] | None = None,
    advisory: bool = False,
    show_interval_level: bool = True,
    trend: IntoDataFrame | Sequence[DailyLiftEstimate | LiftEstimate] | None = None,
    trend_label: str = "Trend",
    trend_max_ylim: float | None = None,
) -> CoefTable:
    """Build a ``coeftable`` HTML readout table from lift-estimate rows.

    ``data`` needs ``metric``, ``method``, ``lift``, ``lower``,
    ``higher``, ``stat_sig``, ``group_id`` (plus ``segment`` for
    ``nest_by="segment"``), as a narwhals-wrappable frame or
    ``estimates_to_readout`` row dicts. Optional columns change the
    render: ``estimand`` labels a non-"itt" row so colliding
    estimand/metric pairs stay distinct; ``value_scale="absolute"`` rows
    render under "Lift (absolute)" instead of "Lift %" with a blank
    forest cell; ``preferred_direction`` colors a row by the metric's
    declared favorability. ``estimates_to_readout`` emits explicitly
    posterior-qualified values which are rendered only when
    ``advisory=True``; a shifted ``null_lift`` also draws a dashed forest
    reference line. Row notes and reliability/numerical caveats are shown
    as attributed source notes, with matching markers in ``Result``; their
    exact source content remains available in the existing evidence details.
    A ``run()`` result or saved result envelope renders its cells with the run's
    scope and integrity qualifications; a live confidence-set row renders as
    ``render`` shows it.

    A ``role`` column with at least one non-``None`` value sections the
    table by concise role labels (coeftable's ``groups=`` +
    ``collapsible_groups=True``); see ``_group_disclosure_column``.
    A ``role`` column that is absent, or ``None`` on every
    row (no plan ever declared, for any row), renders ungrouped.

    ``nest_by`` picks which dimension stacks under each metric row vs.
    splits into side-by-side columns: ``"arm"`` stacks
    arms/splits by method, ``"method"`` stacks methods/splits by arm,
    ``"segment"`` stacks segments/splits by arm (``data`` must already
    be filtered to one method, or this raises). ``None`` (default) picks
    ``"segment"`` when rows of one method carry more than one segment and
    ``"arm"`` otherwise. Segment labels show as written, so the missing-value
    segment reads ``__null__`` and an empty-string segment reads ``""``; a
    segment written as two quote characters reads ``\\""``.
    ``advisory`` explicitly
    renders stored-posterior values with posterior-qualified labels;
    ``show_interval_level`` governs interval-level disclosure - an ``Interval`` column when
    levels differ across rows, or a note appended to ``subtitle`` when
    every row shares one non-95% level (a Bonferroni-corrected breakout
    reads "all intervals 98.33%" once instead of per row).

    ``trend`` adds a per-day sparkline: a native frame, or a raw
    estimate sequence, converted via ``to_frame`` and renamed to the
    main table's ``segment`` column. A metric absent from ``trend``
    renders a blank cell rather than raising; ``None`` (default) omits
    it.

    Raises ``ValueError`` if ``nest_by="segment"`` and ``data`` has more
    than one method; if visible row keys collide without distinct
    ``analysis_population`` values (the refusal's ``route`` names
    ``nest_by="segment"`` when the colliding rows differ by segment);
    if ``trend`` is missing a required key column or
    repeats a resolved readout identity at the same ``ds`` after scale/population
    label disambiguation; or if ``trend`` mixes incompatible ``ds_basis`` values.

    The sparkline's y-domain fit is hardcoded to ``"robust"`` (IQR-based)
    so a noisy early window in a cumulative/as-of series can't dominate
    a plain min/max fit and flatten the later trend."""
    require_tables("readout_table")
    import coeftable as ct
    import narwhals as nw
    import pandas as pd
    from coeftable.theme import DEFAULT

    data = _readout_envelope_rows(data)

    frame, evidence_rows = _readout_input_frame(data, nw, pd)
    multiplicity_markers = _multiplicity_markers(
        [row.get("multiplicity_status") for row in evidence_rows]
    )
    caveat_rows = frame.iter_rows(named=True)
    result_markers, caveat_source_notes = _number_readout_caveats(
        caveat_rows, tuple(multiplicity_markers.values())
    )
    nest_by = _default_nest_by(frame) if nest_by is None else nest_by
    if nest_by == "segment" and not len(frame) and "segment" not in frame.columns:
        frame = frame.with_columns(
            nw.new_series("segment", [], dtype=nw.String, backend=nw.get_native_namespace(frame))
        )
    if nest_by == "segment" and frame["method"].n_unique() > 1:
        _raise("tables.readout_table_nest")

    if nest_by == "arm":
        nest_column, split_column = "group_id", "method"
    elif nest_by == "method":
        nest_column, split_column = "method", "group_id"
    else:
        nest_column, split_column = "segment", "group_id"
        frame = _literal_segments(frame)
    split_columns = split_column if frame[split_column].n_unique() > 1 else None

    labels, scales, identity_labels = _readout_labels(
        frame, nest_column, split_column, split_columns
    )
    frame, unplottable_intervals, has_absolute_rows = _prepare_readout_frame(frame, labels, scales)

    frame, display_columns, shifted_null_lift, group_column = _prepare_readout_metadata(
        frame,
        scales,
        advisory=advisory,
        show_interval_level=show_interval_level,
        result_markers=result_markers,
    )

    additive_values = _column_values(frame, "abs_diff") or []
    has_additive = any(not _is_missing(value) for value in additive_values)
    if has_additive and ("abs_lb" not in frame.columns or "abs_ub" not in frame.columns):
        frame = frame.with_columns(
            *(
                nw.new_series(
                    column,
                    [None] * len(frame),
                    dtype=nw.Float64,
                    backend=nw.get_native_namespace(frame),
                )
                for column in ("abs_lb", "abs_ub")
                if column not in frame.columns
            )
        )

    coeftable_kwargs: dict[str, Any] = {
        "theme": theme if theme is not None else replace(DEFAULT, neutral="#386ba8")
    }
    if group_column is not None:
        coeftable_kwargs["groups"] = "__group_disclosure"
        coeftable_kwargs["collapsible_groups"] = True

    table = _readout_coef_table_type(ct.CoefTable)(
        frame.to_native(),
        rows="metric",
        nest=nest_column,
        split_columns=split_columns,
        source_notes=caveat_source_notes,
        **coeftable_kwargs,
    ).estimate(
        "Lift %",
        "lift",
        ci=("__interval_lower", "__interval_higher"),
        fmt=ct.Percent(scale=100.0, decimals=1),
    )
    if has_absolute_rows:
        table = table.estimate(
            "Lift (absolute)",
            "lift_absolute",
            ci=("__interval_lower_absolute", "__interval_higher_absolute"),
            fmt=ct.Number(decimals=2, signed=True),
        )
    forest_type = _defined_interval_forest(ct, unplottable_intervals)
    table.columns = (
        *table.columns,
        forest_type(
            "Lift Plot",
            of="Lift %",
            ref=0.0,
            symmetric=True,
            annotations=(
                ct.Rule(
                    at=shifted_null_lift,
                    axis="x",
                    color="#E17C05",
                    width=2.0,
                    dash="dashed",
                ),
            ),
        ),
    )
    for index, label in enumerate(display_columns):
        table = table.passthrough(label, f"__display_{index}")

    if has_additive:
        additive_lower = frame["__abs_interval_lower"].to_list()
        additive_upper = frame["__abs_interval_higher"].to_list()
        additive_level, additive_alpha, additive_one_sided = (
            frame["__abs_interval_level"].to_list(),
            frame["__abs_interval_alpha"].to_list(),
            frame["__abs_interval_one_sided"].to_list(),
        )
        additive_available = _column_values(frame, "abs_interval_available") or [False] * len(frame)

        class AdditiveEffect(ct.Estimate):
            def cell(self, ctx: Any) -> str:
                if _is_missing(additive_values[ctx.index]):
                    return ""
                rendered = super().cell(ctx)
                if additive_one_sided[ctx.index]:
                    coverage = format_coverage(additive_level[ctx.index], additive_alpha[ctx.index])
                    rendered += (
                        f'<br><span style="font-size:{ctx.theme.ci_size};'
                        f'color:{ctx.theme.muted}">{coverage} one-sided</span>'
                    )
                if _is_missing(additive_lower[ctx.index]) and _is_missing(
                    additive_upper[ctx.index]
                ):
                    available = additive_available[ctx.index]
                    detail = (
                        format_interval(None, None)
                        if not _is_missing(available) and bool(available)
                        else "Bounds unavailable"
                    )
                    return (
                        f'{rendered}<br><span style="font-size:{ctx.theme.ci_size};'
                        f'color:{ctx.theme.muted}">{detail}</span>'
                    )
                return rendered

        table.columns = (
            *table.columns,
            AdditiveEffect(
                "Additive effect",
                "abs_diff",
                ci=("__abs_interval_lower", "__abs_interval_higher"),
                fmt=lambda value: format_effect(value, relative=False, digits=3),
            ),
        )

    if trend is not None:
        trend_frame = _resolve_trend_frame(
            trend,
            nest_by=nest_by,
            nest_column=nest_column,
            split_column=split_column,
            split_columns=split_columns,
            identity_labels=identity_labels,
        )
        table = table.sparkline(
            trend_label,
            value="lift",
            ci=("lb", "ub"),
            x="ds",
            data=trend_frame.to_native(),
            ref=0.0,
            autoscale="robust",
            max_ylim=trend_max_ylim,
            axis_fmt=ct.DateAxis(),
        )
    _color_result_columns(table, frame)

    level_note = _interval_level_note(
        frame,
        show_interval_level=show_interval_level,
        has_confidence_sets="Confidence set" in display_columns,
    )

    from great_tables import html as gt_html

    evidence = readout_header(
        evidence_rows,
        subtitle=subtitle,
        level_note=level_note,
        empty=not len(frame),
        markers=multiplicity_markers,
    )
    evidence += _posterior_query_disclosure(evidence_rows)
    disclosure = cast(Any, gt_html(evidence))
    return table.header(title or disclosure, disclosure if title else "")


def trend_table[V](
    data: IntoDataFrame | list[dict[str, V]],
    *,
    title: str = "Metric Report",
    subtitle: str = "",
    trend_label: str = "Trend",
) -> CoefTable:
    """Render calendar metric trends (``MetricTrend.to_frame()`` output).

    The headline row per metric (nested by segment when a dimension
    column is present) shows the latest complete period's value and CI;
    the full period series - incomplete tail included - renders as a
    sparkline beside it. A frame with no complete period falls back to
    the latest period available.
    """
    require_tables("trend_table")
    import coeftable as ct
    import narwhals as nw
    import pandas as pd

    frame = (
        nw.from_native(pd.DataFrame(data), eager_only=True)
        if isinstance(data, list)
        else nw.from_native(data, eager_only=True)
    )
    required = {"metric", "period", "period_complete", "value"}
    missing = required - set(frame.columns)
    if missing:
        _raise("tables.trend_table_missing", missing=sorted(missing))
    fixed = {
        "metric",
        "grain",
        "window",
        "period",
        "period_complete",
        "n",
        "value",
        "ci_lb",
        "ci_ub",
    }
    dims = [c for c in frame.columns if c not in fixed]
    if len(dims) > 1:
        _raise("tables.trend_table_supports", dims=dims)

    # Nest axis: the dim when present, else a constant "overall" scope -
    # CoefTable is 2-axis (rows x nest) and always nests on something.
    if dims:
        nest_column = dims[0]
    else:
        nest_column = "scope"
        frame = frame.with_columns(nw.lit("overall").alias("scope"))

    # Prefer the latest complete period per (metric, nest), falling back to
    # the latest period overall; ascending sort + keep-last works since True sorts after False.
    headline = frame.sort(["period_complete", "period"]).unique(
        subset=["metric", nest_column], keep="last"
    )

    has_ci = "ci_lb" in frame.columns and not headline["ci_lb"].is_null().all()
    table = ct.CoefTable(
        headline.to_native(),
        rows="metric",
        nest=nest_column,
        split_columns=None,
    ).estimate(
        "Value",
        "value",
        ci=("ci_lb", "ci_ub") if has_ci else None,
    )
    table = table.sparkline(
        trend_label,
        value="value",
        ci=("ci_lb", "ci_ub") if has_ci else None,
        x="period",
        data=frame.to_native(),
        ref=0.0,  # Explicit: unlike a lift %, a raw metric value has no natural
        # zero reference, so this doesn't rely on coeftable's default.
        autoscale="robust",
        axis_fmt=ct.DateAxis(),
    )
    return table.header(title, subtitle)


_REASON_TEXT: dict[str, str] = {
    "synthesis.assignment_integrity_missing": "This experiment's run has no assignment check.",
    "synthesis.assignment_not_checked": (
        "Without an assignment check, an imbalance between arms would go unnoticed. For an "
        "experiment from a summary table, register its planned counts or pass "
        "planned_split= when reading the archive; for a saved run, declare the design's "
        "allocation and run it again."
    ),
    "synthesis.monitored": (
        "An experiment stopped after a good result reads higher than its true effect, so "
        "the combined estimate may lean high."
    ),
    "synthesis.unfinished_units": (
        "Some assigned units were not measured, because their measurement window had not "
        "ended when the experiment stopped or their data is missing; the estimate uses the "
        "measured units."
    ),
    "synthesis.incomplete_assigned_outcomes": (
        "An experiment is missing outcomes for some assigned units, "
        "so the experiments are not combined."
    ),
    "synthesis.incomplete_roster": "Not combined until every experiment in the set has a result.",
    "synthesis.too_few": "Too few experiments with results to combine.",
    "synthesis.transformation_range": "Too large to show as a percent change.",
    "synthesis.not_applicable": (
        "Not estimated: the common-effect model assumes the true effects do not differ."
    ),
    "synthesis.numeric_range": "Outside the range that can be computed.",
    "synthesis.metric_definitions_differ": (
        "Experiments saved different metric definitions; check that they measured the same outcome."
    ),
    "synthesis.covariate_fill_share_unmeasured": (
        "Some experiments fill missing covariate values; the combined intervals were checked "
        "with only part of each experiment's units filled, and how many units each one filled "
        "is not recorded."
    ),
    "synthesis.assumptions_defaulted": (
        "The set does not state these assumptions. Both the combined-effect and "
        "new-setting intervals rely on roughly Normal setting effects; the combined-effect "
        "interval can cover well under 95% at small or moderate numbers of experiments "
        "when a few settings account for most of the effect. In descriptive checks, "
        "sparse-positive effects gave 73.4% at 10 experiments and 79.3% at 30; "
        "symmetric sparse effects gave 90.3% for the new-setting interval at 1,000. "
        "These are not general guarantees. To state your own, pass setting_effects= and "
        "new_setting_independent_draw= to combine."
    ),
    "synthesis.study_count_beyond_measured": (
        "The evidence stops at 1,000 experiments, so coverage at this size is not measured. "
        "The new-setting interval also relies on roughly Normal setting effects, and a "
        "bias shared by experiments does not shrink as more experiments are added."
    ),
    "synthesis.percent_skew": (
        "Skewed outcomes leave a small bias in percent changes after their correction, "
        "here a noticeable share of the range for the average; read that range as "
        'approximate, or compare it with the same experiments on scale="difference".'
    ),
    RUN_NOT_ADDED: "No run has been added for this experiment yet.",
    SUMMARY_MISSING: "This experiment has no run and no row in the summary table.",
    SUMMARY_NOT_ADJUSTED: (
        "This experiment declares CUPED, which a summary table row cannot adjust for; "
        "add its run to combine it."
    ),
    "results.component.unavailable": "This experiment's run has no estimate on this scale.",
    "estimation.tails.unresolvable": "This experiment's interval is too wide to compute.",
}
_QUALIFICATION_TEXT: dict[_ComponentQualification, str] = {
    "setting_effect_distribution_unspecified": (
        'No interval: setting_effects="unspecified" withholds it. Pass '
        'setting_effects="approximately_normal" if true effects vary between settings '
        "roughly like a Normal distribution."
    ),
    "new_setting_not_an_independent_draw": (
        "No interval: new_setting_independent_draw=False withholds it. Pass True only if a "
        "new setting is like a random draw from these."
    ),
    "member_checks_not_met": (
        "No interval: the experiments named in the notes below do not meet the checks "
        "an interval needs."
    ),
    "estimated_se_not_qualified": (
        "No interval: a common effect has no checked interval, so only the estimate is "
        'shown. Combine with model="exchangeable" for an interval.'
    ),
    "percent_skew_too_large": (
        "No interval: skewed outcomes leave too large a bias in these percent changes after "
        "their correction for an interval to be trusted, so only the estimate is shown. "
        'Combine with scale="difference" for an interval.'
    ),
}
# Each experiment check an interval needs, completing "Experiments ...: <names>.".
_MEMBER_CHECK_TEXT: dict[str, str] = {
    "assignment_check_failed": "whose assignment check failed",
    "unsupported_assignment": "whose assignment design has no assignment check",
    "not_applicable": "whose assignment check does not apply to the analyzed population",
    "observed_arm_counts_missing": "whose run has no unit count for each arm",
    "observed_arm_below_200": "with fewer than 200 units observed in an arm",
    "finite_variance_not_declared": "not declared with finite_variance=True",
    "positive_ratio_scale_not_declared": "not declared with positive_ratio_scale=True",
    "covariate_imbalance": "adjusted with CUPED whose covariate differs between arms",
    "allocation_not_qualified": "adjusted with CUPED without equal planned arms",
    "covariate_missing_not_qualified": (
        "adjusted with CUPED whose rule for a missing covariate has no checked interval"
    ),
}
# Each list of ``SynthesisResult.summary_rows``, completing "<text>: <names>.".
_SUMMARY_ROW_TEXT = (
    ("used", "From the summary table"),
    (
        "without_assigned_counts",
        "Assigned counts not supplied; every assigned unit is assumed analyzed",
    ),
    ("ignored_for_runs", "Summary table rows ignored because the experiment has a run"),
)
_NO_RESULT = "No result is recorded for this experiment."
_LEAVE_ONE_OUT_TOO_FEW = "Not shown: leaving this experiment out leaves only one."
_RUN_REASON = (
    "This experiment's run gave no estimate for this comparison; its own readout states why."
)
_CORRECTED_PERCENT = (
    "The combined rows use each unadjusted lift less its small-sample bias, which leans "
    "toward the group whose average is noisier; each experiment's row shows its own estimate."
)
_SPREAD_TEXT = {
    "tau_difference": (
        "τ is the estimated spread of the true effects between settings, in the metric's unit."
    ),
    "tau_percent": (
        "τ is the estimated spread of the true effects between settings, on the log-ratio scale."
    ),
    "q": (
        "Q tests whether the true effects differ between settings; a small p-value is "
        "evidence they do, and with few experiments a large one does not show they are "
        "the same."
    ),
    "i2": (
        "I² is the share of the observed spread between experiments that is not sampling "
        "noise; it grows with each experiment's sample size even when the spread of true "
        "effects stays the same, and with few experiments it is imprecise."
    ),
    "i2_withheld": (
        "With fewer than 5 experiments the I² estimate is too often large when the true "
        "effects do not differ, so it is not shown."
    ),
}
_FAILED_CHECK_ROUTE = (
    "To combine without an experiment whose assignment check failed, leave it out with "
    "experiments= and say why in inclusion_rule=, or, if it has no run on record, exclude "
    "it with ExperimentArchive.exclude."
)
# Cautions led by the experiments they name.
_NAMED_EXPERIMENTS = {
    "synthesis.assignment_not_checked": "Experiments whose assignment was not checked",
    "synthesis.monitored": "Experiments checked as they ran or stopped early",
}
_UNFINISHED = "synthesis.unfinished_units"
_ASSUMED = "synthesis.assumptions_defaulted"
_BEYOND_MEASURED = "synthesis.study_count_beyond_measured"
# Each assumption ``synthesis.assumptions_defaulted`` names, completing "Assumed: <texts>.".
_ASSUMPTION_TEXT = {
    "setting_effects": "true effects vary between settings roughly like a Normal distribution",
    "new_setting_independent_draw": "a new setting is like a random draw from these",
}
_NOT_QUALIFIED = "synthesis.interval_not_qualified"
_NOTE_REASONS = (
    "reason",
    "interval_reason",
    "display_reason",
    "display_interval_reason",
    "without_this_experiment_reason",
)
_WITHHELD = "\u2014"


def _reason_sentence(reason: EvidenceReason) -> str:
    """The sentence for a synthesis reason; ``interval_not_qualified`` reads its ``reason``."""
    if reason.code == _NOT_QUALIFIED:
        return _QUALIFICATION_TEXT[cast("_ComponentQualification", reason.context["reason"])]
    return _REASON_TEXT[reason.code]


_LISTED = 10  # items a note names; the result keeps every one


def _listed(items: Sequence[str], separator: str = ", ", *, where: str = "cautions") -> str:
    """The first ``_LISTED`` items, and how many more the result's ``where`` holds."""
    more = len(items) - _LISTED
    shown = separator.join(items[:_LISTED])
    return f"{shown} and {more:,} more (listed in {where})" if more > 0 else shown


def _caution_note(caution: EvidenceReason, by_id: Mapping[str, str]) -> str:
    """A caution's sentence, led by the experiments, assumptions or counts it names."""
    sentence = _reason_sentence(caution)
    context = caution.context
    if (lead := _NAMED_EXPERIMENTS.get(caution.code)) is not None:
        names = _listed([by_id[eid] for eid in cast(Sequence[str], context["experiment_ids"])])
        return f"{lead}: {names}. {sentence}"
    if caution.code == _UNFINISHED:
        experiments = cast(Sequence[Mapping[str, Any]], context["experiments"])
        counts = _listed(
            [
                f"{by_id[item['experiment_id']]} ("
                + ", ".join(
                    f"{arm} {analyzed:,} of {item['assigned'][arm]:,}"
                    for arm, analyzed in item["analyzed"].items()
                )
                + ")"
                for item in experiments
            ],
            "; ",
        )
        return f"Measured of assigned units: {counts}. {sentence}"
    if caution.code == _ASSUMED:
        assumed = cast(Sequence[str], context["assumptions"])
        return f"Assumed: {'; '.join(_ASSUMPTION_TEXT[a] for a in assumed)}. {sentence}"
    if caution.code == _BEYOND_MEASURED:
        k, measured = context["k"], context["k_measured"]
        return (
            f"This set has {k:,} experiments; the intervals were checked with up to "
            f"{measured:,}. {sentence}"
        )
    return sentence


def _member_check_text(reason: EvidenceReason) -> str:
    """The failed check of one of ``SynthesisResult.qualifications``."""
    if reason.code == _NOT_QUALIFIED:
        return _MEMBER_CHECK_TEXT[str(reason.context["reason"])]
    return _MEMBER_CHECK_TEXT[str(reason.context.get("status", reason.code))]


def _experiment_reason_sentence(reason: EvidenceReason, status: str) -> str:
    """An experiment's own reason, which may be any code its run recorded."""
    if (removed := removed_run_of(reason)) is not None:
        removed_at, note = removed
        day = datetime.fromisoformat(removed_at).date().isoformat()
        note = None if note is None else note.strip()
        if not note:
            return f"Run removed on {day}."
        stop = "" if note.endswith((".", "?", "!")) else "."
        return f"Run removed on {day}: {note}{stop}"
    if reason.code == SUMMARY_MISSING and (metrics := reason.context.get("table_metrics")):
        listed = ", ".join(str(metric) for metric in cast(Sequence[object], metrics))
        return (
            "This experiment has no run, and the summary table has rows for it only "
            f"under other metric names: {listed}."
        )
    if reason.code in _REASON_TEXT:
        return _REASON_TEXT[reason.code]
    return _NO_RESULT if status == "missing" else _RUN_REASON


def _row_sentences(row: Mapping[str, Any], *, combined: bool) -> list[str]:
    """The distinct sentences of a ``to_frame`` row's filled reasons, in column order.

    With a combined estimate, ``synthesis.too_few`` on the leave-one-out column means only
    that column is withheld, so it gets its own sentence.
    """
    sentences: list[str] = []
    for name in _NOTE_REASONS:
        code = row[f"{name}_code"]
        if _is_missing(code):
            continue
        reason = EvidenceReason(code=code, context=json.loads(row[f"{name}_context"]))
        if name == "reason" and row["row_kind"] == "experiment":
            sentence = _experiment_reason_sentence(reason, row["status"])
        elif name == "without_this_experiment_reason" and combined and code == "synthesis.too_few":
            sentence = _LEAVE_ONE_OUT_TOO_FEW
        else:
            sentence = _reason_sentence(reason)
        if sentence not in sentences:
            sentences.append(sentence)
    return sentences


def _ratio_change(log_ratio: float) -> float | None:
    """The percent-change display of ``log_ratio``, or ``None`` where it cannot be shown."""
    try:
        return resolvable_expm1(log_ratio, what="fractional lift")
    except InvalidRequestError:
        return None


def _synthesis_labels(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """Settings as row labels; a setting shared by two experiments also names each ID."""
    shared = Counter(row["setting"] for row in rows if row["row_kind"] == "experiment")
    return [
        ("Combined" if row["row_kind"] == "combined" else "A new setting")
        if row["row_kind"] != "experiment"
        else f"{row['setting']} ({row['experiment_id']})"
        if shared[row["setting"]] > 1
        else row["setting"]
        for row in rows
    ]


def _spread_notes(result: SynthesisResult, unit: str) -> list[str]:
    """One line per spread statistic, each followed by how to read it when it is shown."""
    spread = result.heterogeneity
    if result.mean.point is None:
        reason = "" if spread.reason is None else _reason_sentence(spread.reason)
        return [f"Spread between experiments not estimated: {reason}"]
    lines = []
    if spread.q is None:
        lines.append(
            "Q and I² could not be computed: the values are outside the range that can be computed."
        )
    else:
        p = spread.q_p_value
        p_text = "" if p is None else " (p < 0.001)" if p < 0.001 else f" (p = {p:.3f})"
        lines.append(f"Q = {spread.q:.2f} on {spread.df} df{p_text}. {_SPREAD_TEXT['q']}")
        lower, upper = spread.i2_lb, spread.i2_ub
        if spread.i2 is not None and lower is not None and upper is not None:
            i2 = f"I² = {spread.i2:.0%} (95% range {lower:.0%} to {upper:.0%})."
            reading = _SPREAD_TEXT["i2"]
        else:
            i2 = (
                "I² not shown below 5 experiments; its range needs at least 3."
                if lower is None or upper is None
                else f"I² not shown below 5 experiments (95% range {lower:.0%} to {upper:.0%})."
            )
            reading = f"{_SPREAD_TEXT['i2']} {_SPREAD_TEXT['i2_withheld']}"
        lines.append(f"{i2} {reading}")
    if spread.tau is None:
        if spread.reason is not None:
            lines.append(f"τ: {_reason_sentence(spread.reason)}")
    elif result.roster.scale == "percent":
        lines.append(f"τ = {spread.tau:.3g} on the log-ratio scale. {_SPREAD_TEXT['tau_percent']}")
    else:
        lines.append(f"τ = {spread.tau:.3g} {unit}. {_SPREAD_TEXT['tau_difference']}")
    return lines


def _neutral_role(*_: object) -> Literal["neutral"]:
    return "neutral"


def _effect_decimals(ranges: Iterable[tuple[float | None, float | None]], least: int = 2) -> int:
    """Decimals, at least ``least``, that show the narrowest range's width to two digits."""
    widths = [
        upper - lower
        for lower, upper in ranges
        if lower is not None and upper is not None and math.isfinite(upper - lower)
    ]
    narrowest = min((width for width in widths if width > 0), default=1.0)
    return max(least, 1 - math.floor(math.log10(narrowest)))


def synthesis_table(
    result: SynthesisResult,
    *,
    title: str | None = None,
    subtitle: str | None = None,
    theme: Theme | None = None,
) -> CoefTable:
    """Show each experiment's result next to the combined effect, with a forest plot.

    Rows follow ``result.to_frame()``: each experiment, labelled by its setting, then the
    combined effect and, for an exchangeable set, the range for a new setting. Each
    experiment's interval is its own 95% interval, not adjusted for multiple comparisons.
    A ``percent`` set shows each effect as a percent change. Wherever a number or
    interval is withheld, the Note column says why; the source notes give the spread
    between experiments and how to read it, and which experiments came from a summary
    table. The title and subtitle default to the compared interventions and the metric.
    """
    require_tables("synthesis_table")
    import coeftable as ct
    import pandas as pd
    from coeftable.theme import DEFAULT

    rows = cast(pd.DataFrame, result.to_frame(backend="pandas")).to_dict("records")
    members = result.roster.members
    unit = members[0].metric_unit if members else ""
    percent = result.roster.scale == "percent"

    def numbers(column: str) -> list[float | None]:
        return [None if _is_missing(row[column]) else float(row[column]) for row in rows]

    lower, upper = numbers("display_lower"), numbers("display_upper")
    fmt = (
        ct.Percent(scale=100.0, decimals=1)
        if percent
        else ct.Number(decimals=_effect_decimals(zip(lower, upper, strict=True)), signed=True)
    )
    effect = "Lift (ratio − 1)" if percent else f"Effect ({unit})" if unit else "Effect"
    labels = _synthesis_labels(rows)

    without, weights, notes = [], [], []
    for row in rows:
        sentences = _row_sentences(row, combined=result.mean.point is not None)
        value, weight = row["without_this_experiment_estimate"], row["weight"]
        shown = None if _is_missing(value) else _ratio_change(value) if percent else value
        if row["row_kind"] != "experiment":
            without.append("")
            weights.append("")
        else:
            if not _is_missing(value) and shown is None:
                sentences.append(_REASON_TEXT["synthesis.transformation_range"])
            without.append(_WITHHELD if shown is None else fmt(shown))
            weights.append(_WITHHELD if _is_missing(weight) else f"{weight:.1%}")
        notes.append(" ".join(dict.fromkeys(sentences)))

    frame = pd.DataFrame(
        {
            "__group": [
                "Each experiment" if row["row_kind"] == "experiment" else "Combined" for row in rows
            ],
            "Setting": [_markdown_literal(label) for label in labels],
            "__effect": pd.Series(numbers("display_estimate"), dtype="float64"),
            "__lower": pd.Series(lower, dtype="float64"),
            "__upper": pd.Series(upper, dtype="float64"),
            **{
                f"__{name}": [escape_html(_markdown_literal(text), quote=True) for text in texts]
                for name, texts in (("without", without), ("weight", weights), ("note", notes))
            },
        }
    )
    by_id = {row["experiment_id"]: label for row, label in zip(rows, labels, strict=True)}
    source_notes = [
        "Each experiment's interval is its own 95% interval, not adjusted for multiple "
        "comparisons.",
        "The combined intervals are approximate."
        if result.guarantee == "approximate"
        else "Descriptive: no combined interval qualified.",
        *_spread_notes(result, unit),
    ]
    if any(record.relative_variances is not None for record in result.records):
        source_notes.append(_CORRECTED_PERCENT)
    if any(
        reason is not None
        and reason.code == _NOT_QUALIFIED
        and reason.context.get("reason") == "member_checks_not_met"
        for reason in (result.mean.interval_reason, result.prediction.interval_reason)
    ):
        failed: dict[str, list[str]] = {}
        for reason in result.qualifications:
            check = _member_check_text(reason)
            failed.setdefault(check, []).append(by_id[reason.context["experiment_id"]])
        source_notes.extend(
            f"Experiments {check}: {_listed(names, where='qualifications')}."
            for check, names in failed.items()
        )
        if _MEMBER_CHECK_TEXT["assignment_check_failed"] in failed:
            source_notes.append(_FAILED_CHECK_ROUTE)
    for field, text in _SUMMARY_ROW_TEXT:
        if ids := getattr(result.summary_rows, field):
            names = _listed([by_id[eid] for eid in ids], where=f"summary_rows.{field}")
            source_notes.append(f"{text}: {names}.")
    if unmatched := result.summary_rows.unmatched_rows:
        source_notes.append(
            f"Summary table rows that matched no experiment and metric here: {unmatched}. "
            "Expected for rows of other programs or metrics; otherwise check how experiment "
            "IDs and metric names are spelled."
        )
    source_notes.extend(_caution_note(caution, by_id) for caution in result.cautions)

    table = _readout_coef_table_type(ct.CoefTable)(
        frame,
        rows="Setting",
        groups="__group",
        source_notes=[escape_html(note) for note in source_notes],
        theme=theme if theme is not None else replace(DEFAULT, neutral="#386ba8"),
        color_rule=_neutral_role,
    ).estimate(effect, "__effect", ci=("__lower", "__upper"), fmt=fmt)
    unplottable = frozenset(
        index for index, bounds in enumerate(zip(lower, upper, strict=True)) if None in bounds
    )
    table.columns = (
        *table.columns,
        _defined_interval_forest(ct, unplottable)("Plot", of=effect, ref=0.0),
    )
    table = (
        table.passthrough("Combined without this experiment", "__without")
        .passthrough("Weight", "__weight")
        .passthrough("Note", "__note")
    )
    if members:
        default_title = f"{members[0].intervention} vs {members[0].comparator}"
        default_subtitle = f"{members[0].metric_definition} ({unit})"
    else:
        default_title, default_subtitle = "Combined experiments", ""
    return table.header(
        default_title if title is None else title,
        default_subtitle if subtitle is None else subtitle,
    )


# Track record cautions that name experiments, completing "<lead>: <names>. <sentence>".
_TRACK_RECORD_LEADS = {
    "synthesis.monitored": "Experiments checked as they ran or stopped early",
    "track_record.covariate_imbalance": (
        "CUPED experiments whose pre-period measure differs between groups"
    ),
    "track_record.cuped_unequal_groups": "CUPED experiments with unequal groups",
    "track_record.cuped_unadjusted": "Shown without CUPED",
    "track_record.recorded_stop": "Experiments with a recorded stop",
    "track_record.summary_row_undated": "From the summary table",
    "track_record.average_corrected": "Corrected in the average",
    "track_record.no_decision_rule": "Experiments without a decision rule",
    "track_record.percent_corrected": "Percent changes corrected in the two lines",
}
_TRACK_RECORD_TEXT = {
    "synthesis.monitored": (
        "One stopped after a good result reads higher than its true effect, on its own line "
        "and in the measured average."
    ),
    "track_record.small_group": (
        "With skewed outcomes, groups this small can make the average's 95% range too narrow."
    ),
    "track_record.covariate_imbalance": (
        "Their CUPED estimates are used; a difference before the test can still move an "
        "estimate, so compare it with the experiment's unadjusted result."
    ),
    "track_record.cuped_unequal_groups": (
        "Their CUPED estimates are used. With unequal groups CUPED can pull an average "
        "slightly; in the hardest case measured (1,000 units in the smaller group, a 9 to 1 "
        "split and very skewed revenue) the average's 95% range covered about 92% of the time."
    ),
    "track_record.cuped_unadjusted": (
        "These CUPED experiments had unequal groups and fewer than 1,000 units in the "
        "smaller group, too many such experiments in the set, or effects read as percent "
        "changes, so their unadjusted estimates are used."
    ),
    "track_record.recorded_stop": (
        "A stop may have had nothing to do with the result; one stopped because it looked "
        "good or bad pulls the average that way."
    ),
    "track_record.summary_row_undated": (
        "Summary table rows carry no date, so these are used as the table stands now."
    ),
    "track_record.average_corrected": (
        "These were checked as they ran or stopped early. The average takes their effects "
        "from a model of all these experiments' effects, which removes most of their lean "
        "towards good results; the measured average is shown on its line."
    ),
    "track_record.no_decision_rule": (
        "They count in the average and the next-experiment line, not in the decision counts. "
        "Give their program a decision rule to count them."
    ),
    "track_record.percent_corrected": (
        "A percent change of a small or noisy group reads slightly off. The average and the "
        "next-experiment line take off that small-sample bias; each experiment's own line "
        "shows its estimate as measured."
    ),
    "track_record.no_unadjusted_estimate": (
        "Its CUPED estimate is not used because of its unequal groups, and its run has no "
        "unadjusted estimate."
    ),
    "synthesis.incomplete_assigned_outcomes": "Some of its assigned units have no outcome.",
}
_TRACK_AVERAGE_NOTE = "including losses. Not a forecast."
_TRACK_NEXT_NOTE = "The range is for the next similar experiment's true effect."


def _track_caution_note(caution: EvidenceReason, by_id: Mapping[str, str]) -> str:
    """A track record caution's sentence, led by what it names."""
    context = caution.context
    code = caution.code
    if (lead := _TRACK_RECORD_LEADS.get(code)) is not None:
        names = _listed(cast(Sequence[str], context["experiment_ids"]))
        return f"{lead}: {names}. {_TRACK_RECORD_TEXT[code]}"
    if code == "track_record.small_group":
        names = _listed(cast(Sequence[str], context["experiment_ids"]))
        below = cast(int, context["smaller_group_below"])
        return (
            f"Fewer than {below:,} units in the smaller group: {names}. {_TRACK_RECORD_TEXT[code]}"
        )
    if code == "track_record.many_monitored":
        m, k = cast(int, context["monitored"]), cast(int, context["experiments"])
        return (
            f"{m:,} of {k:,} experiments were checked as they ran or stopped early. With this "
            "many, the corrected average's 95% range can be too narrow: on 500 experiments it "
            "covered 95% of the time when 10% were checked as they ran, 88% when half were and "
            "75% when all were, against 94%, 60% and 27% for the measured average."
        )
    if code == "track_record.finite_variance_assumed":
        return (
            f"The metric {context['metric']} does not state whether its outcomes have a "
            "finite variance, so they are assumed to: no outcome so extreme that it rules an "
            "average. Declare finite_variance on the program's metric."
        )
    if code == "track_record.positive_ratio_scale_assumed":
        return (
            f"The metric {context['metric']} does not state whether a percent change suits "
            "it, so it is assumed to: its outcomes are positive amounts, such as revenue or "
            "counts. Declare positive_ratio_scale on the program's metric."
        )
    if code == "track_record.few_experiments":
        k = cast(int, context["experiments"])
        return (
            f"Only {k:,} experiments. Below 10, the next-experiment line leans on its model's "
            "assumptions, and experiments checked as they ran are not corrected in the average."
        )
    return _caution_note(caution, by_id)


def _track_line_reason(reason: EvidenceReason) -> str:
    """Why the average and next-experiment lines, or the average's range, are not shown."""
    if reason.code == "track_record.too_few":
        return (
            f"Not shown: {reason.context['experiments']} experiments could be used, and at "
            "least 2 are needed."
        )
    if reason.code == "track_record.not_positive_ratio_scale":
        return (
            f"Not shown: the metric {reason.context['metric']} is declared without "
            'positive_ratio_scale, so its effects have no percent change. Use scale="difference".'
        )
    if reason.code == _NOT_QUALIFIED:
        return (
            "No range: skewed outcomes leave too large a bias in these percent changes after "
            'their correction for the range to be trusted. Use scale="difference" for a range.'
        )
    return (
        f"Not shown: the metric {reason.context['metric']} is declared without a finite "
        "variance, so an average of its effects has no reliable range."
    )


def _track_left_out_reason(reason: EvidenceReason) -> str:
    """Why one experiment is left out of the track record."""
    context = reason.context
    if (message := context.get("message")) is not None:
        return str(message)
    if reason.code == "track_record.different_cap":
        caps, used = (
            cast(tuple[float | None, float | None], context[k]) for k in ("caps", "caps_used")
        )
        return (
            f"Its outcome {_held(*caps)}, unlike most of these experiments, whose outcome "
            f"{_held(*used)}."
        )
    if reason.code == "synthesis.assignment_integrity_failed":
        observed = cast(Mapping[str, int], context["observed"])
        counts = ", ".join(f"{arm} {count:,}" for arm, count in observed.items())
        return (
            f"Its assignment check failed, so its groups may not be comparable (units: {counts})."
        )
    if (text := _TRACK_RECORD_TEXT.get(reason.code)) is not None:
        return text
    return _experiment_reason_sentence(reason, "missing")


def _chance(probability: float) -> str:
    """A probability as a whole percent that never rounds to a certainty."""
    if 0 < probability < 0.005:
        return "under 1%"
    if 0.995 < probability < 1:
        return "over 99%"
    return f"{probability:.0%}"


def track_record_table(
    record: TrackRecord,
    *,
    title: str | None = None,
    subtitle: str | None = None,
    theme: Theme | None = None,
) -> CoefTable:
    """Show a program's track record: the average, the next similar experiment, the
    decisions, and each experiment, included or left out with why.

    Effects are in the metric's units, or percent changes for a ``percent`` record. Notes
    below the table name each experiment a caution covers and what it means. The subtitle
    defaults to the record's date.
    """
    require_tables("track_record_table")
    import coeftable as ct
    import pandas as pd
    from coeftable.theme import DEFAULT

    average, upcoming, decisions = record.average, record.next_experiment, record.decisions
    ranges = ((average.lower, average.upper), (upcoming.lower, upcoming.upper))
    number = ct.Number(decimals=_effect_decimals(ranges), signed=True)
    percent = ct.Percent(scale=100.0, decimals=1)

    def fmt(value: float) -> str:
        if record.scale != "percent":
            return number(value)
        shown = _ratio_change(value)
        return _WITHHELD if shown is None else percent(shown)

    count = f"{average.n_included:,} of {average.n_selected:,} experiments"
    if average.estimate is not None:
        assert average.measured is not None
        average_result = fmt(average.estimate)
        if average.lower is None or average.upper is None:
            assert average.reason is not None
            average_range = _WITHHELD
            average_note = f"{count}, {_TRACK_AVERAGE_NOTE} {_track_line_reason(average.reason)}"
        else:
            average_range = f"{fmt(average.lower)} to {fmt(average.upper)}"
            average_note = f"{count}, {_TRACK_AVERAGE_NOTE}"
        if average.measured != average.estimate:
            average_note += f" Measured average: {fmt(average.measured)}."
    else:
        assert average.reason is not None
        average_result = average_range = _WITHHELD
        average_note = f"{count}. {_track_line_reason(average.reason)}"
    if upcoming.reason is None:
        assert upcoming.probability_increase is not None
        assert upcoming.lower is not None and upcoming.upper is not None
        next_result = f"{_chance(upcoming.probability_increase)} chance of an increase"
        next_range = f"{fmt(upcoming.lower)} to {fmt(upcoming.upper)}"
        next_note = _TRACK_NEXT_NOTE
    else:
        next_result = next_range = _WITHHELD
        next_note = _track_line_reason(upcoming.reason)
    if decisions.n_completed:
        decided = f"{decisions.n_win:,} of {decisions.n_completed:,} decided experiments won"
    else:
        decided = "No decisions recorded"
    decision_note = " ".join(
        text
        for n, text in (
            (decisions.n_launched, f"{decisions.n_launched:,} launched."),
            (decisions.n_stopped, f"{decisions.n_stopped:,} stopped."),
            (decisions.n_missing, f"{decisions.n_missing:,} without a decision yet."),
        )
        if n
    )
    rows: list[tuple[str, str, str, str, str]] = [
        (
            "This program",
            "Average of these experiments",
            average_result,
            average_range,
            average_note,
        ),
        ("This program", "Next similar experiment", next_result, next_range, next_note),
        ("This program", "Decisions", decided, "", decision_note),
    ]
    for line in record.experiments:
        if line.estimate is None:
            assert line.reason is not None
            result, note = "Left out", _track_left_out_reason(line.reason)
        else:
            result, note = fmt(line.estimate), ""
        if line.launch == "launched":
            day = (
                ""
                if line.launch_date is None
                else f" on {line.launch_date.astimezone(UTC).date().isoformat()}"
            )
            note = f"{note} Launched{day}.".strip()
        rows.append(("Each experiment", line.experiment_id, result, "", note))

    groups, labels, results, ranges, notes = zip(*rows, strict=True)
    frame = pd.DataFrame(
        {
            "__group": groups,
            "Line": [_markdown_literal(label) for label in labels],
            **{
                f"__{name}": [escape_html(_markdown_literal(text), quote=True) for text in texts]
                for name, texts in (("result", results), ("range", ranges), ("note", notes))
            },
        }
    )
    by_id = {line.experiment_id: line.experiment_id for line in record.experiments}
    source_notes = [_track_caution_note(caution, by_id) for caution in record.cautions]
    table = (
        _readout_coef_table_type(ct.CoefTable)(
            frame,
            rows="Line",
            groups="__group",
            source_notes=[escape_html(note) for note in source_notes],
            theme=theme if theme is not None else replace(DEFAULT, neutral="#386ba8"),
            color_rule=_neutral_role,
        )
        .passthrough("Result", "__result")
        .passthrough("95% range", "__range")
        .passthrough("Note", "__note")
    )
    return table.header(
        "Track record" if title is None else title,
        f"As of {record.as_of.astimezone(UTC).date().isoformat()}"
        if subtitle is None
        else subtitle,
    )


# Shipped impact cautions that name experiments, completing "<lead>: <names>. <sentence>".
_SHIPPED_LEADS = {
    "shipped_impact.launch_from_exposure": (
        "Counted from the exposure table alone",
        "No launch is recorded for them; listing an experiment in the table says it launched.",
    ),
    "shipped_impact.launches_not_in_exposure": (
        "Launched but not in the exposure table, so left out",
        "Add a row with each one's units to count it.",
    ),
    "shipped_impact.not_in_record": (
        "Ignored",
        "They are not experiments of this track record: another program's, registered after "
        "the record's date, or not selected.",
    ),
}
_SHIPPED_TOO_EARLY = "Too early to say these launches added up to a gain."
_SHIPPED_ADDITIVE = (
    "The total assumes launched changes add up without overlapping. A holdout measured with "
    "measure_impact is stronger evidence of what the program changed."
)


def _shipped_caution_note(caution: EvidenceReason) -> str:
    """A shipped impact caution's sentence, led by what it names."""
    code, context = caution.code, caution.context
    if (lead := _SHIPPED_LEADS.get(code)) is not None:
        names = _listed(cast(Sequence[str], context["experiment_ids"]))
        return f"{lead[0]}: {names}. {lead[1]}"
    if code == "shipped_impact.range_includes_zero":
        return f"The 95% range includes zero. {_SHIPPED_TOO_EARLY}"
    k = cast(int, context["experiments"])
    return (
        f"Only {k:,} experiments. Below 10, the range leans on the model's assumptions about "
        "how effects vary between experiments."
    )


def _shipped_left_out_reason(reason: EvidenceReason) -> str:
    """Why one launched experiment does not count in the total."""
    code, context = reason.code, reason.context
    if code == "shipped_impact.not_in_exposure":
        return "Launched, but not in the exposure table, so how many units got it is unknown."
    if code == "shipped_impact.not_launched":
        day = datetime.fromisoformat(cast(str, context["confirmed_at"])).date().isoformat()
        return f"Recorded as not launched on {day}."
    if code == "shipped_impact.units_missing":
        return "Its units are missing from the exposure table."
    return f"Left out of the track record. {_track_left_out_reason(reason)}"


def _shipped_total_reason(reason: EvidenceReason) -> str:
    """Why the total is not shown."""
    if reason.code == "shipped_impact.no_units":
        return (
            "Not shown: no experiment in the exposure table could be counted with units above zero."
        )
    return _track_line_reason(reason)


def _unit_count(units: float) -> str:
    return f"{units:,.0f}" if units.is_integer() else f"{units:,}"


def shipped_impact_table(
    impact: ShippedImpact,
    *,
    title: str | None = None,
    subtitle: str | None = None,
    theme: Theme | None = None,
) -> CoefTable:
    """Show what a program's launched experiments added up to: the total's 95% range and
    best guess, then each launched experiment, counted or left out with why.

    Each experiment's line is its part of the total: its units times its effect per unit.
    Notes below the table name each experiment a caution covers and what it means. The
    subtitle defaults to the record's date.
    """
    require_tables("shipped_impact_table")
    import coeftable as ct
    import pandas as pd
    from coeftable.theme import DEFAULT

    decimals = _effect_decimals([(impact.lower, impact.upper)], least=0)
    fmt = ct.Number(decimals=decimals, signed=True)
    if impact.reason is None:
        assert impact.total is not None and impact.unadjusted_total is not None
        assert impact.lower is not None and impact.upper is not None
        total_range = f"{fmt(impact.lower)} to {fmt(impact.upper)}"
        total_guess = fmt(impact.total)
        total_note = (
            f"Each counted experiment's units times its true effect, {impact.label}. Corrected "
            "for launching experiments with good results; their measured effects add up to "
            f"{fmt(impact.unadjusted_total)}."
        )
    else:
        total_range = total_guess = _WITHHELD
        total_note = _shipped_total_reason(impact.reason)
    rows: list[tuple[str, str, str, str, str]] = [
        ("Launched experiments", "Total", total_range, total_guess, total_note)
    ]
    for row in impact.rows:
        if row.reason is not None:
            guess, note = "Left out", _shipped_left_out_reason(row.reason)
        else:
            assert row.units is not None and row.measured is not None
            guess = _WITHHELD if row.corrected is None else fmt(row.units * row.corrected)
            note = f"Units: {_unit_count(row.units)}. As measured: {fmt(row.units * row.measured)}."
        rows.append(("Each launched experiment", row.experiment_id, "", guess, note))

    groups, labels, ranges, guesses, notes = zip(*rows, strict=True)
    frame = pd.DataFrame(
        {
            "__group": groups,
            "Line": [_markdown_literal(label) for label in labels],
            **{
                f"__{name}": [escape_html(_markdown_literal(text), quote=True) for text in texts]
                for name, texts in (("range", ranges), ("guess", guesses), ("note", notes))
            },
        }
    )
    source_notes = [_shipped_caution_note(caution) for caution in impact.cautions]
    table = (
        _readout_coef_table_type(ct.CoefTable)(
            frame,
            rows="Line",
            groups="__group",
            source_notes=[escape_html(note) for note in (*source_notes, _SHIPPED_ADDITIVE)],
            theme=theme if theme is not None else replace(DEFAULT, neutral="#386ba8"),
            color_rule=_neutral_role,
        )
        .passthrough("95% range", "__range")
        .passthrough("Best guess", "__guess")
        .passthrough("Note", "__note")
    )
    return table.header(
        "Shipped impact" if title is None else title,
        f"As of {impact.as_of.astimezone(UTC).date().isoformat()}"
        if subtitle is None
        else subtitle,
    )


__all__ = [
    "contrast_results_to_readout",
    "estimates_to_readout",
    "readout_table",
    "shipped_impact_table",
    "synthesis_table",
    "track_record_table",
    "trend_table",
]
