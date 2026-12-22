"""Day-axis views (run_daily/run_daily_lift/run_asof/run_asof_lift) over one
source binding, behind one evidence-acquisition seam and one options seam.

Unsegmented encouragement compliance uses the source's declared uptake
cohort; outcome rows retain their own matching first stages.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

from increment import readouts
from increment._analysis_config import UNSET, _Unset, normalize_display_correction
from increment._day_axis_labels import _DAY_AXIS_LABEL_UNORDERABLE
from increment._evidence_refusals import _TRIGGER_UNSUPPORTED, check_method_covariates
from increment._evidence_types import (
    ComplianceSeriesRequest,
    ComplianceSummary,
    CountsRequest,
    DayAxisRequest,
    DayAxisRoute,
)
from increment._exploratory import (
    select_day_axis_metrics,
    select_exploratory,
    stamp_exploratory,
)
from increment._frame_panel import _day_axis_label_order, _resolve_window_days
from increment._lift_options import LiftOptions
from increment._readout_request import ReadoutRequest
from increment._readout_request import _raise as _raise_readout
from increment._source_admission import _arm_experiment, _require_arm_binding
from increment._source_types import declared_evidence, effective_capabilities
from increment.breakout.estimates import (
    DailyLiftEstimate,
    DailyLiftEstimates,
    DailyMetricValue,
    DailyMetricValues,
    _asof_monitoring_note,
    _calendar_day,
    _slice_reference_kind,
    reject_quantile_metrics,
    reject_retention_under_encouragement,
    reject_winsorized_day_axis,
    resolve_daily_cell_policy,
)
from increment.breakout.estimates import run_daily as _run_daily_values
from increment.errors import (
    CapabilityError,
    InvalidRequestError,
    RefusalSpec,
    UnsupportedRequestError,
    refuse,
)
from increment.estimation.encouragement import (
    ESTIMANDS,
    estimate_compliance,
    validate_day_axis_lift_identification,
)
from increment.estimation.engine import (
    UNBOUNDED_RETENTION_DAILY_REMEDY,
    _validate_methods,
    reject_completed_windows_on_unbounded_retention,
    reject_unbounded_retention,
)
from increment.estimation.inference import validate_readout_inference
from increment.estimation.readout_types import (
    CellAdvisories,
    CellFailure,
    CellKey,
    carried_advisories,
)
from increment.estimation.results import DEFAULT_RELIABILITY_FLOOR
from increment.evidence import evidence_provider, request_evidence
from increment.readouts._common import (
    _sequential_inference,
    _validate_encouragement_asof_inference,
    refuse_encouragement_asof_margin,
)
from increment.readouts._daily import _validate_daily_inference
from increment.readouts._evidence import (
    DayAxisSlice,
    artifact_provenance,
    assigned_breakout_values,
    day_axis_grains,
    day_axis_requires_preflight,
    day_axis_route,
    declared_day_axis_dimensions,
    design_allocation,
    load_compliance_series,
    load_day_axis_rows,
    source_route,
)
from increment.readouts._execution_context import current_execution_context
from increment.readouts._line2 import (
    run_standalone_day_axis_lift,
    run_standalone_day_axis_values,
)
from increment.semantics.design import Encouragement, Observational, Randomized
from increment.sources import _BuiltinMomentSource

if TYPE_CHECKING:
    from increment._binding import SourceBinding
    from increment._evidence_types import SourceContext
    from increment.decision import CompiledDecisionPlan
    from increment.estimation.advisory import ReadoutAdvisory
    from increment.estimation.engine import Method
    from increment.estimation.inference import Prior
    from increment.semantics.models import Experiment, Metric

DayAxisGrain = Literal["daily", "asof"]


class _DayAxisSource(Protocol):
    @property
    def context(self) -> SourceContext:
        """Immutable construction state used before evidence is read."""
        ...


_CLUSTERED_DAY_AXIS = RefusalSpec(
    "facade.analysis.clustered_day_axis",
    CapabilityError,
    template="{method}() is not supported on a clustered experiment; experiment {experiment!r} declares cluster {cluster!r}, and cluster-robust inference is total-grain only (run()/srm()).",
)
_UNKNOWN_DIMENSION = RefusalSpec(
    "facade.analysis.unknown_dimension",
    InvalidRequestError,
    template="{method}: dimension {dimension!r} is not a declared breakout; declared breakout properties: {declared!r}",
)
_UNDECLARED_METRIC_FOR_DIMENSION = RefusalSpec(
    "facade.analysis.undeclared_metric_for_dimension",
    InvalidRequestError,
    template="{method}: dimension={dimension!r} only supports metrics already declared on this experiment; metrics= may exclude declared metrics but not add new ones for the dimensioned path. Not declared: {undeclared!r}",
)
_ENCOURAGEMENT_DAILY_LATE = RefusalSpec(
    "facade.analysis.encouragement_daily_late",
    InvalidRequestError,
    template="daily lift: per-day incremental LATE is statistically meaningless under a weak daily first stage; read the as-of trend with a View.asof() view instead",
    keys=frozenset({"experiment"}),
)
_OBSERVATIONAL_DAY_AXIS = RefusalSpec(
    "facade.analysis.observational_day_axis",
    UnsupportedRequestError,
    template="{method} is not supported for an observational design: confounded day-axis contrasts are refused, not silently emitted",
)
_DAILY_COMPLIANCE_DIMENSION = RefusalSpec(
    "facade.analysis.daily_compliance_dimension_unsupported",
    UnsupportedRequestError,
    template="{method}: dimensioned daily compliance readouts are not supported; use an unsegmented daily compliance readout or an as-of readout",
)
_BH_SEGMENTED_ASOF = RefusalSpec(
    "facade.analysis.bh_segmented_asof",
    UnsupportedRequestError,
    template="{method}: BH multiplicity is supported for breakout families, not segmented as-of series; use bonferroni or none",
)


def _validate_estimands(
    estimands: Sequence[str] | None,
    design: Randomized | Encouragement | Observational | None,
) -> None:
    if estimands is None:
        return
    unknown = set(estimands) - set(ESTIMANDS)
    if unknown:
        _raise_readout("readout.estimands.unknown", unknown=unknown, supported=ESTIMANDS)
    if tuple(estimands) != ("itt",) and not isinstance(design, Encouragement):
        mechanism = getattr(design, "mechanism", "randomized")
        _raise_readout(
            "readout.assignment.estimands", estimands=list(estimands), mechanism=mechanism
        )


def _resolve_lift_estimands(
    estimands: Sequence[str] | None,
    design: Randomized | Encouragement | Observational | None,
) -> tuple[bool, tuple[str, ...], Encouragement | None]:
    """Reuses run()'s own `readout.estimands.*` codes (verified live: run()'s
    inline duplicate already raised these before this function's bare
    ValueErrors could fire), so run() and run_asof_lift agree by construction.
    """
    is_encouragement = isinstance(design, Encouragement)
    _validate_estimands(estimands, design)
    requested = tuple(
        estimands if estimands is not None else (ESTIMANDS if is_encouragement else ("itt",))
    )
    return is_encouragement, requested, design if is_encouragement else None


def validate_lift_request(
    req: DayAxisRequest,
    *,
    src: _DayAxisSource,
    design: Randomized | Encouragement | Observational | None,
    plan: CompiledDecisionPlan,
    route: DayAxisRoute,
    experiment: Experiment | None,
) -> tuple[bool, tuple[str, ...], Encouragement | None]:
    """Validate a day-axis lift and normalize its requested estimands."""
    validate_day_axis(
        req,
        src=src,
        design=design,
        plan=plan,
        route=route,
        experiment=experiment,
    )
    normalized = _resolve_lift_estimands(req.estimands, design)
    if req.caller == "run_asof_lift":
        validate_day_axis_lift_identification(design, req.estimands, req.metrics)
    return normalized


def _compliance_readouts(
    req: DayAxisRequest,
    design: Any,
    estimands: Sequence[str],
    extra: dict[str, Any],
    source: _BuiltinMomentSource,
) -> tuple[bool, dict[Any, ComplianceSummary]]:
    if design is None or req.dimension is not None:
        return False, {}
    extra["estimands"] = tuple(name for name in estimands if name != "compliance")
    if "compliance" not in estimands:
        return True, {}
    return True, dict(
        load_compliance_series(
            source,
            ComplianceSeriesRequest(
                design=design,
                completed_windows_only=req.completed_windows_only,
                population=req.population,
            ),
        )
    )


def validate_day_axis(
    req: DayAxisRequest,
    *,
    src: _DayAxisSource,
    design: Randomized | Encouragement | Observational | None,
    plan: CompiledDecisionPlan,
    route: DayAxisRoute,
    experiment: Experiment | None,
) -> None:
    """Validate one day-axis request while preserving its refusal precedence.

    The source route is carried only for the legacy trigger-refusal context.
    """
    compliance_only = (
        isinstance(design, Encouragement)
        and req.estimands == ("compliance",)
        and req.dimension is None
    )
    trigger_name = (
        experiment.trigger
        if experiment is not None and experiment.trigger is not None
        else src.context.trigger_name
    )
    if req.population == "triggered" and trigger_name is None:
        refuse(
            _TRIGGER_UNSUPPORTED,
            method=req.caller,
            experiment="<unknown>" if experiment is None else experiment.name,
            trigger=None,
            route=route,
            supported_sources=("from_definitions", "from_unit_day_artifact", "from_moments"),
        )
    capabilities = effective_capabilities(declared_evidence(src))
    cluster = (
        experiment.cluster
        if experiment is not None and experiment.cluster is not None
        else src.context.cluster
    )
    if not compliance_only and capabilities.temporal_clusters is False and cluster is not None:
        refuse(
            _CLUSTERED_DAY_AXIS,
            method=req.caller,
            experiment=(
                experiment.name
                if experiment is not None and experiment.cluster is not None
                else src.context.study_id
            ),
            cluster=cluster,
        )
    checkpoint_asof = (
        req.grain == "asof"
        and getattr(plan.inference, "registration", None) is not None
        and capabilities.sequential_capture in {"asof", "replay"}
    )
    if req.caller == "run_asof_lift" and checkpoint_asof and req.dimension is not None:
        from increment.sequential_state import sequential_refuse

        sequential_refuse(
            "route.unsupported",
            "segmented as-of history requires retained per-date stopped states; use the registered breakout checkpoint",
        )
    if compliance_only:
        return
    if req.grain not in day_axis_grains(src) and not checkpoint_asof:
        from increment._evidence_refusals import refuse_grain

        refuse_grain(
            src,
            req.grain,
            tuple(sorted(capabilities.grains)),
            route=capabilities.grain_route or "use a source with the requested day axis",
        )
    reject_winsorized_day_axis(list(req.metrics), req.caller, grain=req.grain)
    if capabilities.temporal_quantiles is False:
        moments_reason = "per-day moments" if req.grain == "daily" else "as-of moments"
        reject_quantile_metrics(
            list(req.metrics),
            f"{req.caller}()",
            reason=f"quantiles do not decompose into {moments_reason}",
        )
    if req.grain == "daily":
        # Route-independent: dimensioned artifact reads reach the source through
        # `breakout_moments`, bypassing the readout gate, so the facade enforces it too.
        reject_unbounded_retention(
            list(req.metrics),
            req.caller,
            remedy=UNBOUNDED_RETENTION_DAILY_REMEDY,
            supported_view="asof",
        )
    # A registered checkpoint's compliance-only request reads uptake and no outcome
    # moments, so retention metrics in the catalog are not part of what it consumes.
    reads_outcomes = not (
        checkpoint_asof and req.estimands is not None and set(req.estimands) == {"compliance"}
    )
    if reads_outcomes and req.caller == "run_asof_lift" and isinstance(design, Encouragement):
        reject_retention_under_encouragement(list(req.metrics), req.caller)
    if reads_outcomes and req.grain == "asof" and req.completed_windows_only:
        reject_completed_windows_on_unbounded_retention(list(req.metrics), req.caller)
    if (
        req.caller == "run_daily_lift"
        and isinstance(design, Encouragement)
        and (req.estimands is None or "late" in req.estimands)
    ):
        refuse(_ENCOURAGEMENT_DAILY_LATE, experiment=getattr(experiment, "name", None))
    if (
        req.caller in ("run_daily_lift", "run_asof_lift")
        and getattr(design, "mechanism", None) == "observational"
    ):
        refuse(_OBSERVATIONAL_DAY_AXIS, method=req.caller)
    if req.caller == "run_asof_lift":
        policy = plan.view_policies.for_view(
            "asof",
            mechanism=getattr(design, "mechanism", None),
            segmented=req.dimension is not None,
        )
        correction = normalize_display_correction(policy.correction)
        if correction == "bh":
            refuse(_BH_SEGMENTED_ASOF, method=req.caller)
        if isinstance(design, Encouragement) and _sequential_inference(plan) is None:
            refuse_encouragement_asof_margin(req.metrics, plan)
    if (
        req.caller == "run_daily_lift"
        and isinstance(design, Encouragement)
        and req.dimension is not None
        and req.estimands is not None
        and "compliance" in req.estimands
    ):
        refuse(_DAILY_COMPLIANCE_DIMENSION, method=req.caller)
    if req.dimension is None:
        return
    declared_breakouts = (
        capabilities.breakouts if req.declared_dimensions is None else req.declared_dimensions
    )
    if req.dimension not in declared_breakouts:
        refuse(
            _UNKNOWN_DIMENSION,
            method=req.caller,
            dimension=req.dimension,
            declared=list(declared_breakouts),
        )
    if (
        capabilities.dimensioned_daily_metrics == "declared"
        and req.caller in ("run_daily", "run_daily_lift")
        and experiment is not None
    ):
        declared_names = {metric.name for metric in src.context.metrics}
        undeclared = [metric.name for metric in req.metrics if metric.name not in declared_names]
        if undeclared:
            refuse(
                _UNDECLARED_METRIC_FOR_DIMENSION,
                method=req.caller,
                dimension=req.dimension,
                undeclared=undeclared,
            )


def _stamp_triggered_cell_failures(
    results, raw_rows, req: DayAxisRequest, *, control_group: str | None = None
):
    if req.population != "triggered":
        return results
    failures: dict[tuple[Any, ...], dict[str, Any]] = {}
    for raw in raw_rows:
        if int(raw.get("n", 0) or 0) >= 2:
            continue
        raw_day = raw.get("ds")
        day = raw_day.date() if isinstance(raw_day, dt.datetime) else raw_day
        if not isinstance(day, dt.date):
            continue
        segment = None if req.dimension is None else str(raw.get(req.dimension))
        key = (day, str(raw.get("metric")), str(raw.get("group_id")), segment)
        failures[key] = {"day": day.isoformat(), "observed_units": int(raw.get("n", 0) or 0)}
    stamped = []
    for row in results:
        if getattr(row, "failure_code", None) is not None:
            stamped.append(row)
            continue
        cell = CellKey.from_row(row)
        if cell.method is not None and getattr(row, "sampling_available", None) is True:
            stamped.append(row)
            continue
        segment = row.dimension_value if req.dimension is not None else None
        failure_context = failures.get((row.ds, row.metric, row.group_id, segment))
        if (
            failure_context is None
            and cell.method is not None
            and getattr(row, "unavailable", None) == "no_control_arm"
            and control_group is not None
        ):
            failure_context = failures.get((row.ds, row.metric, control_group, segment))
        if failure_context is None:
            stamped.append(row)
            continue
        if cell.method is None:
            if failure_context["observed_units"] > 0:
                stamped.append(row)
                continue
            stamped.append(
                row.model_copy(
                    update={
                        "decision_scope_complete": False,
                        "decision_scope_reason_code": "readout.scope.decision_incomplete",
                        "decision_scope_reason_context": {"reason": "triggered_cell_unavailable"},
                    }
                )
            )
            continue
        failure_code = (
            "readout.cell.missing_arm"
            if failure_context["observed_units"] == 0
            else "readout.cell.missing_metric_observations"
        )
        failure = CellFailure(
            hypothesis=cell.hypothesis(),
            code=failure_code,
            context=failure_context,
        )
        updates = {
            "failure_code": failure.code,
            "failure_context": failure.context,
            "decision_scope_complete": False,
            "decision_scope_reason_code": "readout.scope.decision_incomplete",
            "decision_scope_reason_context": {"reason": "triggered_cell_unavailable"},
            "sampling_available": False,
            "sampling_reason_code": failure.code,
            "sampling_reason_context": failure.context,
        }
        stamped.append(row.model_copy(update=updates))
    if any(getattr(row, "decision_scope_complete", None) is False for row in stamped):
        stamped = [
            row.model_copy(
                update={
                    "decision_scope_complete": False,
                    "decision_scope_reason_code": "readout.scope.decision_incomplete",
                    "decision_scope_reason_context": {"reason": "triggered_cell_unavailable"},
                }
            )
            if hasattr(row, "decision_scope_complete")
            else row
            for row in stamped
        ]
    return stamped


def _missing_triggered_lift_rows(
    rows,
    results,
    groups,
    req,
    kwargs,
    source,
    control_group,
    requested_estimands,
    *,
    only_empty: bool = False,
    policy_by_cell=None,
    ds_basis: Literal["calendar", "cohort"] = "calendar",
):
    from increment._immutable import _FrozenMapping
    from increment.breakout.estimates import _nan_lift_rows

    if groups is None:
        groups = sorted({str(raw["group_id"]) for raw in rows})

    present = {(row.ds, row.metric, row.group_id, row.dimension_value) for row in results}
    observed: dict[tuple[Any, ...], int] = {}
    for raw in rows:
        day_value = raw.get("ds")
        day = day_value.date() if isinstance(day_value, dt.datetime) else day_value
        if isinstance(day, dt.date):
            observed[
                (
                    day,
                    str(raw.get("metric")),
                    str(raw.get("group_id")),
                    None if req.dimension is None else str(raw.get(req.dimension)),
                )
            ] = int(raw.get("n", 0) or 0)
    additions = []
    for raw in rows:
        raw_day = raw.get("ds")
        day = raw_day.date() if isinstance(raw_day, dt.datetime) else raw_day
        if not isinstance(day, dt.date):
            continue
        metric = str(raw.get("metric"))
        segment = None if req.dimension is None else str(raw.get(req.dimension))
        for group in groups:
            observed_units = observed.get((day, metric, group, segment), 0)
            if only_empty:
                if observed_units > 0:
                    continue
            elif (group == control_group and observed_units > 0) or observed_units >= 2:
                continue
            key = (day, metric, group, segment)
            if key in present:
                continue
            code = (
                "readout.cell.missing_arm"
                if observed_units == 0
                else "readout.cell.missing_metric_observations"
            )
            unavailable_rows = _nan_lift_rows(
                {(metric, group): "few_units"},
                ds_value=day,
                methods=None,
                ds_basis=ds_basis,
                dimension=req.dimension,
                dim_value=segment,
                source=source,
                inference=kwargs.get("inference") or "fixed",
                alternative=kwargs.get("alternative") or "two-sided",
                methods_by_metric=kwargs.get("methods_by_metric"),
                method_roles_by_metric=kwargs.get("method_roles_by_metric"),
                policy_by_metric=(policy_by_cell or {}).get((day, metric, segment))
                or kwargs.get("policy_by_metric"),
            )
            candidates = [row for row in unavailable_rows if row.estimand in requested_estimands]
            if "late" in requested_estimands and group != control_group:
                candidates.extend(
                    row.model_copy(update={"estimand": "late", "value_scale": scale})
                    for row in unavailable_rows
                    if row.estimand == "itt"
                    for scale in ("absolute", "relative")
                )
            for row in candidates:
                context = _FrozenMapping(
                    {
                        "day": day.isoformat(),
                        "group_id": group,
                        "reason": "missing_arm" if observed_units == 0 else "few_units",
                        "observed_units": observed_units,
                    }
                )
                additions.append(
                    row.model_copy(
                        update={
                            "analysis_population": "triggered",
                            "failure_code": code,
                            "failure_context": _FrozenMapping(dict(context)),
                            "sampling_available": False,
                            "sampling_reason_code": code,
                            "sampling_reason_context": _FrozenMapping(dict(context)),
                            "decision_scope_complete": False,
                            "decision_scope_reason_code": "readout.scope.decision_incomplete",
                            "decision_scope_reason_context": _FrozenMapping(dict(context)),
                            "n_control": observed.get((day, metric, control_group, segment), 0),
                            "n_treat": observed.get((day, metric, group, segment), 0),
                        }
                    )
                )
                present.add(key)
    return additions


def _missing_compliance_rows(
    summary: ComplianceSummary,
    ds: dt.date,
    *,
    arm_roster: Sequence[str],
    control_group: str,
    population: Literal["assigned", "triggered"],
    inference: Any,
    reason: Literal["missing_arm", "few_units"],
) -> list[DailyLiftEstimate]:
    from increment._immutable import _FrozenMapping
    from increment.breakout.estimates import _nan_lift_rows

    arms = {arm.group_id: arm for arm in summary.arms}
    rows = []
    for group_id in arm_roster:
        if group_id == control_group:
            continue
        treatment_units = arms[group_id].n_units if group_id in arms else 0
        control_units = arms[control_group].n_units if control_group in arms else 0
        missing_arm = reason == "missing_arm" or treatment_units == 0 or control_units == 0
        unavailable: Literal["no_control_arm", "no_treatment_arm", "few_units"] = (
            "no_control_arm"
            if control_units == 0
            else "no_treatment_arm"
            if treatment_units == 0
            else "few_units"
        )
        row = _nan_lift_rows(
            {("uptake", group_id): unavailable},
            methods=None,
            ds_value=ds,
            ds_basis="calendar",
            dimension=None,
            dim_value=None,
            source=None,
            inference="sequential" if inference is not None else "fixed",
        )[0]
        context = _FrozenMapping(
            {
                "day": ds.isoformat(),
                "group_id": group_id,
                "reason": "missing_arm" if missing_arm else "few_units",
                "control_group": control_group,
            }
        )
        code = (
            "readout.cell.missing_arm"
            if missing_arm
            else "readout.cell.missing_metric_observations"
        )
        rows.append(
            row.model_copy(
                update={
                    "analysis_population": population,
                    "estimand": "compliance",
                    "value_scale": "absolute",
                    "failure_code": code,
                    "failure_context": context,
                    "sampling_available": False,
                    "sampling_reason_code": code,
                    "sampling_reason_context": context,
                    "decision_scope_complete": False,
                    "decision_scope_reason_code": "readout.scope.decision_incomplete",
                    "decision_scope_reason_context": context,
                    "n_control": control_units,
                    "n_treat": treatment_units,
                }
            )
        )
    return rows


def _estimate_compliance_lift_rows(
    summary: ComplianceSummary,
    design: Encouragement,
    ds: dt.date,
    *,
    alpha: float,
    inference: Any,
    compliance_requested: bool,
    control_group: str,
    population: Literal["assigned", "triggered"],
    arm_roster: Sequence[str],
) -> tuple[list[Any], list[DailyLiftEstimate]]:
    def estimate(summary: ComplianceSummary) -> list[Any]:
        return list(
            estimate_compliance(
                summary,
                design,
                alpha=alpha,
                inference=inference,
                compliance_requested=compliance_requested,
            ).results
        )

    try:
        return estimate(summary), []
    except InvalidRequestError as error:
        if error.code == "estimation.encouragement.control.missing":
            return [], _missing_compliance_rows(
                summary,
                ds,
                arm_roster=arm_roster,
                control_group=control_group,
                population=population,
                inference=inference,
                reason="missing_arm",
            )
        if error.code not in (
            "estimation.armstats.arm_stats.least_compute_metric",
            "estimation.encouragement.cluster.arm_needs_two",
        ):
            raise

    estimates: list[Any] = []
    unavailable: list[DailyLiftEstimate] = []
    for group_id in arm_roster:
        if group_id == control_group:
            continue
        arms = tuple(arm for arm in summary.arms if arm.group_id in (control_group, group_id))
        if not any(arm.group_id == group_id for arm in arms):
            unavailable.extend(
                _missing_compliance_rows(
                    summary,
                    ds,
                    arm_roster=(group_id,),
                    control_group=control_group,
                    population=population,
                    inference=inference,
                    reason="missing_arm",
                )
            )
            continue
        contrast = replace(summary, arms=arms)
        try:
            estimates.extend(estimate(contrast))
        except InvalidRequestError as contrast_error:
            if contrast_error.code not in (
                "estimation.armstats.arm_stats.least_compute_metric",
                "estimation.encouragement.cluster.arm_needs_two",
            ):
                raise
            unavailable.extend(
                _missing_compliance_rows(
                    summary,
                    ds,
                    arm_roster=(group_id,),
                    control_group=control_group,
                    population=population,
                    inference=inference,
                    reason="few_units",
                )
            )
    return estimates, unavailable


def _build_compliance_day_rows(
    compliance_rows: Sequence[Any],
    summary: ComplianceSummary,
    ds: dt.date,
    *,
    control_group: str,
    design: Encouragement,
    inference: Any,
) -> list[DailyLiftEstimate]:
    arms = {arm.group_id: arm for arm in summary.arms}
    return [
        DailyLiftEstimate(
            metric="uptake",
            group_id=row.group_id,
            method=row.method,
            method_role=row.method_role,
            inference=row.inference,
            alternative=row.alternative,
            dof=row.dof,
            reference_kind=_slice_reference_kind(row),
            reference_df=row.reference_df,
            ds=ds,
            lift=row.lift,
            estimand="compliance",
            value_scale=row.value_scale,
            n_control=arms[control_group].n_units,
            n_treat=arms[row.group_id].n_units,
            policy_name="compiled_plan",
            low_reliability=any(
                arm.n_units < DEFAULT_RELIABILITY_FLOOR
                for arm in summary.arms
                if arm.group_id in (row.group_id, control_group)
            ),
            note=_asof_monitoring_note(
                row.note,
                estimand="compliance",
                inference=inference,
                design=design,
            ),
        )
        for row in compliance_rows
    ]


def _key_by_calendar_day(
    compliance_by_date: Mapping[Any, ComplianceSummary],
) -> dict[Any, ComplianceSummary]:
    """Key daily compliance by the ``datetime.date`` the daily outcome rows carry.

    The daily outcome reduction reads each label as the calendar day it names,
    while the compliance series keeps the source's own label. A label that names
    no calendar day keeps its spelling; two labels naming one day refuse rather
    than merge.
    """
    labels_by_day: dict[Any, list[Any]] = {}
    for label in compliance_by_date:
        day = _calendar_day(label)
        labels_by_day.setdefault(label if day is None else day, []).append(label)
    collisions = [labels for labels in labels_by_day.values() if len(labels) > 1]
    if collisions:
        refuse(
            _DAY_AXIS_LABEL_UNORDERABLE,
            labels=tuple(sorted(str(label) for labels in collisions for label in labels)),
        )
    return {day: compliance_by_date[labels[0]] for day, labels in labels_by_day.items()}


def _append_compliance_rows(
    results: list[DailyLiftEstimate],
    compliance_by_date: dict[Any, ComplianceSummary],
    *,
    enabled: bool,
    req: DayAxisRequest,
    design: Encouragement | None,
    control_group: str | None,
    requested_estimands: Sequence[str],
    plan: CompiledDecisionPlan,
    arm_roster: Sequence[str],
) -> None:
    if not enabled or design is None:
        return
    assert control_group is not None
    if not arm_roster:
        arm_roster = sorted(
            {arm.group_id for summary in compliance_by_date.values() for arm in summary.arms}
            | {control_group}
        )
    if req.grain == "daily":
        compliance_by_date = _key_by_calendar_day(compliance_by_date)
    day_order = _day_axis_label_order([*compliance_by_date, *(row.ds for row in results)])
    inference = _sequential_inference(plan)
    for ds in sorted(compliance_by_date, key=day_order.__getitem__):
        summary = compliance_by_date[ds]
        compliance_rows, unavailable_rows = _estimate_compliance_lift_rows(
            summary,
            design,
            ds,
            alpha=plan.alpha,
            inference=inference,
            compliance_requested="compliance" in requested_estimands,
            control_group=control_group,
            population=req.population,
            arm_roster=arm_roster,
        )
        built_rows = _build_compliance_day_rows(
            compliance_rows,
            summary,
            ds,
            control_group=control_group,
            design=design,
            inference=inference,
        )
        if unavailable_rows:
            scope_reason = unavailable_rows[0]
            built_rows = [
                row.model_copy(
                    update={
                        "decision_scope_complete": False,
                        "decision_scope_reason_code": scope_reason.decision_scope_reason_code,
                        "decision_scope_reason_context": scope_reason.decision_scope_reason_context,
                    }
                )
                for row in built_rows
            ]
        results.extend(built_rows)
        results.extend(unavailable_rows)
        if "compliance" in requested_estimands:
            present = {row.group_id for row in (*built_rows, *unavailable_rows)}
            absent = [
                group_id
                for group_id in arm_roster
                if group_id != control_group and group_id not in present
            ]
            results.extend(
                _missing_compliance_rows(
                    summary,
                    ds,
                    arm_roster=absent,
                    control_group=control_group,
                    population=req.population,
                    inference=inference,
                    reason="missing_arm",
                )
            )
    order = {metric.name: index for index, metric in enumerate(req.metrics)}
    results.sort(
        key=lambda row: (
            day_order[row.ds],
            -1 if row.estimand == "compliance" else order[row.metric],
            row.group_id,
        )
    )


def _prepare_triggered_lift_slice(
    rows, evidence_slice, req, kwargs, control_group, requested_estimands, plan, design
):
    metric_by_name = {metric.name: metric for metric in evidence_slice.metrics}
    segment_roster_by_metric = {
        name: sorted(
            {
                str(row[req.dimension])
                for row in rows
                if req.dimension is not None and row.get("metric") == name
            }
        )
        for name in metric_by_name
    }
    segment_counts = {
        name: max(len(values), 1) for name, values in segment_roster_by_metric.items()
    }
    rows_by_cell: dict[tuple[dt.date, str, str | None], list[dict[str, Any]]] = {}
    for raw in rows:
        raw_day = raw.get("ds")
        day = raw_day.date() if isinstance(raw_day, dt.datetime) else raw_day
        if not isinstance(day, dt.date):
            continue
        metric_name = str(raw.get("metric"))
        segment = None if req.dimension is None else str(raw.get(req.dimension))
        rows_by_cell.setdefault((day, metric_name, segment), []).append(raw)

    policy_by_cell = {}
    for cell_key, metric_rows in rows_by_cell.items():
        metric_name = cell_key[1]
        policy_by_cell[cell_key] = {
            metric_name: resolve_daily_cell_policy(
                metric_by_name[metric_name],
                metric_rows,
                control_group=control_group,
                alpha=kwargs.get("alpha", getattr(plan, "alpha", 0.05)),
                alternative=kwargs.get("alternative", "two-sided"),
                design=design,
                view=evidence_slice.view,
                plan=plan,
                segment_count_by_metric=segment_counts,
            )
        }
    ds_basis = "cohort" if evidence_slice.view == "cohort" else "calendar"
    unavailable = _missing_triggered_lift_rows(
        rows,
        [],
        None,
        req,
        kwargs,
        evidence_slice.source_name,
        control_group,
        requested_estimands,
        only_empty=True,
        policy_by_cell=policy_by_cell,
        ds_basis=ds_basis,
    )
    estimation_rows = [row for row in rows if int(row.get("n", 0) or 0) > 0]
    return unavailable, estimation_rows, segment_roster_by_metric, policy_by_cell, ds_basis


def _estimate_day_axis_lift_slice(
    daily_lift,
    raw_rows,
    evidence_slice,
    req,
    kwargs,
    extra,
    control_group,
    requested_estimands,
    plan,
    design,
    advisories,
):
    triggered = req.population == "triggered"
    if triggered:
        (
            unavailable,
            estimation_rows,
            segment_roster_by_metric,
            policy_by_cell,
            ds_basis,
        ) = _prepare_triggered_lift_slice(
            raw_rows,
            evidence_slice,
            req,
            {**kwargs, **extra},
            control_group,
            requested_estimands,
            plan,
            design,
        )
    else:
        unavailable = []
        estimation_rows = raw_rows
        segment_roster_by_metric = None
        policy_by_cell = None
        ds_basis = "cohort" if evidence_slice.view == "cohort" else "calendar"
    results = list(unavailable)
    if estimation_rows:
        # The triggered pre-pass already reports each arm with no triggered units on a day,
        # with its own code; the estimator's roster row for that cell is the same cell.
        held = {_day_cell(row) for row in unavailable}
        results.extend(
            row
            for row in daily_lift(
                summary=estimation_rows,
                metrics=list(evidence_slice.metrics),
                control_group=control_group,
                dimension=evidence_slice.dimension,
                source=evidence_slice.source_name,
                view=evidence_slice.view,
                segment_roster_by_metric=segment_roster_by_metric,
                treatment_arms=tuple(getattr(design, "allocation", None) or ()),
                _policy_by_cell=policy_by_cell,
                **kwargs,
                _cell_advisories=advisories,
                **extra,
            )
            if _day_cell(row) not in held
        )
    if triggered:
        results.extend(
            _missing_triggered_lift_rows(
                raw_rows,
                results,
                sorted({str(row["group_id"]) for row in raw_rows}),
                req,
                {**kwargs, **extra},
                evidence_slice.source_name,
                control_group,
                requested_estimands,
                policy_by_cell=policy_by_cell,
                ds_basis=ds_basis,
            )
        )
    return results


def _metric_slices(evidence_slice: DayAxisSlice) -> tuple[DayAxisSlice, ...]:
    """``evidence_slice`` as one slice per metric, each what a read of that metric alone acquires."""
    edges = evidence_slice.observation_edges
    return tuple(
        replace(
            evidence_slice,
            rows=[row for row in evidence_slice.rows if str(row["metric"]) == metric.name],
            metrics=(metric,),
            observation_edges=(
                None
                if edges is None
                else {name: edge for name, edge in edges.items() if name == metric.name}
            ),
        )
        for metric in evidence_slice.metrics
    )


def _day_cell(row) -> tuple[Any, ...]:
    day = row.ds.date() if isinstance(row.ds, dt.datetime) else row.ds
    return (day, row.metric, row.group_id, row.dimension_value)


def _triggered_group_roster(source: _BuiltinMomentSource, experiment: Experiment) -> list[str]:
    provider = evidence_provider(source)
    if "assignment" in provider.evidence.count_grains:
        counts = cast(
            Any,
            request_evidence(
                provider,
                CountsRequest(kind="assignment", population="assigned"),
            ),
        ).counts
        groups = set(counts)
    elif "unit" in provider.evidence.count_grains:
        counts = cast(
            Any,
            request_evidence(
                provider,
                CountsRequest(kind="unit", population="assigned"),
            ),
        ).counts
        groups = set(counts)
    else:
        return []
    allocation = design_allocation(source)
    if allocation is not None:
        groups.update(allocation)
    groups.add(experiment.control_group)
    from increment.sources import MIXED_ASSIGNMENT_LABEL, UNASSIGNED_LABEL

    return sorted(groups - {MIXED_ASSIGNMENT_LABEL, UNASSIGNED_LABEL})


def _assigned_segment_roster(
    source: _BuiltinMomentSource,
    dimension: str,
    experiment: Experiment,
    source_name: str | None,
) -> list[str]:
    assigned_values = assigned_breakout_values(source)
    if assigned_values is None:
        return []
    values: set[str] = set()
    for breakout in experiment.breakouts:
        if breakout.property == dimension:
            values.update(
                str(value) for value in assigned_values(breakout, source_name=source_name)
            )
    return sorted(values)


def _fill_triggered_early_look_rows(
    rows: list[dict[str, Any]],
    *,
    req: DayAxisRequest,
    metrics: Sequence[Metric],
    experiment: Experiment | None,
    source: _BuiltinMomentSource,
    observation_edges: Mapping[str, tuple[dt.date, dt.date | None]] | None,
    source_name: str | None,
) -> list[dict[str, Any]]:
    """Keep zero-population arms/days visible in triggered day-axis evidence."""
    if req.population != "triggered" or experiment is None:
        return rows
    groups = _triggered_group_roster(source, experiment)
    if not groups:
        return rows
    metric_by_name = {metric.name: metric for metric in metrics}
    templates: dict[tuple[str, str | None], dict[str, Any]] = {}
    present: set[tuple[dt.date, str, str, str | None]] = set()
    edge_by_metric = observation_edges or {}
    ends: dict[str, dt.date] = {}
    for row in rows:
        metric = str(row["metric"])
        if metric not in metric_by_name:
            continue
        raw_day = row.get("ds")
        day = raw_day.date() if isinstance(raw_day, dt.datetime) else raw_day
        if not isinstance(day, dt.date):
            continue
        segment = None if req.dimension is None else str(row.get(req.dimension))
        templates.setdefault((metric, segment), row)
        present.add((day, metric, str(row["group_id"]), segment))
        ends[metric] = max(ends.get(metric, day), day)
    for metric_name, (observed_end, certified_end) in edge_by_metric.items():
        end = observed_end
        if certified_end is not None:
            end = min(end, certified_end)
        if experiment.observation_horizon_day is not None:
            end = min(end, experiment.observation_horizon_day)
        ends[metric_name] = min(ends.get(metric_name, end), end)
    if not ends:
        return rows
    output = list(rows)
    for metric in metrics:
        end = ends.get(metric.name)
        if end is None or end < experiment.start_day:
            continue
        observed_segments = {
            segment for name, segment in templates if name == metric.name and segment is not None
        }
        if req.dimension is None:
            segments: list[str | None] = [None]
        else:
            assigned_segments = _assigned_segment_roster(
                source, req.dimension, experiment, source_name
            )
            segments = sorted(observed_segments | set(assigned_segments))
            if not segments:
                continue
        for offset in range((end - experiment.start_day).days + 1):
            day = experiment.start_day + dt.timedelta(days=offset)
            for segment in segments:
                template = templates.get((metric.name, segment))
                for group in groups:
                    key = (day, metric.name, group, segment)
                    if key in present:
                        continue
                    row = {
                        name: (
                            0
                            if isinstance(value, (int, float)) and not isinstance(value, bool)
                            else value
                        )
                        for name, value in (template or {}).items()
                    }
                    row.update(
                        experiment_id=experiment.name,
                        ds=day,
                        group_id=group,
                        metric=metric.name,
                        n=0,
                    )
                    if req.dimension is not None:
                        row[req.dimension] = segment
                    output.append(row)
                    present.add(key)
    return output


def _day_axis_base_domain(req: DayAxisRequest) -> tuple[dt.date, ...]:
    experiment = req.experiment
    if experiment is None:
        return ()
    start = experiment.start_day
    end = experiment.observation_horizon_day
    if end is None or end < start:
        return ()
    return tuple(start + dt.timedelta(days=n) for n in range((end - start).days + 1))


def _metric_day_axis_domain(req: DayAxisRequest, metric: Any) -> tuple[dt.date, ...]:
    domain = _day_axis_base_domain(req)
    if req.grain != "daily" or not domain or metric.type == "retention":
        return domain
    window_days = _resolve_window_days(metric)
    if window_days is None:
        return domain
    exclusive_end = domain[0] + dt.timedelta(days=window_days)
    return tuple(day for day in domain if day < exclusive_end)


def _day_axis_domain(req: DayAxisRequest) -> tuple[dt.date, ...]:
    if req.grain != "daily" or not req.metrics:
        return _day_axis_base_domain(req)
    domains = (_metric_day_axis_domain(req, metric) for metric in req.metrics)
    return tuple(sorted({day for domain in domains for day in domain}))


def _fill_daily_domain_gaps(rows: list[Any], req: DayAxisRequest) -> list[Any]:
    if req.grain != "daily" or req.population == "triggered" or not rows:
        return rows
    domain = _day_axis_domain(req)
    if not domain:
        return rows
    identity_fields = (
        "metric",
        "group_id",
        "analysis_population",
        "dimension",
        "dimension_value",
        "source",
        "ds_basis",
        "method",
        "method_role",
        "estimand",
    )

    def identity(row: Any) -> tuple[object, ...]:
        return tuple(getattr(row, field, None) for field in identity_fields)

    metric_domains = {}
    for metric in req.metrics:
        declared_domain = () if metric.type == "retention" else _metric_day_axis_domain(req, metric)
        emitted_domain = {row.ds for row in rows if row.metric == metric.name}
        metric_domains[metric.name] = tuple(sorted(set(declared_domain) | emitted_domain))
    if not metric_domains:
        metric_domains = {"": domain}
    present = {(identity(row), row.ds) for row in rows}
    additions = []
    for template in rows:
        key = identity(template)
        row_domain = metric_domains.get(template.metric, domain)
        for day in row_domain:
            if (key, day) in present:
                continue
            present.add((key, day))
            if hasattr(template, "value"):
                additions.append(
                    template.model_copy(
                        update={
                            "ds": day,
                            "value": None,
                            "interval_unavailable_reason": None,
                            "unavailable": "missing_metric_observations",
                            "n": 0,
                        }
                    )
                )
            else:
                additions.append(
                    template.model_copy(
                        update={
                            "ds": day,
                            "lift": None,
                            "relative_confidence_set": None,
                            "sequential_result": None,
                            "binomial_set": None,
                            "delta_evidence": None,
                            "unavailable": "missing_metric_observations",
                            "n_control": 0,
                            "n_treat": 0,
                            "mean_control": None,
                            "mean_treat": None,
                            "sampling_available": False,
                            "sampling_reason_code": "readout.cell.missing_metric_observations",
                            "posterior_available": False,
                            "posterior_reason_code": "readout.cell.missing_metric_observations",
                            "posterior_reason_context": None,
                            "posterior_prob_favorable_reason_code": None,
                            "posterior_model": None,
                            "posterior_scale": None,
                            "posterior_relative_model": None,
                            "posterior_student_t_state": None,
                            "posterior_estimate": None,
                            "posterior_lb": None,
                            "posterior_ub": None,
                            "posterior_level": None,
                            "posterior_alpha": None,
                            "posterior_latent_mean": None,
                            "posterior_latent_sd": None,
                            "posterior_prob_favorable": None,
                            "posterior_components": None,
                            "relative_unavailable_reason": None,
                            "relative_error_code": None,
                            "relative_error_context": None,
                            "abs_diff": None,
                            "abs_se": None,
                            "abs_lb": None,
                            "abs_ub": None,
                            "abs_reference_kind": None,
                            "abs_reference_df": None,
                            "abs_alpha": None,
                        }
                    )
                )
    return [*rows, *additions]


def _day_axis_scope(req: DayAxisRequest):
    from increment._evidence_types import BreakoutIdentity
    from increment.kernel.contracts import View

    experiment = req.experiment
    time_basis = (
        "cohort"
        if req.metrics and all(metric.type == "retention" for metric in req.metrics)
        else "calendar"
    )
    segment = None
    if req.dimension is not None:
        source_name = next(
            (
                breakout.source
                for breakout in getattr(experiment, "breakouts", ())
                if breakout.property == req.dimension
            ),
            None,
        )
        segment = BreakoutIdentity(req.dimension, source_name)
    return View(
        view=req.grain,
        grain=req.grain,
        day_domain=_day_axis_domain(req),
        population=req.population,
        time_basis=time_basis,
        completion_policy=req.completed_windows_only,
        segment=segment,
    )


def _scope_day_axis_rows(  # noqa: PLR0913
    rows,
    req: DayAxisRequest,
    *,
    route: DayAxisRoute,
    plan: Any,
    configs: Sequence[Any] = (),
    design: Any = None,
    source: Any,
    family_populations: set[str] | None = None,
    execution_context=None,
    scope=None,
    identity_rows: Sequence[Any] | None = None,
    advisories: CellAdvisories | None = None,
    family_cells: Sequence[CellKey] = (),
    checkpoint_accounting: Any = None,
):
    """Attach source-local scope, and a skip metric's population to its lift rows.

    ``family_cells`` are cells the request leaves out whose families the rows still
    belong to; the families list them, the returned scope does not.
    """
    from increment._source_identity import source_identity
    from increment.breakout.estimates import DailyLiftEstimates, DailyMetricValues
    from increment.readouts._design_scope import _config_snapshot
    from increment.readouts._multiplicity_scope import scoped_collection

    collection = (
        DailyLiftEstimates
        if req.caller in ("run_daily_lift", "run_asof_lift")
        else DailyMetricValues
    )
    scope = _day_axis_scope(req) if scope is None else scope
    effective_modes = {} if execution_context is None else execution_context.effective_modes
    coherence = (
        None
        if execution_context is None or "provider" in effective_modes.values()
        else execution_context.coherence
    )
    scope_request = {
        "kind": "increment.readout.day_axis",
        "caller": req.caller,
        "view": req.grain,
        "dimension": req.dimension,
        "completed_windows_only": req.completed_windows_only,
        "estimands": req.estimands,
        "population": req.population,
        "source_identity": source_identity(source),
        "metrics": [
            metric.model_dump(mode="json") for metric in sorted(req.metrics, key=lambda m: m.name)
        ],
        "configs": [
            _config_snapshot(config, design)
            for config in sorted(configs, key=lambda c: c.metric.name)
        ],
    }
    result = scoped_collection(
        rows,
        collection,
        plan,
        configs,
        scope_request,
        metrics=req.metrics,
        route=route,
        view=req.grain,
        design=design,
        dimension=req.dimension,
        family_populations=family_populations,
        identity_rows=identity_rows,
        artifact_provenance=artifact_provenance(source),
        advisories={} if advisories is None else advisories,
        family_cells=family_cells,
        checkpoint_accounting=checkpoint_accounting,
    )
    if result.metadata is not None:
        from increment._immutable import _FrozenMapping
        from increment.estimation.readout_types import ReadoutCapture

        result._metadata = result.metadata.model_copy(
            update={
                "coherence": coherence,
                "effective_modes": _FrozenMapping(effective_modes),
                "captures": ()
                if execution_context is None or not execution_context.shared_capture
                else (
                    ReadoutCapture(
                        snapshot_id=execution_context.run_id,
                        coherence=coherence,
                        effective_modes=effective_modes,
                    ),
                ),
            }
        )
    if collection is DailyLiftEstimates:
        from increment.readouts._run import _DAY_LIMITED_POPULATION, _label_skipped_slices

        return _label_skipped_slices(result, source, req.metrics, label=_DAY_LIMITED_POPULATION)
    return result


def _order_day_axis_rows(rows: list[Any], req: DayAxisRequest) -> list[Any]:
    """Give every day-axis collection a source-independent identity order."""
    if len(rows) < 2:
        return rows
    day_order = _day_axis_label_order(row.ds for row in rows)
    days = sorted(
        day_order,
        key=lambda value: (type(value).__qualname__, day_order[value]),
    )
    day_rank = {day: rank for rank, day in enumerate(days)}
    metric_rank = {metric.name: rank for rank, metric in enumerate(req.metrics)}
    return sorted(
        rows,
        key=lambda row: (
            day_rank[row.ds],
            metric_rank.get(row.metric, len(metric_rank)),
            row.group_id,
            getattr(row, "method", None) or "",
            getattr(row, "method_role", None) or "",
            getattr(row, "estimand", ""),
            getattr(row, "dimension", None) or "",
            type(getattr(row, "dimension_value", None)).__qualname__,
            repr(getattr(row, "dimension_value", None)),
            getattr(row, "source", None) or "",
        ),
    )


class DayAxisReadouts:
    """Evidence acquisition and lift/values computation shared by the four
    day-axis entry points.
    """

    def __init__(
        self,
        *,
        src: _BuiltinMomentSource,
        plan: CompiledDecisionPlan,
        design: Randomized | Encouragement | Observational | None,
        experiment: Experiment | None,
        daily_lift: Callable[..., DailyLiftEstimates],
        execution_context=None,
        metadata_context=None,
        scope_is_pinned: bool = False,
    ) -> None:
        self._src = src
        self._plan = plan
        self._design = design
        self._experiment = experiment
        self._daily_lift = daily_lift
        self._execution_context = execution_context
        self._metadata_context = metadata_context
        self._scope_is_pinned = scope_is_pinned

    def resolve_lift_options(
        self,
        metrics: Sequence[Metric],
        *,
        decision_method: Method | _Unset,
        sensitivity_methods: Sequence[Method] | _Unset,
        prior: Prior | None | _Unset,
    ) -> LiftOptions:
        return LiftOptions.resolve(
            self._src,
            metrics,
            decision_method=decision_method,
            sensitivity_methods=sensitivity_methods,
            prior=prior,
            alpha=self._plan.alpha,
        )

    def _route(self) -> DayAxisRoute:
        return day_axis_route(self._src)

    def validate_request(self, req: DayAxisRequest, *, lift: bool = False) -> None:
        """Validate a day-axis request without acquiring evidence."""
        req = replace(req, experiment=self._experiment)
        route = self._route()
        if lift:
            validate_lift_request(
                req,
                src=self._src,
                design=self._design,
                plan=self._plan,
                route=route,
                experiment=self._experiment,
            )
        else:
            validate_day_axis(
                req,
                src=self._src,
                design=self._design,
                plan=self._plan,
                route=route,
                experiment=self._experiment,
            )

    def values(self, req: DayAxisRequest, *, scope=None) -> DailyMetricValues:

        req = replace(req, experiment=self._experiment)
        scope = _day_axis_scope(req) if scope is None else scope
        route = self._route()
        validate_day_axis(
            req,
            src=self._src,
            design=self._design,
            plan=self._plan,
            route=route,
            experiment=self._experiment,
        )
        if self._execution_context is not None:
            context = self._execution_context
            context.validate_typed_request(req)
            context.validate_request(self._src, req.metrics, (), population=req.population)
            if req.grain == "asof" and isinstance(self._design, Encouragement):
                from increment._evidence_types import ComplianceSeriesRequest

                context.validate_typed_request(
                    ComplianceSeriesRequest(
                        design=self._design,
                        completed_windows_only=req.completed_windows_only,
                        population=req.population,
                    )
                )
            if req.dimension is not None:
                from increment._evidence_types import BreakoutIdentity

                source_name = next(
                    (
                        breakout.source
                        for breakout in getattr(self._experiment, "breakouts", ())
                        if breakout.property == req.dimension
                    ),
                    None,
                )
                context.validate_breakouts((BreakoutIdentity(req.dimension, source_name),))
            from increment.readouts._evidence import day_axis_scoped_source

            with context.borrow(source=self._src, metrics=req.metrics) as provider:
                return DayAxisReadouts(
                    src=day_axis_scoped_source(provider),
                    plan=self._plan,
                    design=self._design,
                    experiment=self._experiment,
                    daily_lift=self._daily_lift,
                    metadata_context=context,
                    scope_is_pinned=True,
                ).values(req, scope=scope)
        evidence = load_day_axis_rows(self._src, req, scope_is_pinned=self._scope_is_pinned)
        results: list[DailyMetricValue] = []
        failure_rows: list[dict[str, Any]] = []
        for evidence_slice in evidence.slices:
            raw_rows = _fill_triggered_early_look_rows(
                evidence_slice.rows,
                req=req,
                metrics=evidence_slice.metrics,
                experiment=self._experiment or evidence_slice.experiment,
                source=self._src,
                observation_edges=evidence_slice.observation_edges,
                source_name=evidence_slice.source_name,
            )
            day_values = _run_daily_values(
                summary=raw_rows,
                metrics=list(evidence_slice.metrics),
                dimension=evidence_slice.dimension,
                source=evidence_slice.source_name,
                view=evidence_slice.view,
            )
            results.extend(_stamp_triggered_cell_failures(day_values, raw_rows, req))
            failure_rows.extend(raw_rows)
        if any(getattr(row, "decision_scope_complete", None) is False for row in results):
            results = [
                row.model_copy(
                    update={
                        "decision_scope_complete": False,
                        "decision_scope_reason_code": "readout.scope.decision_incomplete",
                        "decision_scope_reason_context": {"reason": "triggered_cell_unavailable"},
                    }
                )
                if hasattr(row, "decision_scope_complete")
                else row
                for row in results
            ]
        results = [
            row.model_copy(update={"analysis_population": req.population}) for row in results
        ]
        identity_rows = tuple(results)
        results = _fill_daily_domain_gaps(results, req)
        return _scope_day_axis_rows(
            _order_day_axis_rows(results, req),
            req,
            source=self._src,
            route=route,
            plan=self._plan,
            design=self._design,
            execution_context=self._metadata_context,
            identity_rows=identity_rows,
        )

    def lift(
        self,
        req: DayAxisRequest,
        *,
        decision_method: Method | _Unset,
        sensitivity_methods: Sequence[Method] | _Unset,
        prior: Prior | None | _Unset,
        scope=None,
        options: LiftOptions | None = None,
    ) -> DailyLiftEstimates:
        (rows,) = self._lift(
            req,
            None,
            decision_method=decision_method,
            sensitivity_methods=sensitivity_methods,
            prior=prior,
            scope=scope,
            options=options,
        )
        return rows

    def lift_selections(
        self,
        req: DayAxisRequest,
        selections: Sequence[Sequence[Metric]],
        *,
        decision_method: Method | _Unset,
        sensitivity_methods: Sequence[Method] | _Unset,
        prior: Prior | None | _Unset,
        options: LiftOptions | None = None,
    ) -> tuple[DailyLiftEstimates, ...]:
        """Each selection of ``req``'s metrics answered as its own request, from one read.

        ``req`` is validated as a whole, its evidence acquired once and each metric estimated
        alone, as a request for that metric alone estimates it. Each selection's rows are then
        stamped, ordered and scoped with that selection's own request and options, so they
        carry the source snapshot and families a read of the selection alone carries.
        """
        return self._lift(
            req,
            tuple(tuple(selection) for selection in selections),
            decision_method=decision_method,
            sensitivity_methods=sensitivity_methods,
            prior=prior,
            options=options,
        )

    def _lift(  # noqa: PLR0915
        self,
        req: DayAxisRequest,
        selections: tuple[tuple[Metric, ...], ...] | None,
        *,
        decision_method: Method | _Unset,
        sensitivity_methods: Sequence[Method] | _Unset,
        prior: Prior | None | _Unset,
        scope=None,
        options: LiftOptions | None = None,
        selection_options: tuple[LiftOptions, ...] | None = None,
    ) -> tuple[DailyLiftEstimates, ...]:
        req = replace(req, experiment=self._experiment)
        scope = _day_axis_scope(req) if scope is None else scope
        route = self._route()
        from increment._analysis_config import DAY_AXIS_ROUTES, validate_scalar_route

        _, requested_estimands, encouragement_design = validate_lift_request(
            req,
            src=self._src,
            design=self._design,
            plan=self._plan,
            route=route,
            experiment=self._experiment,
        )
        opts = options or LiftOptions.resolve(
            self._src,
            req.metrics,
            decision_method=decision_method,
            sensitivity_methods=sensitivity_methods,
            prior=prior,
            alpha=self._plan.alpha,
        )
        if selections is not None and selection_options is None:
            selection_options = tuple(
                LiftOptions.resolve(
                    self._src,
                    selection,
                    decision_method=decision_method,
                    sensitivity_methods=sensitivity_methods,
                    prior=prior,
                    alpha=self._plan.alpha,
                )
                for selection in selections
            )
        if self._execution_context is not None:
            context = self._execution_context
            if requested_estimands == ("compliance",) and req.dimension is None:
                context.validate_source(self._src)
            context.validate_typed_request(req)
            if requested_estimands != ("compliance",) or req.dimension is not None:
                context.validate_request(
                    self._src, req.metrics, opts.configs, population=req.population
                )
            if req.dimension is not None:
                from increment._evidence_types import BreakoutIdentity

                source_name = next(
                    (
                        breakout.source
                        for breakout in getattr(self._experiment, "breakouts", ())
                        if breakout.property == req.dimension
                    ),
                    None,
                )
                context.validate_breakouts((BreakoutIdentity(req.dimension, source_name),))
            from increment.readouts._evidence import day_axis_scoped_source

            with context.borrow(
                source=self._src, metrics=req.metrics, configs=opts.configs
            ) as provider:
                return DayAxisReadouts(
                    src=day_axis_scoped_source(provider),
                    plan=self._plan,
                    design=self._design,
                    experiment=self._experiment,
                    daily_lift=self._daily_lift,
                    metadata_context=context,
                    scope_is_pinned=True,
                )._lift(
                    req,
                    selections,
                    decision_method=decision_method,
                    sensitivity_methods=sensitivity_methods,
                    prior=prior,
                    scope=scope,
                    options=opts,
                    selection_options=selection_options,
                )
        if req.grain == "asof" and getattr(self._plan.inference, "registration", None) is not None:
            # A registered checkpoint read answers one request; selections are read one by one.
            assert selections is None
            from increment.breakout.estimates import daily_sequential_projection

            asof_policy = self._plan.view_policies.for_view(
                "asof", mechanism=getattr(self._design, "mechanism", None), segmented=False
            )
            correction = normalize_display_correction(asof_policy.correction)
            checkpoint_advisories: dict[CellKey, tuple[ReadoutAdvisory, ...]] = {}
            unrequested: list[Any] = []
            checkpoint: list[Any] = []
            rows = readouts.asof_lift(
                self._src,
                metrics=[m.name for m in req.metrics],
                estimands=req.estimands,
                decision_method=decision_method,
                sensitivity_methods=sensitivity_methods,
                prior=prior,
                completed_windows_only=req.completed_windows_only,
                _population=req.population,
                _cell_advisories=checkpoint_advisories,
                _unrequested=unrequested,
                _checkpoint=checkpoint,
            )
            source_by_dimension = {
                breakout.property: breakout.source
                for breakout in getattr(self._experiment, "breakouts", ())
            }
            projected, unrequested_projected = (
                daily_sequential_projection(
                    selected,
                    correction=correction,
                    source_by_dimension=source_by_dimension,
                )
                for selected in (rows, unrequested)
            )
            return (
                _scope_day_axis_rows(
                    _order_day_axis_rows(projected, req),
                    req,
                    source=self._src,
                    route=route,
                    plan=self._plan,
                    configs=self._src.context.configs,
                    design=self._design,
                    execution_context=self._metadata_context,
                    scope=scope,
                    family_cells=tuple(CellKey.from_row(row) for row in unrequested_projected),
                    checkpoint_accounting=checkpoint[0] if checkpoint else None,
                    advisories=carried_advisories(
                        checkpoint_advisories, zip(rows, projected, strict=True)
                    ),
                ),
            )
        for roles in opts.by_metric.values():
            _validate_methods(list(roles.methods))
        for name, roles in opts.by_metric.items():
            check_method_covariates(self._src, name, roles.methods)
        if req.caller == "run_asof_lift":
            validate_readout_inference(
                ReadoutRequest.from_source(
                    self._src,
                    metrics=list(req.metrics),
                    configs=opts.configs,
                    view="asof",
                    grain="asof",
                )
            )
        correction: str | None = None
        extra: dict[str, Any] = {
            "design": encouragement_design if req.grain == "asof" else None,
            "estimands": (
                tuple(name for name in requested_estimands if name not in ("compliance", "late"))
                if req.grain == "daily"
                else requested_estimands
            ),
        }
        if req.grain == "asof":
            policy = self._plan.view_policies.for_view(
                "asof",
                mechanism=getattr(self._design, "mechanism", None),
                segmented=req.dimension is not None,
            )
            correction = normalize_display_correction(policy.correction)
            inference = _sequential_inference(self._plan)
            _validate_encouragement_asof_inference(
                list(req.metrics),
                cast(Any, self._design),
                inference=inference,
                completed_windows_only=req.completed_windows_only,
                method=req.caller,
            )
            extra = {
                "design": encouragement_design,
                "inference": inference,
                "estimands": requested_estimands,
                "correction": correction,
            }
        else:
            _validate_daily_inference(_sequential_inference(self._plan), method=req.caller)
        scalar_evidence = evidence_provider(self._src).evidence.scalar
        validate_scalar_route(
            opts.configs,
            route=DAY_AXIS_ROUTES[req.caller],
            representation=(
                "registered"
                if getattr(self._plan.inference, "registration", None) is not None
                else "implicit"
            ),
            registered_plan=self._plan,
            design=self._design,
            covariate_moments_available=(
                scalar_evidence is None
                or scalar_evidence.covariate_grains is None
                or req.grain in scalar_evidence.covariate_grains
            ),
        )
        design_compliance, compliance_by_date = _compliance_readouts(
            req, encouragement_design, requested_estimands, extra, self._src
        )
        compliance_only = (
            encouragement_design is not None
            and requested_estimands == ("compliance",)
            and req.dimension is None
        )
        control_group = getattr(self._design, "control_group", None)
        results: list[DailyLiftEstimate] = []
        failure_rows: list[dict[str, Any]] = []
        effective_plan = self._plan
        if req.population == "triggered":
            from increment.plan import with_unassigned_procedures

            effective_plan = with_unassigned_procedures(
                self._plan, req.metrics, design=self._design
            )
        evidence = None
        evidence_slices = ()
        if not compliance_only:
            covariate_metrics = frozenset(
                metric.name for metric in req.metrics if opts.needs_covariate(metric)
            )
            evidence = load_day_axis_rows(
                self._src,
                replace(
                    req,
                    experiment=self._experiment,
                    covariate_metrics=covariate_metrics,
                ),
                scope_is_pinned=self._scope_is_pinned,
            )
            evidence_slices = evidence.slices
        advisories: dict[CellKey, tuple[ReadoutAdvisory, ...]] = {}
        for evidence_slice in evidence_slices:
            for part in (evidence_slice,) if selections is None else _metric_slices(evidence_slice):
                raw_rows = _fill_triggered_early_look_rows(
                    part.rows,
                    req=req,
                    metrics=part.metrics,
                    experiment=self._experiment or part.experiment,
                    source=self._src,
                    observation_edges=part.observation_edges,
                    source_name=part.source_name,
                )
                names = {m.name for m in part.metrics}
                kwargs = opts.daily_lift_kwargs()
                kwargs["methods_by_metric"] = {
                    n: v for n, v in kwargs["methods_by_metric"].items() if n in names
                }
                kwargs["prior_by_metric"] = {
                    n: v for n, v in kwargs["prior_by_metric"].items() if n in names
                }
                kwargs["method_roles_by_metric"] = {
                    n: v for n, v in kwargs["method_roles_by_metric"].items() if n in names
                }
                if not (req.grain == "daily" and requested_estimands == ("compliance",)):
                    results.extend(
                        _estimate_day_axis_lift_slice(
                            self._daily_lift,
                            raw_rows,
                            part,
                            req,
                            kwargs,
                            extra,
                            control_group,
                            requested_estimands,
                            effective_plan,
                            self._design,
                            advisories,
                        )
                    )
                failure_rows.extend(raw_rows)
        arm_roster = (
            _triggered_group_roster(self._src, self._experiment)
            if self._experiment is not None and (req.metrics or design_compliance)
            else []
        )
        from increment.estimation.multiplicity import stamp_multiplicity_status

        requests = (
            ((req, opts),)
            if selections is None
            else tuple(
                (replace(req, metrics=selection), chosen)
                for selection, chosen in zip(
                    selections, cast("tuple[LiftOptions, ...]", selection_options), strict=True
                )
            )
        )
        collections: list[DailyLiftEstimates] = []
        for selection_req, selection_opts in requests:
            selected = {metric.name for metric in selection_req.metrics}
            selection_results = [
                row for row in results if selections is None or row.metric in selected
            ]
            _append_compliance_rows(
                selection_results,
                compliance_by_date,
                enabled=design_compliance,
                req=selection_req,
                design=encouragement_design,
                control_group=control_group,
                requested_estimands=requested_estimands,
                plan=self._plan,
                arm_roster=arm_roster,
            )
            estimated = _stamp_triggered_cell_failures(
                selection_results,
                [
                    row
                    for row in failure_rows
                    if selections is None or str(row.get("metric")) in selected
                ],
                selection_req,
                control_group=control_group,
            )
            populated = [
                row.model_copy(update={"analysis_population": req.population}) for row in estimated
            ]
            identity_rows = tuple(populated)
            collections.append(
                _scope_day_axis_rows(
                    _order_day_axis_rows(
                        stamp_multiplicity_status(
                            _fill_daily_domain_gaps(populated, selection_req),
                            correction=correction,
                        ),
                        selection_req,
                    ),
                    selection_req,
                    source=self._src,
                    route=route,
                    plan=self._plan,
                    configs=selection_opts.configs,
                    design=self._design,
                    execution_context=self._metadata_context,
                    identity_rows=identity_rows,
                    advisories=carried_advisories(
                        advisories, zip(estimated, identity_rows, strict=True)
                    ),
                )
            )
        return tuple(collections)


def require_arm_state(
    binding: SourceBinding,
    method: str,
    *,
    population: Literal["assigned", "triggered"] = "assigned",
) -> SourceBinding:
    """Refuse switchback evidence, naming the triggered route when one was requested."""
    if binding.state.family != "arm_moments" and population == "triggered":
        refuse(
            _TRIGGER_UNSUPPORTED,
            method=method,
            experiment="<unknown>",
            trigger=None,
            route=(
                "switchback" if binding.state.family == "contrast" else source_route(binding.source)
            ),
            supported_sources=("from_definitions", "from_unit_day_artifact"),
        )
    return _require_arm_binding(binding, method)


def _daily_lift(binding: SourceBinding, **kwargs: Any) -> DailyLiftEstimates:
    """Day-axis lift boundary: always supply an effective compiled plan.

    Call-time Metric objects absent from the analysis plan receive locally
    compiled unassigned procedures at the plan's alpha, matching the method/prior
    defaults already resolved for them.
    """
    from increment.breakout.estimates import run_daily_lift as _run_daily_lift_estimates
    from increment.plan import with_unassigned_procedures

    plan = with_unassigned_procedures(
        binding.plan, cast("Sequence[Metric]", kwargs["metrics"]), design=binding.design
    )
    return _run_daily_lift_estimates(plan=plan, **kwargs)


def day_axis_readouts(binding: SourceBinding, execution_context=None) -> DayAxisReadouts:
    """The day-axis reader over this binding's source, plan and design."""
    return DayAxisReadouts(
        src=binding.source,
        plan=binding.plan,
        design=binding.design,
        experiment=_arm_experiment(binding),
        daily_lift=partial(_daily_lift, binding),
        execution_context=execution_context,
    )


def _validate_day_axis_before_context(
    binding: SourceBinding, req: DayAxisRequest, execution_context=None
) -> None:
    source = binding.source
    if day_axis_requires_preflight(source, req, execution_active=execution_context is not None):
        validate = validate_lift_request if req.caller.endswith("_lift") else validate_day_axis
        validate(
            req,
            src=source,
            design=binding.design,
            plan=binding.plan,
            route=day_axis_route(source),
            experiment=_arm_experiment(binding),
        )


def _run_day_axis_values(
    binding: SourceBinding,
    req: DayAxisRequest,
    execution_context=None,
    *,
    coherence: Literal["captured", "live"] = "captured",
) -> DailyMetricValues:
    _validate_day_axis_before_context(binding, req, execution_context)
    return run_standalone_day_axis_values(
        binding,
        req,
        execution_context,
        day_axis=partial(day_axis_readouts, binding),
        coherence=coherence,
    )


def _day_axis_lift(
    binding: SourceBinding,
    req: DayAxisRequest,
    execution_context,
    *,
    decision_method: Method | _Unset,
    sensitivity_methods: Sequence[Method] | _Unset,
    prior: Prior | None | _Unset,
    coherence: Literal["captured", "live"],
    selections: Sequence[Sequence[Metric]] | None = None,
) -> tuple[DailyLiftEstimates, ...]:
    """``req``'s lift, or each of ``selections`` of its metrics from one read of ``req``."""
    _validate_day_axis_before_context(binding, req, execution_context)
    if execution_context is None:
        answered = run_standalone_day_axis_lift(
            binding,
            req,
            day_axis=partial(day_axis_readouts, binding),
            decision_method=decision_method,
            sensitivity_methods=sensitivity_methods,
            prior=prior,
            coherence=coherence,
            selections=selections,
        )
        return (answered,) if selections is None else answered
    reader = day_axis_readouts(binding, execution_context)
    options = reader.resolve_lift_options(
        req.metrics,
        decision_method=decision_method,
        sensitivity_methods=sensitivity_methods,
        prior=prior,
    )
    if selections is not None:
        return reader.lift_selections(
            req,
            selections,
            decision_method=decision_method,
            sensitivity_methods=sensitivity_methods,
            prior=prior,
            options=options,
        )
    return (
        reader.lift(
            req,
            decision_method=decision_method,
            sensitivity_methods=sensitivity_methods,
            prior=prior,
            options=options,
        ),
    )


def run_daily(
    binding: SourceBinding,
    *,
    metrics: Sequence[str | Metric] | None = None,
    dimension: str | None = None,
    exploratory_metrics: Sequence[str] | None = None,
    population: Literal["assigned", "triggered"] = "assigned",
    coherence: Literal["captured", "live"] = "captured",
) -> DailyMetricValues:
    """Per-day absolute metric values, optionally broken out by one declared dimension."""
    execution_context = current_execution_context()
    added = select_exploratory(binding, exploratory_metrics, caller="run_daily")
    require_arm_state(binding, "run_daily")
    selected = select_day_axis_metrics(binding, metrics, caller="run_daily", added=added)
    req = DayAxisRequest(
        caller="run_daily",
        grain="daily",
        metrics=tuple(selected),
        dimension=dimension,
        population=population,
        declared_dimensions=declared_day_axis_dimensions(
            declared_evidence(binding.source), _arm_experiment(binding)
        ),
    )
    rows = _run_day_axis_values(binding, req, execution_context, coherence=coherence)
    rows._default_backend = binding.input_backend
    rows._envelope_view = "daily"
    return rows


def run_daily_lift(
    binding: SourceBinding,
    *,
    decision_method: Method | _Unset = UNSET,
    sensitivity_methods: Sequence[Method] | _Unset = UNSET,
    prior: Prior | None | _Unset = UNSET,
    metrics: Sequence[str | Metric] | None = None,
    estimands: Sequence[str] | None = None,
    dimension: str | None = None,
    population: Literal["assigned", "triggered"] = "assigned",
    coherence: Literal["captured", "live"] = "captured",
) -> DailyLiftEstimates:
    """Per-day relative lift estimates, optionally broken out by one declared dimension."""
    execution_context = current_execution_context()
    require_arm_state(binding, "run_daily_lift", population=population)
    selected = select_day_axis_metrics(binding, metrics, caller="run_daily_lift")
    req = DayAxisRequest(
        caller="run_daily_lift",
        grain="daily",
        metrics=tuple(selected),
        dimension=dimension,
        estimands=tuple(estimands) if estimands is not None else None,
        population=population,
        declared_dimensions=declared_day_axis_dimensions(
            declared_evidence(binding.source), _arm_experiment(binding)
        ),
    )
    (rows,) = _day_axis_lift(
        binding,
        req,
        execution_context,
        decision_method=decision_method,
        sensitivity_methods=sensitivity_methods,
        prior=prior,
        coherence=coherence,
    )
    rows._default_backend = binding.input_backend
    rows._envelope_view = "daily"
    return rows


def run_asof(
    binding: SourceBinding,
    *,
    metrics: Sequence[str | Metric] | None = None,
    dimension: str | None = None,
    completed_windows_only: bool = False,
    exploratory_metrics: Sequence[str] | None = None,
    population: Literal["assigned", "triggered"] = "assigned",
    coherence: Literal["captured", "live"] = "captured",
) -> DailyMetricValues:
    """Per-day absolute metric values as of each day, optionally by one dimension."""
    execution_context = current_execution_context()
    added = select_exploratory(binding, exploratory_metrics, caller="run_asof")
    require_arm_state(binding, "run_asof")
    selected = select_day_axis_metrics(binding, metrics, caller="run_asof", added=added)
    req = DayAxisRequest(
        caller="run_asof",
        grain="asof",
        metrics=tuple(selected),
        dimension=dimension,
        completed_windows_only=completed_windows_only,
        population=population,
        declared_dimensions=declared_day_axis_dimensions(
            declared_evidence(binding.source), _arm_experiment(binding)
        ),
    )
    rows = _run_day_axis_values(binding, req, execution_context, coherence=coherence)
    rows._default_backend = binding.input_backend
    rows._envelope_completion_policy = completed_windows_only
    rows._envelope_view = "asof"
    return rows


def run_asof_lift(
    binding: SourceBinding,
    *,
    decision_method: Method | _Unset = UNSET,
    sensitivity_methods: Sequence[Method] | _Unset = UNSET,
    prior: Prior | None | _Unset = UNSET,
    metrics: Sequence[str | Metric] | None = None,
    dimension: str | None = None,
    estimands: Sequence[str] | None = None,
    completed_windows_only: bool = False,
    exploratory_metrics: Sequence[str] | None = None,
    population: Literal["assigned", "triggered"] = "assigned",
    coherence: Literal["captured", "live"] = "captured",
) -> DailyLiftEstimates:
    """As-of relative lift history, or a registered sequential checkpoint."""
    execution_context = current_execution_context()
    added = select_exploratory(binding, exploratory_metrics, caller="run_asof_lift")
    require_arm_state(binding, "run_asof_lift", population=population)
    selected = select_day_axis_metrics(binding, metrics, caller="run_asof_lift", added=added)
    req = DayAxisRequest(
        caller="run_asof_lift",
        grain="asof",
        metrics=tuple(selected),
        dimension=dimension,
        completed_windows_only=completed_windows_only,
        estimands=tuple(estimands) if estimands is not None else None,
        population=population,
        declared_dimensions=declared_day_axis_dimensions(
            declared_evidence(binding.source), _arm_experiment(binding)
        ),
    )
    asof_policy = binding.plan.view_policies.for_view(
        "asof",
        mechanism=getattr(binding.design, "mechanism", None),
        segmented=dimension is not None,
    )
    (lift_rows,) = _day_axis_lift(
        binding,
        req,
        execution_context,
        decision_method=decision_method,
        sensitivity_methods=sensitivity_methods,
        prior=prior,
        coherence=coherence,
    )
    rows = stamp_exploratory(
        lift_rows, added, correction=normalize_display_correction(asof_policy.correction)
    )
    rows._default_backend = binding.input_backend
    rows._envelope_completion_policy = completed_windows_only
    rows._envelope_view = "asof"
    return rows


def run_asof_lift_together_and_alone(
    binding: SourceBinding,
    *,
    metrics: Sequence[str],
    dimension: str | None = None,
    completed_windows_only: bool = False,
    population: Literal["assigned", "triggered"] = "assigned",
) -> tuple[DailyLiftEstimates, ...]:
    """``run_asof_lift`` of ``metrics`` together, then of each metric alone, from one read.

    The collections equal ``run_asof_lift(binding, metrics=metrics, ...)`` followed by
    ``run_asof_lift(binding, metrics=[name], ...)`` for each name in order: one read acquires
    the evidence and estimates each metric once, and each selection is scoped as its own
    request. A refusal of the joint request is raised before anything is read. A registered
    sequential plan answers each selection from its own checkpoint read.
    """
    names = list(metrics)
    if getattr(binding.plan.inference, "registration", None) is not None:
        return tuple(
            run_asof_lift(
                binding,
                metrics=selection,
                dimension=dimension,
                completed_windows_only=completed_windows_only,
                population=population,
            )
            for selection in (names, *([name] for name in names))
        )
    execution_context = current_execution_context()
    require_arm_state(binding, "run_asof_lift", population=population)
    selected = select_day_axis_metrics(binding, names, caller="run_asof_lift")
    req = DayAxisRequest(
        caller="run_asof_lift",
        grain="asof",
        metrics=tuple(selected),
        dimension=dimension,
        completed_windows_only=completed_windows_only,
        population=population,
        declared_dimensions=declared_day_axis_dimensions(
            declared_evidence(binding.source), _arm_experiment(binding)
        ),
    )
    collections = _day_axis_lift(
        binding,
        req,
        execution_context,
        decision_method=UNSET,
        sensitivity_methods=UNSET,
        prior=UNSET,
        coherence="captured",
        selections=(req.metrics, *((metric,) for metric in req.metrics)),
    )
    for rows in collections:
        rows._default_backend = binding.input_backend
        rows._envelope_completion_policy = completed_windows_only
        rows._envelope_view = "asof"
    return collections
