"""Plan and evaluate user comparisons over the run's prepared unit slices."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

from increment._evidence_types import EvidenceScope
from increment._interpretation import REPEATED_LOOKS_NOTE
from increment._labels import MIXED_ASSIGNMENT_LABEL, UNASSIGNED_LABEL
from increment.comparisons import (
    ComparisonRow,
    UnitComparison,
    _UnavailableRow,
    check_output,
    refuse_comparison,
    validate_comparison,
)
from increment.errors import CodedError

if TYPE_CHECKING:
    from increment._evidence_types import SequentialCaptureRequest
    from increment._source_types import EvidenceCapabilities
    from increment.kernel.context import EvidenceExecutionContext
    from increment.kernel.contracts import View
    from increment.kernel.experiment import Experiment
    from increment.semantics.models import Metric


@dataclass(frozen=True, slots=True)
class ComparisonRequest:
    """Validated, private metric-to-comparisons request carried through a run."""

    by_metric: Mapping[str, tuple[UnitComparison, ...]]

    def __init__(self, value: Mapping[str, Sequence[UnitComparison]]) -> None:
        if not isinstance(value, Mapping) or not value:
            refuse_comparison(
                "comparison.request_invalid",
                item=value,
                reason="expected a non-empty metric mapping",
            )
        copied: dict[str, tuple[UnitComparison, ...]] = {}
        for metric, items in value.items():
            if not isinstance(metric, str) or not metric or isinstance(items, (str, bytes)):
                refuse_comparison(
                    "comparison.request_invalid",
                    item=metric,
                    reason="invalid metric or empty sequence",
                )
            try:
                values = tuple(items)
            except TypeError:
                refuse_comparison(
                    "comparison.request_invalid",
                    item=items,
                    reason="comparisons must be a sequence",
                )
            if not values:
                refuse_comparison(
                    "comparison.request_invalid", item=metric, reason="empty comparison sequence"
                )
            names: set[str] = set()
            for item in values:
                validate_comparison(item)
                item_name = cast(str, item.name)
                if item_name in names:
                    refuse_comparison(
                        "comparison.request_invalid", item=item, reason="duplicate comparison name"
                    )
                names.add(item_name)
            copied[metric] = values
        object.__setattr__(self, "by_metric", MappingProxyType(copied))


def check_comparison_request(
    experiment: Experiment,
    comparisons: Mapping[str, Sequence[UnitComparison]],
    *,
    overrides: Mapping[str, object],
    declared: EvidenceCapabilities,
    capture: SequentialCaptureRequest | None,
) -> ComparisonRequest:
    """Validate a public request and refuse unsupported comparisons before reads."""
    request = ComparisonRequest(comparisons)
    declared_metrics = experiment.metrics
    effective = overrides.get("metrics")
    selected = (
        set(declared_metrics)
        if effective is None
        else {str(getattr(metric, "name", metric)) for metric in cast(Sequence[object], effective)}
    )
    exploratory = set(cast(Sequence[str], overrides.get("exploratory_metrics", ())))
    for name in request.by_metric:
        if name not in declared_metrics or name not in selected or name in exploratory:
            refuse_comparison(
                "comparison.request_invalid",
                item=name,
                reason="metric is unknown, exploratory, or outside the effective metric set",
            )

    mechanism = experiment.design.get("mechanism")
    unsupported = (
        "switchback"
        if declared.kind == "switchback"
        else "clustered"
        if "cluster" in declared.count_grains
        else str(mechanism)
        if mechanism in ("observational", "encouragement")
        else None
    )
    if unsupported is not None:
        refuse_comparison(
            "comparison.design_unsupported",
            reason=f"design {experiment.design.get('type', unsupported)!r} is not supported for independent-unit comparisons",
            design=str(experiment.design.get("type", unsupported)),
        )
    for name in request.by_metric:
        metric = cast(Mapping[str, object], declared_metrics[name])
        if (
            metric.get("type") not in ("mean", "conversion")
            or metric.get("winsorization") is not None
        ):
            refuse_comparison(
                "comparison.metric_unsupported",
                reason=f"metric {name!r} is not an unadjusted mean or conversion; use an unwinsorized mean or conversion metric",
                metric=name,
            )

    plan = experiment.analysis_context.get("plan", {})
    inference = plan.get("inference") if isinstance(plan, Mapping) else None
    inference_kind = (
        inference.get("kind")
        if isinstance(inference, Mapping)
        else getattr(inference, "kind", None)
    )
    registered_inference = (
        inference.get("registration") is not None if isinstance(inference, Mapping) else False
    )
    if (
        capture is not None
        or registered_inference
        or (inference_kind is not None and inference_kind != "fixed")
    ):
        refuse_comparison(
            "comparison.sequential_unsupported",
            reason="fixed-look comparisons are unavailable for sequential runs; remove capture and choose a fixed-look plan",
        )
    return request


@dataclass(frozen=True, slots=True)
class ComparisonPlan:
    request: ComparisonRequest
    by_view: Mapping[str, tuple[tuple[Metric, UnitComparison], ...]]
    unavailable: Mapping[str, tuple[tuple[Metric, UnitComparison, str], ...]]
    metrics: tuple[Metric, ...]
    pairs: tuple[tuple[View, EvidenceScope], ...]


def _comparison_blocking_reason(reason: str, view: View, metric_name: str, source: object) -> str:
    from increment._evidence_refusals import windowed_unit_rows

    if reason == "metric_not_selected":
        return (
            f"{view.grain} view: view does not include metric {metric_name!r}; "
            "add the metric to the view or select a view that includes it"
        )
    if reason == "windowed_metric":
        if view.grain == "total" and not windowed_unit_rows(source):
            return (
                f"{view.grain} view: source has no windowed unit rows; "
                "use an unwindowed metric or a warehouse experiment"
            )
        return (
            f"{view.grain} view: windowed metrics are not available at this grain; "
            "use an unwindowed metric or select a whole-window view"
        )
    if reason == "grain_not_requested":
        return (
            f"{view.grain} view: comparison did not request this grain; "
            "add a view at a grain the comparison allows"
        )
    if reason == "not_built":
        return (
            f"{view.grain} view: source does not provide unit rows at this grain; "
            "use a source that provides them or select a supported grain"
        )
    if reason == "segment_view":
        return f"{view.grain} view: remove segmentation or select an unsegmented view"
    return (
        f"{view.grain} view: triggered populations cannot be compared; "
        "select an assigned-population view"
    )


def plan_views(
    request: ComparisonRequest,
    source: object,
    pairs: Sequence[tuple[View, EvidenceScope]],
) -> ComparisonPlan:
    """Decide runnable views using declarations after built-in view validation."""
    from increment._evidence_refusals import unit_day_grains, windowed_unit_rows
    from increment._source_types import declared_evidence

    declaration = declared_evidence(source)
    context = cast(Any, source).context

    by_view: dict[str, tuple[tuple[Metric, UnitComparison], ...]] = {}
    unavailable: dict[str, tuple[tuple[Metric, UnitComparison, str], ...]] = {}
    metrics: dict[str, Metric] = {}
    runnable_pairs: dict[tuple[str, str], bool] = {}
    blocking_reasons: dict[tuple[str, str], list[str]] = {}
    day_grains = unit_day_grains(source)
    if not declaration.unit_rows:
        from increment._evidence_refusals import require_evidence_declaration

        require_evidence_declaration(declaration, constructor=type(source).__name__, unit_rows=True)
    requested_names = set(request.by_metric)
    metric_order = [metric.name for metric in context.metrics if metric.name in requested_names]
    for view, _ in pairs:
        view_hash = view.hash()
        runnable: list[tuple[Metric, UnitComparison]] = []
        unavailable_view: list[tuple[Metric, UnitComparison, str]] = []
        selected_names = (
            {metric.name for metric in view.metrics} if view.metrics else requested_names
        )
        for metric_name in metric_order:
            comparisons = request.by_metric[metric_name]
            if metric_name not in selected_names:
                for comparison in comparisons:
                    pair = (metric_name, cast(str, comparison.name))
                    runnable_pairs.setdefault(pair, False)
                    blocking_reasons.setdefault(pair, []).append(
                        _comparison_blocking_reason(
                            "metric_not_selected", view, metric_name, source
                        )
                    )
                continue
            metric = (
                context.metric(metric_name)
                if callable(getattr(context, "metric", None))
                else next(m for m in context.metrics if m.name == metric_name)
            )
            metrics[metric_name] = metric
            for comparison in comparisons:
                pair = (metric_name, cast(str, comparison.name))
                runnable_pairs.setdefault(pair, False)
                reason = None
                if view.view == "breakout" or view.segment:
                    reason = "segment_view"
                elif view.population == "triggered":
                    reason = "triggered_population"
                elif view.grain not in comparison.grains:
                    reason = "grain_not_requested"
                elif (
                    view.grain in ("daily", "asof")
                    and getattr(metric, "window_days", None) is not None
                ):
                    reason = "windowed_metric"
                elif view.grain in ("daily", "asof") and view.grain not in day_grains:
                    reason = "not_built"
                elif (
                    view.grain == "total"
                    and getattr(metric, "window_days", None) is not None
                    and not windowed_unit_rows(source)
                ):
                    reason = "windowed_metric"
                if reason is None:
                    runnable.append((metric, comparison))
                    runnable_pairs[pair] = True
                else:
                    unavailable_view.append((metric, comparison, reason))
                    detail = _comparison_blocking_reason(reason, view, metric_name, source)
                    blocking_reasons.setdefault(pair, []).append(detail)
        by_view[view_hash] = tuple(runnable)
        unavailable[view_hash] = tuple(unavailable_view)
    for metric_name in metric_order:
        for comparison in request.by_metric[metric_name]:
            runnable_pairs.setdefault((metric_name, cast(str, comparison.name)), False)
    unrunnable = next((pair for pair, runnable in runnable_pairs.items() if not runnable), None)
    if unrunnable is not None:
        metric_name, comparison_name = unrunnable
        details = "; ".join(blocking_reasons.get(unrunnable, ()))
        refuse_comparison(
            "comparison.no_runnable_view",
            reason=(
                f"metric {metric_name!r}, comparison {comparison_name!r} has no runnable view: "
                f"{details or 'no selected view is compatible'}"
            ),
            metric=metric_name,
            comparison=comparison_name,
        )
    return ComparisonPlan(
        request,
        MappingProxyType(by_view),
        MappingProxyType(unavailable),
        tuple(metrics.values()),
        tuple(pairs),
    )


def evaluate_comparisons(  # noqa: PLR0915
    context: EvidenceExecutionContext,
    source: object,
    plan: ComparisonPlan,
) -> tuple[ComparisonRow, ...]:
    """Acquire and evaluate each comparison inside the existing run capture."""
    import narwhals.stable.v2 as nw

    from increment._evidence_loaders import load_unit_slices
    from increment._evidence_types import CountsRequest
    from increment.readouts._evidence import load_counts
    from increment.readouts._run_acquisition import RunAcquisitionOwner

    context.validate_request(source, plan.metrics, (), population="assigned")
    result: list[ComparisonRow] = []
    slice_order: dict[tuple[str, object], int] = {}
    with context.borrow(source=source, metrics=plan.metrics) as scoped:
        loader = RunAcquisitionOwner.loader_for(scoped)
        design = cast(Any, loader.context).design
        control = str(design.control_group)
        allocation = getattr(design, "allocation", None)
        roster = tuple(str(arm) for arm in allocation) if allocation is not None else ()
        if not roster:
            roster = tuple(
                sorted(
                    str(arm)
                    for arm in load_counts(loader, CountsRequest(kind="assignment")).counts
                    if arm is not None and arm not in {UNASSIGNED_LABEL, MIXED_ASSIGNMENT_LABEL}
                )
            )
        if control not in roster:
            roster = (control, *roster)
        treatments = tuple(arm for arm in roster if arm != control)
        for view, _scope in plan.pairs:
            view_hash = view.hash()
            for metric, comparison, reason in plan.unavailable[view_hash]:
                result.extend(
                    ComparisonRow(
                        metric=metric.name,
                        comparison=cast(str, comparison.name),
                        view_hash=view_hash,
                        view="breakout" if view.view == "breakout" else view.grain,
                        segment=_segment_label(view),
                        population=view.population,
                        ds=None,
                        control=control,
                        treatment=arm,
                        n_control=None,
                        n_treatment=None,
                        estimate=None,
                        lower=None,
                        upper=None,
                        level=None,
                        p_value=None,
                        multiplicity_status="exploratory_unadjusted",
                        notes=REPEATED_LOOKS_NOTE if view.grain in ("daily", "asof") else None,
                        unavailable_reason=reason,
                        detail=None,
                    )
                    for arm in treatments
                )
            metric_comparisons: dict[str, tuple[Metric, list[UnitComparison]]] = {}
            for metric, comparison in plan.by_view[view_hash]:
                metric_comparisons.setdefault(metric.name, (metric, []))[1].append(comparison)
            for metric, comparisons in metric_comparisons.values():
                for slice_index, unit_slice in enumerate(
                    load_unit_slices(loader, metric, view.grain)
                ):
                    rows = unit_slice.units
                    grouped_counts = rows.group_by("group_id").agg(nw.len().alias("__n__"))
                    counts = {
                        str(row["group_id"]): int(row["__n__"])
                        for row in grouped_counts.iter_rows(named=True)
                    }
                    n_control = counts.get(control, 0)
                    available = tuple(arm for arm in treatments if counts.get(arm, 0))
                    ds = unit_slice.ds
                    if isinstance(ds, str):
                        try:
                            ds = datetime.fromisoformat(ds)
                        except ValueError:
                            pass
                    elif isinstance(ds, date) and not isinstance(ds, datetime):
                        ds = datetime.combine(ds, time.min)
                    if ds is not None:
                        slice_order.setdefault((view_hash, ds), slice_index)
                    for comparison in comparisons:
                        common = {
                            "metric": metric.name,
                            "comparison": comparison.name,
                            "view_hash": view_hash,
                            "view": "breakout" if view.view == "breakout" else view.grain,
                            "segment": _segment_label(view),
                            "population": view.population,
                            "ds": ds,
                            "control": control,
                            "multiplicity_status": "exploratory_unadjusted",
                            "notes": REPEATED_LOOKS_NOTE
                            if view.grain in ("daily", "asof")
                            else None,
                        }
                        if not n_control:
                            result.extend(
                                ComparisonRow(
                                    **cast(Any, common),
                                    treatment=arm,
                                    n_control=0,
                                    n_treatment=counts.get(arm, 0),
                                    estimate=None,
                                    lower=None,
                                    upper=None,
                                    level=None,
                                    p_value=None,
                                    unavailable_reason="empty_control",
                                    detail=None,
                                )
                                for arm in treatments
                            )
                            continue
                        if not available:
                            result.extend(
                                ComparisonRow(
                                    **cast(Any, common),
                                    treatment=arm,
                                    n_control=n_control,
                                    n_treatment=0,
                                    estimate=None,
                                    lower=None,
                                    upper=None,
                                    level=None,
                                    p_value=None,
                                    unavailable_reason="empty_arm",
                                    detail=None,
                                )
                                for arm in treatments
                            )
                            continue
                        call_context = {
                            "metric": metric.name,
                            "view_hash": view_hash,
                            "ds": ds,
                            "comparison": comparison.name,
                        }
                        try:
                            output = comparison.evaluate(
                                rows, control=control, treatments=available
                            )
                        except CodedError as error:
                            if error.code != "comparison.request_invalid" or error.context.get(
                                "item"
                            ) not in {"ComparisonResult", "ComparisonUnavailable"}:
                                raise
                            try:
                                refuse_comparison(
                                    "comparison.result_invalid",
                                    reason="evaluate constructed an invalid result value",
                                    **call_context,
                                    treatment=available,
                                )
                            except CodedError as refusal:
                                raise refusal from error
                        except Exception as error:
                            try:
                                refuse_comparison(
                                    "comparison.evaluate_failed",
                                    reason=type(error).__name__,
                                    **call_context,
                                    treatment=available,
                                )
                            except CodedError as refusal:
                                raise refusal from error
                        if not isinstance(output, Mapping):
                            refuse_comparison(
                                "comparison.result_invalid",
                                reason="evaluate must return a mapping",
                                **call_context,
                                treatment=None,
                            )
                        checked = check_output(
                            output,
                            treatments=available,
                            context={
                                **call_context,
                                "treatment": tuple(
                                    key if isinstance(key, str) else type(key).__qualname__
                                    for key in output
                                ),
                            },
                        )
                        for arm in treatments:
                            item = checked.get(arm)
                            if item is None:
                                values = {
                                    "estimate": None,
                                    "lower": None,
                                    "upper": None,
                                    "level": None,
                                    "p_value": None,
                                    "unavailable_reason": "empty_arm",
                                    "detail": None,
                                }
                            elif isinstance(item, _UnavailableRow):
                                values = {
                                    "estimate": None,
                                    "lower": None,
                                    "upper": None,
                                    "level": None,
                                    "p_value": None,
                                    "unavailable_reason": item.reason,
                                    "detail": item.detail,
                                }
                            else:
                                values = {
                                    "estimate": item.estimate,
                                    "lower": item.lower,
                                    "upper": item.upper,
                                    "level": item.level,
                                    "p_value": item.p_value,
                                    "unavailable_reason": None,
                                    "detail": None,
                                }
                            result.append(
                                ComparisonRow(
                                    **cast(Any, common),
                                    treatment=arm,
                                    n_control=n_control,
                                    n_treatment=counts.get(arm, 0),
                                    **values,
                                )
                            )
    return _ordered_rows(result, plan, roster, slice_order=slice_order)


def _ordered_rows(
    result: list[ComparisonRow],
    plan: ComparisonPlan,
    roster: tuple[str, ...],
    *,
    slice_order: Mapping[tuple[str, object], int] | None = None,
) -> tuple[ComparisonRow, ...]:
    """Return rows in the public comparison ordering contract."""
    view_order = {view.hash(): index for index, (view, _) in enumerate(plan.pairs)}
    metric_order = {metric.name: index for index, metric in enumerate(plan.metrics)}
    comparison_order: dict[tuple[str, str, str], int] = {}
    for view, _scope in plan.pairs:
        view_hash = view.hash()
        for metric in plan.metrics:
            for index, comparison in enumerate(plan.request.by_metric[metric.name]):
                comparison_order[(view_hash, metric.name, cast(str, comparison.name))] = index
    treatment_order = {str(arm): index for index, arm in enumerate(roster)}
    day_order = slice_order or {}
    result.sort(
        key=lambda row: (
            view_order[row.view_hash],
            metric_order[row.metric],
            (0,) if row.ds is None else (1, day_order.get((row.view_hash, row.ds), row.ds)),
            comparison_order[(row.view_hash, row.metric, row.comparison)],
            treatment_order.get(row.treatment, len(treatment_order)),
        )
    )
    return tuple(result)


def _segment_label(view: View) -> str | None:
    """Encode the declared segment properties on rows for segmented views."""
    return ",".join(item.property for item in view.segment) or None
