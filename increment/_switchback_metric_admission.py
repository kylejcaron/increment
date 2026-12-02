"""Shared declaration-level admission for switchback metrics."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any, NoReturn

from increment._switchback_refusals import SWITCHBACK_METRIC
from increment.errors import refuse


def refuse_switchback_metric(*, message: str, **context: object) -> NoReturn:
    refuse(SWITCHBACK_METRIC, message=message, **context)


def validate_switchback_metric_admission(
    metrics: Iterable[Any],
    plan: Any,
    *,
    schedule: Any = None,
    pre_assignment_forecasts: Any = None,
    forecast_column: Callable[[Any, Any], str | None] | None = None,
    warehouse: bool = False,
) -> dict[str, str]:
    """Reject unsupported metric, plan, and forecast declarations for switchbacks."""
    metrics = tuple(metrics)
    unsupported = [
        metric.name for metric in metrics if metric.type not in ("mean", "conversion", "ratio")
    ]
    if unsupported:
        refuse_switchback_metric(
            message=(
                "switchback metrics must be a mean, a conversion or a ratio; "
                f"unsupported metrics: {unsupported!r}"
            ),
            metrics=unsupported,
            reason="unsupported_metric_type",
        )
    if schedule is not None:
        schedule.validate_metrics(metrics)

    entries = () if plan is None else (*plan.primaries, *(plan.secondaries or ()), *plan.guardrails)
    for entry in entries:
        if isinstance(entry, str):
            continue
        if getattr(entry, "covariates", ()) or getattr(entry, "wants_cuped_multicovariate", False):
            refuse_switchback_metric(
                message=(
                    "switchback plans cannot use cuped_multicovariate or per-metric covariates; "
                    "use from_unit_summary, from_unit_panel, definitions, or a covariate "
                    "artifact for independent-unit randomized inference"
                ),
                field="covariates",
                reason="cuped_linear_construction_unsupported",
            )

    forecasts: dict[str, str] = {}
    for metric in metrics:
        measures = (metric.numerator, metric.denominator) if metric.type == "ratio" else (metric,)
        for measure in measures:
            if getattr(measure, "filters", ()):
                refuse_switchback_metric(
                    message=f"switchback metric {metric.name!r} declares measure filters that switchback aggregation does not apply",
                    metric=metric.name,
                    field="filters",
                    reason="unsupported_measure",
                )
            aggregation = getattr(measure, "aggregation", None)
            if aggregation is not None and aggregation != "sum":
                refuse_switchback_metric(
                    message=f"switchback metric {metric.name!r} declares aggregation={aggregation!r}, which switchback aggregation does not reproduce",
                    metric=metric.name,
                    field="aggregation",
                    reason="unsupported_measure",
                    route="declare aggregation: sum",
                )
        if getattr(metric, "winsorization", None) is not None:
            refuse_switchback_metric(
                message=f"switchback metric {metric.name!r} declares winsorization, which switchback aggregation does not apply",
                metric=metric.name,
                field="winsorization",
                reason="ignored_metric_option",
            )
        missing = getattr(metric, "missing", "error")
        if missing != "error" and not (schedule is not None and missing == "zero"):
            refuse_switchback_metric(
                message=f"switchback metric {metric.name!r} declares missing={missing!r}, which switchback aggregation does not apply",
                metric=metric.name,
                field="missing",
                policy=missing,
                reason="ignored_metric_option",
            )
        methods = (
            () if getattr(metric, "decision_method", None) is None else (metric.decision_method,)
        ) + tuple(getattr(metric, "sensitivity_methods", ()))
        if any(
            getattr(method, "variance_reduction", None) == "cuped_multicovariate"
            for method in methods
        ):
            refuse_switchback_metric(
                message=(
                    f"switchback metric {metric.name!r} cannot use cuped_multicovariate; "
                    "use from_unit_summary, from_unit_panel, definitions, or a covariate "
                    "artifact for independent-unit randomized inference"
                ),
                metric=metric.name,
                field="covariates",
                reason="cuped_linear_construction_unsupported",
            )
        column = (
            None
            if warehouse or forecast_column is None
            else forecast_column(metric, refuse_switchback_metric)
        )
        if column is not None:
            forecasts[metric.name] = column
        unsupported_method = getattr(metric, "decision_method", None) is not None and column is None
        if warehouse and getattr(metric, "decision_method", None) is not None:
            unsupported_method = True
        if unsupported_method or getattr(metric, "sensitivity_methods", ()):
            field = "decision_method" if unsupported_method else "sensitivity_methods"
            refuse_switchback_metric(
                message=f"switchback metric {metric.name!r} declares {field}, which switchback procedures do not apply",
                metric=metric.name,
                field=field,
                reason="ignored_metric_option",
            )
        if getattr(metric, "prior", None) is not None:
            refuse_switchback_metric(
                message=f"switchback metric {metric.name!r} declares prior, which switchback procedures do not apply",
                metric=metric.name,
                field="prior",
                reason="ignored_metric_option",
            )
    if pre_assignment_forecasts is not None and not forecasts:
        refuse_switchback_metric(
            message="A forecast frame requires a mean with Method.cuped(covariates='column').",
            field="pre_assignment_forecasts",
            reason="unused_forecasts",
        )
    if any(getattr(metric, "window_days", None) is not None for metric in metrics):
        refuse_switchback_metric(
            message="switchback metrics do not support window_days",
            field="window_days",
            reason="unsupported_metric_option",
        )
    return forecasts
