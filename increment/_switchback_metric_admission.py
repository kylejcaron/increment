"""Shared declaration-level admission for switchback metrics."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any, NoReturn

from increment._switchback_refusals import SWITCHBACK_METRIC
from increment.errors import refuse


def refuse_switchback_metric(*, message: str, **context: object) -> NoReturn:
    refuse(SWITCHBACK_METRIC, message=message, **context)


# Fields only a CupedCovariateBinding sets; a plain covariate is a forecast column by name.
_BINDING_FIELDS = ("property", "source", "measure")


def forecast_column_for(
    metric_name: str,
    metric_type: str | None,
    method: Any,
    reject: Callable[..., NoReturn],
    *,
    covariates_field: str = "covariates",
) -> str | None:
    """Return the forecast column a CUPED method adjusts by, or None when not CUPED.

    Shared by the dataframe and warehouse routes so both admit the same forecast contract.
    """
    if method is None or method.variance_reduction != "cuped":
        return None
    if metric_type != "mean":
        reject(
            message=f"CUPED on this switchback requires a mean, not {metric_type!r}.",
            metric=metric_name,
            field="decision_method",
            reason="cuped_requires_mean",
        )
    if (
        method.name != "cuped"
        or method.conversion_inference != "auto"
        or getattr(method, "propensity_learner", None) is not None
        or getattr(method, "outcome_learner", None) is not None
        or getattr(method, "folds", None) is not None
        or getattr(method, "procedure", None) is not None
    ):
        reject(
            message="Declare the switchback adjustment with Method.cuped(covariates='column').",
            metric=metric_name,
            field="decision_method",
            reason="ignored_metric_option",
        )
    covariates = method.covariates
    if (
        not covariates
        or len(covariates) != 1
        or covariates[0].kind != "continuous"
        or covariates[0].missing != "refuse"
        or any(getattr(covariates[0], key, None) is not None for key in _BINDING_FIELDS)
    ):
        reject(
            message="Declare one complete numeric forecast column for switchback CUPED.",
            metric=metric_name,
            field=covariates_field,
            reason="invalid_forecast_declaration",
        )
    return covariates[0].name


def _warehouse_forecast_columns(
    entries: tuple[Any, ...], metrics: tuple[Any, ...], *, warehouse_forecasts: bool
) -> dict[str, str]:
    """Return CUPED forecast columns read from plan entries on the warehouse route.

    The declaration's ``forecasts`` relation must exist exactly when a plan entry uses CUPED.
    """
    metric_types = {metric.name: metric.type for metric in metrics}
    forecasts: dict[str, str] = {}
    for entry in entries:
        if isinstance(entry, str) or getattr(entry, "decision_method", None) is None:
            continue
        column = forecast_column_for(
            entry.metric,
            metric_types.get(entry.metric),
            entry.decision_method,
            refuse_switchback_metric,
            covariates_field="decision_method.covariates",
        )
        if column is not None:
            forecasts[entry.metric] = column
    if forecasts and not warehouse_forecasts:
        refuse_switchback_metric(
            message="CUPED on this warehouse switchback requires a forecasts relation on the design",
            field="design.forecasts",
            reason="pre_assignment_forecasts_required",
        )
    if warehouse_forecasts and not forecasts:
        refuse_switchback_metric(
            message="a forecasts relation requires a plan entry with Method.cuped(covariates='column')",
            field="design.forecasts",
            reason="unused_forecasts",
        )
    return forecasts


def validate_switchback_metric_admission(
    metrics: Iterable[Any],
    plan: Any,
    *,
    schedule: Any = None,
    pre_assignment_forecasts: Any = None,
    forecast_column: Callable[[Any, Any], str | None] | None = None,
    warehouse_forecasts: bool | None = None,
) -> dict[str, str]:
    """Reject unsupported metric, plan, and forecast declarations for switchbacks.

    ``warehouse_forecasts`` is None on the dataframe route. On the warehouse route it says
    whether the declaration carries a ``forecasts`` relation, and CUPED is read from plan entries.
    """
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
            if warehouse_forecasts is not None or forecast_column is None
            else forecast_column(metric, refuse_switchback_metric)
        )
        if column is not None:
            forecasts[metric.name] = column
        unsupported_method = getattr(metric, "decision_method", None) is not None and column is None
        if warehouse_forecasts is not None and getattr(metric, "decision_method", None) is not None:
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
    if warehouse_forecasts is not None:
        forecasts.update(
            _warehouse_forecast_columns(entries, metrics, warehouse_forecasts=warehouse_forecasts)
        )
    elif pre_assignment_forecasts is not None and not forecasts:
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
