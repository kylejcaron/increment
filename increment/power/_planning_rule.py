"""The decision rule a switchback planner judges: the one the runtime compiles from the plan."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Protocol, cast

from increment._metric_specs import MetricsArg, MetricSpec, coerce_metrics
from increment._switchback_procedures import compile_switchback_procedures
from increment._unit_cycle_references import default_unit_cycle_references
from increment.errors import InvalidRequestError
from increment.power._switchback_guards import _invalid
from increment.semantics.assignment import FixedCountOrder
from increment.semantics.models import AnalysisPlan

if TYPE_CHECKING:
    from increment.estimation.decision_types import ContrastDecisionProcedure
    from increment.semantics.assignment import SwitchbackAssignment
    from increment.semantics.models import Metric


class PlanningBaseline(Protocol):
    """What every switchback baseline declares about the design and metric it plans."""

    @property
    def assignment(self) -> SwitchbackAssignment: ...

    @property
    def metric(self) -> str: ...

    @property
    def control_group(self) -> str: ...


def _treatment_arms(assignment: SwitchbackAssignment) -> tuple[str, ...]:
    """The treatment arms a primary's level is split over; empty for one unnamed treatment."""
    sequence = assignment.sequence
    if isinstance(sequence, FixedCountOrder) and isinstance(sequence.treated_periods, dict):
        return tuple(sorted(sequence.treated_periods))
    probabilities = assignment.window_probabilities
    return () if probabilities is None else tuple(sorted(probabilities))


def _baseline_metric(baseline: PlanningBaseline) -> MetricSpec:
    """The baseline's own metric, unadjusted. Only a ratio changes the compiled rule."""
    if getattr(baseline, "metric_kind", None) == "ratio":
        return MetricSpec(
            name=baseline.metric, type="ratio", numerator="numerator", denominator="denominator"
        )
    return MetricSpec(name=baseline.metric, type="mean")


def _declared(
    baseline: PlanningBaseline, metrics: MetricsArg | Sequence[Metric] | None
) -> tuple[MetricSpec | Metric, ...]:
    """The study's metric declarations, in any form the analysis accepts.

    A bare name has no dataframe to read its type from: the pilot's own metric takes the
    pilot's kind, and any other bare name refuses.
    """
    if metrics is None:
        return (_baseline_metric(baseline),)
    if isinstance(metrics, Mapping):
        return tuple(coerce_metrics(cast("MetricsArg", metrics)))
    entries = [metrics] if isinstance(metrics, str) else list(metrics)
    untyped = [entry for entry in entries if isinstance(entry, str) and entry != baseline.metric]
    if untyped:
        _invalid(
            "plan",
            f"Metrics {untyped} are named without a type, and only the pilot's own metric "
            "has a known one.",
            field="metrics",
            value=untyped,
            reason="metric_type_required",
            route="Give each metric's type, e.g. {'orders': 'mean'}.",
        )
    typed = [_baseline_metric(baseline) if isinstance(entry, str) else entry for entry in entries]
    if any(isinstance(entry, Mapping) for entry in typed):
        return tuple(coerce_metrics(cast("MetricsArg", typed)))
    return tuple(cast("list[MetricSpec | Metric]", typed))


def _compiled(
    baseline: PlanningBaseline,
    plan: AnalysisPlan | None,
    metrics: MetricsArg | Sequence[Metric] | None,
) -> Mapping[str, ContrastDecisionProcedure]:
    if plan is not None and not isinstance(plan, AnalysisPlan):
        _invalid(
            "plan",
            "plan must be the study's AnalysisPlan.",
            field="plan",
            value=type(plan).__name__,
            reason="not_a_plan",
            route="Pass the study's AnalysisPlan, and its metric declarations as metrics=.",
        )
    declared = _declared(baseline, metrics)
    planned = next((metric for metric in declared if metric.name == baseline.metric), None)
    if planned is None:
        _invalid(
            "baseline",
            f"The study plan does not declare the baseline's metric {baseline.metric!r}.",
            field="metric",
            value=baseline.metric,
            reason="metric_not_in_plan",
            route="Plan from a baseline of a metric the study declares, or declare it in metrics=.",
        )
    # Only a window pilot may measure a ratio; a two-arm window pilot does not record its kind.
    measured = getattr(baseline, "metric_kind", "total")
    if measured is not None and (planned.type == "ratio") != (measured == "ratio"):
        _invalid(
            "plan",
            f"The plan declares {baseline.metric!r} as a {planned.type} metric, but the baseline "
            f"measured it as a {measured}.",
            field="plan",
            value=planned.type,
            reason="metric_kind_mismatch",
            metric=baseline.metric,
            route="Declare the planned metric as the pilot measured it, or plan from a matching pilot.",
        )
    route = (
        "frame"
        if metrics is None or any(isinstance(metric, MetricSpec) for metric in declared)
        else "warehouse"
    )
    try:
        return compile_switchback_procedures(
            plan,
            declared,
            baseline.assignment,
            route=route,
            treatment_arms=_treatment_arms(baseline.assignment),
        )
    except InvalidRequestError as error:
        if metrics is not None or error.code != "plan.metrics.unknown":
            raise
        unknown = sorted(cast("Iterable[str]", error.context["unknown"]))
        _invalid(
            "plan",
            f"The plan names metrics {unknown} that the planner was not given.",
            field="metrics",
            value=unknown,
            reason="plan_metrics_undeclared",
            route="Pass the study's metric declarations as metrics=.",
        )


def planning_procedure(
    baseline: PlanningBaseline,
    plan: AnalysisPlan | None,
    *,
    metrics: MetricsArg | Sequence[Metric] | None,
) -> ContrastDecisionProcedure:
    """The runtime's per-arm rule for the baseline's metric under the study's plan.

    ``plan=None`` compiles as the runtime compiles a missing plan; ``metrics=None`` declares the
    baseline's metric alone. Every declared metric counts toward the level split. A pilot measures its metric unadjusted, so the planned metric's rule carries no
    forecast column; the other metrics keep theirs.
    """
    return _planned_rule(baseline, _compiled(baseline, plan, metrics))


def _planned_rule(
    baseline: PlanningBaseline, procedures: Mapping[str, ContrastDecisionProcedure]
) -> ContrastDecisionProcedure:
    rule = procedures[baseline.metric]
    if rule.forecast_column is None:
        return rule
    references = default_unit_cycle_references(
        [_baseline_metric(baseline)], baseline.assignment.sequence
    )
    return rule.model_copy(
        update={"forecast_column": None, "reference": references.get(baseline.metric)}
    )
