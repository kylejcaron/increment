"""Compile a switchback's decision rules from its declaration alone.

The builders, the dataframe runtime and the planners call this one function, so a plan
compiles to the same rule wherever it is read.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Literal

from increment._metric_specs import MetricSpec, synthesise_metric
from increment._switchback_metric_admission import (
    _warehouse_forecast_columns,
    forecast_column,
    refuse_switchback_metric,
)
from increment._unit_cycle_references import default_unit_cycle_references
from increment.decision import compile_contrast_procedures

if TYPE_CHECKING:
    from increment.estimation.decision_types import ContrastDecisionProcedure
    from increment.semantics.assignment import SwitchbackAssignment
    from increment.semantics.models import AnalysisPlan, Metric
    from increment.semantics.unit_cycle import UnitCycleReference


def declared_forecast_columns(
    plan: AnalysisPlan | None,
    metrics: Sequence[MetricSpec | Metric],
    *,
    route: Literal["frame", "warehouse"],
) -> dict[str, str]:
    """The forecast column each CUPED metric adjusts by.

    The dataframe route reads CUPED from each metric's declaration; the warehouse route reads
    it from the plan's ``decision_method`` entries.
    """
    if route == "warehouse":
        entries = () if plan is None else tuple(plan.entries())
        return _warehouse_forecast_columns(entries, tuple(metrics))
    return {
        spec.name: column
        for spec in metrics
        if isinstance(spec, MetricSpec)
        and (column := forecast_column(spec, refuse_switchback_metric)) is not None
    }


def compile_switchback_procedures(
    plan: AnalysisPlan | None,
    metrics: Sequence[MetricSpec | Metric],
    assignment: SwitchbackAssignment,
    *,
    route: Literal["frame", "warehouse"],
    forecasts: Mapping[str, str] | None = None,
    contrast_references: Mapping[str, UnitCycleReference] | None = None,
    treatment_arms: tuple[str, ...] = (),
) -> Mapping[str, ContrastDecisionProcedure]:
    """Compile one decision rule per declared metric, as the runtime analyses it.

    ``forecasts`` is resolved from the declaration when omitted. An unadjusted unit-cycle metric
    without a declared reference gets the default t-approximation. ``treatment_arms`` splits
    each primary's level over the arms.
    """
    if forecasts is None:
        forecasts = declared_forecast_columns(plan, metrics, route=route)
    compiled = [synthesise_metric(m) if isinstance(m, MetricSpec) else m for m in metrics]
    references = {
        **default_unit_cycle_references(
            [metric for metric in compiled if metric.name not in forecasts], assignment.sequence
        ),
        **(contrast_references or {}),
    }
    return compile_contrast_procedures(
        plan,
        compiled,
        # The warehouse builder has always compiled its plan on the "frame" declaration path.
        path="frame/contrast" if route == "frame" else "frame",
        contrast_references=references,
        forecast_columns=forecasts,
        forecasts_from_plan=route == "warehouse",
        treatment_arms=treatment_arms,
    )
