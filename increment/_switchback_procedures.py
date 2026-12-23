"""Compile a switchback's decision rules from its declaration alone.

The builders and the dataframe runtime call this one function, so a plan compiles to the
same rule on either route.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Literal

from increment._metric_specs import MetricSpec, synthesise_metric
from increment._unit_cycle_references import default_unit_cycle_references
from increment.decision import compile_contrast_procedures

if TYPE_CHECKING:
    from increment.estimation.decision_types import ContrastDecisionProcedure
    from increment.semantics.assignment import SwitchbackAssignment
    from increment.semantics.models import AnalysisPlan, Metric
    from increment.semantics.unit_cycle import UnitCycleReference


def compile_switchback_procedures(
    plan: AnalysisPlan | None,
    metrics: Sequence[MetricSpec | Metric],
    assignment: SwitchbackAssignment,
    *,
    route: Literal["frame", "warehouse"],
    forecasts: Mapping[str, str],
    contrast_references: Mapping[str, UnitCycleReference] | None = None,
    treatment_arms: tuple[str, ...] = (),
) -> Mapping[str, ContrastDecisionProcedure]:
    """Compile one decision rule per declared metric, as the runtime analyses it.

    An unadjusted unit-cycle metric without a declared reference gets the default
    t-approximation. ``treatment_arms`` splits each primary's level over the arms.
    """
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
