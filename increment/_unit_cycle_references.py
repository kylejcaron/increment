"""The default reference interval of an unadjusted unit-cycle switchback metric."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from increment.semantics.assignment import BernoulliWindowOrder
from increment.semantics.unit_cycle import UnitCycleReference, UnitCycleTApproximation

if TYPE_CHECKING:
    from increment._metric_specs import MetricSpec
    from increment.semantics.assignment import AssignmentSequence
    from increment.semantics.models import Metric


def default_unit_cycle_references(
    metrics: Sequence[Metric | MetricSpec], sequence: AssignmentSequence
) -> Mapping[str, UnitCycleReference]:
    """Return the default t-approximation for eligible unit-cycle metrics."""
    if sequence.independence_unit != "unit_cycle" or isinstance(sequence, BernoulliWindowOrder):
        return {}
    return {
        metric.name: UnitCycleTApproximation()
        for metric in metrics
        if metric.type != "ratio" and getattr(metric, "decision_method", None) is None
    }
