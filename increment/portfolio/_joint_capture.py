"""Coordinate one native readout and its paired reduction without owning a loader."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, cast

from increment import run
from increment._binding import binding_for
from increment._evidence_refusals import require_evidence
from increment._evidence_types import JointMomentsRequest
from increment._execute import _PLANNER
from increment._run import _preflight_persistence
from increment._runnability import operation_options
from increment.errors import CapabilityError, RefusalSpec, refuse
from increment.evidence import evidence_provider, request_evidence
from increment.readouts._line2 import operation_scope, owned_execution_context
from increment.semantics.design import Randomized
from increment.semantics.models import MeanMetric
from increment.store import Run

if TYPE_CHECKING:
    from increment import Experiment, ExperimentReader
    from increment.estimation.portfolio_joint import _PairedArm
    from increment.estimation.portfolio_joint_nd import _PairedArmND
    from increment.portfolio.joint import JointProtocol

_CAPTURE = RefusalSpec(
    "portfolio.joint.run_unsupported",
    CapabilityError,
    template="Joint capture could not verify the assigned outcomes: {reason}.",
)


def capture_joint_run(
    experiment: Experiment, reader: ExperimentReader, protocol: JointProtocol
) -> tuple[Run, dict[str, _PairedArm | _PairedArmND]]:
    """Preflight the declared target, then borrow the same pinned scope for both reads."""
    binding = binding_for(experiment, reader)
    views = experiment.views
    design = binding.design
    if (
        len(views) != 1
        or views[0].view != "run"
        or views[0].grain != "total"
        or views[0].values
        or views[0].segment
        or views[0].population != "assigned"
        or not isinstance(design, Randomized)
        or design.allocation_scheme != "independent"
        or not design.allocation
        or len(design.allocation) not in (2, 3)
        or binding.context.cluster is not None
    ):
        refuse(
            _CAPTURE,
            reason="choose a whole-window independent randomized unit experiment with two or three arms",
        )
    if (
        protocol.planned_counts is not None
        and dict(protocol.planned_counts).keys() != design.allocation.keys()
    ):
        refuse(_CAPTURE, reason="planned counts must name precisely the declared arms")
    by_name = {metric.name: metric for metric in binding.metrics}
    metrics: list[MeanMetric] = []
    legacy = len(protocol.metrics) == 2
    for name in protocol.metrics:
        metric = by_name.get(name)
        if (
            not isinstance(metric, MeanMetric)
            or metric.winsorization is not None
            or (metrics and metric.window_days != metrics[0].window_days)
        ):
            refuse(
                _CAPTURE,
                reason=(
                    "choose two untransformed mean outcomes with the same observation window"
                    if legacy
                    else "choose untransformed mean outcomes with the same observation window"
                ),
            )
        metrics.append(metric)
    for name in protocol.metrics:
        procedure = binding.plan.procedures[name]
        if (
            procedure.inference.kind != "fixed"
            or procedure.decision_method.name != "unadjusted"
            or procedure.decision_method.variance_reduction != "none"
            or procedure.sensitivity_methods
        ):
            refuse(
                _CAPTURE,
                reason=(
                    "both outcomes need fixed-time unadjusted sampling estimates"
                    if legacy
                    else "all outcomes need fixed-time unadjusted sampling estimates"
                ),
            )
    (view,) = views
    overrides = {"metrics": protocol.metrics}
    _preflight_persistence(reader, experiment, overrides, saving=True, logging=False)
    request = JointMomentsRequest(tuple(metrics))
    require_evidence(binding.source, request=request)
    planned = operation_scope(
        binding, "run", operation_options(experiment, view, overrides), planner=_PLANNER
    )
    planned = replace(planned, joint_requests=(request,))
    with owned_execution_context(binding, planned) as context:
        if context.coherence != "captured":
            refuse(_CAPTURE, reason="the reader cannot hold one fixed outcome snapshot")
        result = run(experiment, reader, metrics=protocol.metrics, execution_context=context)
        with context.borrow(source=binding.source, metrics=request.metrics) as pinned:
            moments = cast(
                "dict[str, _PairedArm | _PairedArmND]",
                request_evidence(evidence_provider(pinned), request),
            )
    if not isinstance(result.run, Run):
        refuse(_CAPTURE, reason="the result cannot be saved as a native run")
    return result.run, moments
