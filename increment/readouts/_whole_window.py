"""Whole-window readouts behind one WholeWindowReadouts object.

Both the seam/artifact-moments family (one readouts.arm_moments call per
population) and the native design-routed family (per-metric arm estimation
with guardrail/estimand handling and a triggered-population second pass)
answer through the same WholeWindowRequest/WholeWindowReadouts pair; the
caller decides only which state it holds, never how a route resolves. Also
hosts the operation-lookup and switchback-override helpers that
_breakout_readouts.py and _sitewide.py both need, so neither imports the other.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

from increment._analysis_config import UNSET, _Unset
from increment._day_axis import _TRIGGER_UNSUPPORTED, DayAxisRoute
from increment._evidence_types import CountsRequest
from increment._readout_request import _raise as _raise_readout
from increment.errors import CapabilityError, InvalidRequestError, RefusalSpec
from increment.errors import refuse as _refuse
from increment.readouts._evidence import (
    day_axis_route,
    effective_source_capabilities,
    trigger_integrity_requests,
    validate_populations,
    validate_trigger_fires_in_every_arm,
    validates_populations,
)
from increment.readouts._requests import (
    _default_sequential_compliance_requested,
    _design_compliance_only,
    _sequential_compliance_requested,
)

if TYPE_CHECKING:
    from increment._literals import ValueScale
    from increment.breakout.estimates import LiftEstimates
    from increment.decision import CompiledDecisionPlan
    from increment.declarations import Method
    from increment.estimation.inference import Prior
    from increment.estimation.results import LiftEstimate
    from increment.kernel.context import EvidenceExecutionContext
    from increment.readouts._run_acquisition import PreparedRunAcquisition
    from increment.semantics.design import Encouragement, Observational, Randomized
    from increment.semantics.models import Experiment, Metric
    from increment.sources import _BuiltinMomentSource

RouteName = DayAxisRoute


def _as_lift_estimates(rows: Sequence[LiftEstimate]) -> LiftEstimates:
    from increment.breakout.estimates import LiftEstimates

    if isinstance(rows, LiftEstimates):
        return rows
    return LiftEstimates(rows)


def _select_population(
    rows: LiftEstimates, population: Literal["assigned", "triggered"] | None
) -> LiftEstimates:
    if population is None:
        return rows
    return rows.filter(lambda row: row.analysis_population == population)


_UNKNOWN_METRIC = RefusalSpec(
    "facade.analysis.unknown_metric",
    InvalidRequestError,
    template="metric {metric!r} is not declared on this experiment. Declared metrics: {declared!r}",
)


def reject_role_overrides_under_contrast(
    *,
    decision_method: Method | _Unset,
    sensitivity_methods: Sequence[Method] | _Unset,
    prior: Prior | None | _Unset,
) -> None:
    """Refuse role overrides for plan-owned switchback contrast evidence."""
    for argument, value in (
        ("decision_method", decision_method),
        ("sensitivity_methods", sensitivity_methods),
        ("prior", prior),
    ):
        if value is not UNSET:
            raise CapabilityError(
                "switchback contrast readouts do not accept arm role overrides",
                code="readout.contrast.override",
                context={"argument": argument},
            )


def validate_contrast_request(
    *,
    decision_method: Method | _Unset,
    sensitivity_methods: Sequence[Method] | _Unset,
    prior: Prior | None | _Unset,
    estimands: Sequence[str] | None,
    value_scale: Mapping[str, ValueScale] | None,
) -> None:
    """Validate saved and immediate arguments for a switchback readout."""
    reject_role_overrides_under_contrast(
        decision_method=decision_method,
        sensitivity_methods=sensitivity_methods,
        prior=prior,
    )
    if estimands is not None or value_scale:
        from increment._evidence_refusals import CONTRAST_UNAVAILABLE

        _refuse(CONTRAST_UNAVAILABLE, method="run")


@dataclass(frozen=True, slots=True)
class WholeWindowRequest:
    """Static inputs for one whole-window run after metric selection."""

    metrics: tuple[Metric, ...]
    estimands: tuple[str, ...] | None
    value_scale: Mapping[str, ValueScale] | None
    population: Literal["assigned", "triggered"] | None
    coherence: Literal["captured", "live"]
    decision_method: Method | _Unset
    sensitivity_methods: Sequence[Method] | _Unset
    prior: Prior | None | _Unset


@dataclass(frozen=True, slots=True)
class WholeWindowExploratoryRequest:
    """A preflighted exploratory reader in the shared execution family."""

    request: WholeWindowRequest
    reader: WholeWindowReadouts


@dataclass(frozen=True, slots=True)
class WholeWindowFamilyRequest:
    """One declared run family and its optional exploratory sibling."""

    declared: WholeWindowRequest
    exploratory: WholeWindowExploratoryRequest | None = None
    capture_requested: bool = False


def _outcome_only(request: WholeWindowRequest) -> WholeWindowRequest:
    """Exploratory members read outcome estimands; the declared member owns compliance."""
    if request.estimands is None:
        return request
    outcome = tuple(estimand for estimand in request.estimands if estimand != "compliance")
    return replace(request, estimands=outcome) if outcome else request


def _declared_member(family: WholeWindowFamilyRequest) -> WholeWindowRequest:
    """With an exploratory sibling, a declared member without metrics runs compliance alone."""
    request = family.declared
    if family.exploratory is None or request.metrics or request.estimands is None:
        return request
    if "compliance" not in request.estimands:
        return request
    return replace(request, estimands=("compliance",))


@dataclass(frozen=True, slots=True)
class WholeWindowPreparation:
    """Declaration-validated request and typed whole-window integrity reads."""

    trigger_counts: tuple[CountsRequest, ...]


def validate_whole_window(
    req: WholeWindowRequest,
    *,
    src: _BuiltinMomentSource,
    plan: CompiledDecisionPlan,
    design: Randomized | Encouragement | Observational | None,
    experiment: Experiment | None,
    experiment_id: str,
    route: RouteName,
) -> None:
    """Validate fixed-horizon triggers and scale overrides before any evidence read."""
    capabilities = effective_source_capabilities(src)
    registered = getattr(plan.inference, "registration", None) is not None
    triggered_unsupported = (
        src.context.trigger_name is None
        if registered
        else (not capabilities.fixed_triggered or experiment is None or experiment.trigger is None)
    )
    if req.population == "triggered" and triggered_unsupported:
        _refuse(
            _TRIGGER_UNSUPPORTED,
            method="run",
            experiment=experiment_id if experiment is None else experiment.name,
            trigger=None if experiment is None else experiment.trigger,
            route=route,
            supported_sources=("from_definitions", "from_unit_day_artifact"),
        )
    if req.value_scale and not capabilities.value_scale_overrides:
        _raise_readout("readout.randomized.value_scale")


class WholeWindowReadouts:
    """Evidence acquisition for a whole-window run."""

    def __init__(
        self,
        *,
        src: _BuiltinMomentSource,
        plan: CompiledDecisionPlan,
        design: Randomized | Encouragement | Observational | None,
        experiment: Experiment | None,
        experiment_id: str,
        readout_source: Callable[..., _BuiltinMomentSource],
        arm_moments: Callable[..., list[LiftEstimate]],
        execution_context_scope: Callable[[EvidenceExecutionContext], Any],
        registered_run: Callable[..., Any],
    ) -> None:
        self._src = src
        self._plan = plan
        self._design = design
        self._experiment = experiment
        self._experiment_id = experiment_id
        self._readout_source = readout_source
        self._arm_moments = arm_moments
        self._execution_context_scope = execution_context_scope
        self._registered_run = registered_run

    def validate(self, req: WholeWindowRequest) -> WholeWindowPreparation:
        """Validate requests and portable configuration snapshots before capture."""
        route = day_axis_route(self._src)
        validate_whole_window(
            req,
            src=self._src,
            plan=self._plan,
            design=self._design,
            experiment=self._experiment,
            experiment_id=self._experiment_id,
            route=route,
        )
        capabilities = effective_source_capabilities(self._src)
        trigger_counts: tuple[CountsRequest, ...] = ()
        if (
            capabilities.fixed_triggered
            and getattr(self._plan.inference, "registration", None) is None
            and self._experiment is not None
            and self._experiment.trigger is not None
            and req.population in (None, "triggered")
        ):
            if not validates_populations(self._src):
                _refuse(
                    _TRIGGER_UNSUPPORTED,
                    method="run",
                    experiment=self._experiment.name,
                    trigger=self._experiment.trigger,
                    route=route,
                    supported_sources=("from_definitions", "from_unit_day_artifact"),
                )
            populations = ("assigned", "triggered")
            validate_populations(self._src, populations, operation="run")
            if req.metrics or _design_compliance_only(self._src.context, req.estimands):
                trigger_counts = trigger_integrity_requests(self._src)
        return WholeWindowPreparation(trigger_counts)

    def prepare_family(
        self, family: WholeWindowFamilyRequest
    ) -> tuple[PreparedRunAcquisition, ...]:
        from increment.readouts._run_acquisition import RunAcquisitionOwner, RunAcquisitionRequest

        members = [(self, _declared_member(family))]
        if family.exploratory is not None:
            members.append((family.exploratory.reader, _outcome_only(family.exploratory.request)))

        prepared = []
        for reader, request in members:
            population = request.population or "assigned"
            has_trigger = reader._experiment is not None and reader._experiment.trigger is not None
            registered = getattr(reader._plan.inference, "registration", None) is not None
            populations = (
                ("assigned", "triggered")
                if has_trigger and (request.population is None or population == "triggered")
                else (population,)
            )
            if population == "triggered" and registered:
                populations = tuple(dict.fromkeys((*populations, "assigned")))
            prepared.append(
                RunAcquisitionOwner.prepare(
                    RunAcquisitionRequest(
                        source=reader._src,
                        decision_method=request.decision_method,
                        sensitivity_methods=request.sensitivity_methods,
                        prior=request.prior,
                        metrics=tuple(metric.name for metric in request.metrics),
                        estimands=request.estimands,
                        value_scale=request.value_scale,
                        request_population="assigned"
                        if population == "triggered" and registered
                        else population,
                        family_population=population,
                        family_populations=populations,
                        family_horizon=tuple(reader._src.context.metrics),
                        design=reader._design,
                        capture_requested=family.capture_requested,
                    )
                )
            )
        for reader, request in members:
            reader.validate(request)
        return tuple(prepared)

    def run_family(
        self,
        family: WholeWindowFamilyRequest,
        execution_context: EvidenceExecutionContext | None = None,
    ) -> LiftEstimates:
        """Prepare, capture, execute, and assemble a declared/exploratory family."""
        from increment.breakout.estimates import LiftEstimates, _stamp_exploratory_rows
        from increment.readouts._run_acquisition import RunAcquisitionOwner

        prepared = self.prepare_family(family)

        def execute(context: EvidenceExecutionContext | None) -> LiftEstimates:
            declared = _declared_member(family)
            rows = (
                self.run(
                    declared,
                    execution_context=context,
                    _prepared=prepared[0],
                )
                if (
                    declared.metrics
                    or _design_compliance_only(self._src.context, declared.estimands)
                    or (
                        getattr(self._plan.inference, "registration", None) is not None
                        and _default_sequential_compliance_requested(
                            self._src.context,
                            declared.metrics,
                            declared.estimands,
                        )
                    )
                )
                else LiftEstimates()
            )
            if family.exploratory is not None:
                request = _outcome_only(family.exploratory.request)
                reader = family.exploratory.reader
                if context is not None:
                    context.declare_source_alias(reader._src, parent=self._src)
                extra = reader.run(
                    request,
                    execution_context=context,
                    _prepared=prepared[1],
                )
                extra = LiftEstimates(
                    [row for row in extra if row.estimand != "compliance"],
                    metadata=extra.metadata,
                    source=extra.source,
                    sequential_snapshot=extra.sequential_snapshot,
                    default_backend=extra._default_backend,
                )
                extra = _stamp_exploratory_rows(extra)
                rows = extra if rows.metadata is None else rows.concat(extra)
            if context is not None and rows.metadata is not None:
                metadata = rows.metadata
                rows._metadata = type(metadata).model_validate(
                    {
                        **metadata.__dict__,
                        "coherence": (
                            None
                            if "provider" in context.effective_modes.values()
                            else context.coherence
                        ),
                        "effective_modes": dict(context.effective_modes),
                    }
                )
            return rows

        def owned_execute() -> LiftEstimates:
            from uuid import uuid4

            return RunAcquisitionOwner.execute(
                self._src,
                prepared,
                run_id=uuid4().hex,
                coherence=family.declared.coherence,
                shared_capture=True,
                executor=execute,
                execution_context_scope=self._execution_context_scope,
            )

        if execution_context is not None:
            return execute(execution_context)
        return owned_execute()

    def run(
        self,
        req: WholeWindowRequest,
        execution_context: EvidenceExecutionContext | None = None,
        *,
        _prepared: PreparedRunAcquisition | None = None,
    ) -> LiftEstimates:
        design_summary_only = _design_compliance_only(self._src.context, req.estimands)
        sequential_compliance = _sequential_compliance_requested(self._src.context, req.estimands)
        registered = getattr(self._plan.inference, "registration", None) is not None
        default_sequential_compliance = registered and _default_sequential_compliance_requested(
            self._src.context, req.metrics, req.estimands
        )
        trigger_capable = effective_source_capabilities(self._src).fixed_triggered
        needs_trigger_acquisition = (
            trigger_capable
            and req.population in (None, "triggered")
            and self._experiment is not None
            and self._experiment.trigger is not None
            and not registered
            and (req.metrics or design_summary_only)
        )
        prepared = _prepared
        if (not req.metrics or needs_trigger_acquisition) and prepared is None:
            from increment.readouts._run_acquisition import (
                RunAcquisitionOwner,
                RunAcquisitionRequest,
            )

            if needs_trigger_acquisition and execution_context is None:
                design = self._design
                scope_population = "triggered" if req.population == "triggered" else "assigned"
                populations = ("assigned", "triggered")
                uptake = getattr(design, "uptake", None)
                acquisition_request = RunAcquisitionRequest(
                    source=self._src,
                    decision_method=req.decision_method,
                    sensitivity_methods=req.sensitivity_methods,
                    prior=req.prior,
                    metrics=tuple(metric.name for metric in req.metrics),
                    estimands=req.estimands,
                    value_scale=req.value_scale,
                    request_population=scope_population,
                    family_population=scope_population,
                    family_populations=populations,
                    family_horizon=tuple(self._src.context.metrics),
                    family_uptake_facts=() if uptake is None else (uptake.fact,),
                    design=design,
                )
            else:
                acquisition_request = RunAcquisitionRequest(
                    source=self._src,
                    decision_method=req.decision_method,
                    sensitivity_methods=req.sensitivity_methods,
                    prior=req.prior,
                    metrics=tuple(metric.name for metric in req.metrics),
                    estimands=req.estimands,
                    value_scale=req.value_scale,
                    request_population=(
                        "assigned" if registered else (req.population or "assigned")
                    ),
                    design=self._design,
                )
            prepared = RunAcquisitionOwner.prepare(acquisition_request)
        preparation = self.validate(req)
        if (
            not req.metrics
            and not design_summary_only
            and not sequential_compliance
            and not default_sequential_compliance
        ):
            from increment.breakout.estimates import LiftEstimates

            return LiftEstimates()
        if getattr(self._plan.inference, "registration", None) is not None:
            result = _as_lift_estimates(
                self._registered_run(
                    self._src,
                    metrics=[m.name for m in req.metrics],
                    estimands=req.estimands,
                    decision_method=req.decision_method,
                    sensitivity_methods=req.sensitivity_methods,
                    prior=req.prior,
                    value_scale=req.value_scale,
                    _population="assigned",
                    coherence=(
                        req.coherence
                        if execution_context is None
                        else execution_context.requested_coherence
                    ),
                    execution_context=execution_context,
                )
            )
            return _select_population(result, req.population)
        if execution_context is not None:
            has_trigger = (
                trigger_capable
                and self._experiment is not None
                and self._experiment.trigger is not None
            )
            result_populations = (
                ("assigned", "triggered")
                if has_trigger and req.population is None
                else (req.population or "assigned",)
            )
            required_populations = tuple(
                dict.fromkeys(
                    (
                        *result_populations,
                        *(request.population for request in preparation.trigger_counts),
                    )
                )
            )
            for population in required_populations:
                execution_context.validate_population(population)
            for count_request in preparation.trigger_counts:
                execution_context.validate_typed_request(count_request)
            if preparation.trigger_counts:
                assert self._experiment is not None
                with execution_context.borrow() as pinned:
                    validate_trigger_fires_in_every_arm(pinned, self._experiment.trigger)
            return self._run_seam_family(req, execution_context)
        if needs_trigger_acquisition:
            from uuid import uuid4

            from increment.readouts._run_acquisition import RunAcquisitionOwner

            assert prepared is not None
            with RunAcquisitionOwner.capture(
                self._src,
                (prepared,),
                run_id=uuid4().hex,
                coherence=req.coherence,
            ) as context:
                assert self._experiment is not None
                with context.borrow() as scoped:
                    validate_trigger_fires_in_every_arm(scoped, self._experiment.trigger)
                return self._run_seam_family(req, context)
        return self._run_seam_family(req)

    def _run_seam_family(
        self,
        req: WholeWindowRequest,
        execution_context: EvidenceExecutionContext | None = None,
    ) -> LiftEstimates:
        metric_names = [m.name for m in req.metrics]

        def _read(population: Literal["assigned", "triggered"]) -> LiftEstimates:
            source = self._src
            if population == "triggered":
                if self._experiment is None:
                    _refuse(
                        _TRIGGER_UNSUPPORTED,
                        method="run",
                        experiment=self._experiment_id,
                        trigger=None,
                        route=day_axis_route(self._src),
                        supported_sources=("from_definitions", "from_unit_day_artifact"),
                    )
                source = self._readout_source(population="triggered")
            return _as_lift_estimates(
                self._arm_moments(
                    source,
                    decision_method=req.decision_method,
                    sensitivity_methods=req.sensitivity_methods,
                    prior=req.prior,
                    metrics=metric_names,
                    estimands=req.estimands,
                    value_scale=req.value_scale,
                    population=population,
                    execution_context=execution_context,
                    coherence=(
                        req.coherence
                        if execution_context is None
                        else execution_context.requested_coherence
                    ),
                )
            )

        if req.population == "triggered":
            return _read("triggered")
        assigned = _read("assigned")
        capabilities = effective_source_capabilities(self._src)
        if (
            req.population == "assigned"
            or self._experiment is None
            or self._experiment.trigger is None
            or not capabilities.fixed_triggered
        ):
            return assigned
        return assigned.concat(_read("triggered"))


__all__ = [
    "WholeWindowFamilyRequest",
    "WholeWindowReadouts",
    "WholeWindowRequest",
    "reject_role_overrides_under_contrast",
    "validate_contrast_request",
    "validate_whole_window",
]
