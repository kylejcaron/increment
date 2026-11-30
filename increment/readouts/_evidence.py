from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING, Any, Literal, cast, overload

from increment._analysis_config import overlay_configs, resolve_configs
from increment._evidence_loaders import day_axis_grains as _declared_day_axis_grains
from increment._evidence_loaders import (
    load_moments,
    load_moments_batch,
    load_unit_rows,
    require_request_evidence,
    source_for_population,
)
from increment._evidence_loaders import load_native_trigger_rates as _load_native_trigger_rates
from increment._evidence_loaders import (
    load_triggered_observation_edge as _load_triggered_observation_edge,
)
from increment._evidence_loaders import route_provider_request as _route_provider_request
from increment._evidence_loaders import view_population as _view_population
from increment._evidence_refusals import (
    refuse_assignment_invalid,
    refuse_joint_grouping,
    require_evidence,
    require_population,
)
from increment._evidence_scopes import SCOPE_OWNERS, loader_source
from increment._evidence_scopes import day_axis_requires_preflight as _requires_day_axis_preflight
from increment._evidence_types import (
    UNKNOWN_COVERAGE,
    ArtifactProvenance,
    AssignmentEvidence,
    AssignmentRequest,
    BreakoutIdentity,
    BreakoutMethodMomentsRequest,
    BreakoutRoute,
    BreakoutSlice,
    BreakoutSlices,
    BreakoutSlicesRequest,
    BreakoutUnitRows,
    BreakoutUnitRowsRequest,
    ComplianceRequest,
    ComplianceSeriesRequest,
    ComplianceSummary,
    CountEvidence,
    CountsRequest,
    DayAxisRequest,
    DayAxisRoute,
    DayAxisRows,
    EvidenceScope,
    EvidenceScopeResult,
    HealthDiagnosticEvidence,
    HealthObservationEdgeAnswer,
    LikelihoodCoverage,
    MethodFitAnswer,
    MethodFitRequest,
    MissingValueAccount,
    MomentRows,
    MomentsRequest,
    ScalarBreakoutRows,
    SequentialCapture,
    SequentialCaptureRequest,
    SequentialSnapshotRequest,
    SourceContext,
    TriggeredHealthFeedEvidence,
    UnitRows,
    UnitRowsRequest,
    day_axis_source_partitions,
    day_axis_time_basis,
    validate_compliance_source_match,
)
from increment._labels import MIXED_ASSIGNMENT_LABEL, UNASSIGNED_LABEL
from increment._source_admission import _require_analysis_operation
from increment._source_operations import (
    AllocationHistoryOperation,
)
from increment._source_types import (
    EvidenceCapabilities,
    EvidenceProvider,
    _BuiltinMomentSource,
    compliance_summary_series,
    counts_units_with_loader_code,
    declared_day_axis_metric_objects_supported,
    declared_evidence,
    effective_capabilities,
    is_builtin_source,
    is_custom_source,
)
from increment._trigger_integrity import (
    validate_trigger_fires_in_every_arm as _validate_trigger,
)
from increment.decision import DefinitionsArmAnalysisState
from increment.errors import CapabilityError, CodedError, refuse
from increment.semantics.models import Breakout
from increment.sources import BreakoutMomentsSource, EvidenceSource, require_operation

if TYPE_CHECKING:
    from increment._analysis_config import ResolvedMetricConfig
    from increment._evidence_types import MetricEvidence, MetricEvidenceRequest


def _declared_breakout_property(value: object) -> str | None:
    if isinstance(value, Breakout):
        return value.property
    if isinstance(value, Mapping):
        property_name = value.get("property")
        return property_name if isinstance(property_name, str) else None
    return None


def _declared_breakout_source(value: object) -> str | None:
    if isinstance(value, Breakout):
        return value.source
    if isinstance(value, Mapping):
        source = value.get("source")
        return source if isinstance(source, str) else None
    return None


@dataclass(frozen=True, slots=True)
class DayAxisSlice:
    rows: list[dict[str, Any]]
    metrics: tuple[Any, ...]
    view: Any
    dimension: str | None
    source_name: str | None
    observation_edges: Mapping[str, tuple[date, date | None]] | None = None
    experiment: Any | None = None


ARTIFACT_ROUTE = "artifact"
NATIVE_ROUTE = "native"
MOMENTS_ROUTE = "moments"
PANEL_ROUTE = "panel"
UNSUPPORTED_ROUTE = "unsupported"
SourceRoute = Literal["artifact", "native", "moments", "panel"]


def is_custom_provider(src: object) -> bool:
    """Whether ``src`` is a custom evidence provider rather than a built-in loader."""
    return is_custom_source(src)


def fit_source(src: EvidenceSource) -> EvidenceSource:
    """Return the loader that owns mixed-covariate CUPED fits for this view."""
    return getattr(src, "_source", None) or src


def fits_cuped_in_warehouse(src: EvidenceSource) -> bool:
    """Whether the owning loader fits mixed-covariate CUPED models itself."""
    if is_custom_source(src):
        return declared_evidence(src).method_fit == "warehouse"
    return getattr(fit_source(src), "fit_cuped_multicovariate", None) is not None


def retains_cuped_relation(src: EvidenceSource) -> bool:
    """Whether the owning source keeps CUPED fits rather than unit rows."""
    if is_custom_source(src):
        return declared_evidence(src).method_fit in ("retained", "warehouse")
    return getattr(fit_source(src), "cuped_relation", None) is not None


def fits_uncovered_cells_locally(src: EvidenceSource) -> bool:
    """Whether cells without retained or warehouse fits can be fitted from unit rows."""
    if not is_custom_source(src):
        return False
    evidence = declared_evidence(src)
    return evidence.unit_rows and (evidence.method_fit == "local" or retains_cuped_relation(src))


def allows_local_metric_fit(
    src: EvidenceSource,
    answers: Sequence[tuple[MethodFitRequest, MethodFitAnswer]],
) -> bool:
    """Whether an unavailable custom fit answer permits fitting metric rows locally."""
    return fits_uncovered_cells_locally(src) and any(
        answer.origin == "unavailable" and answer.failure is None for _, answer in answers
    )


def local_metric_fit_components(
    src: EvidenceSource,
    categorical_components: tuple[tuple[str, str, int], ...],
    fit_components: tuple[tuple[str, str, int], ...],
) -> tuple[tuple[str, str, int], ...]:
    """Return retained-fit identity components when local custom fits combine with them."""
    return (*categorical_components, *fit_components) if is_custom_source(src) else ()


def validates_populations(src: EvidenceSource) -> bool:
    """Whether the source can validate requested analysis populations."""
    return is_custom_source(src) or callable(getattr(src, "validate_populations", None))


def validate_populations(
    src: EvidenceSource, populations: Sequence[str], *, operation: str
) -> None:
    """Validate requested populations using declarations or source-owned evidence."""
    if is_custom_source(src):
        for population in populations:
            require_population(src, population)
        return
    cast(Any, src).validate_populations(populations, operation=operation)


def design_allocation(src: EvidenceSource) -> Any:
    """Return the declared design allocation, if the source's design has one."""
    return getattr(getattr(getattr(src, "context", None), "design", None), "allocation", None)


def assigned_breakout_values(src: EvidenceSource) -> Any:
    """Return the source's assigned-breakout-value reader, or None when it has none."""
    reader = getattr(src, "assigned_breakout_values", None)
    return reader if callable(reader) else None


def metric_authenticator(src: EvidenceSource) -> Any:
    """Return the source's metric authenticator for observational quantiles, if any."""
    return getattr(src, "validated_metric", None)


def prior_exclusions(src: EvidenceSource) -> tuple[str, ...]:
    """Metrics whose global prior the source excludes for legacy replay."""
    return tuple(getattr(src, "_legacy_prior_exclusions", ()))


def effective_source_capabilities(src: EvidenceSource) -> EvidenceCapabilities:
    """Resolve one source's declared capabilities for preflight interpretation."""
    return effective_capabilities(declared_evidence(src))


def source_route(src: EvidenceSource) -> SourceRoute:
    return declared_source_route(declared_evidence(src))


def declared_source_route(evidence: EvidenceCapabilities) -> SourceRoute:
    """Select the source view using only its evidence declaration."""
    if "artifact_experiment" in evidence.operations:
        return ARTIFACT_ROUTE
    if "moments_source" not in evidence.operations:
        return PANEL_ROUTE if evidence.shape == "unit_panel" else MOMENTS_ROUTE
    return NATIVE_ROUTE


def day_axis_route(src: EvidenceSource) -> DayAxisRoute:
    return declared_day_axis_route(declared_evidence(src))


def declared_day_axis_route(evidence: EvidenceCapabilities) -> DayAxisRoute:
    """Select the day-axis view without acquiring a source."""
    route = declared_source_route(evidence)
    return MOMENTS_ROUTE if route == PANEL_ROUTE else route


def declared_day_axis_dimensions(
    evidence: EvidenceCapabilities, experiment: Any | None
) -> tuple[str, ...]:
    """Preserve the legacy dimension context for this declared day-axis view."""
    if declared_day_axis_route(evidence) == MOMENTS_ROUTE:
        return tuple(evidence.breakouts)
    if experiment is None:
        return ()
    breakouts = (
        experiment.get("breakouts", ())
        if isinstance(experiment, Mapping)
        else getattr(experiment, "breakouts", ())
    )
    return tuple(
        sorted(
            {
                property_name
                for item in breakouts
                if (property_name := _declared_breakout_property(item)) is not None
            }
        )
    )


def is_artifact_route(src: EvidenceSource) -> bool:
    return source_route(src) == ARTIFACT_ROUTE


def artifact_provenance(src: EvidenceSource) -> ArtifactProvenance:
    """Read artifact provenance through the evidence acquisition boundary.

    A source scoped over an artifact, such as one breakout's moments, carries
    the provenance of the artifact it was read from.
    """
    seen: set[int] = set()
    leaf: object | None = src
    while leaf is not None and id(leaf) not in seen:
        seen.add(id(leaf))
        manifest = getattr(leaf, "_manifest", None)
        if manifest is not None and is_artifact_route(cast(EvidenceSource, leaf)):
            relations = (
                manifest.base.exposures,
                manifest.base.measure_stats,
                *(extension.relation for extension in manifest.extensions),
            )
            return ArtifactProvenance(
                manifest_sha256=manifest.manifest_sha256,
                relation_digests=tuple(
                    sorted((relation.role, relation.content_sha256) for relation in relations)
                ),
            )
        leaf = getattr(leaf, "_source", None)
    return ArtifactProvenance()


def serves_custom_breakouts(src: EvidenceSource) -> bool:
    """Whether a custom provider serves its declared breakouts through scoped slices."""
    return is_custom_source(src) and bool(declared_evidence(src).breakouts)


def breakout_snapshot_population(
    src: EvidenceSource, population: Literal["assigned", "triggered"]
) -> Literal["assigned", "triggered"]:
    """Population a breakout snapshot pins for the selected source."""
    return population if serves_custom_breakouts(src) else "assigned"


def breakout_route(src: EvidenceSource) -> BreakoutRoute:
    if serves_custom_breakouts(src):
        return PANEL_ROUTE
    route = source_route(src)
    return UNSUPPORTED_ROUTE if route == MOMENTS_ROUTE else route


def require_breakout_source_support(
    src: EvidenceSource,
    experiment: Any | None,
    breakouts: Sequence[BreakoutIdentity] | None,
) -> None:
    """Refuse a breakout request when the selected source has no breakout route."""
    if breakout_route(src) != UNSUPPORTED_ROUTE:
        return
    declaration = declared_evidence(src)
    requested = (
        tuple(identity.property for identity in breakouts)
        if breakouts is not None
        else tuple(item.property for item in experiment.breakouts)
        if experiment is not None
        else tuple(declaration.breakouts)
    )
    from increment._evidence_refusals import refuse_breakout

    refuse_breakout(
        src,
        requested,
        declaration.breakouts,
        route="use a source with the requested breakout dimensions",
    )


def validate_breakout_populations(
    src: EvidenceSource,
    experiment: Any | None,
    populations: Sequence[Literal["assigned", "triggered"]],
) -> None:
    """Validate breakout population support using the selected source declaration."""
    if "triggered" not in populations:
        return
    route = breakout_route(src)
    if not serves_custom_breakouts(src) and (
        route not in (ARTIFACT_ROUTE, NATIVE_ROUTE)
        or experiment is None
        or experiment.trigger is None
    ):
        from increment._evidence_refusals import _TRIGGER_UNSUPPORTED

        refuse(
            _TRIGGER_UNSUPPORTED,
            method="run_breakout",
            experiment="<unknown>" if experiment is None else experiment.name,
            trigger=None if experiment is None else experiment.trigger,
            route=route,
            supported_sources=("from_definitions", "from_unit_day_artifact"),
        )
    validate_populations(src, populations, operation="run_breakout")


def breakout_uses_scoped_execution(src: EvidenceSource) -> bool:
    """Whether breakout acquisition binds its slices to one source scope."""
    return breakout_route(src) == NATIVE_ROUTE or serves_custom_breakouts(src)


def breakout_uses_owned_execution_context(src: EvidenceSource, population: str) -> bool:
    """Whether this breakout should open the normal run-owned execution context."""
    return not serves_custom_breakouts(src) and population != "triggered"


def require_breakout_identity(src: EvidenceSource, identities: Sequence[BreakoutIdentity]) -> None:
    """Validate breakout identities against the already-selected source declaration."""
    if isinstance(src, BreakoutMomentsSource):
        requested = tuple(f"{item.source}:{item.property}" for item in identities)
        offered = tuple(f"{src.source_name}:{dimension}" for dimension in src.breakouts)
        if any(
            item.property not in src.breakouts
            or (item.source is not None and item.source != src.source_name)
            for item in identities
        ):
            from increment._evidence_refusals import refuse_breakout

            refuse_breakout(
                src,
                requested=requested,
                offered=offered,
                route="use the breakout source declared by this scoped source",
            )
        return

    validator = getattr(src, "_preflight_breakout", None)
    if callable(validator):
        from increment.semantics.models import Breakout

        for identity in identities:
            validator(
                Breakout(property=identity.property, source=identity.source),
                operation="breakout_evidence",
            )
        return

    evidence = declared_evidence(src)
    if any(identity.property not in evidence.breakouts for identity in identities):
        from increment._evidence_refusals import refuse_breakout

        refuse_breakout(
            src,
            requested=tuple(identity.property for identity in identities),
            offered=evidence.breakouts,
            route="use a breakout declared by this source",
        )


@overload
def evidence_scope(
    src: _BuiltinMomentSource, scope: EvidenceScope
) -> AbstractContextManager[_BuiltinMomentSource]: ...


@overload
def evidence_scope(
    src: EvidenceProvider, scope: EvidenceScope
) -> AbstractContextManager[EvidenceProvider]: ...


@overload
def evidence_scope(
    src: EvidenceSource, scope: EvidenceScope
) -> AbstractContextManager[EvidenceSource]: ...


def evidence_scope(
    src: EvidenceSource, scope: EvidenceScope
) -> AbstractContextManager[EvidenceSource]:
    """Pin the requested source view and reduction lifetime for one readout."""
    return acquire_evidence_scope(src, scope, lambda scoped: scoped).source


def breakout_readout_scope(
    src: EvidenceSource, scope: EvidenceScope
) -> AbstractContextManager[EvidenceSource]:
    """Pin custom breakout reads; built-in sources already own their read scope."""
    if is_custom_source(src):
        return evidence_scope(src, scope)
    return nullcontext(src)


def has_verified_sequential_checkpoint(src: EvidenceSource) -> bool:
    """Return whether the source retains a finalized, integrity-checked checkpoint."""
    snapshot = getattr(src, "_sequential_snapshot", None)
    return (
        snapshot is not None
        and snapshot.finalized
        and snapshot.assignment_counts is not None
        and getattr(src, "_retained_snapshot_integrity", False)
        and getattr(src, "_mixed_assignment_prefix_id", None) == snapshot.prefix_id
    )


def acquire_observational_inputs(
    src: EvidenceSource,
    metrics: Sequence[Any],
    *,
    population: Literal["assigned", "triggered"] = "assigned",
) -> tuple[Any, Any]:
    """Acquire moments and memoized unit rows from the readout-owned source view."""
    from increment.estimation.adjust import ObservationalEvidence

    evidence = ObservationalEvidence(
        dict(
            zip(
                (metric.name for metric in metrics),
                load_moments_batch(
                    src, tuple(MomentsRequest(metric, population=population) for metric in metrics)
                ),
                strict=True,
            )
        ),
        cluster=src.context.cluster,
    )
    frames: dict[tuple[str, tuple[str, ...]], Any] = {}

    def unit_frame(metric, covariates):
        key = (metric.name, tuple(covariates))
        if key not in frames:
            frames[key] = load_unit_rows(
                src,
                UnitRowsRequest(
                    metric=metric,
                    covariates=key[1],
                    population=population,
                ),
            )
        return frames[key]

    return evidence, unit_frame


def acquire_evidence_scope(
    src: EvidenceSource,
    scope: EvidenceScope,
    provider_factory: Callable[[EvidenceSource], Any],
) -> EvidenceScopeResult:
    """Open one typed evidence scope through the shared acquisition path."""
    from increment._evidence_scopes import load_evidence_scope

    return load_evidence_scope(src, scope, provider_factory)


def acquire_dashboard_scope(
    src: EvidenceSource, scope: EvidenceScope
) -> AbstractContextManager[_BuiltinMomentSource]:
    """Pin dashboard evidence and expose its loader view inside that scope."""
    return cast(
        AbstractContextManager[_BuiltinMomentSource],
        acquire_evidence_scope(src, scope, _builtin_source).source,
    )


def acquire_health_scope(
    src: EvidenceSource, scope: EvidenceScope
) -> AbstractContextManager[_BuiltinMomentSource]:
    """Pin health diagnostics to one source snapshot."""
    return cast(
        AbstractContextManager[_BuiltinMomentSource],
        acquire_evidence_scope(src, scope, _builtin_source).source,
    )


def health_population(src: EvidenceSource) -> Literal["assigned", "triggered"]:
    """Select the health report's capture population from its declaration."""
    return _view_population(src)


def load_health_diagnostics(
    src: EvidenceSource,
    *,
    context: Any,
    state: Any,
    runtime_inference: Any,
    session: Any,
) -> HealthDiagnosticEvidence:
    """Resolve health declarations and cutoff fallback without reading diagnostics."""
    experiment = getattr(src, "artifact_experiment", None)
    trigger_name = getattr(experiment, "trigger", None) or getattr(context, "trigger_name", None)
    declared_plan = getattr(experiment, "plan", None)
    if declared_plan is None and isinstance(state, DefinitionsArmAnalysisState):
        declared_plan = state.experiment.plan
    inference = getattr(declared_plan, "inference", runtime_inference)
    registration = getattr(inference, "triggered_registration", None)
    snapshot_evidence = session.source_snapshot_evidence if session is not None else None
    health_cutoff = (
        None if snapshot_evidence is None else snapshot_evidence.observation_cutoff_ts.isoformat()
    )
    return HealthDiagnosticEvidence(
        False,
        None,
        (),
        False,
        {},
        trigger_name,
        registration,
        health_cutoff,
    )


def load_health_observation_edges(
    src: EvidenceSource,
    metrics: Sequence[Any],
    evidence: HealthDiagnosticEvidence,
) -> HealthDiagnosticEvidence:
    """Acquire maturity edges for the health check that consumes them."""
    if evidence.trigger_name is None:
        return evidence
    edge_operation = getattr(src, "triggered_observation_edges", None)
    edge_available = callable(edge_operation)
    edges: dict[str, HealthObservationEdgeAnswer] = {}
    if edge_available:
        for metric in sorted(metrics, key=lambda item: item.name):
            edges[metric.name] = _load_triggered_observation_edge(src, metric)
    else:
        from increment._evidence_refusals import refuse_operation

        for metric in sorted(metrics, key=lambda item: item.name):
            try:
                refuse_operation(
                    src,
                    "triggered_observation_edges",
                    tuple(sorted(declared_evidence(src).operations)),
                    route="This source does not retain trigger maturity evidence.",
                )
            except CapabilityError as refusal:
                edges[metric.name] = HealthObservationEdgeAnswer(failure=refusal)
    return replace(evidence, edge_operation_available=edge_available, edges=edges)


def load_health_feed_diagnostics(
    src: EvidenceSource,
    evidence: HealthDiagnosticEvidence,
    *,
    session: Any,
) -> HealthDiagnosticEvidence:
    """Acquire feed completeness and apply its source-cutoff precedence."""
    health_operation = getattr(src, "triggered_health_evidence", None)
    if not callable(health_operation):
        snapshot_evidence = session.source_snapshot_evidence if session is not None else None
        health_cutoff = (
            None
            if snapshot_evidence is None
            else snapshot_evidence.observation_cutoff_ts.isoformat()
        )
        return replace(evidence, health_cutoff=health_cutoff)
    feed_evidence = health_operation()
    feeds = tuple(
        TriggeredHealthFeedEvidence(
            item.evidence_kind,
            item.feed,
            item.metric,
            item.complete_through,
        )
        for item in feed_evidence.feeds
    )
    health_cutoff = (
        None
        if feed_evidence.observation_cutoff is None
        else feed_evidence.observation_cutoff.isoformat()
    )
    return replace(
        evidence,
        feed_operation_available=True,
        observation_cutoff=feed_evidence.observation_cutoff,
        feeds=feeds,
        health_cutoff=health_cutoff,
    )


def validate_execution_population(source: EvidenceSource, population: str) -> None:
    """Validate triggered-population support at the evidence acquisition boundary."""
    if population != "triggered":
        return
    if is_custom_source(source):
        require_population(source, population)
        return
    _require_analysis_operation(
        cast(Any, source),
        "triggered_source",
        message=(
            "A triggered readout requires a source retaining the raw event stream "
            "and its declared trigger."
        ),
    )


def _builtin_source(src: EvidenceSource) -> _BuiltinMomentSource:
    """Bridge typed scoped providers to the loader-shaped acquisition seam."""
    return loader_source(src)


def day_axis_scoped_source(provider: EvidenceSource) -> _BuiltinMomentSource:
    """Resolve a scoped day-axis provider to its built-in loader at acquisition."""
    return _builtin_source(provider)


def day_axis_grains(src: object) -> frozenset[str]:
    """Return directly declared and source-acquirable day-axis grains."""
    return _declared_day_axis_grains(src)


def day_axis_requires_preflight(
    source: EvidenceSource, request: Any, *, execution_active: bool
) -> bool:
    """Decide whether day-axis declaration checks must run before a scope opens."""
    return _requires_day_axis_preflight(source, request, execution_active=execution_active)


def day_axis_metric_objects_supported(source: EvidenceSource) -> bool:
    """Whether day-axis requests can select undeclared metric definitions."""
    return declared_day_axis_metric_objects_supported(declared_evidence(source))


def load_missing_value_account(src: EvidenceSource, metric: Any) -> MissingValueAccount | None:
    """The enrolled and observed units per arm a ``missing="skip"`` metric was reduced
    over, or None when the source did not count them (a moments cube, a custom provider)."""
    source = loader_source(src)
    if not is_builtin_source(source):
        return None
    account = getattr(source, "missing_value_account", None)
    return account(metric) if callable(account) else None


def likelihood_coverage(
    src: EvidenceSource,
    request: MetricEvidenceRequest,
    evidence: MetricEvidence,
    enrollment_counts: Mapping[str, int] | None,
) -> LikelihoodCoverage:
    """Whether *evidence* covers every assigned unit in each arm, from evidence already read.

    *enrollment_counts* are the per-arm counts a run's roster read for the request's
    population. They, and a ``missing="skip"`` account's enrolled units, are enrollment
    evidence only when counted independently of every metric's outcomes; when both exist they
    must agree, and the account's observed units must be the likelihood's own. Coverage is a
    whole-window, assigned-population fact at unit grain, so segments, a triggered population,
    cluster-grain rows and an adjusted decision likelihood stay unknown.
    """
    if request.population != "assigned" or request.by or evidence.cluster is not None:
        return UNKNOWN_COVERAGE
    # Only a built-in loader's own counting is enrollment evidence; a summary without an
    # enrollment record counts units off its first metric's moments.
    source = loader_source(src)
    independent = (
        enrollment_counts
        if enrollment_counts is not None
        and counts_units_with_loader_code(source)
        and not getattr(source, "_unit_counts_from_moments", False)
        else None
    )
    return recorded_coverage(
        request,
        evidence,
        account=load_missing_value_account(src, request.metric),
        enrollment_counts=independent,
    )


def recorded_coverage(
    request: MetricEvidenceRequest,
    evidence: MetricEvidence,
    *,
    account: MissingValueAccount | None,
    enrollment_counts: Mapping[str, int] | None,
) -> LikelihoodCoverage:
    """Coverage of *evidence* from enrollment records already read, without a source.

    *enrollment_counts* must be counted independently of every metric's outcomes; *account*
    is a ``missing="skip"`` metric's own count of enrolled and observed units. A replay of
    recorded evidence passes the records it holds.
    """
    if request.population != "assigned" or request.by or evidence.cluster is not None:
        return UNKNOWN_COVERAGE
    observed = _likelihood_units(request, evidence)
    if observed is None:
        return UNKNOWN_COVERAGE
    records = []
    if account is not None:
        if _arm_units(account.observed_by_arm) != observed:
            return UNKNOWN_COVERAGE
        records.append(_arm_units(account.units_by_arm))
    if enrollment_counts is not None:
        records.append(_arm_units(enrollment_counts))
    if not records or any(record != records[0] for record in records[1:]):
        return UNKNOWN_COVERAGE
    enrolled = records[0]
    if any(units > enrolled.get(arm, 0) for arm, units in observed.items()):
        return UNKNOWN_COVERAGE
    observed_by_arm = {arm: observed.get(arm, 0) for arm in enrolled}
    status = "complete" if observed_by_arm == enrolled else "incomplete"
    return LikelihoodCoverage(status, enrolled, observed_by_arm)


def _arm_units(counts: Mapping[Any, int]) -> dict[str, int]:
    """Nonzero unit counts per arm; unassigned and mixed-assignment entries are not arms."""
    return {
        str(arm): int(units)
        for arm, units in counts.items()
        if units and arm not in {None, MIXED_ASSIGNMENT_LABEL, UNASSIGNED_LABEL}
    }


def _likelihood_units(
    request: MetricEvidenceRequest, evidence: MetricEvidence
) -> dict[str, int] | None:
    """Units per arm the decision likelihood was reduced over, or None when its evidence does
    not show them: an adjusted fit, or retained winsorization state."""
    if request.methods and request.methods[0].variance_reduction != "none":
        return None
    if evidence.evidence_kind in {"moments_rows", "mixed_rows"}:
        units: dict[str, int] = {}
        for row in evidence.rows:
            arm, count = row.get("group_id"), row.get("n")
            if arm is None or count is None:
                return None
            units[str(arm)] = units.get(str(arm), 0) + int(count)
        return _arm_units(units)
    if evidence.unit_frame is None:
        return None
    import narwhals as nw

    frame = nw.from_native(evidence.unit_frame, eager_only=True)
    counts = frame.group_by("group_id").agg(nw.len().alias("units"))
    return _arm_units({row["group_id"]: row["units"] for row in counts.iter_rows(named=True)})


def load_counts(src: EvidenceSource, request: CountsRequest) -> CountEvidence:
    """Acquire count evidence without changing the requested count grain."""
    if request.kind == "cluster":
        evidence = declared_evidence(src)
        if "cluster" not in evidence.count_grains:
            from increment._evidence_refusals import refuse_cluster

            refuse_cluster(
                src,
                offered=evidence.count_grains,
                route="use a source that retains cluster identities or cluster counts",
            )
        require_request_evidence(src, request)
        routed, answer = _route_provider_request(src, request)
        if routed:
            return answer
        source = source_for_population(_builtin_source(src), request.population)
        unit_counts = (
            source.unit_counts() if "unit" in declared_evidence(source).count_grains else {}
        )
        return CountEvidence(request.population, "cluster", source.cluster_counts(), unit_counts)
    require_request_evidence(src, request)
    routed, answer = _route_provider_request(src, request)
    if routed:
        return answer
    evidence = declared_evidence(src)
    if request.kind == "triggered" or (
        request.population == "triggered"
        and callable(getattr(src, "triggered_counts", None))
        and not (
            request.kind == "assignment"
            and "artifact_experiment" in declared_evidence(src).operations
        )
    ):
        if request.kind != "triggered":
            require_population(src, request.population)
        grain, counts, units = cast(Any, src).triggered_counts()
        if request.kind == "unit":
            return CountEvidence(
                request.population,
                "unit",
                counts if grain == "unit" else units,
                units,
            )
        if request.kind == "assignment":
            return CountEvidence(request.population, "assignment", counts)
        return CountEvidence("triggered", grain, counts, units)

    if request.kind == "assignment":
        counts_method = getattr(src, "assignment_counts", None)
        if callable(counts_method):
            counts = counts_method(population=request.population)
        else:
            source = source_for_population(_builtin_source(src), request.population)
            if "cluster" in declared_evidence(source).count_grains or getattr(
                getattr(source, "context", None), "cluster", None
            ):
                counts = cast(Any, source).cluster_counts()
            else:
                counts = source.unit_counts()
        return CountEvidence(request.population, "assignment", counts)
    source = source_for_population(_builtin_source(src), request.population)
    if request.kind == "unit":
        return CountEvidence(request.population, "unit", source.unit_counts())
    grain, counts, units = cast(Any, source).triggered_counts()
    return CountEvidence("triggered", grain, counts, units)


def load_trigger_rates(src: EvidenceSource) -> Mapping[str, float]:
    """Acquire trigger-rate evidence using the source's declared route."""
    if is_artifact_route(src):
        operations = declared_evidence(src).operations
        if "triggered_counts" not in operations:
            from increment._evidence_refusals import refuse_operation

            refuse_operation(
                src,
                "triggered_counts",
                tuple(sorted(operations)),
                route="trigger_rates() requires complete trigger evidence",
            )
        return cast(Any, src).trigger_rates()

    return _load_native_trigger_rates(src)


def load_allocation_history(
    src: EvidenceSource, *, population: Literal["assigned", "triggered"]
) -> Any:
    """Acquire the declared unit-grain enrollment history."""
    source = _require_acquisition_operation(
        src,
        "allocation_history",
        (
            "allocation_history() needs an experiment built by from_definitions; "
            "a frame, warehouse or moments experiment retains no raw event stream "
            "to build a daily enrollment timeline from."
        ),
    )
    return source.allocation_history(population=population)


def _require_acquisition_operation(src: EvidenceSource, operation: str, message: str) -> Any:
    """Validate a declared diagnostic operation before handing out its adapter."""
    if operation == "allocation_history":
        protocol = AllocationHistoryOperation
    else:
        protocol = None
    return _require_analysis_operation(
        cast(Any, src), cast(Any, operation), protocol, message=message
    )


def load_unit_counts(src: EvidenceSource) -> CountEvidence:
    """Acquire enrolled-unit counts through the source's existing count path."""
    if not is_custom_source(src):
        src = _require_acquisition_operation(
            src,
            "unit_counts",
            "unit_counts() requires a source with enrolled total-grain counts.",
        )
    request = CountsRequest(kind="unit", population=getattr(src, "population", "assigned"))
    return load_counts(src, request)


def acquire_custom_triggered_population(
    src: EvidenceSource, *, trigger: str, control_group: str, metric: Any
) -> tuple[AbstractContextManager[_BuiltinMomentSource], float] | None:
    """Acquire a custom provider's scoped triggered population and control rate."""
    if not is_custom_source(src):
        return None
    assigned = load_counts(src, CountsRequest(kind="unit"))
    triggered = load_counts(src, CountsRequest(kind="triggered"))

    observed = triggered.unit_counts if triggered.grain == "cluster" else triggered.counts
    rates = {
        group: float(observed.get(group, 0)) / count
        for group, count in assigned.counts.items()
        if count > 0 and group not in {MIXED_ASSIGNMENT_LABEL, UNASSIGNED_LABEL}
    }
    _validate_trigger(rates, trigger)
    scoped = evidence_scope(src, EvidenceScope(metrics=(metric,), population="triggered"))
    return cast(AbstractContextManager[_BuiltinMomentSource], scoped), rates[control_group]


def baseline_trigger(
    src: EvidenceSource, declared_trigger: str | None, context_trigger: str | None
) -> str | None:
    """Resolve a legacy provider-only trigger name outside statistical assembly."""
    return (
        context_trigger if declared_trigger is None and is_custom_source(src) else declared_trigger
    )


def load_assignment(src: EvidenceSource, request: AssignmentRequest) -> AssignmentEvidence:
    """Acquire assignment evidence through the designated source boundary."""
    if request.experiment != src.context.study_id:
        from increment._evidence_refusals import refuse_assignment_selection

        refuse_assignment_selection(src, requested=request.experiment, offered=src.context.study_id)
    identity_operation = getattr(src, "identity_assignment_evidence", None)
    if callable(identity_operation):
        evidence = identity_operation(request)
        if evidence is not None:
            return evidence
    operation = getattr(src, "assignment_evidence", None)
    if callable(operation):
        return operation(request)
    declaration = declared_evidence(src)
    if declaration.assignment_relation != "reduced":
        counts_method = getattr(src, "assignment_counts", None)
        aggregate_request = (
            callable(counts_method)
            and request.version in (None, 1)
            and request.period is None
            and not request.all_periods
        )
        if not aggregate_request:
            from increment._evidence_refusals import refuse_assignment

            refuse_assignment(src, offered=declaration.assignment_relation)
    if request.version not in (None, 1) or request.period is not None or request.all_periods:
        from increment._evidence_refusals import refuse_assignment_selection

        refuse_assignment_selection(
            src,
            requested={"version": request.version, "period": request.period},
            offered={"version": (1,), "period": (None,)},
        )
    counts = load_counts(src, CountsRequest(kind="assignment", population=request.population))
    allocation = getattr(src.context.design, "allocation", None)
    probabilities: tuple[tuple[str, float], ...] = ()
    if isinstance(allocation, Mapping):
        try:
            weights = tuple((str(arm), Decimal(str(weight))) for arm, weight in allocation.items())
        except (InvalidOperation, TypeError, ValueError):
            refuse_assignment_invalid("invalid_allocation_weight")
        if weights:
            if any(not weight.is_finite() or weight <= 0 for _, weight in weights):
                refuse_assignment_invalid("invalid_allocation_weight")
            scale = max(weight for _, weight in weights)
            scaled = tuple((arm, weight / scale) for arm, weight in weights)
            total = sum((weight for _, weight in scaled), Decimal(0))
            probabilities = tuple(sorted((arm, float(weight / total)) for arm, weight in scaled))
    return AssignmentEvidence(
        experiment=request.experiment,
        population=request.population,
        versions=(1,),
        periods=(None,),
        arm_counts=tuple(
            (1, None, str(arm), int(count)) for arm, count in sorted(counts.counts.items())
        ),
        independence_grain="cluster" if src.context.cluster else "unit",
        probabilities=probabilities,
    )


def method_fit_input_digest(src: EvidenceSource, request: MethodFitRequest) -> str | None:
    owner = fit_source(src)
    digest = getattr(owner, "method_fit_input_digest", None)
    if callable(digest):
        return digest(request)
    if not declared_evidence(src).unit_rows:
        return None

    import narwhals as nw

    from increment.estimation.readout_types import StreamingDigest

    unit_rows = load_unit_rows(
        src,
        UnitRowsRequest(
            metric=request.metric,
            covariates=tuple(item.name for item in request.method.covariates or ()),
            population=request.population,
        ),
    )
    frame = nw.from_native(unit_rows, eager_only=True)
    digest = StreamingDigest()
    digest.update_positional_rows(
        frame.iter_rows(named=False),
        columns=tuple(frame.columns),
        normalize_frame_floats=True,
    )
    return digest.hexdigest()


def trigger_integrity_requests(src: EvidenceSource) -> tuple[CountsRequest, CountsRequest]:
    """Select uptake counts at the source's declared randomization grain."""
    declaration = declared_evidence(src)
    if "assignment" in declaration.count_grains:
        kind = "assignment"
    elif src.context.cluster is not None:
        kind = "cluster"
    else:
        kind = "unit"
    return (
        CountsRequest(kind=kind, population="assigned"),
        CountsRequest(kind=kind, population="triggered"),
    )


def validate_trigger_fires_in_every_arm(src: EvidenceSource, trigger: str | None) -> None:
    """Validate trigger uptake from the same evidence source used by the readout."""
    assigned_request, triggered_request = trigger_integrity_requests(src)
    assigned = load_counts(src, assigned_request)
    triggered = load_counts(src, triggered_request)
    rates = {
        arm: triggered.counts.get(arm, 0) / count if count else 0.0
        for arm, count in assigned.counts.items()
        if arm not in (MIXED_ASSIGNMENT_LABEL, UNASSIGNED_LABEL)
    }
    _validate_trigger(rates, trigger)


def load_method_fit(src: EvidenceSource, request: MethodFitRequest) -> MethodFitAnswer:
    """Acquire retained or warehouse method-fit evidence, never fitting locally."""
    owner = src if is_custom_source(src) else getattr(src, "_source", src)
    require_request_evidence(src, request, declaration_source=owner)
    routed, answer = _route_provider_request(src, request)

    if routed:
        if (
            isinstance(answer, MethodFitAnswer)
            and answer.origin in {"warehouse", "retained_fitted"}
            and answer.evidence_sha256 is None
        ):
            from dataclasses import replace

            answer = replace(
                answer,
                evidence_sha256=method_fit_input_digest(src, request),
            )
        return answer
    if request.cell is None and declared_evidence(src).method_fit == "retained":
        evidence = cast(Any, src).categorical_evidence(request.metric, request.method)
        if evidence is not None:
            return MethodFitAnswer(
                origin="retained_categorical",
                cells=evidence.cells,
                evidence_sha256=evidence.payload_sha256,
            )

    fit_source = (
        getattr(src, "_source", src)
        if request.cell is not None
        else src
        if getattr(src, "cuped_relation", None) is not None
        else getattr(src, "_source", None) or src
    )
    origin = (
        "retained_fitted" if getattr(fit_source, "cuped_relation", None) is None else "warehouse"
    )
    fit = getattr(fit_source, "fit_cuped_multicovariate", None)
    if fit is None:
        return MethodFitAnswer(origin="unavailable")

    request_identity: tuple[object, ...] = ()
    if request.cell is None:
        from increment._canonical import canonical_json_bytes
        from increment._source_identity import source_identity

        request_identity = (
            "warehouse-cuped-fit-v1",
            request.metric.name,
            request.population,
            source_identity(fit_source),
            canonical_json_bytes(request.method.model_dump(mode="json", exclude={"name"})).decode(),
            request.control,
            request.arm_order,
            None,
            None,
            None,
            False,
        )
    kwargs = {
        "control": request.control,
        "arm_order": request.arm_order,
        "population": request.population,
    }
    if request.cell is not None:
        kwargs.update(
            breakout_dimension=request.cell.breakout.property,
            breakout_source=request.cell.breakout.source,
            breakout_value=request.cell.value,
            breakout_is_null=request.cell.is_null,
        )
    try:
        identity, envelope = fit(request.metric, request.method, **kwargs)
    except CodedError as exc:
        return MethodFitAnswer(
            origin=origin,
            failure=exc,
            fit_identity=request_identity,
        )
    if isinstance(envelope, CodedError):
        return MethodFitAnswer(
            origin=origin,
            failure=envelope,
            fit_identity=tuple(identity),
        )
    return MethodFitAnswer(
        origin=origin,
        envelope=envelope,
        fit_identity=tuple(identity),
        evidence_sha256=method_fit_input_digest(src, request),
    )


def load_sequential_capture(
    src: EvidenceSource, request: SequentialCaptureRequest
) -> SequentialCapture:
    """Capture a source snapshot: built-in loaders here, custom providers by their own request."""
    if is_custom_source(src):
        # The provider owns its horizon preconditions, continuation proof and freezes.
        require_request_evidence(src, request)
        return cast(Any, src).capture_sequential(request)
    from increment.sequential_source import (
        adopt_source_snapshot,
        source_snapshot,
        validate_capture_request,
    )
    from increment.sequential_state import declare_sequential_freeze

    capture = getattr(src, "capture_sequential", None)
    validate_capture_request(request, dynamic=capture is not None)
    if capture is None:
        snapshot = source_snapshot(src, previous=request.previous)
    else:
        snapshot = capture(
            finalized=request.finalized,
            previous=request.previous,
            as_of=request.as_of,
        )
    if request.freeze:
        snapshot = adopt_source_snapshot(
            src, declare_sequential_freeze(snapshot, tuple(request.freeze))
        )
    return snapshot


def current_source_snapshot(
    src: EvidenceSource, *, previous: SequentialCapture | None = None
) -> SequentialCapture:
    """Request the provider-owned current checkpoint, linked to its optional parent.

    A view yielded by an entered custom scope, built-in or not, defers to that provider.
    """
    owner = _scope_owner(src)
    if is_custom_source(owner):
        method = getattr(owner, "sequential_snapshot", None)
        if method is None:
            from increment.sequential_state import sequential_refuse

            sequential_refuse(
                "continuation.legacy",
                "implement sequential_snapshot(SequentialSnapshotRequest)",
            )
        return method(SequentialSnapshotRequest(previous=previous))
    return loader_snapshot(src, previous=previous)


def loader_snapshot(
    src: EvidenceSource, *, previous: SequentialCapture | None = None
) -> SequentialCapture:
    """Read a built-in loader's own retained checkpoint."""
    from increment.sequential_source import source_snapshot

    return source_snapshot(src, previous=previous)


def _read_retained(
    src: Any,
    execution_context: Any | None,
    read: Callable[[Any], SequentialCapture],
) -> SequentialCapture:
    """Read the source directly, or through a run's borrowed scope and retain the result."""
    if execution_context is None:
        return read(src)
    execution_context.validate_request(src, tuple(src.context.metrics), tuple(src.context.configs))
    with execution_context.borrow() as scoped:
        snapshot = read(scoped if is_custom_source(src) else _builtin_source(scoped))
    if is_custom_source(src):
        return snapshot
    from increment.sequential_source import adopt_source_snapshot

    return adopt_source_snapshot(src, snapshot)


def retained_sequential_capture(
    src: Any, request: SequentialCaptureRequest, execution_context: Any | None = None
) -> SequentialCapture:
    """Capture a finalized prefix, borrowing an active run's capture when one is given."""
    return _read_retained(
        src, execution_context, lambda source: load_sequential_capture(source, request)
    )


def retained_sequential_snapshot(
    src: Any,
    previous: SequentialCapture | None = None,
    execution_context: Any | None = None,
) -> SequentialCapture:
    """The current exact checkpoint, borrowing an active run's capture when one is given."""
    return _read_retained(
        src,
        execution_context,
        lambda source: current_source_snapshot(source, previous=previous),
    )


def _scope_owner(src: Any) -> Any:
    """Return the provider whose entered scope yielded ``src``, following nested scopes."""
    owner = src._snapshot_provider if isinstance(src, _BreakoutScopedProvider) else src
    for view_id, scope_owner in reversed(SCOPE_OWNERS.get()):
        if view_id == id(owner) and scope_owner is not owner:
            owner = scope_owner
    return owner


class _BreakoutScopedProvider:
    """Bind each custom breakout slice's primitive reads to its identity scope."""

    __slots__ = (
        "provider",
        "identity",
        "population",
        "configs",
        "_scoped",
        "_snapshot_provider",
    )

    def __init__(
        self,
        provider: EvidenceProvider,
        identity: BreakoutIdentity,
        population: Literal["assigned", "triggered"],
        configs: tuple[ResolvedMetricConfig, ...] | None = None,
        *,
        scoped: bool = False,
        snapshot_provider: Any | None = None,
    ) -> None:
        self.provider = provider
        self.identity = identity
        self.population = population
        self.configs = configs
        self._scoped = scoped
        self._snapshot_provider = provider if snapshot_provider is None else snapshot_provider

    @property
    def evidence(self) -> EvidenceCapabilities:
        return self.provider.evidence

    @property
    def context(self) -> SourceContext:
        return self.provider.context

    def _scope_request(self, request: object) -> EvidenceScope:
        metric = getattr(request, "metric", None)
        metrics = getattr(request, "metrics", ())
        if not metrics and metric is not None:
            metrics = (metric,)
        requested_breakouts = getattr(request, "breakouts", ())
        conflicting = tuple(
            identity
            for identity in requested_breakouts
            if identity.property == self.identity.property
            and identity.source is not None
            and self.identity.source is not None
            and identity.source != self.identity.source
        )
        if conflicting:
            from increment._evidence_refusals import refuse_breakout

            refuse_breakout(
                self.provider,
                tuple(f"{item.source}:{item.property}" for item in conflicting),
                (f"{self.identity.source}:{self.identity.property}",),
                route="use the breakout identity bound to this slice",
            )
        return EvidenceScope(
            metrics=metrics,
            population=cast(
                Literal["assigned", "triggered"],
                getattr(request, "population", self.population),
            ),
            grain=getattr(request, "grain", None),
            breakouts=(self.identity,),
            configs=getattr(request, "configs", None) or self.configs,
        )

    def _run(self, request: object, method: str) -> object:
        require_evidence(self.provider, request=request)

        def read(pinned: EvidenceSource) -> object:
            if is_builtin_source(pinned):
                # Built-in loaders validate against the loader that owns each operation.
                loaders: dict[str, Any] = {
                    "moments": load_moments,
                    "unit_rows": load_unit_rows,
                    "method_fit": load_method_fit,
                    "breakout_method_moments": load_breakout_method_moments,
                    "compliance": load_compliance,
                    "compliance_series": load_compliance_series,
                    "counts": load_counts,
                    "capture_sequential": load_sequential_capture,
                }
                return loaders[method](pinned, request)
            require_request_evidence(pinned, request)
            answer = getattr(pinned, method)(request)
            if (
                isinstance(request, MethodFitRequest)
                and isinstance(answer, MethodFitAnswer)
                and answer.origin in {"warehouse", "retained_fitted"}
                and answer.evidence_sha256 is None
            ):
                from dataclasses import replace

                answer = replace(
                    answer,
                    evidence_sha256=method_fit_input_digest(pinned, request),
                )
            return answer

        if self._scoped:
            return read(self.provider)
        scoped = self.provider.scope(self._scope_request(request))
        with scoped.source as pinned:
            return read(pinned)

    def moments(self, request: MomentsRequest) -> MomentRows:
        return cast(MomentRows, self._run(request, "moments"))

    def unit_rows(self, request: UnitRowsRequest) -> UnitRows:
        return cast(UnitRows, self._run(request, "unit_rows"))

    def method_fit(self, request: MethodFitRequest) -> MethodFitAnswer:
        return cast(MethodFitAnswer, self._run(request, "method_fit"))

    def breakout_method_moments(self, request: BreakoutMethodMomentsRequest) -> ScalarBreakoutRows:
        return cast(ScalarBreakoutRows, self._run(request, "breakout_method_moments"))

    def compliance(self, request: ComplianceRequest) -> ComplianceSummary:
        return cast(ComplianceSummary, self._run(request, "compliance"))

    def compliance_series(
        self, request: ComplianceSeriesRequest
    ) -> tuple[tuple[object, ComplianceSummary], ...]:
        return cast(
            tuple[tuple[object, ComplianceSummary], ...],
            self._run(request, "compliance_series"),
        )

    def counts(self, request: CountsRequest) -> CountEvidence:
        return cast(CountEvidence, self._run(request, "counts"))

    def capture_sequential(self, request: SequentialCaptureRequest) -> SequentialCapture:
        return cast(SequentialCapture, self._run(request, "capture_sequential"))

    def scope(self, request: EvidenceScope) -> EvidenceScopeResult:
        conflicting = tuple(
            identity
            for identity in request.breakouts
            if identity.property == self.identity.property
            and identity.source is not None
            and self.identity.source is not None
            and identity.source != self.identity.source
        )
        if conflicting:
            from increment._evidence_refusals import refuse_breakout

            refuse_breakout(
                self.provider,
                tuple(f"{item.source}:{item.property}" for item in conflicting),
                (f"{self.identity.source}:{self.identity.property}",),
                route="use the breakout identity bound to this slice",
            )
        scope = replace(
            request,
            breakouts=tuple(
                dict.fromkeys(
                    (
                        self.identity,
                        *(
                            identity
                            for identity in request.breakouts
                            if identity.property != self.identity.property
                        ),
                    )
                )
            ),
            configs=request.configs if request.configs is not None else self.configs,
        )
        scoped = self.provider.scope(scope)

        @contextmanager
        def source() -> Iterator[EvidenceSource]:
            with scoped.source as pinned:
                if is_builtin_source(pinned):
                    yield pinned
                else:
                    yield cast(
                        EvidenceSource,
                        _BreakoutScopedProvider(
                            cast(EvidenceProvider, pinned),
                            self.identity,
                            self.population,
                            self.configs,
                            scoped=True,
                            snapshot_provider=self._snapshot_provider,
                        ),
                    )

        return EvidenceScopeResult(source(), scope)


def _load_borrowed_breakout_slices(
    request: BreakoutSlicesRequest,
    *,
    execution_context: Any,
    fallback_source: EvidenceSource | None,
) -> BreakoutSlices:
    execution_context.validate_breakouts(request.breakouts)
    with execution_context.borrow(
        source=fallback_source, metrics=request.metrics, configs=request.configs
    ) as provider:
        scoped_source = _builtin_source(provider)
        available_metrics = {metric.name for metric in scoped_source.context.metrics}
        exploratory_metrics = tuple(
            metric for metric in request.metrics if metric.name not in available_metrics
        )
        if exploratory_metrics:
            derive = getattr(scoped_source, "exploratory_source", None)
            if callable(derive):
                scoped_source = derive(metrics=exploratory_metrics)
        if breakout_route(scoped_source) == UNSUPPORTED_ROUTE and fallback_source is not None:
            readout_source = _builtin_source(fallback_source)
            if breakout_route(readout_source) != UNSUPPORTED_ROUTE:
                scoped_source = readout_source
        return load_breakout_evidence(scoped_source, request)


def _complete_breakout_request(
    src: EvidenceSource,
    request: BreakoutSlicesRequest | BreakoutUnitRowsRequest,
) -> tuple[BreakoutSlicesRequest | BreakoutUnitRowsRequest, tuple[BreakoutIdentity, ...]]:
    if not isinstance(request, BreakoutSlicesRequest):
        return request, (request.breakout,)
    definitions = tuple(request.breakout_definitions)
    source = _builtin_source(src)
    experiment = getattr(source, "_experiment", None) or getattr(
        source, "artifact_experiment", None
    )
    if not definitions and experiment is not None:
        definitions = tuple(experiment.breakouts)
    if request.breakouts:
        from increment.semantics.models import Breakout

        declared = {BreakoutIdentity(item.property, item.source): item for item in definitions}
        selected: list[Any] = []
        for identity in request.breakouts:
            definition = declared.get(identity)
            if definition is None and identity.source is None:
                matches = [
                    item
                    for candidate, item in declared.items()
                    if candidate.property == identity.property
                ]
                if len(matches) == 1:
                    definition = matches[0]
            selected.append(
                definition
                if definition is not None
                else Breakout(property=identity.property, source=identity.source)
            )
        definitions = tuple(selected)
        identities = request.breakouts
    else:
        identities = (
            tuple(BreakoutIdentity(item.property, item.source) for item in definitions)
            if definitions
            else tuple(BreakoutIdentity(name, None) for name in declared_evidence(src).breakouts)
        )
    return (
        replace(request, breakouts=identities, breakout_definitions=tuple(definitions)),
        identities,
    )


@overload
def load_breakout_evidence(
    src: EvidenceSource,
    request: BreakoutSlicesRequest,
    *,
    execution_context: Any | None = None,
    fallback_source: EvidenceSource | None = None,
) -> BreakoutSlices: ...


@overload
def load_breakout_evidence(
    src: EvidenceSource,
    request: BreakoutUnitRowsRequest,
    *,
    execution_context: Any | None = None,
    fallback_source: EvidenceSource | None = None,
) -> BreakoutUnitRows: ...
def load_breakout_evidence(
    src: EvidenceSource,
    request: BreakoutSlicesRequest | BreakoutUnitRowsRequest,
    *,
    execution_context: Any | None = None,
    fallback_source: EvidenceSource | None = None,
) -> BreakoutSlices | BreakoutUnitRows:
    """Acquire one typed breakout evidence request."""
    src = _builtin_source(src)
    request, identities = _complete_breakout_request(src, request)
    require_request_evidence(src, request)
    require_breakout_identity(src, identities)
    if isinstance(request, BreakoutSlicesRequest) and not is_custom_source(src):
        from increment._analysis_config import require_resolved_configs

        # A built-in loader reduces each requested metric under its resolved configuration.
        require_resolved_configs(request.metrics, request.configs)
    if isinstance(request, BreakoutSlicesRequest) and execution_context is not None:
        return _load_borrowed_breakout_slices(
            request,
            execution_context=execution_context,
            fallback_source=fallback_source,
        )
    if is_custom_source(src):
        if isinstance(request, BreakoutUnitRowsRequest):
            scope = EvidenceScope(
                metrics=(request.metric,),
                population=request.population,
                breakouts=(request.breakout,),
            )
            with src.scope(scope).source as pinned:
                require_request_evidence(pinned, request)
                if is_builtin_source(pinned):
                    return load_breakout_evidence(pinned, request)
                covariates = tuple(dict.fromkeys((request.breakout.property, *request.covariates)))
                frame = load_unit_rows(
                    pinned,
                    UnitRowsRequest(
                        metric=request.metric,
                        covariates=covariates,
                        population=request.population,
                    ),
                )
            return BreakoutUnitRows(request.breakout, frame, True)
        definitions = request.breakout_definitions
        return BreakoutSlices(
            tuple(
                BreakoutSlice(
                    identity,
                    _BreakoutScopedProvider(src, identity, request.population, request.configs),
                    identity.source,
                    identity.source
                    if identity.source is not None or index >= len(definitions)
                    else definitions[index].source,
                    tuple(metric.name for metric in request.metrics),
                )
                for index, identity in enumerate(request.breakouts)
            ),
        )
    if isinstance(request, BreakoutUnitRowsRequest):
        source = source_for_population(_builtin_source(src), request.population)
        declaration = declared_evidence(source)
        if declaration.kind == "breakout" and declaration.shape is None:
            frame = source.unit_frame(request.metric, covariates=request.covariates)
            dimension_in_frame = False
        else:
            covariates = tuple(dict.fromkeys((request.breakout.property, *request.covariates)))
            frame = source.unit_frame(request.metric, covariates=covariates)
            dimension_in_frame = True
        return BreakoutUnitRows(request.breakout, frame, dimension_in_frame)

    route = breakout_route(src)
    if route == ARTIFACT_ROUTE:
        definitions = request.breakout_definitions
        if not definitions:
            from increment.semantics.models import Breakout

            definitions = tuple(
                Breakout(property=item.property, source=item.source) for item in request.breakouts
            )
        source = cast(Any, src)
        sources = source.breakout_sources(
            definitions,
            metrics=list(request.metrics),
            population=request.population,
            configs=request.configs,
        )
        slices = tuple(
            BreakoutSlice(
                identity,
                scoped,
                None,
                scoped.source_name,
                tuple(metric.name for metric in request.metrics),
            )
            for identity, scoped in zip(request.breakouts, sources, strict=True)
        )
    elif route == PANEL_ROUTE:
        slices = tuple(
            BreakoutSlice(
                identity,
                src,
                None,
                None,
                tuple(metric.name for metric in request.metrics),
            )
            for identity in request.breakouts
        )
    elif route == NATIVE_ROUTE:
        declaration = declared_evidence(src)
        if "breakout_sources" not in declaration.operations:
            from increment._evidence_refusals import refuse_breakout

            refuse_breakout(
                src,
                tuple(item.property for item in request.breakouts),
                declaration.breakouts,
                route=(
                    "a breakout view needs an experiment built by from_definitions or "
                    'from_frame(shape="panel") with declared breakouts'
                ),
            )
        route_message = (
            "a breakout view needs an experiment built by from_definitions or "
            'from_frame(shape="panel") with declared breakouts'
        )
        if not isinstance(src.context, SourceContext):
            from increment._evidence_refusals import refuse_operation

            refuse_operation(
                src, "breakout_sources", tuple(sorted(declaration.operations)), route=route_message
            )
        native = cast(Any, require_operation(src, "breakout_sources"))
        definitions = request.breakout_definitions
        if not definitions:
            from increment.semantics.models import Breakout

            definitions = tuple(
                Breakout(property=item.property, source=item.source) for item in request.breakouts
            )
        sources = native.breakout_sources(
            definitions,
            metrics=list(request.metrics),
            population=request.population,
            configs=request.configs,
        )
        slices = tuple(
            BreakoutSlice(
                identity,
                scoped,
                scoped.source_name
                if sum(item.property == identity.property for item in request.breakouts) > 1
                else None,
                scoped.source_name,
                tuple(metric.name for metric in request.metrics),
            )
            for identity, scoped in zip(request.breakouts, sources, strict=True)
        )
    else:
        slices = ()
    return BreakoutSlices(slices)


def _groups(req: DayAxisRequest) -> list[tuple[Any, tuple[Any, ...]]]:
    if req.caller in ("run_daily", "run_asof"):
        return [
            (
                "asof"
                if req.grain == "asof"
                else ("cohort" if day_axis_time_basis(metric, req.grain) == "cohort" else "daily"),
                (metric,),
            )
            for metric in req.metrics
        ]
    if req.grain == "asof":
        return [("asof", tuple(req.metrics))] if req.metrics else []
    activity = tuple(
        metric for metric in req.metrics if day_axis_time_basis(metric, req.grain) == "calendar"
    )
    retention = tuple(
        metric for metric in req.metrics if day_axis_time_basis(metric, req.grain) == "cohort"
    )
    groups = []
    if activity:
        groups.append(("daily", activity))
    if retention:
        groups.append(("cohort", retention))
    return groups


def _include_covariate(req: DayAxisRequest, metric: Any) -> bool:
    return metric.name in req.covariate_metrics


def _metric_kwargs(metric: Any, req: DayAxisRequest) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"grain": req.grain}
    if req.grain == "asof":
        kwargs["completed_windows_only"] = req.completed_windows_only
    if _include_covariate(req, metric):
        kwargs["include_covariate"] = True
    return kwargs


def _rows(
    src: EvidenceSource,
    req: DayAxisRequest,
    *,
    validate_daily_readout: bool = False,
    require_uptake: bool | None = None,
) -> Iterator[DayAxisSlice]:
    by = req.by or ((req.dimension,) if req.dimension is not None else ())
    if validate_daily_readout:
        for metric in req.metrics:
            _validate_daily_readout(src, req, metric)
    requests = tuple(
        MomentsRequest(
            metric=metric,
            grain=req.grain,
            by=by,
            include_covariate=_include_covariate(req, metric),
            completed_windows_only=req.completed_windows_only,
            population=req.population,
            experiment=req.experiment,
        )
        for metric in req.metrics
    )
    if (
        require_uptake is not None
        and getattr(src.context.design, "mechanism", None) == "encouragement"
    ):
        answers = tuple(
            tuple(
                cast(Any, _builtin_source(src)).moments(
                    metric, by=by, require_uptake=require_uptake, **_metric_kwargs(metric, req)
                )
            )
            for metric in req.metrics
        )
    else:
        answers = load_moments_batch(src, requests)
    for view, metrics in _groups(req):
        rows = [dict(row) for metric in metrics for row in answers[req.metrics.index(metric)]]
        yield DayAxisSlice(rows, metrics, view, req.dimension, None)


def _validate_daily_readout(src: EvidenceSource, req: DayAxisRequest, metric: Any) -> None:
    if req.caller not in ("run_daily", "run_daily_lift") or req.grain != "daily":
        return
    from increment._readout_request import ReadoutRequest, validate_request

    config = next((item for item in src.context.configs if item.metric.name == metric.name), None)
    if config is None:
        (config,) = resolve_configs((metric,), None, None, methods=None, prior=None)
    readout_request = ReadoutRequest.from_source(
        src,
        metrics=(metric,),
        configs=(config,),
        view="daily",
        grain="daily",
        by=req.by,
        estimands=req.estimands,
        population=req.population,
        daily_lift=req.caller == "run_daily_lift",
    )
    validate_request(replace(readout_request, capabilities=_declared_day_axis_grains(src)))


def _trigger_edge_source(src: Any) -> Any:
    owner = _scope_owner(src)
    for root in (src, owner):
        if root is None:
            continue
        if callable(getattr(root, "triggered_observation_edges", None)):
            return root
        adapter = getattr(root, "adapter", None)
        source = getattr(root, "source", None)
        for candidate in (source, getattr(adapter, "source", None)):
            if callable(getattr(candidate, "triggered_observation_edges", None)):
                return candidate
    return src


def _acquire_triggered_observation_edges(
    src: Any, request: DayAxisRequest
) -> Mapping[str, tuple[date, date | None]] | None:
    if request.population != "triggered":
        return None
    experiment = request.experiment or _trigger_experiment(src)
    trigger_declared = (experiment is not None and experiment.trigger is not None) or getattr(
        getattr(src, "context", None), "trigger_name", None
    ) is not None
    if not trigger_declared:
        return None
    edge_source = _trigger_edge_source(src)
    if not callable(getattr(edge_source, "triggered_observation_edges", None)):
        from increment._evidence_refusals import refuse_operation

        refuse_operation(
            src,
            "triggered_observation_edges",
            tuple(sorted(declared_evidence(src).operations)),
            route="triggered daily readouts need trigger observation edges; "
            "build the experiment with from_definitions or from_unit_day_artifact",
        )
    return {
        metric.name: edge_source.triggered_observation_edges(metric) for metric in request.metrics
    }


def _trigger_metadata_source(src: Any) -> Any | None:
    owner = _scope_owner(src)
    for root in (src, owner):
        if root is None:
            continue
        adapter = getattr(root, "adapter", None)
        provider = getattr(root, "provider", None)
        for candidate in (
            root,
            getattr(root, "source", None),
            getattr(adapter, "source", None),
            provider,
            getattr(provider, "source", None),
        ):
            if candidate is not None and any(
                getattr(candidate, name, None) is not None
                for name in ("artifact_experiment", "experiment", "_experiment")
            ):
                return candidate
    return None


def _trigger_experiment(src: Any) -> Any | None:
    metadata_source = _trigger_metadata_source(src)
    if metadata_source is None:
        return None
    for name in ("artifact_experiment", "experiment", "_experiment"):
        experiment = getattr(metadata_source, name, None)
        if experiment is not None:
            return experiment
    return None


class _MomentsDayAxis:
    __slots__ = ("src", "validate_daily_readout")

    def __init__(self, src: EvidenceSource, *, validate_daily_readout: bool) -> None:
        self.src = src
        self.validate_daily_readout = validate_daily_readout

    def slices(self, req: DayAxisRequest) -> Iterator[DayAxisSlice]:
        yield from _rows(
            self.src,
            req,
            validate_daily_readout=self.validate_daily_readout,
        )


class _ArtifactDayAxis:
    __slots__ = ("src", "experiment")

    def __init__(self, src: EvidenceSource, experiment: Any | None) -> None:
        self.src = src
        self.experiment = experiment

    def slices(self, req: DayAxisRequest) -> Iterator[DayAxisSlice]:
        if req.dimension is None:
            yield from _rows(self.src, req, validate_daily_readout=True)
            return
        matching = [
            breakout
            for breakout in (self.experiment.breakouts if self.experiment else ())
            if breakout.property == req.dimension
        ]
        for breakout in matching:
            for metric in req.metrics:
                result = cast(Any, self.src).breakout_moments(
                    metric, breakout, **_metric_kwargs(metric, req)
                )
                view = (
                    "asof"
                    if req.grain == "asof"
                    else (
                        "cohort" if day_axis_time_basis(metric, req.grain) == "cohort" else "daily"
                    )
                )
                yield DayAxisSlice(
                    list(result.rows), (metric,), view, req.dimension, result.source_name
                )


class _NativeDayAxis:
    __slots__ = ("src", "experiment")

    def __init__(self, src: EvidenceSource, experiment: Any | None) -> None:
        self.src = src
        self.experiment = experiment

    def slices(self, req: DayAxisRequest) -> Iterator[DayAxisSlice]:
        require_uptake = (
            req.estimands is not None and any(estimand != "itt" for estimand in req.estimands)
        ) or (req.caller == "run_asof_lift" and req.estimands is None)
        if req.completed_windows_only and req.grain == "asof":
            from increment.semantics.design import Encouragement

            require_uptake = require_uptake or isinstance(self.src.context.design, Encouragement)
        native_day_source = declared_evidence(self.src).kind != "artifact"
        uptake_requirement = require_uptake if native_day_source else None
        if req.dimension is not None:
            matching = [
                breakout
                for breakout in (self.experiment.breakouts if self.experiment else ())
                if breakout.property == req.dimension
            ]
            for breakout in matching:
                for view, metrics in _groups(req):
                    rows: list[dict[str, Any]] = []
                    source_name: str | None = None
                    for index, metric in enumerate(metrics):
                        kwargs = _metric_kwargs(metric, req)
                        if uptake_requirement is not None:
                            kwargs["require_uptake"] = uptake_requirement
                        result = cast(Any, self.src).breakout_moments(
                            metric,
                            breakout,
                            **kwargs,
                        )
                        rows.extend(result.rows)
                        if index == 0:
                            source_name = result.source_name
                    yield DayAxisSlice(rows, metrics, view, req.dimension, source_name)
            return
        yield from _rows(self.src, req, require_uptake=uptake_requirement)


def load_day_axis_rows(
    src: EvidenceSource, request: DayAxisRequest, *, scope_is_pinned: bool = False
) -> DayAxisRows:
    """Acquire daily/as-of rows using the evidence route declared by ``src``."""
    require_request_evidence(src, request)
    if is_custom_source(src):
        for metric in request.metrics:
            _validate_daily_readout(src, request, metric)
        context_trigger = getattr(src.context, "trigger_name", None)
        dimensions = tuple(
            dict.fromkeys((*request.by, *((request.dimension,) if request.dimension else ())))
        )
        experiment_metadata = request.experiment or _trigger_experiment(src)
        partitions = day_axis_source_partitions(experiment_metadata, dimensions)
        requested_properties = set(dimensions)
        source_properties = tuple(
            (
                source_name,
                tuple(
                    sorted(
                        {
                            property_name
                            for breakout in breakouts
                            if (
                                (property_name := _declared_breakout_property(breakout)) is not None
                                and property_name in requested_properties
                            )
                        }
                    )
                ),
            )
            for source_name, _, breakouts in partitions
        )
        declared_properties = {prop for _, properties in source_properties for prop in properties}
        bound_identity = src.identity if isinstance(src, _BreakoutScopedProvider) else None
        if bound_identity is None:
            if len(declared_properties) > 1 and any(
                set(properties) != declared_properties for _, properties in source_properties
            ):
                refuse_joint_grouping(src, dimensions, source_properties)
        else:
            bound_properties = {
                prop
                for source_name, properties in source_properties
                if source_name == bound_identity.source
                for prop in properties
            }
            if len(declared_properties) > 1 and not declared_properties.issubset(bound_properties):
                refuse_joint_grouping(src, dimensions, source_properties)
            if bound_identity.source is not None:
                bound_partitions = tuple(
                    partition for partition in partitions if partition[0] == bound_identity.source
                )
                if bound_partitions:
                    partitions = bound_partitions
        scopes = tuple(
            (
                source_name,
                EvidenceScope(
                    metrics=request.metrics,
                    population=request.population,
                    grain=request.grain,
                    breakouts=identities,
                ),
            )
            for source_name, identities, _ in partitions
        )
        route = day_axis_route(src)
        for _source_name, scope in scopes:
            require_evidence(src, request=scope)

        def scoped_slices() -> Iterator[DayAxisSlice]:
            for (source_name, scope), (_, _, breakouts) in zip(scopes, partitions, strict=True):
                manager = (
                    evidence_scope(src, scope)
                    if not scope_is_pinned or is_custom_source(src)
                    else nullcontext(src)
                )
                with manager as pinned:
                    experiment = request.experiment or _trigger_experiment(pinned)
                    if experiment is not None and bound_identity is not None:
                        scoped_source = bound_identity.source or source_name
                        # A source-less declaration claims no other source; the loader's own
                        # preflight resolves it, so only conflicting explicit sources are dropped.
                        breakouts = tuple(
                            breakout
                            for breakout in experiment.breakouts
                            if _declared_breakout_property(breakout) not in requested_properties
                            or scoped_source is None
                            or _declared_breakout_source(breakout) in (None, scoped_source)
                        )
                        experiment = experiment.model_copy(update={"breakouts": breakouts})
                    elif experiment is not None and breakouts:
                        # Preserve declarations discovered only after entering the scope.
                        experiment = experiment.model_copy(update={"breakouts": breakouts})
                    scoped_request = (
                        request
                        if experiment is request.experiment
                        else replace(request, experiment=experiment)
                    )
                    if (
                        request.population == "triggered"
                        and context_trigger is not None
                        and experiment is None
                        and _trigger_metadata_source(pinned) is None
                    ):
                        from increment._evidence_refusals import refuse_operation

                        refuse_operation(
                            pinned,
                            "artifact_experiment",
                            tuple(sorted(declared_evidence(pinned).operations)),
                            route="triggered day-axis filling needs experiment reconstruction metadata",
                        )
                    # Custom typed moments can preserve trigger-aware scoped semantics.
                    # A typed adapter may wrap a built-in loader; unwrap only for the
                    # loader-backed day-axis route.
                    pinned_loader = _builtin_source(pinned)
                    if is_builtin_source(pinned_loader):
                        delegated = _load_day_axis_rows(pinned_loader, scoped_request)
                        for item in delegated.slices:
                            yield DayAxisSlice(
                                item.rows,
                                item.metrics,
                                item.view,
                                item.dimension,
                                item.source_name
                                or (bound_identity.source if bound_identity is not None else None)
                                or source_name,
                                item.observation_edges,
                                experiment,
                            )
                        continue
                    require_request_evidence(pinned, scoped_request)
                    observation_edges = _acquire_triggered_observation_edges(pinned, scoped_request)
                    for item in _MomentsDayAxis(
                        pinned, validate_daily_readout=route != NATIVE_ROUTE
                    ).slices(scoped_request):
                        yield DayAxisSlice(
                            item.rows,
                            item.metrics,
                            item.view,
                            item.dimension,
                            item.source_name
                            or (bound_identity.source if bound_identity is not None else None)
                            or source_name,
                            observation_edges,
                            experiment,
                        )

        evidence = _MomentsDayAxis(src, validate_daily_readout=route != NATIVE_ROUTE)
        return DayAxisRows(evidence, route, scoped_slices())
    return _load_day_axis_rows(src, request)


def load_builtin_day_moments(src: EvidenceSource, request: MomentsRequest) -> MomentRows:
    """Answer a typed daily or as-of moments request from a built-in loader's day source."""
    experiment = (
        request.experiment
        or getattr(src, "_experiment", None)
        or getattr(src, "artifact_experiment", None)
    )
    day_request = DayAxisRequest(
        caller="run_daily_lift" if request.grain == "daily" else "run_asof_lift",
        grain=cast(Literal["daily", "asof"], request.grain),
        metrics=(request.metric,),
        dimension=request.by[0] if len(request.by) == 1 else None,
        by=request.by,
        completed_windows_only=request.completed_windows_only,
        population=request.population,
        experiment=experiment,
        declared_dimensions=declared_day_axis_dimensions(declared_evidence(src), experiment),
        covariate_metrics=(
            frozenset((request.metric.name,)) if request.include_covariate else frozenset()
        ),
    )
    declared_sources = {
        item.source
        for item in (() if experiment is None else experiment.breakouts)
        if item.property in request.by
    }
    if len(declared_sources) > 1:
        from increment._evidence_refusals import refuse_breakout

        # A typed moments request carries no breakout source, so rows would mix sources.
        refuse_breakout(
            src,
            request.by,
            tuple(sorted(str(item) for item in declared_sources)),
            route="request each breakout source through its own breakout scope",
        )
    return tuple(row for item in _load_day_axis_rows(src, day_request).slices for row in item.rows)


def _load_day_axis_rows(src: EvidenceSource, request: DayAxisRequest) -> DayAxisRows:
    require_request_evidence(src, request)
    route = day_axis_route(src)
    if route == NATIVE_ROUTE and request.experiment is None:
        experiment = _trigger_experiment(src)
        if experiment is not None:
            request = replace(request, experiment=experiment)
    if route == NATIVE_ROUTE and (
        request.experiment is not None
        or request.caller in ("run_daily_lift", "run_asof_lift")
        or request.dimension is not None
        or request.population == "triggered"
    ):
        day_source = cast(Any, require_operation(src, "day_source")).day_source(
            metrics=list(request.metrics), population=request.population
        )
        evidence = _NativeDayAxis(day_source, request.experiment)
    elif route == ARTIFACT_ROUTE:
        source = source_for_population(_builtin_source(src), request.population)
        evidence = _ArtifactDayAxis(source, request.experiment)
    else:
        source = (
            src
            if is_custom_source(src)
            else source_for_population(_builtin_source(src), request.population)
        )
        evidence = _MomentsDayAxis(source, validate_daily_readout=route != NATIVE_ROUTE)
    observation_edges = _acquire_triggered_observation_edges(evidence.src, request)
    return DayAxisRows(
        evidence,
        route,
        (replace(item, observation_edges=observation_edges) for item in evidence.slices(request)),
    )


def load_breakout_method_moments(
    src: EvidenceSource, request: BreakoutMethodMomentsRequest
) -> ScalarBreakoutRows:
    """Acquire the method-specific breakout moments used by segment readouts."""
    from increment._evidence_refusals import refuse_operation

    require_request_evidence(src, request)
    require_breakout_identity(src, (request.breakout,))
    routed, answer = _route_provider_request(src, request)
    if routed:
        return answer
    if request.completed_windows_only:
        refuse_operation(
            src,
            {"breakout_method_moments": True, "completed_windows_only": True},
            ("method-specific breakout moments without window filtering",),
            route="use a source that supports completed-window method evidence",
        )
    method_source = _builtin_source(src)
    if callable(getattr(src, "breakout_source", None)):
        from increment.semantics.models import Breakout

        configs = overlay_configs(
            (request.metric,), src.context.configs, methods=[request.method], prior=None
        )
        method_source = cast(Any, src).breakout_source(
            Breakout(property=request.breakout.property, source=request.breakout.source),
            metrics=(request.metric,),
            configs=configs,
            population=request.population,
        )
    declaration = declared_evidence(method_source).scalar
    if declaration is None or not declaration.breakout_evidence:
        refuse_operation(
            src,
            "breakout_method_moments",
            ("method-specific breakout moments",),
            route="use a source that retains method-specific breakout evidence",
        )
    return cast(Any, method_source).breakout_moments_for_method(
        request.metric, request.method, by=(request.breakout.property,)
    )


def load_compliance(src: EvidenceSource, request: ComplianceRequest) -> ComplianceSummary:
    require_request_evidence(src, request)
    routed, answer = _route_provider_request(src, request)
    if routed:
        return answer
    source = source_for_population(_builtin_source(src), request.population)
    summary = source.compliance_summary(
        request.design,
        as_of=request.as_of,
        completed_windows_only=request.completed_windows_only,
    )
    validate_compliance_source_match(summary, source.context, as_of=request.as_of)
    return summary


def load_compliance_series(
    src: EvidenceSource, request: ComplianceSeriesRequest
) -> tuple[tuple[object, ComplianceSummary], ...]:
    require_request_evidence(src, request)
    routed, answer = _route_provider_request(src, request)
    if routed:
        return answer
    source = source_for_population(_builtin_source(src), request.population)
    summaries = compliance_summary_series(
        source, request.design, completed_windows_only=request.completed_windows_only
    )
    return tuple(summaries.items())
