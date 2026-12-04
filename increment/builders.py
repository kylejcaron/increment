"""Module-level builders for portable experiment execution."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import stat
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from inspect import signature
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast, overload

if TYPE_CHECKING:
    from ibis.backends.sql import SQLBackend

    from increment._frame_switchback_observations import SwitchbackObservationSchedule
    from increment._metric_specs import MetricsArg
    from increment._study import SwitchbackStudyEnvelope
    from increment.artifacts import SourceSnapshotEvidence
    from increment.decision import ContrastSource
    from increment.estimation.decision_types import ContrastDecisionProcedure
    from increment.frame import IntoDataFrame
    from increment.query.artifact_contract import ArtifactStore
    from increment.query.session import WarehouseSession
    from increment.semantics.artifact import ArtifactContext, UnitDayArtifactRef
    from increment.semantics.design import Encouragement, Observational, Randomized
    from increment.semantics.models import AnalysisPlan, Definitions
    from increment.semantics.models import Experiment as AnalysisExperiment
    from increment.semantics.unit_cycle import UnitCycleReference
    from increment.sources import EvidenceSource
    from increment.switchback import SwitchbackAssignment


from increment._analysis_config import UNSET, _Unset
from increment._binding import ExperimentReader, SourceBinding, resolver_for
from increment._frame_switchback_observations import resolve_declaration
from increment._optional import require_warehouse
from increment._switchback_metric_admission import (
    _BASE_ALPHAS,
    _refuse_excess_primaries,
    admit_multi_arm_design,
    refuse_multi_arm_design,
)
from increment.errors import InvalidRequestError, RefusalSpec, raiser, refusals
from increment.kernel.contracts import _refuse
from increment.kernel.experiment import Experiment

_BINDING_REFUSALS = refusals(
    InvalidRequestError,
    {
        "facade.analysis.definitions_state_requires_identification": "definitions state requires a declared parallel identification",
        "facade.analysis.unknown_experiment": RefusalSpec(
            "facade.analysis.unknown_experiment",
            InvalidRequestError,
            lambda *, requested, available: (
                f"experiment {requested!r} is not declared in these definitions "
                f"(available: {list(available)!r})"
            ),
        ),
        "facade.analysis.source_context_design_disagrees_arm": "source context design disagrees with the design passed to the builder",
        "facade.analysis.invalid_mixed_assignment_policy": RefusalSpec(
            "facade.analysis.invalid_mixed_assignment_policy",
            InvalidRequestError,
            template="on_mixed_assignment must be 'error', 'warn', or 'exclude', got {on_mixed_assignment!r}",
        ),
        "facade.analysis.invalid_store_policy": RefusalSpec(
            "facade.analysis.invalid_store_policy",
            InvalidRequestError,
            template="store must be 'auto', 'always', or 'none'; got {store!r}",
        ),
    },
)
_bind_raise = raiser(_BINDING_REFUSALS)


def _build_state(
    *,
    src: Any,
    defs: Any,
    experiment: AnalysisExperiment | None,
    con: SQLBackend | None,
    session: Any,
    experiment_name: str,
    backend: str | None,
    store: Literal["auto", "always", "none"] = "auto",
    on_mixed_assignment: Literal["error", "warn", "exclude"] = "error",
) -> Any:
    from increment._study import ParallelStudyEnvelope
    from increment.decision import (
        ContrastAnalysisState,
        ContrastContext,
        DefinitionsArmAnalysisState,
        SeamArmAnalysisState,
    )

    context = src.context
    if isinstance(context, ContrastContext):
        return ContrastAnalysisState(source=src, experiment_name=experiment_name)
    design = context.design
    study = None if design is None else ParallelStudyEnvelope(identification=design)
    if defs is None:
        return SeamArmAnalysisState(source=src, study=study, experiment_name=experiment_name)
    if study is None:
        _bind_raise("facade.analysis.definitions_state_requires_identification")
    return DefinitionsArmAnalysisState(
        source=src,
        study=study,
        definitions=defs,
        experiment=cast(Any, experiment),
        connection=cast(Any, con),
        session=session,
        experiment_name=experiment_name,
        backend=backend or "",
        store=store,
        on_mixed_assignment=on_mixed_assignment,
        exposure_lookup={e.name: e for e in defs.exposures},
    )


def bind_source(
    src: EvidenceSource | ContrastSource,
    design: Randomized | Encouragement | Observational | None = None,
    *,
    defs: Definitions | None = None,
    experiment: AnalysisExperiment | None = None,
    con: SQLBackend | None = None,
    session: WarehouseSession | None = None,
    experiment_name: str | None = None,
    backend: str | None = None,
    store: Literal["auto", "always", "none"] = "auto",
    on_mixed_assignment: Literal["error", "warn", "exclude"] = "error",
) -> SourceBinding:
    from increment.decision import ContrastContext

    context = src.context
    if isinstance(context, ContrastContext):
        if design is not None and context.study.identification != design:
            _bind_raise("facade.analysis.source_context_design_disagrees_arm")
    elif design is not None and context.design != design:
        _bind_raise("facade.analysis.source_context_design_disagrees_arm")

    state = _build_state(
        src=src,
        defs=defs,
        experiment=experiment,
        con=con,
        session=session,
        experiment_name=experiment_name or src.context.study_id,
        backend=backend,
        store=store,
        on_mixed_assignment=on_mixed_assignment,
    )
    return SourceBinding(state)


def _admit_multi_arm_registration(
    study: SwitchbackStudyEnvelope,
    procedures: Mapping[str, ContrastDecisionProcedure],
    *,
    control: str,
    treatments: tuple[str, ...],
    plan: AnalysisPlan | None = None,
) -> None:
    """Refuse a several-arm registration the committed multi-arm admission table does not cover.

    Runs before any frame or table is read. The plan-level limits (at most three primary
    metrics, and a plan alpha at a base level) hold whenever several arms are declared. The
    design is judged only when the study declares its units; a registration without them is
    checked against the plan-level limits alone.
    """
    if len(treatments) < 2:
        return
    primaries = [name for name, procedure in procedures.items() if procedure.role == "primary"]
    _refuse_excess_primaries(primaries)
    if plan is not None and plan.alpha not in _BASE_ALPHAS:
        refuse_multi_arm_design(
            message=f"a multi-arm design admits plan alpha {_BASE_ALPHAS}; got {plan.alpha}",
            metric=None,
            nearest_admitted=None,
        )
    roster = study.observation_design
    if roster is None or roster.units is None:
        return
    admit_multi_arm_design(
        study.assignment,
        control=control,
        units=len(roster.units),
        cycles=roster.cycles,
        metric_tests={name: (p.alternative, p.alpha, p.role) for name, p in procedures.items()},
    )


def _bind_definitions(
    experiment_name: str,
    definitions_path: str | Path,
    con: SQLBackend,
    *,
    backend: str | None = None,
    store: Literal["auto", "always", "none"] = "auto",
    on_mixed_assignment: Literal["error", "warn", "exclude"] = "error",
    source_snapshot_evidence: SourceSnapshotEvidence | None = None,
    definitions: Definitions | None = None,
) -> tuple[SourceBinding, str]:
    from increment.plan import bind_automatic_sequential_plan, compile_decision_plan
    from increment.query.native_source import DefinitionsMomentSource
    from increment.query.session import WarehouseSession
    from increment.semantics.loader import load, verify_sql_admission_matches_execution
    from increment.semantics.models import (
        Experiment as AnalysisExperiment,
    )
    from increment.semantics.models import (
        SwitchbackDeclaration,
    )
    from increment.sequential_source import native_observation_mapping

    if on_mixed_assignment not in ("error", "warn", "exclude"):
        _bind_raise(
            "facade.analysis.invalid_mixed_assignment_policy",
            on_mixed_assignment=on_mixed_assignment,
        )
    if store not in ("auto", "always", "none"):
        _bind_raise("facade.analysis.invalid_store_policy", store=store)
    defs = load(definitions_path) if definitions is None else definitions
    definitions_digest = _definitions_digest(Path(definitions_path), definitions=defs)
    experiment = defs.experiment(experiment_name)
    if experiment is None:
        _bind_raise(
            "facade.analysis.unknown_experiment",
            requested=experiment_name,
            available=tuple(sorted(e.name for e in defs.experiments)),
        )
    metrics_by_name = {m.name: m for m in defs.metrics}
    metrics = [metrics_by_name[name] for name in experiment.metric_names if name in metrics_by_name]
    design = experiment.resolved_design()

    if isinstance(experiment.design, SwitchbackDeclaration):
        from increment._study import SwitchbackObservationDesign, SwitchbackStudyEnvelope
        from increment.decision import ContrastContext, compile_contrast_procedures
        from increment.query.switchback_source import (
            SwitchbackWarehouseSource,
            resolve_window_identification,
        )
        from increment.semantics.design import Randomized
        from increment.switchback import (
            _single_treatment,
            _switchback_groups,
            default_unit_cycle_references,
            treatment_arm_count,
            validate_switchback_metric_admission,
        )

        sequence = experiment.design.assignment.sequence
        forecast_columns = validate_switchback_metric_admission(
            metrics,
            experiment.plan,
            warehouse_forecasts=experiment.design.forecasts is not None,
            assignment=experiment.design.assignment,
            treatment_arms=treatment_arm_count(experiment.design.assignment),
            fact_columns=(
                (fact.name, fact.column) for source in defs.fact_sources for fact in source.facts
            ),
        )
        references = default_unit_cycle_references(
            [metric for metric in metrics if metric.name not in forecast_columns], sequence
        )
        per_arm = experiment.design.assignment.per_arm_fixed_count
        treatment_arms: tuple[str, ...] = ()
        if per_arm:
            from increment.semantics.assignment import FixedCountOrder

            sequence = cast(FixedCountOrder, experiment.design.assignment.sequence)
            treated = cast(dict[str, int], sequence.treated_periods)
            treatment_arms = tuple(str(arm) for arm in treated)
        procedures = compile_contrast_procedures(
            experiment.plan,
            metrics,
            path="frame",
            contrast_references=references,
            forecast_columns=forecast_columns,
            forecasts_from_plan=True,
            treatment_arms=treatment_arms,
        )
        if per_arm:
            # Several-arm analysis is not routed yet: admission runs, then the per-arm mapping
            # refuses before any read.
            control, treatments = _switchback_groups(
                cast(Randomized, design), experiment.design.assignment
            )
            randomized = cast(Randomized, design)
            _admit_multi_arm_registration(
                SwitchbackStudyEnvelope(
                    identification=randomized,
                    assignment=experiment.design.assignment,
                    observation_design=SwitchbackObservationDesign(
                        units=None,
                        cycles=experiment.design.cycles,
                        complete_event_metrics=experiment.design.complete_event_metrics,
                    ),
                ),
                procedures,
                control=control,
                treatments=treatments,
                plan=experiment.plan,
            )
            _single_treatment(randomized, experiment.design.assignment, control, treatments)
        session = WarehouseSession(con, defs, source_snapshot_evidence=source_snapshot_evidence)
        verify_sql_admission_matches_execution(defs, con)
        # The run re-validates these labels against the pinned schedule before any read.
        design = resolve_window_identification(con, experiment.design, design)
        context = ContrastContext(
            study_id=experiment.name,
            study=SwitchbackStudyEnvelope(
                identification=cast(Randomized, design),
                assignment=experiment.design.assignment,
                observation_design=SwitchbackObservationDesign(
                    units=None,
                    cycles=experiment.design.cycles,
                    complete_event_metrics=experiment.design.complete_event_metrics,
                ),
            ),
            metrics=tuple(metrics),
            procedures=procedures,
            contrast_references=references,
        )
        session.drop_materialized()
        source = SwitchbackWarehouseSource(session, experiment.design, context)
        binding = bind_source(
            source,
            design,
            defs=defs,
            experiment=experiment,
            con=con,
            session=session,
            experiment_name=experiment_name,
            backend=backend,
            store=store,
            on_mixed_assignment=on_mixed_assignment,
        )
        return binding, definitions_digest
    experiment_plan = bind_automatic_sequential_plan(
        experiment.plan,
        metrics,
        design=design,
        source_id=experiment.name,
        source_mapping=native_observation_mapping(
            defs, experiment, on_mixed_assignment=on_mixed_assignment
        ),
        pre_period_covariate=experiment.n_pre_periods > 0,
        trigger=experiment.trigger,
    )
    if experiment_plan is not experiment.plan:
        experiment = AnalysisExperiment.model_validate(
            experiment.model_copy(update={"plan": experiment_plan})
        )
        defs = defs.model_copy(
            update={
                "experiments": tuple(
                    experiment if item.name == experiment.name else item
                    for item in defs.experiments
                )
            }
        )
    compiled_plan = compile_decision_plan(
        experiment_plan,
        metrics,
        path="warehouse",
        design=design,
    )
    session = WarehouseSession(con, defs, source_snapshot_evidence=source_snapshot_evidence)
    verify_sql_admission_matches_execution(defs, con)
    session.drop_materialized()
    src = DefinitionsMomentSource(
        session,
        experiment,
        metrics,
        store=store,
        on_mixed_assignment=on_mixed_assignment,
        backend=backend,
        design=design,
        plan=compiled_plan,
    )
    if defs._shared_metrics is not None:
        src.validate_shared_metrics()
    binding = bind_source(
        src,
        design,
        defs=defs,
        experiment=experiment,
        con=con,
        session=session,
        experiment_name=experiment_name,
        backend=backend,
        store=store,
        on_mixed_assignment=on_mixed_assignment,
    )
    return binding, definitions_digest


def _input_backend_of(frame: IntoDataFrame) -> Any:
    import narwhals as nw

    return nw.from_native(frame, eager_only=True).implementation.value


def _bind_summary(  # noqa: PLR0913
    frame: IntoDataFrame,
    *,
    unit: str,
    group: str,
    control: object | None = None,
    metrics: MetricsArg,
    experiment_id: str = "frame",
    design: Randomized | Encouragement | Observational | None = None,
    plan: AnalysisPlan | None = None,
    uptake: str | None = None,
    on_unassigned: Literal["error", "exclude"] = "error",
    cluster: str | None = None,
    intervention_grain: Literal["unit", "cluster"] = "unit",
    exposure_date: str | None = None,
    breakouts: Sequence[str] = (),
) -> SourceBinding:
    from increment.frame import from_unit_summary
    from increment.query.fact_resolution import _require_design

    _require_design(control, design, constructor="from_frame")
    if control is None:
        assert design is not None
        control = str(design.control_group)
    source = from_unit_summary(
        frame,
        unit=unit,
        group=group,
        control=cast(str, control),
        metrics=metrics,
        experiment_id=experiment_id,
        uptake=uptake,
        design=design,
        plan=plan,
        on_unassigned=on_unassigned,
        cluster=cluster,
        intervention_grain=intervention_grain,
        exposure_date=exposure_date,
        breakouts=breakouts,
    )
    binding = bind_source(source, source.context.design)
    return SourceBinding(binding.state, input_backend=_input_backend_of(frame))


def _bind_panel(  # noqa: PLR0913
    frame: IntoDataFrame,
    *,
    unit: str,
    group: str,
    date: str,
    control: object | None = None,
    metrics: MetricsArg,
    experiment_id: str = "frame",
    design: Randomized | Encouragement | Observational | None = None,
    plan: AnalysisPlan | None = None,
    uptake: str | None = None,
    exposure_date: str | None = None,
    observation_end: dt.date | dt.datetime | str | int | float | None = None,
    breakouts: Sequence[str] = (),
    on_unassigned: Literal["error", "exclude"] = "error",
    cluster: str | None = None,
) -> SourceBinding:
    from increment.frame import from_unit_panel
    from increment.query.fact_resolution import _require_design

    _require_design(control, design, constructor="from_frame")
    if control is None:
        assert design is not None
        control = str(design.control_group)
    source = from_unit_panel(
        frame,
        unit=unit,
        group=group,
        date=date,
        control=cast(str, control),
        metrics=metrics,
        experiment_id=experiment_id,
        uptake=uptake,
        design=design,
        plan=plan,
        exposure_date=exposure_date,
        observation_end=observation_end,
        breakouts=breakouts,
        on_unassigned=on_unassigned,
        cluster=cluster,
    )
    binding = bind_source(source, source.context.design)
    return SourceBinding(binding.state, input_backend=_input_backend_of(frame))


def _bind_artifact(
    store: ArtifactStore,
    ref: UnitDayArtifactRef,
    *,
    expected_context: ArtifactContext,
    verification: Literal["lazy_digest"] = "lazy_digest",
) -> SourceBinding:
    from increment.query.source import open_artifact

    source = open_artifact(
        store,
        ref,
        expected_context=expected_context,
        verification=verification,
    )
    return bind_source(source, source.context.design)


def _bind_switchback(  # noqa: PLR0913
    frame: IntoDataFrame,
    *,
    unit: str,
    cycle: str,
    period: str | None = None,
    step: str | None = None,
    timestamp: str | None = None,
    group: str,
    metrics: MetricsArg,
    identification: Randomized | None = None,
    assignment: SwitchbackAssignment | None = None,
    experiment_id: str = "frame",
    plan: AnalysisPlan | None = None,
    contrast_references: Mapping[str, UnitCycleReference] | None = None,
    schedule: SwitchbackObservationSchedule | None = None,
    pre_assignment_forecasts: IntoDataFrame | None = None,
) -> SourceBinding:
    from increment._study import with_derived_allocation
    from increment.switchback import from_switchback_panel

    identification, assignment = resolve_declaration(schedule, identification, assignment)
    if assignment is not None:
        identification = with_derived_allocation(identification, assignment)

    source = from_switchback_panel(
        frame,
        unit=unit,
        cycle=cycle,
        period=period,
        step=step,
        timestamp=timestamp,
        group=group,
        metrics=metrics,
        identification=identification,
        assignment=assignment,
        experiment_id=experiment_id,
        plan=plan,
        contrast_references=contrast_references,
        schedule=schedule,
        pre_assignment_forecasts=pre_assignment_forecasts,
    )
    # A per-window declaration may omit its allocation; the panel fills it from the realized
    # labels, so the design to bind is the one the source carries.
    bound = identification
    if identification.allocation is None:
        bound = cast(Any, source.context).study.identification
    binding = bind_source(cast(Any, source), bound)
    return SourceBinding(binding.state, input_backend=_input_backend_of(frame))


def _bind_moments(
    rows: Sequence[Mapping[str, object]],
    *,
    metrics: MetricsArg,
    control: object | None = None,
    experiment_id: str | None = None,
    design: Randomized | Encouragement | Observational | None = None,
    plan: AnalysisPlan | None = None,
) -> SourceBinding:
    from increment._analysis_config import (
        refuse_cuped_linear_moments,
        refuse_missing_scalar_evidence,
        resolve_configs,
        validate_scalar_route,
    )
    from increment._cuped_evidence import invalid_evidence, method_key
    from increment._frame_validation import (
        _coerce_source_metrics,
        canonical_control_for_moments,
        canonical_design_for_moments,
        validate_moments_control,
    )
    from increment.frame import synthesise_metric
    from increment.query.fact_resolution import _require_design
    from increment.semantics.design import Encouragement, Randomized
    from increment.sources import MomentsSource, cuped_evidence_items

    design = canonical_design_for_moments(design)
    _require_design(control, design, constructor="from_moments")
    if control is None:
        assert design is not None
        control = canonical_control_for_moments(design.control_group)
    else:
        control = canonical_control_for_moments(control)
    validate_moments_control(rows, control)
    if design is None:
        design = MomentsSource.design_summary_design(rows, control_group=control) or Randomized(
            control_group=control
        )
    specs = _coerce_source_metrics(metrics, design=design)
    evidence_items = cuped_evidence_items(rows, require_plan=plan is None)
    evidence = {
        metric: {key: item.kind for key, item in items.items()}
        for metric, items in evidence_items.items()
    }
    portable_metrics: set[str] = set()
    for spec in specs:
        for item in evidence_items.get(spec.name, {}).values():
            if item.kind == "categorical_cells":
                expected_components = 2 if spec.type == "ratio" else 1
                actual_components = 0 if item.cells is None else len(item.cells.outcome_references)
            elif item.kind == "fitted_multicovariate":
                expected_components = 2 if spec.type == "ratio" else 1
                actual_components = 0 if item.fit_state is None else len(item.fit_state.slopes)
            else:
                continue
            if actual_components != expected_components:
                invalid_evidence(
                    f"{item.kind} evidence for metric {spec.name!r} has "
                    f"{actual_components} components; expected {expected_components}"
                )
        methods_for_metric = (
            () if spec.decision_method is None else (spec.decision_method,)
        ) + spec.sensitivity_methods
        carried = evidence.get(spec.name, {})
        for method in methods_for_metric:
            carried_kind = carried.get(method_key(method))
            if method.variance_reduction == "cuped_multicovariate":
                if carried_kind not in ("categorical_cells", "fitted_multicovariate"):
                    refuse_cuped_linear_moments(spec.name)
                portable_metrics.add(spec.name)
        if "scalar_moments" in carried.values():
            for method in methods_for_metric:
                if (
                    method.variance_reduction == "cuped"
                    and carried.get(method_key(method)) != "scalar_moments"
                ):
                    refuse_missing_scalar_evidence("from_moments", method.name)
            portable_metrics.add(spec.name)
            continue
        requested_covariates = {
            covariate.name
            for method in methods_for_metric
            if method.variance_reduction == "cuped"
            for covariate in method.covariates or ()
        }
        provenance_names = {
            str(row["covariate_name"])
            for row in rows
            if row.get("metric") == spec.name and row.get("covariate_name") is not None
        }
        if requested_covariates and provenance_names and provenance_names != requested_covariates:
            from increment._analysis_config import refuse_unidentified_scalar_moments

            refuse_unidentified_scalar_moments(spec.name)
        if requested_covariates and any(
            row.get("metric") == spec.name
            and row.get("ref_x") is not None
            and row.get("x_role") not in (None, "covariate")
            for row in rows
        ):
            from increment._analysis_config import refuse_unidentified_scalar_moments

            refuse_unidentified_scalar_moments(spec.name)
    metric_catalog = [synthesise_metric(spec) for spec in specs]
    configs = resolve_configs(
        metric_catalog,
        bindings=None,
        specs={spec.name: spec for spec in specs},
        methods=None,
        prior=None,
    )
    validate_scalar_route(
        tuple(config for config in configs if config.metric.name not in portable_metrics),
        route="from_moments",
        representation="moments",
        design=design,
    )
    if experiment_id is None:
        experiment_id = (
            str(rows[0].get("experiment_id", "moments"))
            if rows
            and (
                isinstance(design, Encouragement)
                or rows[0].get("record_kind") == "sequential_checkpoint"
            )
            else "moments"
        )
    # Only a skip policy is recorded: it qualifies the rows' population, and
    # recording any other policy would change every moments experiment's identity.
    source = MomentsSource(
        rows,
        metrics=metric_catalog,
        study_id=experiment_id,
        design=design,
        plan=plan,
        configs=configs,
        metric_missingness={spec.name: "skip" for spec in specs if spec.missing == "skip"},
    )
    return bind_source(source, design)


@contextmanager
def _catalog_lock(lock_path: Path) -> Iterator[None]:
    with lock_path.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            if lock.read(1) == b"":
                lock.seek(0)
                lock.write(b"\0")
                lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)


_CATALOG_VERSION = 2


def _definitions_digest(path: Path, *, definitions: Definitions | None = None) -> str:
    """Hash the parsed definitions, so comment and formatting edits keep the digest."""
    from increment.semantics.loader import _load

    defs = _load(path, advise=False) if definitions is None else definitions
    declared = defs.model_dump(mode="json")
    if defs._shared_metrics is not None:
        declared["shared_metrics"] = defs._shared_metrics.selection
    encoded = json.dumps(declared, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _loaded_digest(path: Path) -> str | None:
    """The digest of the definitions on disk, or None when they no longer load."""
    # Coded refusals, undecodable text and impossible YAML values are all ValueErrors.
    try:
        return _definitions_digest(path)
    except (ValueError, OSError):
        return None


def _require_unchanged_definitions(path: Path, expected_digest: str | None) -> None:
    digest = _loaded_digest(path)
    if digest is None or digest != expected_digest:
        _refuse("kernel.definitions.catalog_stale", path=str(path))


def _catalog_path(path: Path) -> Path:
    return (
        path.with_suffix(path.suffix + ".kernel.json")
        if path.is_file()
        else path / ".increment-kernel-catalog.json"
    )


def _select_catalog_path(path: Path, override: str | os.PathLike[str] | None) -> Path:
    if override is None:
        return _catalog_path(path)
    requested = Path(override).absolute()
    try:
        target = requested.parent.resolve() / requested.name
        if target.is_symlink():
            _refuse("kernel.definitions.catalog_invalid_destination", path=str(target))
    except (OSError, RuntimeError):
        _refuse("kernel.definitions.catalog_unwritable", path=str(requested))
    definitions = path.resolve()
    if target == definitions or (
        path.is_dir()
        and target.is_relative_to(definitions)
        and any(
            Path(part).match("*.yaml") or Path(part).match("*.yml")
            for part in target.relative_to(definitions).parts
        )
    ):
        _refuse("kernel.definitions.catalog_invalid_destination", path=str(target))
    return target


def _existing_catalog(path: Path, *, protect: bool) -> dict[str, Any] | None:
    try:
        if protect and not stat.S_ISREG(path.lstat().st_mode):
            _refuse("kernel.definitions.catalog_invalid_destination", path=str(path))
        catalog = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (json.JSONDecodeError, UnicodeDecodeError):
        if protect:
            _refuse("kernel.definitions.catalog_invalid_destination", path=str(path))
        raise
    if protect and not (
        isinstance(catalog, dict)
        and set(catalog) == {"schema_version", "definitions_digest", "experiments"}
        and type(catalog["schema_version"]) is int
        and catalog["schema_version"] in (1, _CATALOG_VERSION)
        and isinstance(catalog["definitions_digest"], str)
        and isinstance(catalog["experiments"], dict)
    ):
        _refuse("kernel.definitions.catalog_invalid_destination", path=str(path))
    return catalog


def _write_catalog(
    path: Path,
    catalog_path: Path,
    experiment: Experiment,
    expected_digest: str | None,
    *,
    protect: bool,
) -> None:
    payload = json.loads(experiment.to_json())
    try:
        catalog_path.parent.mkdir(parents=True, exist_ok=True)
        with _catalog_lock(catalog_path.with_suffix(catalog_path.suffix + ".lock")):
            _require_unchanged_definitions(path, expected_digest)
            previous = _existing_catalog(catalog_path, protect=protect)
            catalog: dict[str, Any]
            if (
                previous is not None
                and previous.get("schema_version") == _CATALOG_VERSION
                and previous.get("definitions_digest") == expected_digest
            ):
                catalog = previous
            else:
                catalog = {
                    "schema_version": _CATALOG_VERSION,
                    "definitions_digest": expected_digest,
                    "experiments": {},
                }
            catalog["experiments"][experiment.experiment_id] = payload
            _replace_catalog(catalog_path, catalog)
    except OSError:
        _refuse("kernel.definitions.catalog_unwritable", path=str(catalog_path))


def _replace_catalog(catalog_path: Path, catalog: dict[str, Any]) -> None:
    data = json.dumps(catalog, sort_keys=True, separators=(",", ":")) + "\n"
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{catalog_path.name}.", dir=catalog_path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, catalog_path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@overload
def from_frame(
    frame: IntoDataFrame,
    *,
    shape: Literal["summary"],
    unit: str,
    group: str,
    control: object | None = None,
    metrics: MetricsArg,
    experiment_id: str = "frame",
    design: Randomized | Encouragement | Observational | None = None,
    plan: AnalysisPlan | None = None,
    uptake: str | None = None,
    on_unassigned: Literal["error", "exclude"] = "error",
    cluster: str | None = None,
    intervention_grain: Literal["unit", "cluster"] = "unit",
    exposure_date: str | None = None,
    breakouts: Sequence[str] = (),
) -> tuple[Experiment, ExperimentReader]: ...


@overload
def from_frame(
    frame: IntoDataFrame,
    *,
    shape: Literal["panel"],
    unit: str,
    group: str,
    date: str,
    control: object | None = None,
    metrics: MetricsArg,
    experiment_id: str = "frame",
    design: Randomized | Encouragement | Observational | None = None,
    plan: AnalysisPlan | None = None,
    uptake: str | None = None,
    exposure_date: str | None = None,
    observation_end: dt.date | dt.datetime | str | int | float | None = None,
    breakouts: Sequence[str] = (),
    on_unassigned: Literal["error", "exclude"] = "error",
    cluster: str | None = None,
) -> tuple[Experiment, ExperimentReader]: ...


def from_frame(  # noqa: PLR0913
    frame: IntoDataFrame,
    *,
    shape: Literal["summary", "panel"],
    unit: str | _Unset = UNSET,
    group: str | _Unset = UNSET,
    date: str | _Unset = UNSET,
    control: object | None = None,
    metrics: MetricsArg | _Unset = UNSET,
    experiment_id: str = "frame",
    design: Randomized | Encouragement | Observational | None = None,
    plan: AnalysisPlan | None = None,
    uptake: str | None = None,
    on_unassigned: Literal["error", "exclude"] = "error",
    cluster: str | None = None,
    intervention_grain: Literal["unit", "cluster"] | _Unset = UNSET,
    exposure_date: str | None = None,
    observation_end: dt.date | dt.datetime | str | int | float | None | _Unset = UNSET,
    breakouts: Sequence[str] = (),
) -> tuple[Experiment, ExperimentReader]:
    """Build an experiment from a unit-summary or unit-panel frame.

    Each shape accepts only the keywords its overload declares.
    """
    supplied = {
        name: value
        for name, value in (
            ("unit", unit),
            ("group", group),
            ("date", date),
            ("control", control),
            ("metrics", metrics),
            ("experiment_id", experiment_id),
            ("design", design),
            ("plan", plan),
            ("uptake", uptake),
            ("on_unassigned", on_unassigned),
            ("cluster", cluster),
            ("intervention_grain", intervention_grain),
            ("exposure_date", exposure_date),
            ("observation_end", observation_end),
            ("breakouts", breakouts),
        )
        if not isinstance(value, _Unset)
    }
    if shape == "summary":
        # Binding the supplied keywords raises the TypeError a direct call would.
        signature(_bind_summary).bind(frame, **supplied)
        assert not isinstance(unit, _Unset)
        assert not isinstance(group, _Unset)
        assert not isinstance(metrics, _Unset)
        binding = _bind_summary(
            frame,
            unit=unit,
            group=group,
            control=control,
            metrics=metrics,
            experiment_id=experiment_id,
            design=design,
            plan=plan,
            uptake=uptake,
            on_unassigned=on_unassigned,
            cluster=cluster,
            intervention_grain=(
                "unit" if isinstance(intervention_grain, _Unset) else intervention_grain
            ),
            exposure_date=exposure_date,
            breakouts=breakouts,
        )
    elif shape == "panel":
        signature(_bind_panel).bind(frame, **supplied)
        assert not isinstance(unit, _Unset)
        assert not isinstance(group, _Unset)
        assert not isinstance(date, _Unset)
        assert not isinstance(metrics, _Unset)
        binding = _bind_panel(
            frame,
            unit=unit,
            group=group,
            date=date,
            control=control,
            metrics=metrics,
            experiment_id=experiment_id,
            design=design,
            plan=plan,
            uptake=uptake,
            exposure_date=exposure_date,
            observation_end=None if isinstance(observation_end, _Unset) else observation_end,
            breakouts=breakouts,
            on_unassigned=on_unassigned,
            cluster=cluster,
        )
    else:
        _refuse("kernel.request.invalid", field="shape must be summary or panel")
    return resolver_for(binding)


def from_definitions(
    definitions_path: str | os.PathLike[str],
    con: SQLBackend | None = None,
    *,
    experiment_name: str | None = None,
    backend: str | None = None,
    store: Literal["auto", "always", "none"] = "auto",
    on_mixed_assignment: Literal["error", "warn", "exclude"] = "error",
    source_snapshot_evidence: SourceSnapshotEvidence | None = None,
    catalog_path: str | os.PathLike[str] | None = None,
) -> tuple[Experiment, ExperimentReader]:
    """Bind warehouse definitions, including selected portable metrics, or reopen offline.

    ``catalog_path`` names the catalog file and puts its lock in the same
    directory. Use the same path to reopen offline. Omit it to keep both
    files beside the definitions.
    """
    require_warehouse("from_definitions")
    path = Path(definitions_path)
    catalog = _select_catalog_path(path, catalog_path)
    protect = catalog_path is not None
    if con is None:
        catalog_label = str(catalog if protect else path)
        if not catalog.is_file():
            _refuse("kernel.definitions.catalog_missing", path=catalog_label)
        try:
            contents = json.loads(catalog.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            _refuse("kernel.definitions.catalog_stale", path=catalog_label)
        if not isinstance(contents, dict) or contents.get("schema_version") != _CATALOG_VERSION:
            _refuse("kernel.definitions.catalog_stale", path=catalog_label)
        _require_unchanged_definitions(path, contents.get("definitions_digest"))
        experiments = contents.get("experiments")
        if not isinstance(experiments, dict):
            _refuse("kernel.definitions.catalog_stale", path=catalog_label)
        name = experiment_name
        if name is None:
            if len(experiments) != 1:
                _refuse("kernel.request.invalid", field="experiment_name is required")
            name = next(iter(experiments))
        payload = experiments.get(name)
        if not isinstance(payload, dict):
            _refuse("kernel.definitions.catalog_missing", path=catalog_label)
        experiment = Experiment.from_json(json.dumps(payload))
        return experiment, ExperimentReader(None, experiment)

    from increment.semantics.loader import load

    if protect:
        try:
            _existing_catalog(catalog, protect=True)
        except OSError:
            _refuse("kernel.definitions.catalog_unwritable", path=str(catalog))

    definitions = None
    if experiment_name is None:
        definitions = load(path)
        if len(definitions.experiments) != 1:
            _refuse("kernel.request.invalid", field="experiment_name is required")
        experiment_name = definitions.experiments[0].name
    assert con is not None
    binding, definitions_digest = _bind_definitions(
        experiment_name,
        path,
        con,
        backend=backend,
        store=store,
        on_mixed_assignment=on_mixed_assignment,
        source_snapshot_evidence=source_snapshot_evidence,
        definitions=definitions,
    )

    def write_catalog(captured: Experiment) -> None:
        _write_catalog(path, catalog, captured, definitions_digest, protect=protect)

    experiment, reader = resolver_for(
        binding,
        record_schema=True,
        catalog_writer=write_catalog,
        definitions_guard=lambda: _require_unchanged_definitions(path, definitions_digest),
    )
    try:
        write_catalog(experiment)
    except BaseException:
        reader.close()
        raise
    return experiment, reader


def from_unit_day_artifact(
    store: ArtifactStore,
    ref: UnitDayArtifactRef,
    *,
    expected_context: ArtifactContext,
    verification: Literal["lazy_digest"] = "lazy_digest",
) -> tuple[Experiment, ExperimentReader]:
    require_warehouse("from_unit_day_artifact")
    return resolver_for(
        _bind_artifact(store, ref, expected_context=expected_context, verification=verification)
    )


def from_switchback_frame(  # noqa: PLR0913
    frame: IntoDataFrame,
    *,
    unit: str,
    cycle: str,
    period: str | None = None,
    step: str | None = None,
    timestamp: str | None = None,
    group: str,
    metrics: MetricsArg,
    identification: Randomized | None = None,
    assignment: SwitchbackAssignment | None = None,
    experiment_id: str = "frame",
    plan: AnalysisPlan | None = None,
    contrast_references: Mapping[str, UnitCycleReference] | None = None,
    schedule: SwitchbackObservationSchedule | None = None,
    pre_assignment_forecasts: IntoDataFrame | None = None,
) -> tuple[Experiment, ExperimentReader]:
    """Bind a switchback frame and return its experiment and reader.

    ``identification`` and ``assignment`` may be omitted when ``schedule`` came from
    ``draw_switchback_schedule``, which supplies them.
    """
    binding = _bind_switchback(
        frame,
        unit=unit,
        cycle=cycle,
        period=period,
        step=step,
        timestamp=timestamp,
        group=group,
        metrics=metrics,
        identification=identification,
        assignment=assignment,
        experiment_id=experiment_id,
        plan=plan,
        contrast_references=contrast_references,
        schedule=schedule,
        pre_assignment_forecasts=pre_assignment_forecasts,
    )
    return resolver_for(binding)


def from_moments(
    rows: Sequence[Mapping[str, object]],
    *,
    metrics: MetricsArg,
    control: object | None = None,
    experiment_id: str | None = None,
    design: Randomized | Encouragement | Observational | None = None,
    plan: AnalysisPlan | None = None,
) -> tuple[Experiment, ExperimentReader]:
    from increment._frame_validation import require_moment_rows

    require_moment_rows(rows, constructor="from_moments")
    binding = _bind_moments(
        rows,
        metrics=metrics,
        control=control,
        experiment_id=experiment_id,
        design=design,
        plan=plan,
    )
    return resolver_for(binding)
