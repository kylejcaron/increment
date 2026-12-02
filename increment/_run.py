from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime
from typing import TYPE_CHECKING, Any, Literal, cast

from increment._analysis_config import UNSET, _Unset
from increment._binding import require_reader
from increment._compile_gaps import translating_compile_gaps
from increment._execute import _run_identity_hashes
from increment._interpretation import EffectEstimate
from increment.comparisons import ComparisonRow
from increment.errors import CodedError, InvalidRequestError, RefusalSpec, WireFormatError, refuse
from increment.estimation.readout_types import (
    ReadoutAssembly,
    ScopedReadout,
    merge_collection_metadata,
)
from increment.kernel.contracts import (
    BreakoutIdentity,
    CellKey,
    CompiledPlanBinding,
    Registration,
    View,
    _refuse,
    contract_hash,
    method_config_hash,
    method_estimator_id,
    metric_hash,
)
from increment.kernel.ports import (
    DecisionLogPort,
    ResultsStorePort,
    RunHandlePort,
    RunRecord,
    program_store_operations,
)
from increment.kernel.program_refusals import refuse_store
from increment.result_envelope import AnalysisEnvelope, ResultCell, _cell_order, result_rows

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame
    from pydantic import BaseModel

    from increment._binding import ExperimentReader, SourceBinding
    from increment._evidence_types import SequentialCaptureRequest
    from increment._literals import Backend, ValueScale
    from increment.breakout.estimates import (
        BreakoutEstimates,
        DailyLiftEstimates,
        DailyMetricValues,
        LiftEstimates,
    )
    from increment.decide.evaluator import Decisions
    from increment.decision import CompiledDecisionPlan, ContrastContext
    from increment.estimation.contrast_results import ContrastResults
    from increment.estimation.engine import Method
    from increment.estimation.inference import Prior
    from increment.estimation.readout_types import ReadoutMetadata
    from increment.estimation.results import LiftEstimate
    from increment.kernel.context import EvidenceExecutionContext
    from increment.kernel.experiment import Experiment
    from increment.readouts._comparisons import ComparisonRequest
    from increment.semantics.models import Metric


_CONTRAST_CONTEXT_NOT_PORTABLE = RefusalSpec(
    "wire.procedure.contrast_context",
    WireFormatError,
    template="switchback contrast runs carry no portable arm decision plan; {action} is unavailable",
)
_LIVE_RAW_SET_NOT_PORTABLE = RefusalSpec(
    "wire.result.raw_outcomes_unavailable",
    WireFormatError,
    template="a live confidence-set result depends on raw outcomes; {action} is unavailable",
)
_READOUT_SCOPE_REQUIRED = RefusalSpec(
    "results.readout.scope_required",
    InvalidRequestError,
    template="run {run_id} holds several result views; pass one of them to readout(view)",
    keys=frozenset({"scope_hashes"}),
)
_READOUT_SCOPE_UNKNOWN = RefusalSpec(
    "results.readout.scope_unknown",
    InvalidRequestError,
    template="run {run_id} did not execute the requested view; pass a view the run selected",
    keys=frozenset({"scope_hash"}),
)
_READOUT_NOT_RETAINED = RefusalSpec(
    "results.readout.not_retained",
    InvalidRequestError,
    template=(
        "run {run_id} keeps only its saved result cells; read its cells or envelope, "
        "or run the experiment again for its result collections"
    ),
)

# A printed run lists at most this many cells per view and counts the rest.
_REPR_CELLS_PER_VIEW = 20


@dataclass(frozen=True, slots=True, repr=False)
class RunResult:
    cells: tuple[ResultCell, ...]
    effects: tuple[EffectEstimate | None, ...]
    decisions: Decisions
    run: RunRecord
    live_rows: tuple[LiftEstimate | None, ...] = ()
    _scoped: tuple[ScopedReadout, ...] = field(default=(), compare=False)
    _row_models: tuple[type[BaseModel], ...] = field(default=(), compare=False)
    _input_backend: Backend | None = field(default=None, compare=False)

    @classmethod
    def from_handle(cls, handle: RunHandlePort, *, registration: Registration) -> RunResult:
        """Restore a saved run's portable cells and decide them again under ``registration``.

        The saved decision plan must belong to ``registration``. Live readouts are
        not stored, so every restored cell reports none and ``readout`` refuses. A
        saved switchback run keeps no decision plan and refuses with
        ``store.decision.reference_invalid``; read its cells with
        ``handle.envelope()``, ``store.query`` or ``store.history``.
        """
        from increment.decide import decide

        decisions = decide(handle, registration)
        envelope = handle.envelope()
        return cls(
            cells=envelope.cells,
            effects=tuple(cell.summary for cell in envelope.cells),
            decisions=decisions,
            run=handle.run,
            live_rows=(None,) * len(envelope.cells),
        )

    @property
    def metadata(self) -> ReadoutMetadata | None:
        """The run's scope, integrity, family and capture record."""
        return self.run.metadata

    @property
    def envelope(self) -> AnalysisEnvelope:
        """The portable result cells with the run's metadata."""
        return AnalysisEnvelope(self.cells, self.run.metadata)

    def readout(
        self, view: View | None = None
    ) -> (
        LiftEstimates | DailyLiftEstimates | DailyMetricValues | BreakoutEstimates | ContrastResults
    ):
        """Return the result collection one executed view produced, unchanged.

        ``view`` may be omitted only when the run executed one view. A result
        restored from a store or a pickle keeps its portable cells only.
        """
        if not self._scoped:
            refuse(_READOUT_NOT_RETAINED, run_id=self.run.run_id)
        if view is None:
            if len(self._scoped) != 1:
                refuse(
                    _READOUT_SCOPE_REQUIRED,
                    run_id=self.run.run_id,
                    scope_hashes=tuple(
                        part.scope.hash() for part in self._scoped if part.scope is not None
                    ),
                )
            return self._scoped[0].collection
        scope_hash = view.hash()
        for part in self._scoped:
            if part.scope is not None and part.scope.hash() == scope_hash:
                return part.collection
        refuse(_READOUT_SCOPE_UNKNOWN, run_id=self.run.run_id, scope_hash=scope_hash)

    def to_frame(
        self,
        *,
        backend: Backend | None = None,
        columns: Sequence[str] | Literal["summary"] | None = None,
    ) -> IntoDataFrame:
        """Project every result row with its view and qualification columns as one native frame.

        Each row leads with ``scope_view`` and ``scope_values``, the ``view`` and
        ``values`` of the scope that produced it, and ``scope_key``, which identifies
        that view, then keeps its collection's ``to_frame`` columns; qualification
        columns describe the whole run. A restored result projects its saved cells
        the same way, and a live confidence-set row appears as ``render`` shows it.
        Views with different row types share their common columns;
        ``readout(view).to_frame()`` returns one view's frame. ``columns`` selects
        typed columns as there; ``columns="summary"`` keeps each view's compact
        preset and refuses with ``results.frame.summary_unavailable`` when a view's
        collection has none. A selection always keeps the scope columns and
        ``view_partial``.
        """
        from itertools import groupby

        from increment._literals import default_frame_backend
        from increment.breakout.projection import result_frame

        groups = [
            (model, tuple(rows))
            for model, rows in groupby(result_rows(self.cells, self.live_rows), key=type)
        ]
        if not groups:
            if not self._row_models:
                refuse(_READOUT_NOT_RETAINED, run_id=self.run.run_id)
            groups = [(model, ()) for model in self._row_models]
        return result_frame(
            cast(Any, groups),
            self.metadata,
            scopes=tuple(cell.identity.scope for cell in self.cells),
            backend=default_frame_backend(backend or self._input_backend),
            columns=columns,
        )

    def __repr__(self) -> str:
        from increment._interpretation import _varying_fields
        from increment.breakout.projection import scope_key

        program = self.decisions.program
        verdict = program.status
        if program.reason_codes:
            verdict += f" ({', '.join(program.reason_codes)})"
        lines = [f"RunResult {self.run.run_id}", f"Program verdict: {verdict}"]
        if not self.cells:
            lines.append("No result cells")
        views: dict[str | None, list[int]] = {}
        for index, cell in enumerate(self.cells):
            scope = cell.identity.scope
            views.setdefault(None if scope is None else scope_key(scope), []).append(index)
        indent = "  " if len(views) > 1 else ""
        rows = result_rows(self.cells, self.live_rows)
        names = {
            "run": "Whole-window",
            "breakout": "Breakout",
            "daily": "Daily",
            "asof": "As-of",
            "switchback": "Switchback",
        }
        for indexes in views.values():
            scope = self.cells[indexes[0]].identity.scope
            varying = _varying_fields(self.cells[index].identity.key for index in indexes)
            if indent and scope is None:
                lines.append("No recorded view:")
            elif indent and scope is not None:
                heading = names[scope.view]
                if scope.view in ("daily", "asof"):
                    heading += " values" if scope.values else " lift"
                if scope.completion_policy:
                    heading += ", completed windows only"
                if scope.time_basis == "cohort":
                    heading += ", cohort time basis"
                lines.append(f"{heading}:")
            for index in indexes[:_REPR_CELLS_PER_VIEW]:
                line = _compact_cell_line(
                    self.cells[index], self.effects[index], rows[index], varying
                )
                lines.append(f"{indent}{line}")
            if len(indexes) > _REPR_CELLS_PER_VIEW:
                lines.append(f"{indent}… {len(indexes) - _REPR_CELLS_PER_VIEW} more cells")
        readout = (
            ""
            if not self._scoped
            else " or result.readout()"
            if len(self._scoped) == 1
            else " or result.readout(view)"
        )
        lines.append(f"Full readout: render(result){readout}")
        return "\n".join(lines)

    def __reduce__(self):
        reason = self.run.decision_plan_unavailable_reason
        if reason is not None:
            raise WireFormatError(
                "An in-memory-only decision plan cannot be serialized",
                code=reason,
                context={"run_id": self.run.run_id},
            )
        if any(row is not None for row in self.live_rows):
            refuse(_LIVE_RAW_SET_NOT_PORTABLE, action="serialization")
        return type(self), (
            self.cells,
            self.effects,
            self.decisions,
            self.run,
            self.live_rows,
            (),
            self._row_models,
            self._input_backend,
        )


def _compact_cell_line(
    cell: ResultCell, effect: EffectEstimate | None, row: Any, varying: frozenset[str]
) -> str:
    """Print one cell as its coordinates, retained effect and availability."""
    from increment._interpretation import (
        _cell_coordinates,
        _confidence_set_text,
        _effect_text,
        _has_sampling_result,
        _retained_set_text,
        _retained_unavailable_reason,
    )

    # A set its bounds cannot show (every value, none, typed endpoints) is printed
    # from the row's own set, and the point is printed without bounds.
    owned = None if effect is None else _retained_set_text(row, effect.value_scale)
    if effect is not None and owned is not None:
        effect = replace(effect, lower=None, upper=None, intervals=(), geometry=None)
    name = "mean" if cell.row_kind in ("daily_metric", "asof_metric") else "effect"
    text = None if effect is None else _effect_text(effect, label=name)
    if text is None:
        text = f"{name} unavailable"
        if owned is None and effect is not None and effect.reason is not None:
            text += f" ({effect.reason})"
    confidence_set = (
        owned if owned is not None else None if effect is None else _confidence_set_text(effect)
    )
    if confidence_set is not None:
        text += f"; {confidence_set}"
    if effect is not None and effect.qualification is not None:
        text += f"; qualification={effect.qualification}"
    # Available means a point or a usable retained set, whatever the cell's portable
    # operations; otherwise the set's own reason, the row's failure, then the cell's
    # status says why not.
    unusable = _retained_unavailable_reason(row)
    if unusable is not None:
        text += f"; status=unavailable; reason={unusable}"
    elif _has_sampling_result(row):
        text += "; status=available"
    elif getattr(row, "failure_code", None) is not None:
        text += f"; status=unavailable; code={row.failure_code}"
    else:
        status = cell.components["sampling"][0]
        text += f"; status={status.state}"
        if status.code is not None:
            text += f"; code={status.code}"
    # A fallback to another scale is labelled with the scale it shows.
    key, shown = cell.identity.key, varying
    if effect is not None and key.value_scale not in (None, effect.value_scale):
        key = key.model_copy(update={"value_scale": effect.value_scale})
        shown = varying | {"value_scale"}
    return f"{_cell_coordinates(key, shown)}: {text}"


@dataclass(frozen=True, slots=True)
class _InMemoryRunHandle:
    run: RunRecord

    def get(self, identity):
        for cell in self.run.cells:
            if cell.identity.hash() == identity.hash():
                return cell
        raise CodedError(
            "Cell is absent from the in-memory run",
            code="store.run.roster_mismatch",
            context={"identity_hash": identity.hash()},
        )

    def envelope(self) -> AnalysisEnvelope:
        return AnalysisEnvelope(self.run.cells, self.run.metadata)


def _validate_registered_options(
    compiled_plan: CompiledDecisionPlan | ContrastContext, options: Mapping[str, object]
) -> None:
    values = dict(options)
    requested_metrics = values.pop("metrics", None)
    if requested_metrics is not None:
        names = {
            item if isinstance(item, str) else getattr(item, "name", None)
            for item in cast(Sequence[object], requested_metrics)
        }
        if names != set(compiled_plan.procedures):
            raise CodedError(
                "Registered run cannot omit or add decision metrics",
                code="store.decision.reference_invalid",
                context={},
            )
    if values:
        raise CodedError(
            "Run options cannot override registered decision or population settings",
            code="store.decision.reference_invalid",
            context={"options": tuple(sorted(values))},
        )


def _require_registered_plan(registration: Registration, plan: CompiledDecisionPlan) -> None:
    if not registration.matches(plan):
        raise CodedError(
            "Analysis execution plan differs from its pre-estimation registration",
            code="store.decision.reference_invalid",
            context={},
        )


def _require_registered_contrast(registration: Registration, contrast: ContrastContext) -> None:
    if registration.registration_hash != contract_hash(
        "registration", contrast.model_dump(mode="json")
    ):
        raise CodedError(
            "Switchback contrast context differs from its pre-estimation registration",
            code="store.decision.reference_invalid",
            context={},
        )


def _contrast_context(binding: SourceBinding) -> Any | None:
    context = binding.context
    return context if not hasattr(context, "plan") and hasattr(context, "procedures") else None


def _events(run: RunRecord, decisions: Decisions, binding: CompiledPlanBinding) -> tuple[Any, ...]:
    operations = program_store_operations()
    cells_by_hash = {cell.identity.hash(): cell for cell in run.cells}
    metadata = run.metadata
    if metadata is None:
        raise CodedError(
            "Registered decision events require complete run metadata",
            code="store.run.metadata_mismatch",
            context={"run_id": run.run_id},
        )
    scope = metadata.scope
    output: list[Any] = []
    for verdict in decisions.families:
        if verdict.procedure not in {"bh", "e_bh", "bonferroni"}:
            continue
        family_scope = next(
            family
            for family in scope.families
            if family.family_id == verdict.family_id
            and family.source_snapshot_id == verdict.source_snapshot_id
            and str(family.analysis_population) == verdict.analysis_population
        )
        references = tuple(
            operations.DecisionReference(cells_by_hash[member.identity_hash].identity, run.run_id)
            for member in verdict.members
            if member.identity_hash in cells_by_hash
        )
        if len(references) != len(verdict.members):
            raise CodedError(
                "Family decision does not resolve to the complete stored roster",
                code="store.run.roster_mismatch",
                context={"family_id": verdict.family_id},
            )
        family_q = family_scope.family.q if family_scope.family is not None else None
        alpha_spent = float(family_q or 0.05)
        threshold = alpha_spent
        source = scope.by_source.get(verdict.source_snapshot_id)
        integrity = (
            "unknown"
            if source is None
            else ",".join(
                sorted(
                    {
                        result.status.value
                        for result in source.integrity
                        if str(result.analysis_population) == "assigned"
                    }
                )
            )
            or "unknown"
        )
        event_rule = cast(
            Literal["bh", "ebh", "bonferroni"],
            {"bh": "bh", "e_bh": "ebh", "bonferroni": "bonferroni"}[verdict.procedure],
        )
        output.append(
            operations.DecisionEvent(
                experiment_id=run.experiment_id,
                family_id=verdict.family_id,
                registration_hash=run.registration_hash or binding.registration_hash,
                decided_at=datetime.now(UTC),
                rule=event_rule,
                threshold=threshold,
                alpha_spent=alpha_spent,
                references=references,
                evidence_digest=operations.run_digest(run),
                integrity_status=integrity,
                outcome=verdict.status,
                reason_codes=verdict.reason_codes,
                decision_plan=binding,
            )
        )
    return tuple(output)


def _execution_config_for_cell(binding: SourceBinding, cell: Any) -> tuple[Any, tuple[Any, ...]]:
    from increment._analysis_config import effective_methods

    key = cell.identity.key
    # A compliance cell estimates the declared uptake, whichever outcome row names it.
    if key.estimand == "compliance":
        uptake = getattr(binding.design, "uptake", None)
        if uptake is not None:
            from increment.estimation.engine import Method

            return uptake, (Method(name="unadjusted"),)

    configs = getattr(binding.context, "configs", None)
    if configs is None:
        raise CodedError(
            "Execution method identity is unavailable",
            code="store.run.identity_incomplete",
            context={"field": "method_identity"},
        )
    config = next((item for item in configs if item.metric.name == key.metric), None)
    if config is None:
        raise CodedError(
            "Cell metric has no execution configuration",
            code="store.run.identity_incomplete",
            context={"field": "metric_identity"},
        )
    return config.metric, tuple(effective_methods(config, design=binding.design))


def _execution_identities(
    binding: SourceBinding,
    results: Any,
    decision_method: Any,
    sensitivity_methods: Any,
    extra_metrics: Sequence[Any] = (),
) -> tuple[dict[tuple[str, str, str], Method], dict[str, Any]]:
    """The effective method of each emitted cell and the metric declarations it names."""
    from increment.estimation.engine import Method

    design = binding.design
    procedures = binding.plan.procedures
    cells = results.as_cells()
    cell_metrics = {cell.identity.key.metric for cell in cells}
    metrics = {metric.name: metric for metric in (*binding.metrics, *extra_metrics)}
    if "uptake" in cell_metrics and "uptake" not in metrics:
        from increment.semantics.models import MeanMetric

        uptake = getattr(design, "uptake", None)
        metrics["uptake"] = MeanMetric(
            name="uptake",
            entity="__uptake__",
            fact="__uptake__",
            aggregation="avg_event",
            window_days=getattr(uptake, "window_days", None),
        )
    methods: dict[tuple[str, str, str], Method] = {}
    method_overrides: list[Method] = []
    if isinstance(decision_method, Method):
        method_overrides.append(decision_method)
    if sensitivity_methods is not UNSET:
        method_overrides.extend(cast(Sequence[Method], sensitivity_methods))
    for cell in cells:
        key = cell.identity.key
        estimator = key.method or "unadjusted"
        role = key.method_role or "decision"
        procedure = procedures.get(key.metric)
        declared_methods: tuple[Method | None, ...] = (
            ()
            if procedure is None
            else (
                getattr(procedure, "decision_method", None),
                *getattr(procedure, "sensitivity_methods", ()),
            )
        )
        selected = next(
            (
                method
                for method in (*method_overrides, *declared_methods)
                if isinstance(method, Method) and method.name == estimator
            ),
            None,
        )
        if selected is None:
            selected = Method.cuped() if estimator == "cuped" else Method(name=estimator)
        methods[(key.metric, estimator, role)] = selected
    return methods, metrics


def _execution_identity_fields(
    binding: SourceBinding,
    cell: ResultCell,
    identity_methods: Mapping[tuple[str, str, str], Any] | None = None,
    identity_metrics: Mapping[str, Any] | None = None,
) -> dict[str, str | None]:
    key = cell.identity.key
    if key.estimand == "compliance":
        metric = _execution_config_for_cell(binding, cell)[0]
    else:
        metric = None if identity_metrics is None else identity_metrics.get(key.metric)
    if key.kind == "contrast":
        if metric is None:
            metric = next((item for item in binding.metrics if item.name == key.metric), None)
        if metric is None:
            raise CodedError(
                "Contrast cell has no matching metric declaration",
                code="store.run.identity_incomplete",
                context={"field": "metric_identity"},
            )
        contrast = _contrast_context(binding)
        procedure = None if contrast is None else contrast.procedures.get(key.metric)
        reference = None if procedure is None else procedure.reference
        return {
            "metric_hash": metric_hash(metric),
            "estimator_id": key.method,
            "method_config_hash": contract_hash(
                "contrast_reference_config",
                None if reference is None else reference.model_dump(mode="json"),
            ),
            "method_instance_id": f"{key.metric}:{key.method_role}:{key.method}",
        }
    if key.method is None and key.method_role is None:
        if metric is None:
            metric = _execution_config_for_cell(binding, cell)[0]
        return {
            "metric_hash": metric_hash(metric),
            "estimator_id": None,
            "method_config_hash": None,
            "method_instance_id": None,
        }
    method = (
        None
        if identity_methods is None
        else identity_methods.get(
            (key.metric, key.method or "unadjusted", key.method_role or "decision")
        )
    )
    methods: Sequence[Any] = ()
    if metric is None or method is None:
        configured_metric, methods = _execution_config_for_cell(binding, cell)
        if metric is None:
            metric = configured_metric
    if method is None:
        for index, candidate in enumerate(methods):
            role = "decision" if index == 0 else "sensitivity"
            if candidate.name == key.method and role == key.method_role:
                method = candidate
                break
    if method is None:
        raise CodedError(
            "Cell method has no matching execution configuration",
            code="store.run.identity_incomplete",
            context={"field": "method_identity"},
        )
    estimator = method_estimator_id(method)
    if estimator is None:
        raise CodedError(
            "Cell estimator has no registered execution identity",
            code="store.run.identity_incomplete",
            context={"field": "estimator_id"},
        )
    method_instance_id = f"{key.metric}:{key.method_role}:{method.name}"
    try:
        config_hash = method_config_hash(method, method_instance_id=method_instance_id)
    except CodedError as error:
        if error.code != "kernel.method.implementation_ref_missing":
            raise
        config_hash = None
    return {
        "metric_hash": metric_hash(metric),
        "estimator_id": estimator,
        "method_config_hash": config_hash,
        "method_instance_id": method_instance_id,
    }


def _metadata_with_cell_scales(metadata: Any, cells: Sequence[ResultCell]) -> Any:
    """Project records to emitted cells while retaining the declared family scope."""
    if metadata is None:
        return None

    cells_by_source: dict[str | None, list[CellKey]] = {}
    for cell in cells:
        cells_by_source.setdefault(cell.identity.source_snapshot_id, []).append(cell.identity.key)

    key_map: dict[Any, Any] = {}
    records = []
    for record in metadata.cells:
        candidates = cells_by_source.get(record.source_snapshot_id, [])
        if record.cell in candidates:
            key = record.cell
        else:
            matching = [
                candidate
                for candidate in candidates
                if candidate.model_copy(update={"value_scale": None})
                == record.cell.model_copy(update={"value_scale": None})
            ]
            if len(matching) != 1:
                continue
            key = matching[0]
        key_map[record.cell] = key
        records.append(record.model_copy(update={"cell": key}) if key != record.cell else record)

    filtered = len(records) != len(metadata.cells)
    if not filtered and not any(old != new for old, new in key_map.items()):
        return metadata

    def rekey(key):
        return key_map.get(key, key)

    by_source = {
        source_id: source.model_copy(
            update={
                "cells": tuple(sorted({rekey(key) for key in source.cells}, key=_cell_order)),
                "decision_cells": tuple(
                    sorted({rekey(key) for key in source.decision_cells}, key=_cell_order)
                ),
            }
        )
        for source_id, source in metadata.scope.by_source.items()
    }
    scope = metadata.scope.model_copy(
        update={
            "cells": tuple(sorted({rekey(key) for key in metadata.scope.cells}, key=_cell_order)),
            "decision_cells": tuple(
                sorted({rekey(key) for key in metadata.scope.decision_cells}, key=_cell_order)
            ),
            "by_source": by_source,
            "families": tuple(
                family.model_copy(
                    update={
                        "members": tuple(
                            sorted({rekey(key) for key in family.members}, key=_cell_order)
                        )
                    }
                )
                for family in metadata.scope.families
            ),
        }
    )
    records = tuple(
        sorted(
            records,
            key=lambda record: (
                0 if record.cell.analysis_population == "assigned" else 1,
                record.source_snapshot_id,
                _cell_order(record.cell),
            ),
        )
    )
    partial_reason = metadata.partial_reason
    if filtered:
        partial_reason = tuple(
            item
            for item in ("slice", "filter", "cross_snapshot_concat")
            if item in (*partial_reason, "filter")
        )
    return metadata.model_copy(
        update={
            "scope": scope,
            "cells": records,
            "partial": metadata.partial or filtered,
            "partial_reason": partial_reason,
        }
    )


def _execution_overrides(
    binding: SourceBinding,
    rows: Any,
    options: Mapping[str, object] | None,
    *,
    contrast: bool,
) -> tuple[Mapping[tuple[str, str, str], Any] | None, Mapping[str, Any] | None, bool]:
    if contrast:
        return None, {metric.name: metric for metric in binding.metrics}, False
    if not options or not any(
        name in options
        for name in ("decision_method", "sensitivity_methods", "metrics", "exploratory_metrics")
    ):
        return None, None, False

    selected_metrics = options.get("metrics", ())
    extra_metrics = (
        tuple(
            metric
            for metric in selected_metrics
            if not isinstance(metric, str)
            and hasattr(metric, "name")
            and hasattr(metric, "model_dump")
        )
        if isinstance(selected_metrics, Sequence)
        else ()
    )
    exploratory_names = options.get("exploratory_metrics")
    if exploratory_names:
        from increment._exploratory import select_exploratory

        extra_metrics += tuple(
            select_exploratory(binding, cast(Sequence[str], exploratory_names), caller="run")
        )
    methods, metrics = _execution_identities(
        binding,
        rows,
        cast(Any, options.get("decision_method")),
        cast(Any, options.get("sensitivity_methods", ())),
        extra_metrics=cast(Any, extra_metrics),
    )
    runtime_method_unavailable = False
    for (metric_name, _method_name, role), method in methods.items():
        if (
            method.folds is not None
            or method.propensity_learner is not None
            or method.outcome_learner is not None
        ):
            runtime_method_unavailable = True
            break
        try:
            method_config_hash(method, method_instance_id=f"{metric_name}:{role}:{method.name}")
        except CodedError as error:
            if error.code != "kernel.method.implementation_ref_missing":
                raise
            runtime_method_unavailable = True
            break
    return methods, metrics, runtime_method_unavailable


def _scope_for_cell(cell: ResultCell, declared_scope: View | None) -> View:
    key = cell.identity.key
    if declared_scope is None:
        if key.kind == "segment":
            return View(
                view="breakout",
                grain="total",
                population=key.analysis_population,
                segment=(BreakoutIdentity(property=key.dimension or "", source=key.source),),
            )
        return View(
            view="run",
            grain="total",
            population=key.analysis_population,
        )

    resolved_scope = cell.identity.scope
    scope_update: dict[str, Any] = {"population": key.analysis_population}
    if resolved_scope is not None:
        scope_update["time_basis"] = resolved_scope.time_basis
    raw_day = key.ds
    day: date | None = None
    if isinstance(raw_day, datetime):
        day = raw_day.date()
    elif isinstance(raw_day, date):
        day = raw_day
    elif isinstance(raw_day, str):
        try:
            day = date.fromisoformat(raw_day)
        except ValueError:
            try:
                day = datetime.fromisoformat(raw_day).date()
            except ValueError:
                day = None
    if isinstance(day, date):
        scope_update["through_day"] = day
    if key.ds_basis is not None:
        scope_update["time_basis"] = key.ds_basis

    row_scope = declared_scope.model_copy(update=scope_update)
    if (declared_scope.segment or declared_scope.view == "breakout") and key.dimension is not None:
        row_scope = row_scope.model_copy(
            update={"segment": (BreakoutIdentity(property=key.dimension, source=key.source),)}
        )
    return row_scope


def _live_winsor_effect(row: Any) -> EffectEstimate:
    confidence_set = row.confidence_set
    value_scale = getattr(row, "value_scale", "relative")
    interval = confidence_set.additive if value_scale == "absolute" else confidence_set.relative
    point = confidence_set.additive_point if value_scale == "absolute" else confidence_set.point
    reasons = tuple(
        f"{side} endpoint {endpoint.status}: {endpoint.reason}"
        for side, endpoint in (("lower", interval.lower), ("upper", interval.upper))
        if endpoint.status != "finite" and endpoint.reason is not None
    )
    reason = (
        getattr(row, "relative_unavailable_reason", None)
        if point is None and value_scale != "absolute"
        else None
    )
    if reason is None and reasons:
        reason = "; ".join(reasons)
    return EffectEstimate(
        point,
        interval.lower.value if interval.lower.status == "finite" else None,
        interval.upper.value if interval.upper.status == "finite" else None,
        confidence_set.alpha,
        value_scale,
        reason,
        qualification=confidence_set.qualification,
    )


def _selected_percentile_winsorization(
    binding: SourceBinding, options: Mapping[str, object]
) -> bool:
    metrics = tuple(binding.metrics)
    selected = options.get("metrics")
    if selected is None:
        candidates = metrics
    else:
        selected_metrics = cast(Sequence[object], selected)
        names = {
            value if isinstance(value, str) else getattr(value, "name", None)
            for value in selected_metrics
        }
        candidates = tuple(metric for metric in metrics if metric.name in names)
    return any(
        getattr(getattr(metric, "winsorization", None), "has_percentile", False)
        for metric in candidates
    )


def _merge_scoped_readouts(parts: Sequence[ScopedReadout]) -> Any:
    rows = parts[0].collection
    sequential_snapshot = rows.sequential_snapshot
    for part in parts[1:]:
        if part.collection.metadata is None:
            continue
        if rows.metadata is None:
            rows = part.collection
            sequential_snapshot = sequential_snapshot or rows.sequential_snapshot
            continue
        metadata, source, merged = merge_collection_metadata(
            rows, part.collection, scoped_assembly=True
        )
        sequential_snapshot = sequential_snapshot or part.collection.sequential_snapshot
        rows = ReadoutAssembly(tuple(merged.values()), metadata, source, sequential_snapshot)
    return rows


def _run_rows(
    source_binding: SourceBinding,
    parts: tuple[ScopedReadout, ...],
    registration: Registration,
    compiled_plan: CompiledDecisionPlan | None,
    *,
    experiment_id: str,
    analysis_spec_hash: str,
    execution_identity_hash: str,
    run_id: str,
    results_store: ResultsStorePort | None = None,
    decision_log: DecisionLogPort | None = None,
) -> RunResult:
    operations = program_store_operations()
    contrast_context = _contrast_context(source_binding)
    overrides = [
        _execution_overrides(
            source_binding, part.collection, part.options, contrast=contrast_context is not None
        )
        for part in parts
    ]
    runtime_method_unavailable = any(item[2] for item in overrides)
    rows = _merge_scoped_readouts(parts)
    if contrast_context is not None:
        if decision_log is not None:
            refuse(_CONTRAST_CONTEXT_NOT_PORTABLE, action="logging")
        binding = None
        # A saved switchback run keeps no decision plan; only an in-memory run names why.
        binding_unavailable_reason = (
            None if results_store is not None else "wire.procedure.contrast_context"
        )
    else:
        try:
            if runtime_method_unavailable:
                raise WireFormatError(
                    "A runtime method has no portable implementation reference",
                    code="wire.procedure.runtime_method",
                    context={},
                )
            if compiled_plan is None:
                raise CodedError(
                    "A run decision plan is unavailable",
                    code="store.run.identity_incomplete",
                    context={"field": "compiled_plan"},
                )
            binding = CompiledPlanBinding.from_plan(registration, compiled_plan)
            binding_unavailable_reason = None
        except WireFormatError as error:
            if (
                error.code != "wire.procedure.runtime_method"
                or results_store is not None
                or decision_log is not None
            ):
                raise
            binding = None
            binding_unavailable_reason = error.code
    created_at = datetime.now(UTC)
    cells: list[ResultCell] = []
    live_rows: list[LiftEstimate | None] = []
    for part, (identity_methods, identity_metrics, _) in zip(parts, overrides, strict=True):
        collection = part.collection
        live_rows_by_key = {
            ResultCell.from_row(row, collection.metadata, created_at=created_at).identity.key: row
            for row in collection
            if getattr(row, "confidence_set", None) is not None
        }
        if live_rows_by_key and results_store is not None:
            refuse(_LIVE_RAW_SET_NOT_PORTABLE, action="saving")
        for cell in collection.as_cells(created_at=created_at):
            live_rows.append(live_rows_by_key.get(cell.identity.key))
            row_scope = _scope_for_cell(cell, part.scope)
            identity = cell.identity.model_copy(
                update={
                    **_execution_identity_fields(
                        source_binding, cell, identity_methods, identity_metrics
                    ),
                    "experiment_id": experiment_id,
                    "analysis_spec_hash": part.analysis_spec_hash or analysis_spec_hash,
                    "scope": row_scope,
                }
            )
            provenance = replace(
                cell.provenance,
                run_id=run_id,
                execution_identity_hash=execution_identity_hash,
                artifact_manifest_sha256=(
                    cell.provenance.artifact_manifest_sha256
                    or (
                        None
                        if collection.metadata is None
                        else collection.metadata.artifact_manifest_sha256
                    )
                ),
                artifact_relation_digests=(
                    cell.provenance.artifact_relation_digests
                    or (
                        ()
                        if collection.metadata is None
                        else collection.metadata.artifact_relation_digests
                    )
                ),
            )
            cells.append(replace(cell, identity=identity, provenance=provenance))
    run_record = operations.Run(
        experiment_id=experiment_id,
        run_id=run_id,
        analysis_spec_hash=analysis_spec_hash,
        execution_identity_hash=execution_identity_hash,
        registration_hash=registration.registration_hash,
        expected_roster=tuple(cell.identity for cell in cells),
        cells=tuple(cells),
        metadata=_metadata_with_cell_scales(rows.metadata, cells),
        captured_at=created_at,
        committed_at=datetime.now(UTC),
        scope_analysis_hashes=tuple(
            dict.fromkeys(
                (
                    analysis_spec_hash,
                    *(cast(str, cell.identity.analysis_spec_hash) for cell in cells),
                )
            )
        ),
        cell_scope_hashes=tuple(
            (cell.identity.hash(), cast(str, cell.identity.analysis_spec_hash)) for cell in cells
        ),
        decision_plan=binding,
        decision_plan_unavailable_reason=binding_unavailable_reason,
        empty_selection_reason="empty_metric_selection" if not cells else None,
    )
    if results_store is None:
        handle: RunHandlePort = _InMemoryRunHandle(run_record)
    else:
        results_store.put(run_record)
        handle = results_store.open_run(experiment_id, analysis_spec_hash, run_id)
    from increment.decide import decide

    decisions = decide(handle, registration, contrast_context or compiled_plan)
    events = ()
    if decision_log is not None:
        assert binding is not None
        events = _events(handle.run, decisions, binding)
    envelope = handle.envelope()
    result = RunResult(
        cells=envelope.cells,
        effects=tuple(
            _live_winsor_effect(row) if row is not None else cell.summary
            for cell, row in zip(envelope.cells, live_rows, strict=True)
        ),
        decisions=decisions,
        run=handle.run,
        live_rows=tuple(live_rows),
        _scoped=parts,
        _row_models=tuple(dict.fromkeys(type(part.collection)._model for part in parts)),
        _input_backend=next(
            (getattr(part.collection, "_default_backend", None) for part in parts), None
        ),
    )
    if decision_log is not None:
        for event in events:
            decision_log.append(event)
    return result


def _experiment_result(
    binding: SourceBinding,
    experiment: Experiment,
    scoped: Sequence[ScopedReadout],
    *,
    run_id: str,
    results_store: ResultsStorePort | None,
    decision_log: DecisionLogPort | None,
) -> RunResult:
    """Convert the executed scoped readouts into one identified, decided run."""
    single = len(scoped) == 1
    identity_options = (
        scoped[0].options
        if single
        else {"views": tuple({"scope": item.scope, "options": item.options} for item in scoped)}
    )
    analysis_spec_hash, execution_identity_hash = _run_identity_hashes(experiment, identity_options)
    return _run_rows(
        binding,
        tuple(scoped),
        experiment.registration,
        binding.plan if hasattr(binding.context, "plan") else None,
        experiment_id=experiment.experiment_id,
        analysis_spec_hash=analysis_spec_hash,
        execution_identity_hash=execution_identity_hash,
        run_id=run_id,
        results_store=results_store,
        decision_log=decision_log,
    )


def _readout_overrides(**options: object) -> dict[str, object]:
    """Keep the readout options a caller set; an explicit ``prior=None`` differs from omitted."""
    unset_defaults = {"decision_method", "sensitivity_methods", "prior", "coherence"}
    return {
        name: value
        for name, value in options.items()
        if (value is not UNSET if name in unset_defaults else value is not None)
    }


def _coherence_override(experiment: Experiment, overrides: dict[str, object]) -> dict[str, object]:
    """Drop a call-time coherence that equals the saved one, or ``captured`` when none is saved.

    The run then keeps the identity and saving admission of an omitted coherence;
    any other call-time value replaces the saved one.
    """
    if overrides.get("coherence") == experiment.request_options.get("coherence", "captured"):
        del overrides["coherence"]
    return overrides


def _scope_population(experiment: Experiment, overrides: dict[str, object]) -> dict[str, object]:
    """Admit a run population only where every selected view already declares it."""
    population = overrides.pop("population", None)
    if population is not None and any(view.population != population for view in experiment.views):
        _refuse("kernel.request.population_scope_only")
    return overrides


def _preflight_persistence(
    reader: ExperimentReader,
    experiment: Experiment,
    overrides: Mapping[str, object],
    *,
    saving: bool,
    logging: bool,
) -> None:
    """Refuse a run that cannot be saved or logged under its registration, before any read."""
    from increment._runnability import default_metrics, operation_options, typed_request_options

    binding = reader._binding
    contrast = _contrast_context(binding)
    if contrast is None:
        _require_registered_plan(experiment.registration, binding.plan)
    else:
        _require_registered_contrast(experiment.registration, contrast)
    reader._validate_experiment(experiment)
    if contrast is None:
        CompiledPlanBinding.from_plan(experiment.registration, binding.plan)
    elif logging:
        refuse(_CONTRAST_CONTEXT_NOT_PORTABLE, action="logging")
    registered = {**typed_request_options(experiment.request_options), **overrides}
    selected = registered.get("metrics")
    if not registered.get("metrics", True):
        # An empty selection is an empty run, which the store refuses itself.
        del registered["metrics"]
    compiled = binding.plan if contrast is None else contrast
    _validate_registered_options(compiled, registered)
    if selected is None:
        complete_overall = any(scope.view == "run" for scope in experiment.views) and set(
            experiment.metrics
        ) == set(compiled.procedures)
        for scope in experiment.views:
            metrics = default_metrics(experiment, scope)
            if scope.view == "breakout" and scope.metrics and complete_overall:
                continue
            if metrics:
                _validate_registered_options(compiled, {"metrics": metrics})
    if saving and any(
        _selected_percentile_winsorization(binding, operation_options(experiment, scope, overrides))
        for scope in experiment.views
    ):
        refuse(_LIVE_RAW_SET_NOT_PORTABLE, action="saving")


def run(  # noqa: PLR0913
    experiment: Experiment,
    reader: ExperimentReader,
    *,
    views: Sequence[View] | None = None,
    run_id: str | None = None,
    results_store: ResultsStorePort | None = None,
    decision_log: DecisionLogPort | None = None,
    capture: SequentialCaptureRequest | None = None,
    execution_context: EvidenceExecutionContext | None = None,
    decision_method: Method | _Unset = UNSET,
    sensitivity_methods: Sequence[Method] | _Unset = UNSET,
    prior: Prior | None | _Unset = UNSET,
    metrics: Sequence[str | Metric] | None = None,
    estimands: Sequence[str] | None = None,
    value_scale: Mapping[str, ValueScale] | None = None,
    exploratory_metrics: Sequence[str] | None = None,
    population: Literal["assigned", "triggered"] | None = None,
    coherence: Literal["captured", "live"] | _Unset = UNSET,
) -> RunResult:
    """Run an experiment through its reader.

    ``views`` selects declared experiment views by hash, in declaration order.
    ``None`` executes all declared views in one capture. Only the readout
    options set by the caller apply; ``coherence`` defaults to the experiment's
    saved value, else ``captured``. A population must match every selected
    view, which declares it. ``results_store`` and ``decision_log`` save or log
    the run under the experiment's registration, checked before the source is
    read; ``run_id`` is generated when omitted.
    """
    result, _ = _run_with_comparisons(
        experiment,
        reader,
        None,
        views=views,
        run_id=run_id,
        results_store=results_store,
        decision_log=decision_log,
        capture=capture,
        execution_context=execution_context,
        decision_method=decision_method,
        sensitivity_methods=sensitivity_methods,
        prior=prior,
        metrics=metrics,
        estimands=estimands,
        value_scale=value_scale,
        exploratory_metrics=exploratory_metrics,
        population=population,
        coherence=coherence,
    )
    return result


def _run_with_comparisons(  # noqa: PLR0913
    experiment: Experiment,
    reader: ExperimentReader,
    comparisons: ComparisonRequest | None,
    *,
    views: Sequence[View] | None = None,
    run_id: str | None = None,
    results_store: ResultsStorePort | None = None,
    decision_log: DecisionLogPort | None = None,
    capture: SequentialCaptureRequest | None = None,
    execution_context: EvidenceExecutionContext | None = None,
    decision_method: Method | _Unset = UNSET,
    sensitivity_methods: Sequence[Method] | _Unset = UNSET,
    prior: Prior | None | _Unset = UNSET,
    metrics: Sequence[str | Metric] | None = None,
    estimands: Sequence[str] | None = None,
    value_scale: Mapping[str, ValueScale] | None = None,
    exploratory_metrics: Sequence[str] | None = None,
    population: Literal["assigned", "triggered"] | None = None,
    coherence: Literal["captured", "live"] | _Unset = UNSET,
) -> tuple[RunResult, tuple[ComparisonRow, ...]]:
    """Run built-in readouts and private comparison requests in one acquisition."""
    from increment.kernel.resolver import _select_views
    from increment.kernel.resolver import run as run_experiment

    with translating_compile_gaps():
        overrides = _readout_overrides(
            decision_method=decision_method,
            sensitivity_methods=sensitivity_methods,
            prior=prior,
            metrics=metrics,
            estimands=estimands,
            value_scale=value_scale,
            exploratory_metrics=exploratory_metrics,
            population=population,
            coherence=coherence,
        )
        require_reader(reader)
        selected = _select_views(experiment, views)
        overrides = _coherence_override(selected, _scope_population(selected, overrides))
        if comparisons is not None:
            _check_comparison_request(selected, reader, comparisons, overrides, capture)
        if run_id is not None and not run_id:
            refuse_store(
                "store.run.identity_incomplete",
                "A complete run identity is required",
                field="run_id",
            )
        if results_store is not None or decision_log is not None:
            _preflight_persistence(
                reader,
                selected,
                overrides,
                saving=results_store is not None,
                logging=decision_log is not None,
            )
        scoped = run_experiment(
            selected,
            reader,
            options=overrides,
            capture=capture,
            execution_context=execution_context,
            comparisons=comparisons,
        )
        from uuid import uuid4

        if comparisons is None:
            scoped_readouts, comparison_rows = cast(tuple[ScopedReadout, ...], scoped), ()
        else:
            scoped_readouts, comparison_rows = cast(
                tuple[tuple[ScopedReadout, ...], tuple[ComparisonRow, ...]], scoped
            )
        return _experiment_result(
            reader._binding,
            selected,
            scoped_readouts,
            run_id=f"run-{uuid4().hex}" if run_id is None else run_id,
            results_store=results_store,
            decision_log=decision_log,
        ), tuple(comparison_rows)


def _check_comparison_request(
    experiment: Experiment,
    reader: ExperimentReader,
    request: ComparisonRequest,
    options: Mapping[str, object],
    capture: object | None,
) -> None:
    """Apply stage-one comparison refusals before persistence preflight or reads."""
    from increment._source_types import declared_evidence
    from increment.semantics.design import Encouragement, Observational
    from increment.semantics.models import ConversionMetric, MeanMetric

    names = set(request.by_metric)
    declared = {metric.name: metric for metric in reader._binding.context.metrics}
    effective = cast(Sequence[object] | None, options.get("metrics"))
    selected = (
        set(declared)
        if effective is None
        else {str(getattr(metric, "name", metric)) for metric in effective}
    )
    for name in names:
        if (
            name not in declared
            or name not in selected
            or name in set(cast(Sequence[str], options.get("exploratory_metrics", ())))
        ):
            from increment.comparisons import refuse_comparison

            refuse_comparison(
                "comparison.request_invalid",
                item=name,
                reason="metric is unknown, exploratory, or outside the effective metric set",
            )
    source = reader._binding.source
    evidence = declared_evidence(source)
    design = reader._binding.design
    if (
        isinstance(design, (Observational, Encouragement))
        or "cluster" in evidence.count_grains
        or evidence.kind == "switchback"
    ):
        from increment.comparisons import refuse_comparison

        refuse_comparison(
            "comparison.design_unsupported",
            reason="the design does not provide independent randomized units",
        )
    for name in names:
        metric = declared[name]
        if (
            not isinstance(metric, (MeanMetric, ConversionMetric))
            or getattr(metric, "winsorization", None) is not None
        ):
            from increment.comparisons import refuse_comparison

            refuse_comparison(
                "comparison.metric_unsupported",
                reason=f"metric {name!r} is not an unadjusted mean or conversion",
            )
    inference = experiment.analysis_context.get("plan", {}).get("inference")
    always_valid = getattr(inference, "kind", None) == "always_valid"
    selected_decision = cast(Any, options.get("decision_method", UNSET))
    sequential_method = (
        getattr(selected_decision, "sequential_policy", None) is not None
        and getattr(selected_decision.sequential_policy, "kind", None) == "always_valid"
    )
    if capture is not None or always_valid or sequential_method:
        from increment.comparisons import refuse_comparison

        refuse_comparison(
            "comparison.sequential_unsupported",
            reason="fixed-look comparisons are unavailable for sequential runs",
        )
