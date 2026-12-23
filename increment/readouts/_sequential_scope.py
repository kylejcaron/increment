"""Scope and evidence records for registered sequential readouts."""

from __future__ import annotations

from hashlib import sha256
from typing import TYPE_CHECKING, Any, Literal

from increment._canonical import canonical_digest_bytes, canonical_json_bytes
from increment._source_identity import source_identity
from increment.breakout.estimates import LiftEstimates
from increment.estimation.assignment_integrity import assignment_integrity
from increment.estimation.decision_types import (
    AsymptoticSequentialEvidence,
    EValueEvidence,
    sequential_hypothesis_key,
)
from increment.estimation.readout_types import (
    CellAdvisories,
    CellFailure,
    CellKey,
    CellRecord,
    Population,
    PopulationRoster,
    ReadoutMetadata,
    ReadoutScope,
    SamplingInference,
    SourceReadoutScope,
    _record_order,
    cell_advisories,
    cell_order,
)
from increment.estimation.results import LiftEstimate
from increment.estimation.sequential_result import AsymptoticSequentialResult
from increment.readouts._common import _raise, _require_design
from increment.readouts._design_scope import ResolvedRoster, resolve_roster
from increment.readouts._metric_type import declared_metric_type, declared_metric_types
from increment.readouts._multiplicity_scope import attach_multiplicity_scope
from increment.readouts._source_digest import component, composite_source

if TYPE_CHECKING:
    from collections.abc import Sequence

    from increment._literals import MetricType
    from increment.sequential_state import SequentialSnapshot

UNSUPPORTED_CODE = "readout.cell.unsupported_request"
TRIGGERED_UNAVAILABLE = frozenset({"triggered_chain_uncommitted", "triggered_uptake_unsupported"})


def _evidence(row: LiftEstimate, cell: CellKey):
    result = row.sequential_result
    if result is None:
        return None
    hypothesis = sequential_hypothesis_key(result.checkpoint.cell)
    if hypothesis != cell.hypothesis():
        return None
    if isinstance(result, AsymptoticSequentialResult):
        return AsymptoticSequentialEvidence(hypothesis=hypothesis, method=row.method, result=result)
    return EValueEvidence(
        hypothesis=hypothesis,
        method=row.method,
        log_e=result.log_e,
        process="raw_likelihood_v1",
        checkpoint=result.checkpoint,
        certificate=result.certificate,
    )


def _snapshot_identity(
    plan,
    snapshot,
    metrics,
    estimands,
    trigger_name,
    assignment_counts,
    *,
    configs=None,
    source=None,
    component_source: str | None = None,
    dimension: str | None = None,
    source_identity_record: Any = None,
):
    if source is None:
        components = [
            component(
                kind="sequential_prefix",
                metric=None,
                population="assigned",
                sha256=sha256(
                    canonical_json_bytes(
                        {
                            "registration_id": snapshot.registration_id,
                            "prefix_id": snapshot.prefix_id,
                        }
                    )
                ).hexdigest(),
                source=component_source,
                dimension=dimension,
            )
        ]
        if assignment_counts is not None:
            components.append(
                component(
                    kind="assignment_counts",
                    metric=None,
                    population="assigned",
                    sha256=sha256(canonical_digest_bytes(assignment_counts)).hexdigest(),
                    source=component_source,
                    dimension=dimension,
                )
            )
        if snapshot.triggered is not None:
            chain = snapshot.triggered
            components.append(
                component(
                    kind="sequential_prefix",
                    metric=None,
                    population="triggered",
                    sha256=sha256(
                        canonical_json_bytes(
                            {
                                "registration_id": chain.registration_id,
                                "prefix_id": chain.prefix_id,
                            }
                        )
                    ).hexdigest(),
                    source=component_source,
                    dimension=dimension,
                )
            )
            if chain.assignment_counts is not None:
                components.append(
                    component(
                        kind="assignment_counts",
                        metric=None,
                        population="triggered",
                        sha256=sha256(canonical_digest_bytes(chain.assignment_counts)).hexdigest(),
                        source=component_source,
                        dimension=dimension,
                    )
                )
        source = composite_source(components)
    compliance_only = estimands is not None and set(estimands) == {"compliance"}
    requested_metric_names = None if metrics is None or compliance_only else set(metrics)
    method_configs = []
    for config in sorted(configs or (), key=lambda item: item.metric.name):
        if requested_metric_names is not None and config.metric.name not in requested_metric_names:
            continue
        effective_methods = (
            ()
            if config.methods_explicitly_empty
            else (() if config.decision_defaulted else (config.decision_method,))
            + config.sensitivity_methods
        )
        source_methods = config.source_methods
        if effective_methods != source_methods:
            method_configs.append(
                {
                    "metric": config.metric.name,
                    "decision_method": config.decision_method.model_dump(mode="json"),
                    "sensitivity_methods": [
                        method.model_dump(mode="json") for method in config.sensitivity_methods
                    ],
                }
            )
    request = {
        "view": "run",
        "population": "assigned",
        "metrics": None if metrics is None or compliance_only else sorted(metrics),
        "estimands": None if estimands is None else sorted(estimands),
        "registration_id": snapshot.registration_id,
        "alpha": plan.alpha,
        "q": plan.q,
        "trigger_declared": trigger_name is not None,
        "source_identity": source_identity_record,
    }
    if method_configs:
        request["method_configs"] = method_configs
    if trigger_name is not None:
        request["trigger_name"] = trigger_name
    preimage = {
        "kind": "increment.readout.snapshot",
        "version": 2,
        "collection": "LiftEstimates",
        "source": source,
        "request": request,
    }
    return "sha256:" + sha256(canonical_json_bytes(preimage)).hexdigest(), source


def _checkpoint_roster(src: Any, design: Any, rows, snapshot: SequentialSnapshot):
    observed_by_metric: dict[str, set[str]] = {}
    for row in rows:
        observed_by_metric.setdefault(row.metric, set()).add(row.group_id)
    counts = dict(snapshot.assignment_counts) if snapshot.assignment_counts is not None else None
    arms = tuple(
        sorted(
            {
                snapshot.registration.control_group,
                *(cell.group_id for cell in snapshot.registration.roster),
            }
        )
    )
    has_enrollment_counts = snapshot.assignment_counts is not None
    base_roster = ResolvedRoster(
        arms=arms,
        source="experiment_counts" if has_enrollment_counts else "unknown",
        complete=has_enrollment_counts,
        counts=counts,
        integrity_counts=snapshot.assignment_counts,
        arms_by_metric={},
        known_arms=frozenset(arms),
    )
    return resolve_roster(src, design, "assigned", observed_by_metric, base_roster=base_roster)


def _unavailable_triggered_cell(
    cell: Any,
    assigned_row: LiftEstimate,
    snapshot_id: str,
    *,
    metric_type: MetricType | None,
    missing: int,
) -> tuple[LiftEstimate, CellRecord]:
    """An identity-preserving unavailable row for a triggered decision cell.

    Assignment-anchored uptake lies outside the triggered construction; any other
    cell is missing because the process was committed without a triggered chain.
    """
    reason = (
        "triggered_uptake_unsupported"
        if cell.estimand == "compliance"
        else "triggered_chain_uncommitted"
    )
    context = {"reason": reason, "analysis_population": "triggered"}
    failure = CellFailure(hypothesis=cell.hypothesis(), code=UNSUPPORTED_CODE, context=context)
    row = LiftEstimate(
        metric=cell.metric,
        group_id=cell.group_id,
        method=cell.method,
        method_role=cell.method_role,
        estimand=cell.estimand,
        analysis_population="triggered",
        value_scale=cell.value_scale,
        alternative=cell.alternative,
        reference_kind="sequential",
        scale="linear",
        inference=assigned_row.inference,
        role=assigned_row.role,
        lift=None,
        source_snapshot_id=snapshot_id,
        metric_type=metric_type,
        failure_code=failure.code,
        failure_context=failure.context,
        sampling_available=False,
        sampling_reason_code=failure.code,
        sampling_reason_context=failure.context,
        decision_scope_complete=False,
        decision_scope_reason_code="readout.scope.decision_incomplete",
        decision_scope_reason_context={"missing_cells": missing},
    )
    record = CellRecord(
        cell=cell,
        source_snapshot_id=snapshot_id,
        failure=failure,
        sampling=SamplingInference(
            available=False, reason_code=failure.code, reason_context=failure.context
        ),
    )
    return row, record


def _population_accounting(
    snapshot: SequentialSnapshot,
    trigger_name: str | None,
    *,
    arms: tuple[str, ...],
    roster_source: Literal["declared_allocation", "experiment_counts", "observed_union", "unknown"],
    assigned_complete: bool,
    triggered_complete: bool,
    control_group: str | None,
) -> tuple[dict[Population, bool], list[PopulationRoster], tuple[Population, ...]]:
    """Per-population decision completeness and rosters for the scoped collection."""
    complete: dict[Population, bool] = {"assigned": assigned_complete}
    rosters = [
        PopulationRoster(
            analysis_population="assigned",
            arms=arms,
            source=roster_source,
            complete=assigned_complete,
            control_group=control_group,
        )
    ]
    if trigger_name is None:
        return complete, rosters, ("assigned",)
    complete["triggered"] = triggered_complete
    chain = snapshot.triggered
    counted = chain is not None and chain.assignment_counts is not None
    rosters.append(
        PopulationRoster(
            analysis_population="triggered",
            arms=arms,
            source="experiment_counts" if counted else "unknown",
            complete=counted,
            control_group=control_group,
        )
    )
    return complete, rosters, ("assigned", "triggered")


def scope_sequential_results(
    src: Any,
    rows: Sequence[LiftEstimate],
    snapshot: SequentialSnapshot,
    *,
    metrics: Sequence[str] | None,
    estimands: Sequence[str] | None,
    base_roster=None,
    configs: Sequence[Any] | None = None,
    advisories: CellAdvisories | None = None,
) -> LiftEstimates:
    """Attach both retained populations and account for every unavailable decision.

    ``advisories`` are the assigned rows' typed advisories keyed by each cell's full
    identity; the triggered checkpoint's own advisories are keyed here.
    """
    from increment._sequential_readouts import sequential_readout

    advisories = {} if advisories is None else dict(advisories)
    plan = src.context.plan
    design = _require_design(src, "run")
    registration = plan.inference.registration
    trigger_name = src.context.trigger_name

    existing_source_scope = None
    existing_integrity = None
    existing_source = None
    if isinstance(rows, LiftEstimates) and rows.metadata is not None:
        existing_source_scope = next(iter(rows.metadata.scope.by_source.values()), None)
        if existing_source_scope is not None:
            existing_integrity = existing_source_scope.integrity[0]
            existing_source = rows.source
    if existing_source_scope is None:
        roster = (
            base_roster
            if base_roster is not None
            else _checkpoint_roster(src, design, rows, snapshot)
        )
        integrity_counts = roster.integrity_counts
    else:
        integrity_counts = None
    if snapshot.triggered is not None:
        triggered_rows, triggered_advisories = sequential_readout(
            src,
            population="triggered",
            snapshot=snapshot,
            _include_unrequested=True,
            configs=configs,
        )
        advisories.update(cell_advisories(triggered_rows, triggered_advisories))
        rows = [*rows, *triggered_rows]
    snapshot_id, source = _snapshot_identity(
        plan,
        snapshot,
        metrics,
        estimands,
        trigger_name,
        integrity_counts,
        configs=configs,
        source=existing_source,
        source_identity_record=source_identity(src),
    )

    family_cells = tuple(sorted({CellKey.from_row(row) for row in rows}, key=cell_order))
    metric_names = None if metrics is None else set(metrics)
    estimand_names = None if estimands is None else set(estimands)
    visible_rows = [
        row
        for row in rows
        if (metric_names is None or row.metric in metric_names or row.estimand == "compliance")
        and (estimand_names is None or row.estimand in estimand_names)
    ]
    assigned_rows = {CellKey.from_row(row): row for row in visible_rows}
    decision_assigned = [
        cell
        for cell in assigned_rows
        if cell.method_role == "decision" and cell.analysis_population == "assigned"
    ]
    triggered_cells = {}
    if trigger_name is not None:
        for cell in decision_assigned:
            triggered_cell = cell.model_copy(update={"analysis_population": "triggered"})
            if triggered_cell not in assigned_rows:
                triggered_cells[triggered_cell] = cell
    roster_groups = {design.control_group} | {cell.group_id for cell in registration.roster}
    roster_source = (
        "declared_allocation" if getattr(design, "allocation", None) else "observed_union"
    )

    metric_types = declared_metric_types(src.context.metrics)
    # Fixed caps clip each outcome as it arrives (percentile caps are refused at
    # registration); the row keeps them as a fixed-look row does.
    caps = {
        metric.name: {
            "winsor_lower_bound": bounds.lower_value,
            "winsor_upper_bound": bounds.upper_value,
        }
        for metric in src.context.metrics
        if (bounds := getattr(metric, "winsorization", None)) is not None
    }
    output = []
    records: list[CellRecord] = []
    for cell in sorted(assigned_rows, key=cell_order):
        row = assigned_rows[cell].model_copy(
            update={
                "source_snapshot_id": snapshot_id,
                "metric_type": declared_metric_type(cell, metric_types),
                "sampling_available": True,
                "decision_scope_complete": True,
                **({} if cell.estimand == "compliance" else caps.get(cell.metric, {})),
            }
        )
        output.append(row)
        records.append(
            CellRecord(
                cell=cell,
                source_snapshot_id=snapshot_id,
                sampling=SamplingInference(available=True, evidence=_evidence(row, cell)),
                advisories=advisories.get(cell, ()),
            )
        )

    for cell in sorted(triggered_cells, key=cell_order):
        row, record = _unavailable_triggered_cell(
            cell,
            assigned_rows[triggered_cells[cell]],
            snapshot_id,
            metric_type=declared_metric_type(cell, metric_types),
            missing=len(triggered_cells),
        )
        output.append(row)
        records.append(record)

    all_cells = tuple(sorted({*assigned_rows, *triggered_cells}, key=cell_order))
    decision_cells = tuple(
        sorted(
            {cell for cell in assigned_rows if cell.method_role == "decision"}
            | set(triggered_cells),
            key=cell_order,
        )
    )
    complete, rosters, populations = _population_accounting(
        snapshot,
        trigger_name,
        arms=tuple(sorted(roster_groups)),
        roster_source=roster_source,
        assigned_complete=bool(decision_assigned),
        triggered_complete=not triggered_cells
        and any(cell.analysis_population == "triggered" for cell in assigned_rows),
        control_group=getattr(design, "control_group", None),
    )
    integrity = (
        existing_integrity
        if existing_integrity is not None
        else assignment_integrity(
            design,
            integrity_counts,
            randomization_grain="cluster" if getattr(src.context, "cluster", None) else "unit",
        )
    )
    output = [
        row.model_copy(
            update={
                "decision_scope_complete": complete[row.analysis_population],
                "decision_scope_reason_code": (
                    None
                    if complete[row.analysis_population]
                    else "readout.scope.decision_incomplete"
                ),
                "decision_scope_reason_context": (
                    None
                    if complete[row.analysis_population]
                    else {"missing_cells": len(triggered_cells)}
                ),
            }
        )
        for row in output
    ]
    output, families = attach_multiplicity_scope(
        output,
        tuple(dict.fromkeys((*family_cells, *all_cells))),
        plan,
        src.context.configs,
        snapshot_id,
        family_populations={"assigned", "triggered"}
        if snapshot.triggered is not None
        else {"assigned"},
    )
    source_scope = SourceReadoutScope(
        source_snapshot_id=snapshot_id,
        cells=all_cells,
        decision_cells=decision_cells,
        rosters=tuple(rosters),
        decision_complete_by_population=complete,
        integrity=(integrity,),
    )
    scope = ReadoutScope(
        snapshot_id=snapshot_id,
        cells=all_cells,
        decision_cells=decision_cells,
        populations=populations,
        families=families,
        by_source={snapshot_id: source_scope},
    )

    def cell_record_order(record: Any):
        if not isinstance(record, CellRecord):
            _raise(
                "readout.scope.cell_incomplete",
                cell={"record_type": type(record).__name__, "value": repr(record)},
            )
        return _record_order(record)

    metadata = ReadoutMetadata(
        scope=scope,
        cells=tuple(sorted(records, key=cell_record_order)),
    )
    return LiftEstimates(output, metadata=metadata, source=source, sequential_snapshot=snapshot)
