"""Acquire original shared assignments and exact bounded outcomes on one native pin."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import TYPE_CHECKING, Any, NoReturn, Protocol, cast

import ibis
from duckdb import Error as DuckDBError
from ibis.backends.duckdb import Backend
from ibis.common.exceptions import IbisError
from ibis.expr import datatypes as dt
from ibis.expr import types as ir
from sqlglot.errors import SqlglotError

from increment._interaction_types import (
    CapturedCombinationCells,
    InteractionHistoryCapture,
    InteractionHistoryRequest,
    PinnedHistoryProof,
    _combination_capture_sha256,
)
from increment._overlap_evidence import (
    CELL_IDS,
    DECISION_STATUSES,
    DELIVERY_KEYS,
    GATE_KEYS,
    MAX_EXACT_INTEGER,
)
from increment._overlap_refusals import EVIDENCE_INVALID, SCAN_INVALID
from increment._overlap_sdk import OverlapSdkArchive
from increment.assignment._hash import _CUTOFF, _FULL, _MAX_WORD
from increment.errors import refuse
from increment.query._timestamps import _naive_utc, _utc_timestamp_literal
from increment.query.overlap import (
    _assignment_cells,
    _cell_moment_bins,
    _cell_values,
    _delivery_counts,
    _fact_queries,
    _finite_timestamp,
    _focal_projection_facts,
    _identity,
    _interaction_settings,
    _joint_assignments,
    _make_cell,
    _native_interaction_fact,
    _native_query_table,
    _query,
    _sealed_duckdb_generation,
    _sealed_focal_fact,
    _tallies,
    _union_sections,
)
from increment.semantics.interaction_history import (
    HISTORY_REQUIRED_ROLES,
    HISTORY_ROLES,
    HistoryRole,
    InteractionArchiveRecord,
    _configured_family,
    _parse_archive_record,
    _saved_metrics,
    history_feed_key,
    interaction_definition_sha256,
)
from increment.semantics.interaction_scan import (
    CapturedAssignmentPair,
    CombinationCell,
    CombinationReason,
    ConfiguredInteractionFamily,
    ConfiguredJointStudy,
    FocalSourceFacts,
    InteractionScanPlan,
    ObservedInventory,
    PairInput,
    ScanCapture,
    ScanReason,
    SourceFact,
    UnavailablePair,
    _configured_entry,
    _metric_issues,
)
from increment.semantics.overlap import (
    JointAssignmentEvidence,
    OverlapCapture,
    OverlapDeliveryCount,
    OverlapFactor,
    OverlapFeed,
    OverlapStudy,
)

if TYPE_CHECKING:
    from increment.semantics.interaction_scan import ScanCandidate, UnresolvedScanCandidate
    from increment.semantics.models import Definitions, Experiment, Metric


class _HistorySnapshot(Protocol):
    @property
    def observation_cutoff_ts(self) -> datetime: ...

    @property
    def complete_through_by_feed(self) -> Mapping[str, datetime | None]: ...


class _HistorySession(Protocol):
    @property
    def _source_tables(self) -> Mapping[str, ir.Table] | None: ...

    @property
    def _snapshot_inputs(self) -> Mapping[str, ir.Table] | None: ...

    @property
    def source_snapshot_evidence(self) -> _HistorySnapshot | None: ...

    def temp_name(self, *parts: str) -> str: ...

    def materialize_table(
        self, name: str, expr: ir.Table, *, required: bool = False, replace: bool = False
    ) -> ir.Table: ...


class _HistorySource(Protocol):
    @property
    def _con(self) -> Backend: ...

    @property
    def _defs(self) -> Definitions: ...

    @property
    def _experiment(self) -> Experiment: ...

    @property
    def _session(self) -> _HistorySession: ...

    def _interaction_require_route(self) -> None: ...

    def _interaction_pin(
        self,
        relations: Mapping[HistoryRole, ir.Table],
        *,
        assignments: Mapping[str, ir.Table],
        metrics: Sequence[str],
    ) -> AbstractContextManager[
        tuple[_HistorySource, Mapping[HistoryRole, ir.Table], _HistorySession]
    ]: ...

    def _interaction_metric_watermarks(
        self, names: Sequence[str], cutoff: datetime
    ) -> tuple[tuple[str, datetime | None], ...]: ...

    def _interaction_null_checks(self, metric: Metric, cohort: ir.Table) -> None: ...

    def _interaction_sql_relation(self, query: str, scratch: _HistorySession) -> ir.Table: ...

    def _interaction_assignment_relation(self, experiment: Experiment) -> ir.Table | None: ...

    def _interaction_outcome_relation(
        self,
        metric: Metric,
        cohort: ir.Table,
        *,
        start: datetime,
        end: datetime,
        cutoff: datetime,
    ) -> ir.Table: ...


_TIMESTAMP = "timestamp('UTC')"
_TYPES = {
    "eligible": "boolean",
    "gate": "boolean",
    "assigned_weight": "int64",
    "archive_payload": "binary",
    **dict.fromkeys(
        (
            "eligibility_at",
            "entry_at",
            "gate_at",
            "decided_at",
            "delivered_at",
            "active_from",
            "active_until",
        ),
        _TIMESTAMP,
    ),
}
_NULLABLE = {
    "eligibility": {"gate", "gate_at"},
    "decisions": {"selected_experiment", "arm", "assigned_weight"},
    "deliveries": set(),
    "archives": set(),
}
_ERRORS = (DuckDBError, IbisError, OSError, SqlglotError)


def _invalid(field: str, reason: str) -> NoReturn:
    refuse(SCAN_INVALID, field=field, reason=reason)


def _execute(source: _HistorySource, table: ir.Table) -> list[dict[str, Any]]:
    return _query(source._con.con, source._con, table)


def _violations(
    source: _HistorySource, table: ir.Table, **conditions: ir.BooleanValue
) -> tuple[str, ...]:
    summary = table.aggregate(
        [
            table.count(where=condition.fill_null(ibis.literal(False))).name(name)
            for name, condition in conditions.items()
        ]
    )
    (row,) = _execute(source, summary)
    return tuple(name for name in conditions if row[name])


def _projection(
    source: _HistorySource, request: InteractionHistoryRequest, role: HistoryRole
) -> tuple[ir.Table, ir.Table]:
    declaration = getattr(request.history, role)
    catalog, schema, name = declaration.table
    physical = source._con.table(name, database=(catalog, schema))
    fields = physical.schema()
    normalized = {}
    for logical in HISTORY_ROLES[role]:
        column = declaration.roles.get(logical, logical)
        expected = _TYPES.get(logical, "string")
        if column not in fields:
            if logical not in HISTORY_REQUIRED_ROLES[role]:
                normalized[logical] = ibis.null(expected)
                continue
            _invalid(role, "missing_column")
        dtype = fields[column]
        valid = (
            isinstance(dtype, dt.Timestamp) and dtype.timezone is not None
            if expected == _TIMESTAMP
            else dtype.is_boolean()
            if expected == "boolean"
            else dtype.is_integer()
            if expected == "int64"
            else dtype.is_binary()
            if expected == "binary"
            else dtype.is_string()
        )
        if not valid:
            _invalid(role, "invalid_column_type")
        normalized[logical] = physical[column].cast(expected)
    return physical, physical.select(**normalized)


@dataclass(frozen=True)
class _PinnedHistory:
    source: _HistorySource
    relations: Mapping[HistoryRole, ir.Table]
    facts: tuple[tuple[HistoryRole, SourceFact], ...]
    generation: tuple[str, str]
    fact_cache: dict[object, SourceFact]
    scratch: _HistorySession


def _assignment_key(query: str) -> str:
    return "interaction:assignment:" + _identity(
        "increment.interaction.assignment.source.v1", query
    )


def _assignment_queries(source: _HistorySource, experiment: Experiment) -> tuple[str, ...] | None:
    exposure = next(item for item in source._defs.exposures if item.name == experiment.exposure)
    queries = (
        (exposure.sql,) if exposure.sql is not None else _fact_queries(source._defs, exposure.fact)
    )
    if queries is None:
        return None
    ledger = experiment.assignment_ledger
    return tuple(dict.fromkeys((*queries, *((ledger.sql,) if ledger is not None else ()))))


def _assignment_inputs(
    source: _HistorySource, catalog: str, cache: dict[object, SourceFact]
) -> dict[str, ir.Table]:
    inputs = {}
    checked = set()
    for experiment in source._defs.experiments:
        for query in _assignment_queries(source, experiment) or ():
            if query in checked:
                continue
            checked.add(query)
            table = _native_query_table(source._con, catalog, query)
            if table is not None and _native_interaction_fact(source._con, table, cache=cache):
                inputs[query] = table
    return inputs


@contextmanager
def _acquisition(
    source: _HistorySource, request: InteractionHistoryRequest
) -> Iterator[_PinnedHistory]:
    source._interaction_require_route()
    with _interaction_settings(source._con):
        generation = _sealed_duckdb_generation(source._con)
        if generation is None:
            _invalid("source", "native_facts_required")
        snapshot = source._session.source_snapshot_evidence
        if snapshot is None:
            _invalid("source", "source_snapshot_evidence_required")
        if snapshot.observation_cutoff_ts != request.cutoff:
            _invalid("cutoff", "cutoff_mismatch")
        saved = next(
            (item for item in source._defs.experiments if item.name == request.focal_name), None
        )
        if saved is None or source._experiment.name != request.focal_name:
            _invalid("focal", "focal_identity_mismatch")
        if (
            interaction_definition_sha256(saved) != request.focal_definition_sha256
            or interaction_definition_sha256(source._experiment) != request.focal_definition_sha256
        ):
            _invalid("focal", "definition_mismatch")
        relations = {}
        facts = []
        cache: dict[object, SourceFact] = {}
        for role in HISTORY_ROLES:
            physical, projection = _projection(source, request, role)
            selected = tuple(
                sorted(
                    {
                        getattr(request.history, role).roles.get(name, name)
                        for name in HISTORY_ROLES[role]
                        if getattr(request.history, role).roles.get(name, name) in physical.columns
                    }
                )
            )
            fact = _native_interaction_fact(
                source._con, physical, projection=physical.select(*selected), cache=cache
            )
            if fact is None:
                _invalid(role, "native_facts_required")
            facts.append(
                (
                    role,
                    SourceFact(
                        coordinate=getattr(request.history, role).table,
                        content_sha256=fact.content_sha256,
                    ),
                )
            )
            relations[role] = projection
        assignments = _assignment_inputs(source, generation[0], cache)
        planned, _, _ = _saved_metrics(source._defs, source._experiment)
        with source._interaction_pin(
            relations, assignments=assignments, metrics=tuple(metric.name for metric in planned)
        ) as (
            pinned,
            pinned_relations,
            scratch,
        ):
            yield _PinnedHistory(pinned, pinned_relations, tuple(facts), generation, cache, scratch)
            if _sealed_duckdb_generation(source._con) != generation:
                _invalid("source", "source_generation_changed")


def _check_scalars(source: _HistorySource, role: HistoryRole, table: ir.Table) -> None:
    required = [name for name in table.columns if name not in _NULLABLE[role]]
    conditions = [table[name].isnull() for name in required]
    for name, dtype in table.schema().items():
        if dtype.is_string():
            conditions.append(table[name].notnull() & (table[name] == ""))
        elif dtype.is_timestamp():
            finite = cast("ir.BooleanValue", _finite_timestamp(table[name]))
            conditions.append(table[name].notnull() & ~finite)
    bad = cast("ir.BooleanValue", ibis.or_(*conditions))
    (row,) = _execute(source, table.aggregate(invalid=table.count(where=bad)))
    if row["invalid"]:
        refuse(EVIDENCE_INVALID, role=role, reason="invalid_value", count=row["invalid"])


def _events(
    source: _HistorySource, role: HistoryRole, table: ir.Table, cutoff: datetime
) -> ir.Table:
    timestamp = "decided_at" if role == "decisions" else "delivered_at"
    _check_scalars(source, role, table)
    table = table.filter(table[timestamp] <= ibis.literal(cutoff)).distinct()
    conflicts = table.group_by("event_id").aggregate(n=table.count())
    (row,) = _execute(source, conflicts.aggregate(n=conflicts.count(where=conflicts.n > 1)))
    if row["n"]:
        refuse(EVIDENCE_INVALID, role=role, reason="conflicting_event_id", count=row["n"])
    return table


def _normalize_decisions(table: ir.Table) -> ir.Table:
    keys = ["unit_id", "target", "experiment_id", "revision"]
    payload = (
        ibis.struct(
            {
                name: table[name]
                for name in (
                    "archive_sha256",
                    "status",
                    "selected_experiment",
                    "arm",
                    "assigned_weight",
                )
            }
        )
        .cast("json")
        .cast("string")
    )
    versions = table.group_by(keys).aggregate(_variants=cast("ir.StringColumn", payload).nunique())
    window = ibis.window(
        group_by=[table[key] for key in keys], order_by=[table.decided_at, table.event_id]
    )
    first = table.mutate(_row=ibis.row_number().over(window))
    first = first.filter(first._row == 0).drop("_row")
    return first.inner_join(versions, keys).select(first, _conflict=versions._variants > 1)


def _normalize_eligibility(source: _HistorySource, table: ir.Table, cutoff: datetime) -> ir.Table:
    _check_scalars(source, "eligibility", table)
    table = table.filter(table.eligibility_at <= ibis.literal(cutoff)).distinct()
    keys = ["unit_id", "experiment_id", "revision"]
    original = table.group_by(keys).aggregate(_entry=table.entry_at.min())
    entries = table.inner_join(original, keys).select(table, original._entry)
    entries = entries.filter(entries.entry_at == entries._entry).drop("_entry")
    versions = entries.group_by(keys).aggregate(_variants=entries.count())
    window = ibis.window(group_by=[entries[key] for key in keys], order_by=entries.eligibility_at)
    first = entries.mutate(_row=ibis.row_number().over(window))
    first = first.filter(first._row == 0).drop("_row")
    return first.inner_join(versions, keys).select(first, _conflict=versions._variants > 1)


@dataclass(frozen=True)
class _History:
    source: _HistorySource
    request: InteractionHistoryRequest
    family: ConfiguredInteractionFamily
    plan: InteractionScanPlan
    eligibility: ir.Table
    decisions: ir.Table
    deliveries: ir.Table
    archives: tuple[InteractionArchiveRecord, ...]
    proof: PinnedHistoryProof
    observed: ObservedInventory
    scratch: _HistorySession
    fact_cache: dict[object, SourceFact]
    native_assignments: dict[tuple[str, datetime], ir.Table | None] = field(default_factory=dict)
    native_verified: dict[str, bool] = field(default_factory=dict)
    baselines: dict[tuple[str, str, str], tuple[tuple[InteractionArchiveRecord, str], ...]] = field(
        default_factory=dict
    )
    outcomes: dict[tuple[str, datetime, datetime], ir.Table] = field(default_factory=dict)
    replay: dict[tuple[str, str], ir.Table] = field(default_factory=dict)


def _metadata(
    pin: _PinnedHistory, request: InteractionHistoryRequest
) -> tuple[
    ConfiguredInteractionFamily,
    InteractionScanPlan,
    tuple[InteractionArchiveRecord, ...],
    PinnedHistoryProof,
]:
    source, relations, facts, generation = pin.source, pin.relations, pin.facts, pin.generation
    raw_archives = relations["archives"].distinct()
    _check_scalars(source, "archives", raw_archives)
    archives = tuple(_parse_archive_record(row) for row in _execute(source, raw_archives))
    snapshot = source._session.source_snapshot_evidence
    assert snapshot is not None
    family = _configured_family(
        source._defs,
        archives,
        history=request.history,
        complete_through_by_feed=snapshot.complete_through_by_feed,
        cutoff=request.cutoff,
        combinations=request.combinations,
    )
    plan = family.plan_for(request.focal_name)
    catalog, dataset = generation
    focal = _focal_projection_facts(
        source,
        plan,
        catalog,
        dataset,
        "duckdb-file:" + dataset,
        fact_cache=pin.fact_cache,
        include_dimensions=True,
    )
    if focal is None:
        _invalid("source", "focal_projection_unverified")
    coverage = _identity(
        "increment.interaction.history.coverage.v1",
        {
            "cutoff": request.cutoff.isoformat(),
            "history": [
                (
                    role,
                    getattr(request.history, role).covered_from.isoformat(),
                    mark.isoformat()
                    if (
                        mark := snapshot.complete_through_by_feed.get(
                            history_feed_key(request.history, role)
                        )
                    )
                    is not None
                    else None,
                )
                for role in HISTORY_ROLES
            ],
            "metrics": [
                (
                    name,
                    watermark.isoformat() if watermark is not None else None,
                    edge.isoformat(),
                    certified.isoformat() if certified is not None else None,
                )
                for name, watermark, edge, certified in focal.horizons
            ],
        },
    )
    identifier = "duckdb-history-v1:" + _identity(
        "increment.interaction.history.generation.v1",
        {
            "dataset": dataset,
            "source": request.history.source_id,
            "mapping": request.history.mapping_sha256,
            "definitions": family.definitions_sha256,
            "coverage": coverage,
            "cutoff": request.cutoff.isoformat(),
            "focal": {
                "assignments": focal.assignments.model_dump(mode="json"),
                "exposures": focal.exposures.model_dump(mode="json"),
                "outcomes": [(name, fact.model_dump(mode="json")) for name, fact in focal.outcomes],
            },
            "history": [(role, fact.model_dump(mode="json")) for role, fact in facts],
        },
    )
    proof = PinnedHistoryProof(
        source_id=request.history.source_id,
        mapping_sha256=request.history.mapping_sha256,
        definitions_sha256=family.definitions_sha256,
        coverage_sha256=coverage,
        cutoff=request.cutoff,
        focal=replace(focal, generation_id=identifier),
        history_facts=facts,
    )
    return family, plan, archives, proof


def _prepare(pin: _PinnedHistory, request: InteractionHistoryRequest) -> _History:
    source, relations = pin.source, pin.relations
    family, plan, archives, proof = _metadata(pin, request)
    identifier = proof.generation_id
    facts = pin.facts
    eligibility = pin.scratch.materialize_table(
        pin.scratch.temp_name("interaction_eligibility"),
        _normalize_eligibility(source, relations["eligibility"], request.cutoff),
        required=True,
    )
    decisions = pin.scratch.materialize_table(
        pin.scratch.temp_name("interaction_decisions"),
        _normalize_decisions(_events(source, "decisions", relations["decisions"], request.cutoff)),
        required=True,
    )
    deliveries = pin.scratch.materialize_table(
        pin.scratch.temp_name("interaction_deliveries"),
        _events(source, "deliveries", relations["deliveries"], request.cutoff),
        required=True,
    )
    identities = [
        entry.identity
        for item in family.experiments
        if (entry := _configured_entry(item)) is not None
    ]
    visible = decisions.filter(
        decisions.decided_at >= ibis.literal(request.history.decisions.covered_from),
        decisions.decided_at < ibis.literal(plan.scope.end),
    )
    known = (
        ibis.or_(
            *[
                (visible.target == identity.target)
                & (visible.experiment_id == identity.experiment_id)
                & (visible.revision == identity.revision)
                for identity in identities
            ],
            *[
                (visible.target == archive.target)
                & (visible.experiment_id == archive.experiment_id)
                & (visible.revision == archive.revision)
                & (visible.decided_at >= ibis.literal(archive.active_from))
                & (visible.decided_at < ibis.literal(archive.active_until))
                for archive in archives
            ],
        )
        if identities or archives
        else ibis.literal(False)
    )
    drift = bool(_violations(source, visible, unknown=~cast("ir.BooleanValue", known)))
    visible_eligibility = eligibility.filter(
        eligibility.entry_at >= ibis.literal(request.history.eligibility.covered_from),
        eligibility.entry_at < ibis.literal(plan.scope.end),
    )
    known_eligibility = (
        ibis.or_(
            *[
                (visible_eligibility.experiment_id == identity.experiment_id)
                & (visible_eligibility.revision == identity.revision)
                for identity in identities
            ],
            *[
                (visible_eligibility.experiment_id == archive.experiment_id)
                & (visible_eligibility.revision == archive.revision)
                & (visible_eligibility.eligibility_at >= ibis.literal(archive.active_from))
                & (visible_eligibility.eligibility_at < ibis.literal(archive.active_until))
                for archive in archives
            ],
        )
        if identities or archives
        else ibis.literal(False)
    )
    drift |= bool(
        _violations(
            source, visible_eligibility, unknown=~cast("ir.BooleanValue", known_eligibility)
        )
    )
    expected = {(item.target, item.experiment_id, item.revision) for item in identities}
    drift |= any(
        (row.target, row.experiment_id, row.revision) not in expected
        and row.active_from < plan.scope.end
        and plan.scope.entry_open < row.active_until
        for row in archives
    )
    complete = not drift and plan.roster_coverage == "complete"
    inventory = family._inventory
    observed = ObservedInventory(
        universe_id=family.universe_id,
        source_id=family.source_id,
        version=identifier,
        digest=_identity(
            "increment.interaction.history.inventory.v1",
            [(role, fact.content_sha256) for role, fact in facts],
        ),
        covered_from=family.covered_from,
        complete_through=family.complete_through,
        cutoff=request.cutoff,
        coverage="complete" if complete else "partial",
        entries=inventory.entries,
    )
    return _History(
        source,
        request,
        family,
        plan,
        eligibility,
        decisions,
        deliveries,
        archives,
        proof,
        observed,
        pin.scratch,
        pin.fact_cache,
    )


def _coverage_reasons(
    history: _History, study: OverlapStudy | ConfiguredJointStudy
) -> tuple[str, ...]:
    snapshot = history.source._session.source_snapshot_evidence
    assert snapshot is not None
    marks = snapshot.complete_through_by_feed
    reasons = []
    for role in HISTORY_ROLES:
        declaration = getattr(history.request.history, role)
        mark = marks.get(history_feed_key(history.request.history, role))
        required = min(history.request.cutoff, study.end) if role == "deliveries" else study.start
        if declaration.covered_from > study.entry_open:
            reasons.append("history_coverage_starts_late")
        if mark is None or mark < required:
            reasons.append("history_coverage_incomplete")
    return tuple(sorted(set(reasons)))


def _factor_rows(table: ir.Table, factor: OverlapFactor, *, decision: bool) -> ir.Table:
    predicates = [(table.experiment_id == factor.experiment), (table.revision == factor.revision)]
    if decision:
        predicates.append(table.target == factor.target)
    return table.filter(*predicates)


def _sdk_draws(history: _History, units: ir.Table, prefixes: Sequence[bytes]) -> ir.Table:
    """Lower compiled protocol draws; framing and rejection bounds come from the SDK."""
    values = ", ".join(f"({index}, '{prefix.hex()}')" for index, prefix in enumerate(prefixes))
    query = history.source._con.compile(units.select("unit_id").distinct())
    word = (
        "('0x' || substr(sha256(payload || "
        "unhex(lpad(to_hex(attempt + 1), 8, '0'))), 1, 8))::UBIGINT"
    )
    columns = ", ".join(
        f"max(CASE WHEN draw_id = {index} THEN word % {_FULL} END)::BIGINT AS draw_{index}"
        for index in range(len(prefixes))
    )
    return history.source._interaction_sql_relation(
        f"""
        WITH RECURSIVE units AS ({query}),
        inputs AS (
            SELECT unit_id, draw_id,
                unhex(prefix_hex) ||
                unhex(lpad(to_hex(octet_length(encode(unit_id))), 8, '0')) ||
                encode(unit_id) AS payload
            FROM units CROSS JOIN (VALUES {values}) AS prefixes(draw_id, prefix_hex)
            WHERE octet_length(encode(unit_id)) <= {_MAX_WORD}
        ),
        attempts(unit_id, draw_id, payload, attempt, word) AS (
            SELECT unit_id, draw_id, payload, 0::UBIGINT,
                ('0x' || substr(sha256(payload || unhex('00000000')), 1, 8))::UBIGINT
            FROM inputs
            UNION ALL
            SELECT unit_id, draw_id, payload, attempt + 1, {word}
            FROM attempts WHERE word >= {_CUTOFF} AND attempt < {_MAX_WORD}
        )
        SELECT unit_id, {columns}
        FROM attempts WHERE word < {_CUTOFF} GROUP BY unit_id
    """,
        history.scratch,
    )


def _sdk_expected(history: _History, factor: OverlapFactor, archive_sha: str) -> ir.Table:
    key = (archive_sha, factor.target)
    if key in history.replay:
        return history.replay[key]
    archive = next(item for item in history.archives if item.archive_sha256 == archive_sha)
    program = OverlapSdkArchive.from_bytes(archive.archive_payload)._replay_program(factor.target)
    units = (
        history.decisions.filter(
            history.decisions.target == factor.target,
            history.decisions.archive_sha256 == archive_sha,
        )
        .select("unit_id")
        .distinct()
    )
    draws = _sdk_draws(history, units, program.prefixes) if program.prefixes else units
    conditions = tuple(
        ibis.and_(
            *[
                (draws[f"draw_{rule.draw}"] >= rule.start)
                & (draws[f"draw_{rule.draw}"] < rule.stop)
                for rule in branch.ranges
            ]
        )
        for branch in program.cases
    )

    def outcome_field(name: str, dtype: str) -> ir.Value:
        default = ibis.literal(getattr(program.default, name), type=dtype)
        return (
            ibis.cases(
                *[
                    (condition, ibis.literal(getattr(branch.disposition, name), type=dtype))
                    for condition, branch in zip(conditions, program.cases, strict=True)
                ],
                else_=default,
            )
            if conditions
            else default
        )

    result = draws.select(
        "unit_id",
        expected_status=outcome_field("status", "string"),
        expected_selection=outcome_field("experiment", "string"),
        expected_arm=outcome_field("arm", "string"),
        expected_weight=outcome_field("arm_bps", "int64"),
    )
    result = history.scratch.materialize_table(
        history.scratch.temp_name("interaction_replay", str(len(history.replay))),
        result,
        required=True,
    )
    history.replay[key] = result
    return result


def _sdk_replay(
    history: _History,
    spine: ir.Table,
    factors: Sequence[OverlapFactor],
    prefixes: Sequence[str],
    archives: Sequence[str],
) -> tuple[ir.Table, ir.BooleanValue]:
    conditions = []
    for factor, prefix, archive in zip(factors, prefixes, archives, strict=True):
        expected = _sdk_expected(history, factor, archive)
        original = spine
        spine = spine.left_join(expected, "unit_id").select(
            original,
            **{
                f"{prefix}_{name}": expected[name] for name in expected.columns if name != "unit_id"
            },
        )
    for prefix in prefixes:
        same = ibis.and_(
            *[
                spine[f"{prefix}_{actual}"].identical_to(spine[f"{prefix}_expected_{expected}"])
                for actual, expected in (
                    ("status", "status"),
                    ("selected_experiment", "selection"),
                    ("arm", "arm"),
                    ("assigned_weight", "weight"),
                )
            ]
        )
        conditions.append(spine[f"{prefix}_status"].notnull() & ~same)
    return spine, cast("ir.BooleanValue", ibis.or_(*conditions))


def _study_deliveries(
    history: _History,
    study: OverlapStudy | ConfiguredJointStudy,
    *,
    start: datetime,
) -> ir.Table:
    factors = (study.a, study.b) if isinstance(study, OverlapStudy) else study.factors
    events = history.deliveries
    return events.filter(
        events.delivered_at >= ibis.literal(start),
        events.delivered_at < ibis.literal(study.end),
        events.target.isin(tuple(factor.target for factor in factors))
        | events.experiment_id.isin(tuple(factor.experiment for factor in factors)),
    )


def _first_treatments(
    history: _History,
    study: OverlapStudy | ConfiguredJointStudy,
    factors: Sequence[OverlapFactor],
    prefixes: Sequence[str],
) -> ir.Table:
    events = history.deliveries.filter(history.deliveries.delivered_at < ibis.literal(study.end))
    moments = {}
    for factor, prefix in zip(factors, prefixes, strict=True):
        key = factor.target, factor.experiment, factor.off
        if key not in history.baselines:
            history.baselines[key] = tuple(
                (archive, baseline)
                for archive in history.archives
                if (archive.target == factor.target or archive.experiment_id == factor.experiment)
                and (baseline := archive._baseline_arm(factor.off)) is not None
            )
        baseline = ibis.or_(
            *[
                (events.target == archive.target)
                & (events.experiment_id == archive.experiment_id)
                & (events.revision == archive.revision)
                & (events.delivered_at >= ibis.literal(archive.active_from))
                & (events.delivered_at < ibis.literal(archive.active_until))
                & (events.delivered_arm == arm)
                for archive, arm in history.baselines[key]
            ],
            cast("ir.BooleanValue", ibis.literal(False)),
        )
        moments[f"{prefix}_first_treatment_at"] = events.delivered_at.min(
            where=((events.target == factor.target) | (events.experiment_id == factor.experiment))
            & ~baseline
        )
    return events.group_by("unit_id").aggregate(**moments)


def _native_assignments(history: _History, factor: OverlapFactor, end: datetime) -> ir.Table | None:
    key = factor.experiment, end
    if key in history.native_assignments:
        return history.native_assignments[key]
    history.native_assignments[key] = None
    definition = next(
        item for item in history.source._defs.experiments if item.name == factor.experiment
    )
    queries = _assignment_queries(history.source, definition)
    session = history.source._session
    projections, originals = session._source_tables, session._snapshot_inputs
    if queries is None or projections is None or originals is None:
        return None
    catalog = history.proof.focal.assignments.coordinate[0]
    for query in queries:
        stream = _assignment_key(query)
        if stream not in projections or stream not in originals:
            return None
        if query not in history.native_verified:
            history.native_verified[query] = (
                _sealed_focal_fact(
                    history.source._con,
                    catalog,
                    query,
                    projections[stream],
                    originals[stream],
                    fact_cache=history.fact_cache,
                )
                is not None
            )
        if not history.native_verified[query]:
            return None
    records = history.source._interaction_assignment_relation(definition)
    if records is None:
        return None
    records = records.filter(
        records.recorded_at < _utc_timestamp_literal(records.recorded_at, end),
        records.recorded_at <= _utc_timestamp_literal(records.recorded_at, history.request.cutoff),
    )
    summary = records.group_by("unit_id").aggregate(
        arm=records.arm.min(),
        invalid=(records.arm.nunique() > 1) | records.arm.isnull().any(),
        first_at=records.recorded_at.min(),
        last_at=records.recorded_at.max(),
    )
    attempts = history.decisions
    attempts = attempts.filter(
        (attempts.target == factor.target) | (attempts.experiment_id == factor.experiment),
        attempts.decided_at < ibis.literal(end),
    )
    first = attempts.group_by("unit_id").aggregate(
        original_first_at=_naive_utc(attempts.decided_at.min())
    )
    native = summary
    summary = native.outer_join(first, "unit_id").select(
        unit_id=ibis.coalesce(native.unit_id, first.unit_id),
        arm=native.arm,
        invalid=native.invalid,
        first_at=native.first_at,
        original_first_at=first.original_first_at,
        last_at=native.last_at,
    )
    captured = history.scratch.materialize_table(
        history.scratch.temp_name("interaction_native", factor.experiment), summary, required=True
    )
    history.native_assignments[key] = captured
    return captured


def _spine(
    history: _History, study: OverlapStudy | ConfiguredJointStudy
) -> tuple[ir.Table | None, tuple[str, ...]]:
    factors = (study.a, study.b) if isinstance(study, OverlapStudy) else study.factors
    prefixes = (
        ("a", "b") if len(factors) == 2 else tuple(f"f{index}" for index in range(len(factors)))
    )
    parts = []
    for factor, prefix in zip(factors, prefixes, strict=True):
        native = _native_assignments(history, factor, study.end)
        if native is None:
            return None, ("assignment_history_unavailable",)
        eligibility = _factor_rows(history.eligibility, factor, decision=False)
        decisions = _factor_rows(history.decisions, factor, decision=True)
        visible = native.filter(
            native.last_at >= _utc_timestamp_literal(native.last_at, study.entry_open)
        )
        units = (
            eligibility.select("unit_id")
            .union(decisions.select("unit_id"), visible.select("unit_id"))
            .distinct()
        )
        part = units.left_join(eligibility, "unit_id").select(
            units.unit_id,
            **{
                f"{name}_{prefix}"
                if name in ("eligible", "eligibility_at", "gate", "gate_at")
                else f"{prefix}_{name}": eligibility[name]
                for name in ("entry_at", "eligible", "eligibility_at", "gate", "gate_at")
            },
            **{f"{prefix}_eligibility_conflict": eligibility._conflict},
        )
        part = part.left_join(decisions, "unit_id").select(
            part,
            **{
                f"{prefix}_{name}": decisions[name]
                for name in decisions.columns
                if name not in ("unit_id", "_conflict")
            },
            **{f"{prefix}_decision_conflict": decisions._conflict},
        )
        part = part.left_join(native, "unit_id").select(
            part,
            **{f"{prefix}_native_{name}": native[name] for name in ("arm", "invalid", "first_at")},
            **{f"{prefix}_original_first_at": native.original_first_at},
        )
        other = (part[f"{prefix}_selected_experiment"] != factor.experiment).fill_null(False)
        part = part.mutate(
            **{f"{prefix}_disposition": other.ifelse("other_selected", part[f"{prefix}_status"])}
        )
        parts.append(part)
    units = parts[0].select("unit_id")
    for part in parts[1:]:
        units = units.union(part.select("unit_id"))
    deliveries = _study_deliveries(history, study, start=study.entry_open)
    units = units.union(deliveries.select("unit_id"))
    spine = units.distinct()
    for part in parts:
        spine = spine.left_join(part, "unit_id").select(
            spine, *[part[name] for name in part.columns if name != "unit_id"]
        )
    entry = ibis.least(*[spine[f"{prefix}_entry_at"] for prefix in prefixes])
    spine = spine.mutate(entry_at=entry)
    spine = spine.filter(
        spine.entry_at.isnull()
        | (
            (spine.entry_at >= ibis.literal(study.entry_open))
            & (spine.entry_at < ibis.literal(study.start))
        )
    )
    treatments = _first_treatments(history, study, factors, prefixes)
    original = spine
    spine = spine.left_join(treatments, "unit_id").select(
        original, *[treatments[name] for name in treatments.columns if name != "unit_id"]
    )
    mismatch = ibis.literal(False)
    if study.law.origin == "sdk_v1":
        spine, mismatch = _sdk_replay(history, spine, factors, prefixes, study.law.archive_sha256)
    both = ibis.and_(*[spine[f"eligible_{prefix}"].fill_null(False) for prefix in prefixes])
    first = ibis.least(
        *[spine[f"{prefix}_original_first_at"] for prefix in prefixes],
        *[spine[f"{prefix}_native_first_at"] for prefix in prefixes],
    )
    first_treatment = _naive_utc(
        cast(
            "ir.TimestampValue",
            ibis.least(*[spine[f"{prefix}_first_treatment_at"] for prefix in prefixes]),
        )
    )
    latest_eligibility = _naive_utc(
        cast(
            "ir.TimestampValue",
            ibis.greatest(*[spine[f"eligibility_at_{prefix}"] for prefix in prefixes]),
        )
    )
    issues = {
        "eligibility_history_unavailable": ibis.or_(
            *[spine[f"eligible_{prefix}"].isnull() for prefix in prefixes]
        ),
        "enrollment_timing_unavailable": (
            (latest_eligibility >= first)
            | (latest_eligibility >= first_treatment)
            | ibis.or_(
                *[
                    (spine[f"eligibility_at_{prefix}"] < spine.entry_at)
                    | (spine[f"eligibility_at_{prefix}"] >= ibis.literal(study.start))
                    for prefix in prefixes
                ]
            )
        ),
    }
    for factor, prefix, archive in zip(factors, prefixes, study.law.archive_sha256, strict=True):
        eligible = spine[f"eligible_{prefix}"].fill_null(False)
        status = spine[f"{prefix}_status"]
        selected = spine[f"{prefix}_selected_experiment"]
        arm = spine[f"{prefix}_arm"]
        weight = spine[f"{prefix}_assigned_weight"]
        actual = spine[f"{prefix}_disposition"]
        present = status.notnull()
        assigned = status == "assigned"
        not_enrolled = status == "not_enrolled"
        valid_arm = ((arm == factor.off) & (weight == factor.off_weight)) | (
            (arm == factor.on) & (weight == factor.on_weight)
        )
        bad = (
            (
                assigned
                & (
                    selected.isnull()
                    | arm.isnull()
                    | weight.isnull()
                    | (weight <= 0)
                    | (weight > MAX_EXACT_INTEGER)
                    | ((selected == factor.experiment) & ~valid_arm)
                )
            )
            | (not_enrolled & (selected.isnull() | arm.notnull() | weight.notnull()))
            | (~assigned & ~not_enrolled & (selected.notnull() | arm.notnull() | weight.notnull()))
        )
        checks = {
            "assignment_history_unavailable": eligible & ~present,
            "unexpected_decision": ~eligible & present,
            "assignment_history_conflict": spine[f"{prefix}_decision_conflict"].fill_null(False)
            | spine[f"{prefix}_eligibility_conflict"].fill_null(False),
            "assignment_archive_mismatch": present & (spine[f"{prefix}_archive_sha256"] != archive),
            "assignment_history_invalid": present & (~status.isin(DECISION_STATUSES) | bad),
            "enrollment_timing_unavailable": (
                eligible & (spine[f"{prefix}_decided_at"] >= ibis.literal(study.start))
            )
            | (present & (spine[f"{prefix}_first_treatment_at"] < spine[f"{prefix}_decided_at"])),
        }
        if study.law.gate_basis == "preassigned_roster":
            latest_gate = _naive_utc(
                cast(
                    "ir.TimestampValue",
                    ibis.greatest(*[spine[f"gate_at_{key}"] for key in prefixes]),
                )
            )
            checks["enrollment_timing_unavailable"] |= both & (
                spine[f"gate_{prefix}"].isnull()
                | spine[f"gate_at_{prefix}"].isnull()
                | (spine[f"gate_at_{prefix}"] < spine[f"eligibility_at_{prefix}"])
                | (latest_gate >= first)
                | (latest_gate >= first_treatment)
            )
            checks["enrollment_gate_mismatch"] = both & (
                spine[f"gate_{prefix}"] != (actual == "assigned")
            )
        if study.law.admission == "both_guaranteed":
            checks["admission_count_mismatch"] = both & (actual != "assigned")
        for name, condition in checks.items():
            issues[name] = issues.get(name, ibis.literal(False)) | condition.fill_null(False)
    issues["focal_assignment_mismatch"] = both & ibis.or_(
        *[
            spine[f"{prefix}_native_invalid"].fill_null(False)
            | (
                spine[f"{prefix}_native_arm"].notnull()
                & (spine[f"{prefix}_native_arm"] != spine[f"{prefix}_arm"])
            )
            for prefix in prefixes
        ]
    )
    issues["assignment_replay_mismatch"] = mismatch
    reasons = _violations(history.source, spine, **issues)
    return spine.mutate(study_id=ibis.literal(study.study_id)), reasons


def _observations(
    history: _History, study: OverlapStudy | ConfiguredJointStudy, target: ir.Table
) -> ir.Table:
    metrics = {metric.name: metric for metric in history.source._defs.metrics}
    relations = []
    for planned in study.metrics:
        metric = metrics[planned.name]
        key = (metric.name, study.start, study.end)
        if key not in history.outcomes:
            units = (
                history.eligibility.select("unit_id")
                .union(history.decisions.select("unit_id"))
                .distinct()
            )
            relation = history.source._interaction_outcome_relation(
                metric,
                units,
                start=study.start,
                end=study.end,
                cutoff=history.request.cutoff,
            )
            history.outcomes[key] = history.scratch.materialize_table(
                history.scratch.temp_name("interaction_metric", str(len(history.outcomes))),
                relation,
                required=True,
            )
        values = history.outcomes[key]
        outcome = target.left_join(values, "unit_id").select(
            target, values.metric, values.value, values.finalized_at
        )
        pending = outcome.finalized_at.isnull()
        observed = ~pending & outcome.value.notnull()
        invalid = observed & (outcome.value.isnan() | outcome.value.isinf())
        if planned.kind == "binary_mean":
            invalid |= observed & ~outcome.value.isin((0.0, 1.0))
        if _violations(history.source, outcome, invalid=invalid):
            refuse(EVIDENCE_INVALID, role="outcomes", reason="invalid_value", count=1)
        history.source._interaction_null_checks(metric, target)
        relations.append(
            outcome.select(
                "metric",
                "cell",
                pending=pending,
                observed=observed,
                success=observed & (outcome.value == 1.0),
                mean_value=(
                    observed.ifelse(outcome.value, ibis.null("float64"))
                    if planned.kind == "mean"
                    else ibis.null("float64")
                ),
            )
        )
    return ibis.union(*relations) if len(relations) > 1 else relations[0]


def _reduced(
    history: _History, study: OverlapStudy | ConfiguredJointStudy, target: ir.Table
) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[tuple[str, str], list[dict[str, Any]]]]:
    counts, bins = _cell_moment_bins(_observations(history, study, target))
    rows = _execute(history.source, _union_sections((counts, bins)))
    by_cell = {(row["metric"], row["cell"]): row for row in rows if row["section"] == 0}
    by_bin = defaultdict(list)
    for row in rows:
        if row["section"] == 1:
            by_bin[row["metric"], row["cell"]].append(row)
    return by_cell, by_bin


def _metric_watermarks(
    history: _History, study: OverlapStudy | ConfiguredJointStudy
) -> tuple[tuple[str, datetime | None], ...]:
    return history.source._interaction_metric_watermarks(
        tuple(metric.name for metric in study.metrics), history.request.cutoff
    )


def _receipt(history: _History, study: OverlapStudy) -> OverlapCapture:
    snapshot = history.source._session.source_snapshot_evidence
    assert snapshot is not None
    facts = dict(history.proof.history_facts)
    feeds = []
    for role, physical in (
        ("roster", "eligibility"),
        ("decisions", "decisions"),
        ("deliveries", "deliveries"),
    ):
        declaration = getattr(history.request.history, physical)
        mark = snapshot.complete_through_by_feed.get(
            history_feed_key(history.request.history, physical)
        )
        feeds.append(
            OverlapFeed(
                role=role,
                source_id=history.request.history.source_id,
                version=facts[physical].content_sha256,
                recipe_sha256=history.request.history.mapping_sha256,
                covered_from=declaration.covered_from,
                complete_through=min(history.request.cutoff, mark) if mark is not None else None,
            )
        )
    marks = [mark for _, mark in _metric_watermarks(history, study)]
    known = tuple(item for item in marks if item is not None)
    mark = min((history.request.cutoff, *known)) if len(known) == len(marks) else None
    if mark is not None and mark < study.start:
        mark = None
    feeds.append(
        OverlapFeed(
            role="outcomes",
            source_id=history.request.history.source_id,
            version=history.proof.generation_id,
            recipe_sha256=history.proof.definitions_sha256,
            covered_from=study.start,
            complete_through=mark,
        )
    )
    return OverlapCapture(
        generation_id=history.proof.generation_id,
        origin=study.law.origin,
        law_sha256=study.law_sha256,
        archive_sha256=study.law.archive_sha256,
        cutoff=history.request.cutoff,
        feeds=tuple(feeds),
    )


def _pair(history: _History, candidate: ScanCandidate | UnresolvedScanCandidate) -> PairInput:
    descriptor = history.family.pair_descriptor(candidate.key)
    study = descriptor.study if descriptor is not None else None
    reasons = tuple(reason.code for reason in candidate.reasons)
    if study is None:
        reasons = (
            tuple(sorted({*reasons, *(reason.code for reason in descriptor.reasons)}))
            if descriptor is not None
            else (*reasons, "study_unavailable")
        )
    else:
        reasons = (*reasons, *_coverage_reasons(history, study))
    spine = None
    if not reasons and study is not None:
        spine, reasons = _spine(history, study)
    if reasons or study is None:
        return PairInput(
            candidate=candidate,
            value=UnavailablePair(
                reasons=tuple(ScanReason(code=code) for code in sorted(set(reasons)))
            ),
        )
    assert spine is not None
    target = _assignment_cells(_joint_assignments(spine), study)
    counts, bins = _reduced(history, study, target)
    (tallies,) = _execute(history.source, _tallies(spine))
    deliveries = (
        _study_deliveries(history, study, start=study.start)
        .rename(experiment="experiment_id")
        .mutate(study_id=ibis.literal(study.study_id))
    )
    delivery = {
        (row["cell"], row["factor"]): row
        for row in _execute(history.source, _delivery_counts(deliveries, spine, target, study))
    }
    evidence = JointAssignmentEvidence(
        study=study,
        capture=_receipt(history, study),
        metric_complete_through=_metric_watermarks(history, study),
        eligibility_counts=tuple(tallies[f"eligibility_{cell}"] for cell in CELL_IDS),
        gate_counts=tuple(tallies[f"gate_{index}"] for index in range(len(GATE_KEYS))),
        delivery_counts=tuple(
            OverlapDeliveryCount(
                cell=cell,
                factor=factor,
                **{
                    name: delivery.get((cell, factor), {}).get(name, 0)
                    for name in ("n_without_delivery", "n_matching", "n_inconsistent")
                },
            )
            for cell, factor in DELIVERY_KEYS
        ),
        cells=tuple(
            _make_cell(metric, cell, counts.get((metric.name, cell), {}), bins[metric.name, cell])
            for metric in study.metrics
            for cell in CELL_IDS
        ),
    )
    return PairInput(
        candidate=candidate,
        value=CapturedAssignmentPair(
            evidence=evidence,
            focal_side="A"
            if history.plan.scope.focal.entry.identity.sort_key
            == (study.a.target, study.a.experiment, study.a.revision)
            else "B",
            metric_issues=_metric_issues(history.plan, study),
        ),
    )


def _joint_delivery_reasons(
    history: _History, study: ConfiguredJointStudy, spine: ir.Table
) -> tuple[str, ...]:
    events = history.deliveries.filter(
        history.deliveries.delivered_at >= ibis.literal(study.start),
        history.deliveries.delivered_at < ibis.literal(study.end),
    )
    for index, factor in enumerate(study.factors):
        related = events.filter(
            (events.target == factor.target) | (events.experiment_id == factor.experiment)
        )
        matched = related.inner_join(spine, "unit_id").select(
            related,
            disposition=spine[f"f{index}_disposition"],
            assigned_arm=spine[f"f{index}_arm"],
        )
        matches = (
            (matched.target == factor.target)
            & (matched.experiment_id == factor.experiment)
            & (matched.revision == factor.revision)
            & (matched.disposition == "assigned")
            & (matched.delivered_arm == matched.assigned_arm)
        ).fill_null(False)
        if _violations(history.source, matched, delivery_conflicts=~matches):
            return ("delivery_conflicts",)
    return ()


def _combinations(history: _History) -> tuple[CapturedCombinationCells, ...]:
    captured = []
    for descriptor in history.family._sets.get(history.plan.scope.focal.entry.identity, ()):
        study = descriptor.study
        codes = tuple(reason.code for reason in descriptor.reasons)
        cells = ()
        if study is not None:
            codes = (*codes, *_coverage_reasons(history, study))
            if not codes:
                spine, codes = _spine(history, study)
            if not codes:
                assert spine is not None
                prefixes = tuple(f"f{index}" for index in range(len(study.factors)))
                assigned = ibis.and_(
                    *[
                        spine[f"eligible_{prefix}"] & (spine[f"{prefix}_disposition"] == "assigned")
                        for prefix in prefixes
                    ]
                )
                target = spine.filter(assigned)
                bits = [
                    (target[f"{prefix}_arm"] == factor.on).ifelse("1", "0")
                    for prefix, factor in zip(prefixes, study.factors, strict=True)
                ]
                cell = bits[0]
                for bit in bits[1:]:
                    cell += bit
                target = target.select("unit_id", cell=cell)
                counts, bins = _reduced(history, study, target)
                cells = tuple(
                    CombinationCell(
                        cell=cell,
                        **_cell_values(
                            metric, counts.get((metric.name, cell), {}), bins[metric.name, cell]
                        ),
                    )
                    for metric in study.metrics
                    for cell in descriptor.declaration.assignments
                )
                codes = _joint_delivery_reasons(history, study, spine)
        reasons = tuple(CombinationReason(code) for code in sorted(set(codes)))
        study_sha = study.study_sha256 if study is not None else None
        captured.append(
            CapturedCombinationCells(
                descriptor.declaration,
                cells,
                _combination_capture_sha256(descriptor.declaration, study_sha, cells, reasons),
                reasons,
                study_sha,
            )
        )
    return tuple(captured)


def interaction_history(
    source: _HistorySource, request: InteractionHistoryRequest
) -> InteractionHistoryCapture:
    """Read normalized history and return only bounded cell and source receipts."""
    try:
        with _acquisition(source, request) as pin:
            history = _prepare(pin, request)
            pairs = tuple(_pair(history, candidate) for candidate in history.plan.candidates)
            capture = ScanCapture(
                plan=history.plan,
                observed_inventory=history.observed,
                coverage="complete"
                if history.observed.coverage_for(history.plan.scope) == "complete"
                and history.plan.matches_observed_roster(history.observed)
                else "partial",
                pairs=pairs,
            )
            return InteractionHistoryCapture(
                request, capture, _combinations(history), history.proof
            )
    except _ERRORS:
        pass
    _invalid("source", "native_history_unavailable")


def interaction_history_focal_facts(
    source: _HistorySource, request: InteractionHistoryRequest
) -> FocalSourceFacts | None:
    """Recompute actual sealed-file and mapped-projection proof on the same reader."""
    try:
        with _acquisition(source, request) as pin:
            return _metadata(pin, request)[3].focal
    except _ERRORS:
        return None
