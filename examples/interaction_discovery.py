"""Discover interactions from original SDK decisions and ordinary search events.

Run ``uv run --extra demo --extra dashboard python -m examples.interaction_discovery interaction.html``.
Add ``--demonstrate-recovery`` to export missing and restored original history at
the same cutoff. ``--registered`` selects the separate registered-pair example.
"""

from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from hashlib import file_digest, sha256
from itertools import product
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Literal, TypedDict

import duckdb
import ibis

from increment import from_definitions, load_definitions
from increment.artifacts import SourceSnapshotEvidence
from increment.assignment import compile_allocation
from increment.dashboard import DashboardConfig, dashboard_html, prepare_dashboard
from increment.overlap import (
    CombinationFeed,
    CombinationRegistration,
    ExperimentIdentity,
    FocalStudy,
    InteractionCombination,
    InteractionDuckDBSource,
    InteractionHistory,
    InteractionInventory,
    InteractionTable,
    InventoryEntry,
    ObservedInventory,
    OverlapCapture,
    OverlapClaim,
    OverlapEvidence,
    OverlapFactor,
    OverlapFeed,
    OverlapLaw,
    OverlapMetric,
    OverlapPlan,
    SourceFact,
    SourceGenerationManifest,
    StudyFeedFact,
    bind_interaction_scan,
    capture_interaction_scan,
    capture_overlap_warehouse,
    freeze_interaction_scan,
    interaction_duckdb_fact,
    interaction_metric_sha256,
    prepare_interactions,
)
from increment.query.overlap import bind_overlap_warehouse

if TYPE_CHECKING:
    from collections.abc import Iterator

    from ibis.backends.duckdb import Backend

    from increment import Experiment, ExperimentReader
    from increment.dashboard import DashboardSnapshot
    from increment.overlap import InteractionScanPlan

_FOCAL = "search_layout"
_SAVE = "save_rate"
_SHARE = "share_rate"
_UNIT = "account_id"
_ENTRY = datetime(2026, 1, 1, tzinfo=UTC)
_REGISTERED = _ENTRY - timedelta(days=1)
_START = _ENTRY + timedelta(days=1)
_END = _START + timedelta(days=2)
_CUTOFF = _END + timedelta(hours=12)
_SOURCE = "synthetic-assignment-archive"
_GENERATION = "synthetic-search-2026-01-04"
_ALLOCATION = {"off": 0.5, "on": 0.5}

# Each candidate overlaps a different eligible cohort of the focal experiment.
# These are synthetic realized counts, not quotas in the declared assignment law.
# A rare tips assignment makes an empty 11 group plausible even with a large off group.
# Each tuple lists (assigned, saved) in cell order 00, 10, 01, 11.
_CANDIDATES = (
    (
        "product_cards",
        "Product cards",
        1,
        ((10_000, 3_100), (10_000, 3_400), (10_000, 3_000), (10_000, 2_800)),
    ),
    (
        "quick_filters",
        "Quick filters",
        1,
        ((10_000, 3_100), (10_000, 3_200), (10_000, 3_000), (10_000, 3_100)),
    ),
    ("search_tips", "Search tips", 1_999, ((10_000, 3_100), (10_000, 3_400), (6, 2), (0, 0))),
)
_FeedRole = Literal["roster", "decisions", "deliveries", "outcomes"]
_FEED_WINDOWS: tuple[tuple[_FeedRole, datetime, datetime], ...] = (
    ("roster", _ENTRY, _START),
    ("decisions", _ENTRY, _START),
    ("deliveries", _ENTRY, _END),
    ("outcomes", _START, _END),
)


def _digest(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def _definitions(path: Path, *, triggered: bool) -> None:
    trigger = "    trigger: opened_search\n" if triggered else ""
    path.write_text(
        f"""dialect: duckdb
fact_sources:
  - name: event_log
    sql: SELECT * FROM analytics.event_log
    timestamp_column: event_at
    entities: [{_UNIT}]
    facts:
      - {{name: assignment, column: null}}
      - {{name: search_opened, column: null}}
      - {{name: saved, column: null}}
      - {{name: shared, column: null}}
exposures:
  - {{name: assigned, fact: assignment}}
  - {{name: opened_search, fact: search_opened}}
metrics:
  - {{name: {_SAVE}, type: conversion, entity: {_UNIT}, fact: saved, window_days: 2}}
  - {{name: {_SHARE}, type: conversion, entity: {_UNIT}, fact: shared, window_days: 2}}
experiments:
  - name: {_FOCAL}
    exposure: assigned
{trigger}    unit: {_UNIT}
    start: {_START.date()}
    end: {_START.date()}
    observation_end: {(_END - timedelta(days=1)).date()}
    control_group: 'off'
    allocation: {{'off': 0.5, 'on': 0.5}}
    plan:
      primary: {_SAVE}
""",
        encoding="utf-8",
    )


def _regime(name: str, label: str, off_weight: int) -> tuple[InventoryEntry, OverlapFactor, str]:
    factor = OverlapFactor(
        target=name,
        experiment=name,
        revision="v1",
        off="off",
        on="on",
        off_weight=off_weight,
        on_weight=1,
        arm_draw_id=f"{name}-arm-draw",
        layer=None,
    )
    archive = factor.model_dump_json()
    entry = InventoryEntry(
        identity=ExperimentIdentity(target=name, experiment_id=name, revision=factor.revision),
        archive_sha256=_digest(archive),
        unit_namespace=_UNIT,
        active_from=_ENTRY,
        active_until=_END,
        arms=(factor.off, factor.on),
        display_name=label,
    )
    return entry, factor, archive


class _RosterFields(TypedDict):
    universe_id: str
    source_id: str
    digest: str
    covered_from: datetime
    complete_through: datetime
    coverage: Literal["complete"]
    entries: tuple[InventoryEntry, ...]


def _roster_fields(entries: tuple[InventoryEntry, ...]) -> _RosterFields:
    schedule = [
        item.model_dump(mode="json")
        for item in sorted(entries, key=lambda entry: entry.identity.sort_key)
    ]
    return {
        "universe_id": "search-changes",
        "source_id": _SOURCE,
        "digest": _digest(json.dumps(schedule, sort_keys=True)),
        "covered_from": _ENTRY,
        "complete_through": _END,
        "coverage": "complete",
        "entries": entries,
    }


_WAREHOUSE = """
    CREATE TEMP TABLE unit_ledger AS
    SELECT concat_ws(':', study_id, cell, slot) AS unit_id,
           (cell % 2)::VARCHAR || (cell // 2)::VARCHAR AS assignment,
           [study_id] AS candidates, slot, slot < saves AS saved
    FROM cell_counts, LATERAL range(assigned) AS units(slot)
    UNION ALL
    SELECT concat_ws(':', 'joint', length(assignment), assignment, slot),
           assignment, candidates, slot, slot < saves
    FROM combo_counts, LATERAL range(assigned) AS units(slot);

    CREATE TEMP TABLE pair_units AS
    SELECT unit_id, unnest(candidates) AS study_id, saved,
           starts_with(assignment, '1') AS focal_on,
           substr(assignment, generate_subscripts(candidates, 1) + 1, 1) = '1' AS other_on
    FROM unit_ledger;

    CREATE TABLE analytics.roster AS
    SELECT study_id, unit_id, entry_at, true AS eligible_a, true AS eligible_b,
           entry_at AS eligibility_at_a, entry_at AS eligibility_at_b,
           true AS gate_a, true AS gate_b,
           entry_at + INTERVAL '1 hour' AS gate_at_a,
           entry_at + INTERVAL '2 hours' AS gate_at_b
    FROM pair_units, fixed_look;

    CREATE TABLE analytics.decisions AS
    SELECT study_id, unit_id, factor->>'target' AS target, window_start AS decided_at,
           factor->>'revision' AS revision, sha256(archive_json) AS archive_sha256,
           factor->>'experiment' AS selected_experiment, 'assigned' AS status,
           CASE WHEN arm_on THEN 'on' ELSE 'off' END AS arm,
           (factor->>CASE WHEN arm_on THEN 'on_weight' ELSE 'off_weight' END)::BIGINT
               AS assigned_weight
    FROM pair_units, fixed_look, analytics.assignment_archive,
         LATERAL (SELECT archive_json::JSON AS factor),
         LATERAL (SELECT CASE WHEN experiment_id = focal THEN focal_on ELSE other_on END AS arm_on)
    WHERE experiment_id IN (focal, study_id);

    CREATE TABLE analytics.deliveries AS
    SELECT study_id, concat_ws(':', unit_id, target) AS event_id, unit_id, target,
           selected_experiment AS experiment, revision, arm AS delivered_arm,
           decided_at AS delivered_at
    FROM analytics.decisions;

    CREATE TABLE analytics.event_log AS
    SELECT unit_id AS account_id, window_start AS event_at, 'assignment' AS event,
           CASE WHEN starts_with(assignment, '1') THEN 'on' ELSE 'off' END AS group_id,
           focal AS experiment_id
    FROM unit_ledger, fixed_look
    UNION ALL
    SELECT unit_id, window_start + INTERVAL '1 hour', 'search_opened', NULL, focal
    FROM unit_ledger, fixed_look WHERE slot % 2 = 0
    UNION ALL
    SELECT unit_id, window_end - INTERVAL '1 hour', 'saved', NULL, focal
    FROM unit_ledger, fixed_look WHERE saved
    UNION ALL
    SELECT unit_id, window_end - INTERVAL '1 hour', 'shared', NULL, focal
    FROM unit_ledger, fixed_look WHERE slot % 5 = 0;

    CREATE TABLE analytics.outcomes AS
    SELECT study_id, unit_id, metric, definition_sha256, window_start, window_end,
           saved::DOUBLE AS value, cutoff AS finalized_at
    FROM pair_units CROSS JOIN fixed_look;
"""


def _write_warehouse(
    path: Path,
    regimes: tuple[tuple[InventoryEntry, OverlapFactor, str], ...],
    metric: OverlapMetric,
    plan: InteractionScanPlan,
) -> None:
    with duckdb.connect(str(path)) as con:
        con.execute("CREATE SCHEMA analytics")
        con.execute("""CREATE TABLE analytics.assignment_archive (
            experiment_id VARCHAR, entry_json VARCHAR, archive_json VARCHAR
        )""")
        con.executemany(
            "INSERT INTO analytics.assignment_archive VALUES (?, ?, ?)",
            [
                (factor.experiment, entry.model_dump_json(), archive)
                for entry, factor, archive in regimes
            ],
        )
        con.execute("""CREATE TEMP TABLE cell_counts (
            study_id VARCHAR, cell BIGINT, assigned BIGINT, saves BIGINT
        )""")
        con.executemany(
            "INSERT INTO cell_counts VALUES (?, ?, ?, ?)",
            [
                (study, cell, n, saved)
                for study, _, _, cells in _CANDIDATES
                for cell, (n, saved) in enumerate(cells)
            ],
        )
        con.execute(
            """CREATE TEMP TABLE fixed_look AS SELECT ? AS focal, ? AS metric,
            ? AS definition_sha256, ? AS entry_at, ? AS window_start, ? AS window_end, ? AS cutoff""",
            [_FOCAL, metric.name, metric.definition_sha256, _ENTRY, _START, _END, _CUTOFF],
        )
        _stage_combinations(con, plan)
        con.execute(_WAREHOUSE)
        if plan.combinations:
            _publish_combinations(con, plan)
        con.execute(
            "CREATE TABLE main.increment_interaction_generation AS "
            "SELECT 1 AS version, CAST(? AS VARCHAR) AS generation_id",
            [_GENERATION],
        )
        con.execute("CHECKPOINT")


def _stage_combinations(con: duckdb.DuckDBPyConnection, plan: InteractionScanPlan) -> None:
    con.execute("""CREATE TEMP TABLE combo_counts (
        assignment VARCHAR, candidates VARCHAR[], assigned INTEGER, saves INTEGER)""")
    registration = plan.combination_registration
    if registration is None:
        return
    con.execute("""CREATE TABLE main.increment_interaction_combination_registration(
        registration_sha256 VARCHAR, registered_at TIMESTAMPTZ)""")
    con.execute(
        "INSERT INTO main.increment_interaction_combination_registration VALUES (?, ?)",
        [registration.registration_id, registration.registered_at],
    )
    # These realized synthetic cohorts share original unit records with each
    # relevant pair. The five-factor cohort intentionally lacks all-on units.
    for item in registration.combinations:
        n = len(item.candidates) + 1
        sample_size = {3: 3_000, 4: 2_000, 5: 250}[n]
        candidates = [candidate.experiment_id for candidate in item.candidates]
        rows = []
        for bits in product((0, 1), repeat=n):
            if n == 5 and all(bits):
                continue
            a, b, c, d, e = (*bits, 0, 0)[:5]
            percent = (
                30
                + 8 * a
                + 2 * b
                + c
                + 2 * d
                + e
                + a * b * (2 - 22 * c)
                + a * b * c * d
                + a * b * c * d * e
            )
            rows.append(
                ("".join(map(str, bits)), candidates, sample_size, sample_size * percent // 100)
            )
        con.executemany("INSERT INTO combo_counts VALUES (?, ?, ?, ?)", rows)


def _publish_combinations(con: duckdb.DuckDBPyConnection, plan: InteractionScanPlan) -> None:
    con.execute("CREATE TEMP TABLE combo_metrics(metric VARCHAR, definition_sha256 VARCHAR)")
    con.executemany(
        "INSERT INTO combo_metrics VALUES (?, ?)",
        [(m.name, m.definition_sha256) for m in plan.metrics],
    )
    for size in (3, 4, 5):
        con.execute(f"""CREATE TABLE analytics.combination_{size}_roster AS
            SELECT unit_id, assignment FROM unit_ledger WHERE length(assignment) = {size}""")
        con.execute(f"""CREATE TABLE analytics.combination_{size}_outcomes AS
            SELECT unit_id, metric, combo_metrics.definition_sha256,
                   (CASE WHEN combo_metrics.metric = 'save_rate' THEN saved ELSE slot % 5 = 0 END)::DOUBLE AS value,
                   cutoff AS finalized_at
            FROM unit_ledger CROSS JOIN combo_metrics CROSS JOIN (SELECT cutoff FROM fixed_look)
            WHERE length(assignment) = {size}""")


def _capture_pair(con: Backend, plan: OverlapPlan, catalog: str) -> OverlapEvidence:
    capture = OverlapCapture(
        generation_id="synthetic-v1",
        origin=plan.law.origin,
        law_sha256=plan.law_sha256,
        archive_sha256=plan.law.archive_sha256,
        cutoff=_CUTOFF,
        feeds=tuple(
            OverlapFeed(
                role=role,
                source_id=f"synthetic-{role}",
                version="v1",
                recipe_sha256=_digest(f"{role}-from-synthetic-joint-units-v1"),
                covered_from=covered_from,
                complete_through=complete_through,
            )
            for role, covered_from, complete_through in _FEED_WINDOWS
        ),
    )
    roster, decisions, deliveries, outcomes = (
        con.table(role, database=(catalog, "analytics")) for role, _, _ in _FEED_WINDOWS
    )
    bound = bind_overlap_warehouse(
        plan,
        capture=capture,
        roster=roster,
        decisions=decisions,
        deliveries=deliveries,
        outcomes=outcomes,
    )
    return capture_overlap_warehouse(
        plan,
        capture=bound,
        roster=roster,
        decisions=decisions,
        deliveries=deliveries,
        outcomes=outcomes,
    )


def _pair_plan(
    focal: FocalStudy, a: OverlapFactor, b: OverlapFactor, archive: str, metric: OverlapMetric
) -> OverlapPlan:
    assert focal.entry.archive_sha256 is not None
    return OverlapPlan(
        study_id=b.experiment,
        unit_namespace=_UNIT,
        population_id=focal.population_id,
        eligibility_rule_sha256=focal.eligibility_rule_sha256,
        enrollment_rule_sha256=focal.enrollment_rule_sha256,
        registered_at=_REGISTERED,
        entry_open=_ENTRY,
        start=_START,
        end=_END,
        target=focal.target,
        a=a,
        b=b,
        law=OverlapLaw(
            scheme="independent_unit_bernoulli",
            origin="external",
            archive_sha256=(focal.entry.archive_sha256, _digest(archive)),
            gate_basis="preassigned_roster",
            admission="both_guaranteed",
            rule_source_id=_SOURCE,
            rule_version="v1",
            serving_barrier_id="both-decisions-before-showing-search",
        ),
        metrics=(metric,),
        claims=(
            OverlapClaim(metric=metric.name, contrast="interaction", alternative="difference"),
        ),
        alpha=0.05,
    )


@dataclass(frozen=True, slots=True)
class RegisteredExample:
    """The definitions reader and registered pair receipts from one archive."""

    source: InteractionDuckDBSource
    plan: InteractionScanPlan
    observed_inventory: ObservedInventory | None
    evidence_by_study: dict[str, OverlapEvidence]

    def prepare(
        self, *, show_second_metric: bool = False, replay_pairs: bool = False
    ) -> DashboardSnapshot:
        """Prepare the report with original or restored pair evidence."""
        pairs = self.evidence_by_study
        if replay_pairs:
            pairs = {
                study: OverlapEvidence.from_json(
                    pair.to_json(), expected_sha256=pair.evidence_sha256
                )
                for study, pair in pairs.items()
            }
        capture = capture_interaction_scan(
            self.plan, observed_inventory=self.observed_inventory, evidence_by_study=pairs
        )
        attachment = bind_interaction_scan(capture, source=self.source)
        return prepare_dashboard(
            self.source.experiment,
            self.source.reader,
            config=DashboardConfig(
                title="Search layout",
                source_label="Synthetic account history",
                expected_allocation=_ALLOCATION,
                exploratory_metrics=(_SHARE,) if show_second_metric else (),
            ),
            interactions=attachment,
        )


@contextmanager
def open_registered_example(
    directory: Path, *, triggered: bool = False, combinations: bool = False
) -> Iterator[RegisteredExample]:
    """Open the explicitly registered pair and combination demonstration read-only."""
    definitions = directory / "search.yaml"
    _definitions(definitions, triggered=triggered)
    metrics = tuple(
        OverlapMetric(
            name=metric.name,
            unit="proportion",
            definition_sha256=interaction_metric_sha256(metric),
            kind="binary_mean",
            role="primary" if metric.name == _SAVE else "secondary",
            better="higher",
        )
        for metric in load_definitions(definitions).metrics
    )
    primary = next(metric for metric in metrics if metric.name == _SAVE)
    focal_regime = _regime(_FOCAL, "Search layout", 1)
    candidates = tuple(_regime(name, label, weight) for name, label, weight, _ in _CANDIDATES)
    regimes = (focal_regime, *candidates)
    if combinations:
        regimes += (
            _regime("smart_suggestions", "Smart suggestions", 1),
            _regime("account_prompts", "Account prompts", 1),
        )
    focal = FocalStudy(
        entry=focal_regime[0],
        population_id="accounts-eligible-for-both-changes",
        eligibility_rule_sha256=_digest("eligible accounts in each candidate's search cohort"),
        enrollment_rule_sha256=_digest("record both gates before either decision"),
        target="jointly_eligible",
    )
    inventory = InteractionInventory(
        version="schedule-v1",
        frozen_at=_REGISTERED,
        **_roster_fields(tuple(entry for entry, _, _ in regimes)),
    )
    plan = freeze_interaction_scan(
        inventory=inventory,
        focal=focal,
        metrics=metrics,
        entry_open=_ENTRY,
        start=_START,
        end=_END,
        cutoff=_CUTOFF,
        alpha=0.05,
    )
    registration = None
    if combinations:
        joint_entries = (regimes[1][0], regimes[2][0], regimes[4][0], regimes[5][0])
        registration = CombinationRegistration(
            registered_at=_REGISTERED,
            scope=plan.scope,
            metrics=plan.metrics,
            combinations=tuple(
                InteractionCombination(
                    candidates=tuple(entry.identity for entry in joint_entries[:width]),
                    joint_assignment="independent_unit_bernoulli",
                )
                for width in (2, 3, 4)
            ),
        )
        plan = plan.model_copy(update={"combination_registration": registration})
    pair_plans = tuple(
        _pair_plan(focal, focal_regime[1], factor, archive, primary)
        for _, factor, archive in regimes[1:]
    )

    database = directory / "search.duckdb"
    _write_warehouse(database, regimes, primary, plan)
    con = ibis.duckdb.connect(database, read_only=True)
    try:
        [(catalog,)] = con.con.execute("SELECT current_database()").fetchall()
        observed_entries = tuple(
            InventoryEntry.model_validate_json(raw)
            for (raw,) in con.con.execute(
                "SELECT entry_json FROM analytics.assignment_archive"
            ).fetchall()
        )
        observed = ObservedInventory(
            version="observed-v1",
            cutoff=_CUTOFF,
            combination_registration_sha256=registration.registration_id if registration else None,
            **_roster_fields(observed_entries),
        )
        receipts = {pair.study_id: _capture_pair(con, pair, catalog) for pair in pair_plans}
        experiment, reader = from_definitions(
            definitions,
            con,
            source_snapshot_evidence=SourceSnapshotEvidence(
                observation_cutoff_ts=_CUTOFF, complete_through_by_feed={"event_log": _END}
            ),
        )
        try:
            event_log = interaction_duckdb_fact(
                con.table("event_log", database=(catalog, "analytics"))
            )
            pair_feeds = tuple(
                StudyFeedFact(
                    study_id=study,
                    role=role,
                    fact=SourceFact(
                        coordinate=(catalog, "analytics", role),
                        content_sha256=receipt.capture.feed(role).version.removeprefix(
                            "duckdb-rows-v1:"
                        ),
                    ),
                )
                for study, receipt in receipts.items()
                for role, _, _ in _FEED_WINDOWS
            )
            with database.open("rb") as stream:
                dataset_sha256 = file_digest(stream, "sha256").hexdigest()
            manifest = SourceGenerationManifest(
                source_id=_SOURCE,
                generation_id=_GENERATION,
                dataset_sha256=dataset_sha256,
                cutoff=_CUTOFF,
                scan_plan_id=plan.plan_id,
                definition_sha256=experiment.hash(),
                focal_assignments=event_log,
                focal_outcomes=tuple((metric.name, event_log) for metric in metrics),
                pair_feeds=pair_feeds,
                observed_inventory_sha256=observed.roster_sha256,
                combination_feeds=tuple(
                    CombinationFeed(
                        candidates=item.candidates,
                        roster=interaction_duckdb_fact(
                            con.table(f"combination_{size}_roster", database=(catalog, "analytics"))
                        ),
                        outcomes=interaction_duckdb_fact(
                            con.table(
                                f"combination_{size}_outcomes", database=(catalog, "analytics")
                            )
                        ),
                    )
                    for item in plan.combinations
                    for size in (len(item.candidates) + 1,)
                ),
            )
            source = InteractionDuckDBSource(experiment, reader, manifest)
            yield RegisteredExample(source, plan, observed, receipts)
        finally:
            reader.close()
    finally:
        con.disconnect()


EXPERIMENTS = (_FOCAL, "product_cards", "quick_filters", "search_tips")
_VALUE = "search_value"
_HISTORY_SOURCE = "synthetic-original-search-records"
_HISTORY_ROLES = ("eligibility", "decisions", "deliveries", "archives")
_SDK_REVISION = "search-v1"
_HISTORY_SCHEMA = {
    "eligibility": {
        "account_id": "string",
        "experiment_id": "string",
        "revision": "string",
        "eligible": "boolean",
        "eligibility_at": "timestamp('UTC')",
        "entry_at": "timestamp('UTC')",
    },
    "decisions": {
        "event_id": "string",
        "account_id": "string",
        "target": "string",
        "experiment_id": "string",
        "revision": "string",
        "archive_sha256": "string",
        "status": "string",
        "selected_experiment": "string",
        "arm": "string",
        "assigned_weight": "int64",
        "decided_at": "timestamp('UTC')",
    },
    "deliveries": {
        "event_id": "string",
        "account_id": "string",
        "target": "string",
        "experiment_id": "string",
        "revision": "string",
        "delivered_arm": "string",
        "delivered_at": "timestamp('UTC')",
    },
    "archives": {
        "target": "string",
        "experiment_id": "string",
        "revision": "string",
        "active_from": "timestamp('UTC')",
        "active_until": "timestamp('UTC')",
        "origin": "string",
        "archive_sha256": "string",
        "archive_payload": "binary",
    },
    "assignments": {
        "unit_id": "string",
        "experiment_id": "string",
        "group_id": "string",
        "ts": "timestamp('UTC')",
    },
    "event_log": {
        "account_id": "string",
        "event_at": "timestamp('UTC')",
        "event": "string",
        "amount": "float64",
    },
}


def _automatic_definitions(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "dialect": "duckdb",
                "fact_sources": [
                    {
                        "name": "event_log",
                        "sql": "SELECT * FROM analytics.event_log",
                        "timestamp_column": "event_at",
                        "entities": [_UNIT],
                        "facts": [
                            {"name": "saved"},
                            {"name": _VALUE, "column": "amount"},
                        ],
                    }
                ],
                "exposures": [
                    {
                        "name": "assigned",
                        "sql": "SELECT * FROM analytics.assignments",
                    }
                ],
                "metrics": [
                    {
                        "name": _SAVE,
                        "type": "conversion",
                        "entity": _UNIT,
                        "fact": "saved",
                        "window_days": 2,
                        "preferred_direction": "increase",
                    },
                    {
                        "name": _VALUE,
                        "type": "mean",
                        "entity": _UNIT,
                        "fact": _VALUE,
                        "aggregation": "sum",
                        "window_days": 2,
                        "preferred_direction": "increase",
                    },
                ],
                "experiments": [
                    {
                        "name": name,
                        "exposure": "assigned",
                        "unit": _UNIT,
                        "start": _START.isoformat(),
                        "end": _START.isoformat(),
                        "observation_end": (_END - timedelta(days=1)).isoformat(),
                        "control_group": "off",
                        "allocation": _ALLOCATION,
                        "allocation_scheme": "independent",
                        "plan": {"primary": _SAVE, "secondaries": [_VALUE]},
                    }
                    for name in EXPERIMENTS
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _original_records(
    *, missing_archive: str | None, n_accounts: int = 16_384
) -> dict[str, list[dict[str, object]]]:
    config = {
        "protocol": 1,
        "revision": _SDK_REVISION,
        "experiments": [
            {
                "key": name,
                "enrollment_bps": 10_000,
                "arms": [
                    {"key": "off", "weight_bps": 5_000},
                    {"key": "on", "weight_bps": 5_000},
                ],
            }
            for name in EXPERIMENTS
        ],
        "layers": [],
        "holdouts": [],
    }
    original = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    archive_sha256 = sha256(original).hexdigest()
    allocator = compile_allocation(config)
    rows: dict[str, list[dict[str, object]]] = {name: [] for name in _HISTORY_SCHEMA}
    rows["archives"] = [
        {
            "target": name,
            "experiment_id": name,
            "revision": _SDK_REVISION,
            "active_from": _ENTRY,
            "active_until": _END,
            "origin": "sdk_v1",
            "archive_sha256": archive_sha256,
            "archive_payload": original,
        }
        for name in EXPERIMENTS
        if name != missing_archive
    ]
    random = Random(20260104)
    entry = _ENTRY + timedelta(hours=6)
    exposed = _START + timedelta(hours=9)
    observed = _START + timedelta(days=1, hours=10)
    for index in range(n_accounts):
        unit = f"account:{index}"
        arms = {}
        for position, name in enumerate(EXPERIMENTS):
            decision = allocator.decide(name, unit)
            assert decision["status"] == "assigned"
            arm = decision["arm"]
            arms[name] = arm == "on"
            rows["eligibility"].append(
                {
                    "account_id": unit,
                    "experiment_id": name,
                    "revision": _SDK_REVISION,
                    "eligible": True,
                    "eligibility_at": entry + timedelta(seconds=position + 1),
                    "entry_at": entry,
                }
            )
            rows["decisions"].append(
                {
                    "event_id": f"decision:{unit}:{name}",
                    "account_id": unit,
                    "target": decision["target"],
                    "experiment_id": name,
                    "revision": decision["revision"],
                    "archive_sha256": archive_sha256,
                    "status": decision["status"],
                    "selected_experiment": decision["experiment"],
                    "arm": arm,
                    "assigned_weight": decision["arm_bps"],
                    "decided_at": entry + timedelta(seconds=20 + position),
                }
            )
            rows["assignments"].append(
                {
                    "unit_id": unit,
                    "experiment_id": name,
                    "group_id": arm,
                    "ts": exposed,
                }
            )
            rows["deliveries"].append(
                {
                    "event_id": f"delivery:{unit}:{name}",
                    "account_id": unit,
                    "target": decision["target"],
                    "experiment_id": name,
                    "revision": decision["revision"],
                    "delivered_arm": arm,
                    "delivered_at": exposed + timedelta(minutes=1),
                }
            )
        a, b, c, d = (arms[name] for name in EXPERIMENTS)
        # Product cards reverse the search effect; the other changes are additive.
        probability = 0.32 + 0.08 * a + 0.02 * b + 0.01 * c + 0.01 * d - 0.20 * a * b
        value = 10 + 2 * a + 0.5 * b + 0.2 * c + 0.2 * d - 5 * a * b + random.gauss(0, 2)
        rows["event_log"].append(
            {"account_id": unit, "event_at": observed, "event": _VALUE, "amount": value}
        )
        if random.random() < probability:
            rows["event_log"].append(
                {"account_id": unit, "event_at": observed, "event": "saved", "amount": None}
            )
    return rows


def _write_original_warehouse(path: Path, *, missing_archive: str | None) -> None:
    rows = _original_records(missing_archive=missing_archive)
    writer = ibis.duckdb.connect(path)
    try:
        writer.raw_sql("CREATE SCHEMA analytics")
        for name, schema in _HISTORY_SCHEMA.items():
            writer.create_table(
                name, ibis.memtable(rows[name], schema=schema), database="analytics"
            )
        writer.raw_sql("CHECKPOINT")
    finally:
        writer.disconnect()


@dataclass(frozen=True, slots=True)
class Example:
    """One reader of original records; prepared snapshots outlive its connection."""

    experiment: Experiment
    reader: ExperimentReader
    history: InteractionHistory
    cutoff: datetime
    combinations: tuple[tuple[str, ...], ...]
    focal: str

    @property
    def config(self) -> DashboardConfig:
        """Use the same declared allocation for every focal view."""
        return DashboardConfig(
            title=self.focal.replace("_", " ").capitalize(),
            source_label="Synthetic original account records",
            expected_allocation=_ALLOCATION,
        )

    def prepare(self) -> DashboardSnapshot:
        """Reconstruct comparisons and retain the ordinary dashboard readout."""
        interactions = prepare_interactions(
            self.experiment,
            self.reader,
            history=self.history,
            cutoff=self.cutoff,
            combinations=self.combinations,
        )
        return prepare_dashboard(
            self.experiment, self.reader, config=self.config, interactions=interactions
        )


@contextmanager
def open_example(
    directory: Path,
    *,
    focal: str = _FOCAL,
    combinations: bool = True,
    missing_archive: bool = False,
) -> Iterator[Example]:
    """Seal original SDK decisions and ordinary events, then open them read-only.

    Use separate directories with and without ``missing_archive`` to restore a
    non-focal experiment's original archive at the same cutoff, without altering an open file.
    """
    directory.mkdir(parents=True, exist_ok=True)
    definitions = directory / "search.yaml"
    database = directory / "search.duckdb"
    _automatic_definitions(definitions)
    omitted = next(name for name in EXPERIMENTS if name != focal) if missing_archive else None
    _write_original_warehouse(database, missing_archive=omitted)
    con = ibis.duckdb.connect(database, read_only=True)
    try:
        [(catalog,)] = con.con.execute("SELECT current_database()").fetchall()
        history = InteractionHistory(
            source_id=_HISTORY_SOURCE,
            unit_namespace=_UNIT,
            eligibility=InteractionTable(
                (catalog, "analytics", "eligibility"), _ENTRY, roles={"unit_id": _UNIT}
            ),
            decisions=InteractionTable(
                (catalog, "analytics", "decisions"), _ENTRY, roles={"unit_id": _UNIT}
            ),
            deliveries=InteractionTable(
                (catalog, "analytics", "deliveries"), _ENTRY, roles={"unit_id": _UNIT}
            ),
            archives=InteractionTable((catalog, "analytics", "archives"), _ENTRY),
        )
        watermarks = {f"interaction:{history.source_id}:{role}": _CUTOFF for role in _HISTORY_ROLES}
        watermarks["event_log"] = _CUTOFF
        experiment, reader = from_definitions(
            definitions,
            con,
            experiment_name=focal,
            store="none",
            source_snapshot_evidence=SourceSnapshotEvidence(_CUTOFF, watermarks),
        )
        try:
            yield Example(
                experiment,
                reader,
                history,
                _CUTOFF,
                ((focal, *(name for name in EXPERIMENTS if name != focal)),)
                if combinations
                else (),
                focal,
            )
        finally:
            reader.close()
    finally:
        con.disconnect()


def main() -> None:
    """Export the prepared dashboard without keeping its data source open."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="output HTML path")
    parser.add_argument("--focal", choices=EXPERIMENTS, default=_FOCAL)
    parser.add_argument(
        "--combinations",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="include explicit joint comparisons (on by default for automatic discovery)",
    )
    parser.add_argument(
        "--missing-original-archive",
        action="store_true",
        help="omit the original product-cards archive from the sealed input",
    )
    parser.add_argument(
        "--demonstrate-recovery",
        action="store_true",
        help="also export a .missing-history.html sibling before restoring the original archive",
    )
    parser.add_argument(
        "--registered", action="store_true", help="use the separate registered-pair workflow"
    )
    parser.add_argument(
        "--show-second-metric",
        action="store_true",
        help="show the offered share rate in the registered-pair workflow",
    )
    parser.add_argument(
        "--replay-pairs",
        action="store_true",
        help="select the registered-pair workflow and restore its archived pair JSON",
    )
    args = parser.parse_args()
    registered = args.registered or args.replay_pairs
    if registered:
        if args.focal != _FOCAL or args.missing_original_archive or args.demonstrate_recovery:
            parser.error("focal selection and original-history recovery use the automatic workflow")
        with (
            TemporaryDirectory() as directory,
            open_registered_example(
                Path(directory), combinations=bool(args.combinations)
            ) as example,
        ):
            experiment = example.source.experiment
            snapshot = example.prepare(
                show_second_metric=args.show_second_metric, replay_pairs=args.replay_pairs
            )
    else:
        if args.show_second_metric:
            parser.error("the automatic workflow already includes conversion and mean metrics")
        if args.demonstrate_recovery and args.missing_original_archive:
            parser.error("choose either missing original history or the recovery demonstration")
        combinations = args.combinations is not False
        with TemporaryDirectory() as directory:
            if args.demonstrate_recovery:
                missing_output = args.output.with_name(
                    f"{args.output.stem}.missing-history{args.output.suffix}"
                )
                with open_example(
                    Path(directory) / "missing",
                    focal=args.focal,
                    combinations=combinations,
                    missing_archive=True,
                ) as missing:
                    missing_experiment = missing.experiment
                    missing_snapshot = missing.prepare()
                missing_output.write_text(
                    dashboard_html(missing_experiment, snapshot=missing_snapshot), encoding="utf-8"
                )
            with open_example(
                Path(directory) / "restored",
                focal=args.focal,
                combinations=combinations,
                missing_archive=args.missing_original_archive,
            ) as automatic:
                experiment = automatic.experiment
                snapshot = automatic.prepare()
    args.output.write_text(dashboard_html(experiment, snapshot=snapshot), encoding="utf-8")


if __name__ == "__main__":
    main()
