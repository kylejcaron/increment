# Prepare interaction reports from DuckDB

## Prepare reports from shared history

Use `prepare_interactions` with your existing definitions and raw metric facts.
Declare the four original history tables once with `InteractionHistory`; reuse
that mapping for each focal experiment. No pair plan, launch claim,
per-unit outcome table, or separately published manifest is required.

The automatic route requires native tables in one local, file-backed DuckDB
database opened read-only. It supports independent binary experiments,
UTC fixed windows, and compatible ordinary mean or conversion recipes.
Ratios, clusters, sequential decisions, CUPED, winsorization, and breakout
analyses are not supported by this route. It does not promise automatic
preparation on arbitrary Ibis backends.

For source verification, fact, dimension, exposure and assignment-ledger queries
must be `SELECT * FROM schema.table` over native tables. Declared dimensions
use the same joins and filters as ordinary experiment analysis. Keep canonical
exposure columns in the table; put supported outcome filters and windows in
the metric recipe.
See the [measured source support](capabilities-by-entry-point.md#capability-triggered-auxiliary-automatic-interaction-preparation-from_definitions).

Each comparison also verifies every included experiment's declared exposure and
assignment ledger inputs, without trimming history to the outcome dates.
A missing or unverifiable candidate source makes that comparison unavailable;
it does not erase the candidate or change the correction.
Native timestamps without a time zone are interpreted as UTC. The four history
tables below still require time-zone-aware timestamps.

### Map original records and coverage

`InteractionTable(table, covered_from, roles={})` takes a
`(catalog, schema, table)` tuple, a timezone-aware lower coverage bound, and
optional logical-role-to-column renames, for example
`roles={"unit_id": "account_key"}`. Unmapped roles use their own names.
Text identifiers retain exact case. Time columns must be timezone-aware;
weights are integers, flags are booleans, and archive payloads are bytes.

- **eligibility:** `unit_id`, `experiment_id`, `revision`, `eligible`,
  `eligibility_at`, `entry_at`; optional nullable `gate` and `gate_at`.
  Eligibility and any external gate decision must precede every relevant
  original assignment attempt, including earlier allocations in the configured
  assignment ledger. SDK gates are replayed from the archive.
- **decisions:** `event_id`, `unit_id`, `target`, `experiment_id`, `revision`,
  `archive_sha256`, `status`, nullable `selected_experiment`, `arm`, and
  `assigned_weight`, plus `decided_at`. Keep negative decisions, retries, and
  earlier revisions. The earliest known attempt still constrains eligibility
  when no treatment was delivered. A missing or declined decision is not an off
  assignment; a later contradiction does not overwrite the first assignment.
- **deliveries:** `event_id`, `unit_id`, `target`, `experiment_id`, `revision`,
  `delivered_arm`, `delivered_at`. Keep disagreements with assignment and earlier
  revisions: a revision label does not reset treatment history. Eligibility
  fixed after known on-treatment delivery cannot certify the comparison.
- **archives:** `target`, `experiment_id`, `revision`, `active_from`,
  `active_until`, `origin`, `archive_sha256`, `archive_payload`. Use original
  allocator bytes and their SHA-256, not a reconstructed configuration.
  `origin="sdk_v1"` reads an archived assignment-protocol-1 configuration.
  `origin="external"` reads the original publisher's declaration with
  `format=1`, `scheme="independent_unit_bernoulli"`, `target`, `experiment_id`,
  `revision`, `unit_namespace`, `off`, `on`, `off_weight`, `on_weight`,
  `arm_draw_id`, nullable `layer`, `gate_basis="preassigned_roster"`,
  `admission`, `rule_source_id`, `rule_version`, `independence_ref`, and
  optional `admission_open`. `admission` is `both_guaranteed`,
  `joint_gate_required`, or `joint_gate_impossible`, as originally recorded.

Pass `SourceSnapshotEvidence(cutoff, watermarks)` to `from_definitions`.
For each history role, the exact watermark key is
`interaction:{history.source_id}:{role}`. Raw outcome feeds use their
`fact_sources` names. A watermark certifies completeness through event time;
neither the latest observed event nor the file's creation time proves it.
Omitted or null watermarks remain unknown. These declarations cannot prove
that the producer recorded every experiment or followed its assignment rules.

### Complete synthetic example

Install `increment[dashboard,demo]`. This example creates original SDK
decisions and logs before deriving outcomes. In production, use your existing
native tables and the producer's actual coverage declarations instead.
The requested sets are chosen before generating outcomes; each ordered set
starts with its dashboard experiment.

```python
import json
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import ibis

from increment import from_definitions
from increment.artifacts import SourceSnapshotEvidence
from increment.assignment import compile_allocation
from increment.dashboard import DashboardConfig, dashboard_html, prepare_dashboard
from increment.overlap import InteractionHistory, InteractionTable, prepare_interactions

names = ("A", "B", "C", "D")
sets = {focal: ((focal, *(name for name in names if name != focal)),) for focal in names}
covered = datetime(2026, 1, 1, tzinfo=UTC)
entry = datetime(2026, 1, 8, tzinfo=UTC)
start = datetime(2026, 1, 15, tzinfo=UTC)
cutoff = datetime(2026, 1, 23, tzinfo=UTC)
original = json.dumps(
    {
        "protocol": 1,
        "revision": "r1",
        "experiments": [
            {
                "key": name,
                "enrollment_bps": 10000,
                "arms": [
                    {"key": "off", "weight_bps": 5000},
                    {"key": "on", "weight_bps": 5000},
                ],
            }
            for name in names
        ],
        "layers": [],
        "holdouts": [],
    }
).encode()
evaluator = compile_allocation(json.loads(original))
archive_hash = sha256(original).hexdigest()
ts = "timestamp('UTC')"
schemas = {
    "eligibility": {
        "unit_id": "string",
        "experiment_id": "string",
        "revision": "string",
        "eligible": "boolean",
        "eligibility_at": ts,
        "entry_at": ts,
    },
    "decisions": {
        "event_id": "string",
        "unit_id": "string",
        "target": "string",
        "experiment_id": "string",
        "revision": "string",
        "archive_sha256": "string",
        "status": "string",
        "selected_experiment": "string",
        "arm": "string",
        "assigned_weight": "int64",
        "decided_at": ts,
    },
    "deliveries": {
        "event_id": "string",
        "unit_id": "string",
        "target": "string",
        "experiment_id": "string",
        "revision": "string",
        "delivered_arm": "string",
        "delivered_at": ts,
    },
    "archives": {
        "target": "string",
        "experiment_id": "string",
        "revision": "string",
        "active_from": ts,
        "active_until": ts,
        "origin": "string",
        "archive_sha256": "string",
        "archive_payload": "binary",
    },
    "assignments": {
        "unit_id": "string",
        "experiment_id": "string",
        "group_id": "string",
        "ts": ts,
    },
    "events": {"account": "string", "ts": ts, "event": "string", "amount": "float64"},
}
rows = {name: [] for name in schemas}
for name in names:
    rows["archives"].append(
        {
            "target": name,
            "experiment_id": name,
            "revision": "r1",
            "active_from": covered,
            "active_until": datetime(2026, 2, 1, tzinfo=UTC),
            "origin": "sdk_v1",
            "archive_sha256": archive_hash,
            "archive_payload": original,
        }
    )
for i in range(512):
    unit = f"account:{i}"
    arms = {}
    for position, name in enumerate(names):
        rows["eligibility"].append(
            {
                "unit_id": unit,
                "experiment_id": name,
                "revision": "r1",
                "eligible": True,
                "entry_at": entry,
                "eligibility_at": entry + timedelta(seconds=position + 1),
            }
        )
        decision = evaluator.decide(name, unit)
        arms[name] = decision["arm"]
        rows["decisions"].append(
            {
                "event_id": f"{unit}:{name}",
                "unit_id": unit,
                "target": name,
                "experiment_id": name,
                "revision": decision["revision"],
                "archive_sha256": archive_hash,
                "status": decision["status"],
                "selected_experiment": decision["experiment"],
                "arm": decision["arm"],
                "assigned_weight": decision["arm_bps"],
                "decided_at": entry + timedelta(seconds=20 + position),
            }
        )
        rows["assignments"].append(
            {
                "unit_id": unit,
                "experiment_id": name,
                "group_id": decision["arm"],
                "ts": start + timedelta(hours=9),
            }
        )
        rows["deliveries"].append(
            {
                "event_id": f"delivery:{unit}:{name}",
                "unit_id": unit,
                "target": name,
                "experiment_id": name,
                "revision": "r1",
                "delivered_arm": decision["arm"],
                "delivered_at": start + timedelta(hours=9, minutes=1),
            }
        )
    a, b = arms["A"] == "on", arms["B"] == "on"
    rows["events"].append(
        {
            "account": unit,
            "ts": start + timedelta(hours=10),
            "event": "spend",
            "amount": float(10 + i % 5 + 4 * a + 3 * b - 5 * a * b),
        }
    )
    if i % 3 == 0:
        rows["events"].append(
            {
                "account": unit,
                "ts": start + timedelta(hours=11),
                "event": "purchase",
                "amount": None,
            }
        )

definitions = {
    "dialect": "duckdb",
    "fact_sources": [
        {
            "name": "events",
            "sql": "SELECT * FROM main.events",
            "timestamp_column": "ts",
            "entities": ["account"],
            "facts": [
                {"name": "spend", "column": "amount", "missing": "skip"},
                {"name": "purchase"},
            ],
        }
    ],
    "exposures": [{"name": "assignment", "sql": "SELECT * FROM main.assignments"}],
    "metrics": [
        {
            "name": "spend",
            "type": "mean",
            "entity": "account",
            "fact": "spend",
            "aggregation": "sum",
            "window_days": 2,
            "preferred_direction": "increase",
        },
        {
            "name": "purchase",
            "type": "conversion",
            "entity": "account",
            "fact": "purchase",
            "window_days": 2,
            "preferred_direction": "increase",
        },
    ],
    "experiments": [
        {
            "name": name,
            "exposure": "assignment",
            "unit": "account",
            "start": "2026-01-15",
            "end": "2026-01-21",
            "control_group": "off",
            "allocation": {"off": 0.5, "on": 0.5},
            "plan": {
                "alpha": 0.025 if name == "B" else 0.05,
                "primary": "spend",
                "secondaries": ["purchase"],
            },
        }
        for name in names
    ],
}
snapshots, experiments = {}, {}
with TemporaryDirectory() as directory:
    database = Path(directory, "shared_history.duckdb")
    definitions_path = Path(directory, "experiments.yaml")
    definitions_path.write_text(json.dumps(definitions))
    writer = ibis.duckdb.connect(database)
    for name, schema in schemas.items():
        writer.create_table(name, ibis.memtable(rows[name], schema=schema))
    writer.raw_sql("CHECKPOINT")
    writer.disconnect()

    history = InteractionHistory(
        "shared-assignments",
        "account",
        **{
            role: InteractionTable((database.stem, "main", role), covered)
            for role in ("eligibility", "decisions", "deliveries", "archives")
        },
    )
    watermarks = {
        f"interaction:{history.source_id}:{role}": cutoff
        for role in ("eligibility", "decisions", "deliveries", "archives")
    }
    watermarks["events"] = cutoff
    source_snapshot = SourceSnapshotEvidence(cutoff, watermarks)
    connection = ibis.duckdb.connect(database, read_only=True)
    try:
        for focal in names:
            experiment, reader = from_definitions(
                definitions_path,
                connection,
                experiment_name=focal,
                store="none",
                source_snapshot_evidence=source_snapshot,
            )
            with reader:
                attachment = prepare_interactions(
                    experiment,
                    reader,
                    history=history,
                    cutoff=cutoff,
                    combinations=sets[focal],
                )
                snapshots[focal] = prepare_dashboard(
                    experiment,
                    reader,
                    interactions=attachment,
                    config=DashboardConfig(expected_allocation={"off": 1, "on": 1}),
                )
            experiments[focal] = experiment
    finally:
        connection.disconnect()

Path("A-interactions.html").write_text(dashboard_html(experiments["A"], snapshot=snapshots["A"]))
```

Open `A-interactions.html`, then **Explore → Interactions**. The four snapshots
share one history mapping and pair correction; each also has its explicitly
requested four-factor view. The joint cells come from the original shared
assignments, not extrapolation from pair effects. Exporting uses captured
results after the database is closed. Synthetic differences do not support a
real launch decision.

## Capture a registered pair from original tables

Use `increment.query.overlap.capture_overlap_warehouse` when the roster, first
decisions, deliveries, and finalized outcomes for a registered pair are already
in DuckDB. Unlike automatic preparation, this manual route takes your original
pair plan and outcome table. The result contains counts and per-cell outcome
summaries, not unit keys or event records.

## Bind the source tables

Use four native tables in the same local, file-backed DuckDB catalog, on one Ibis connection. Pass catalog- and schema-qualified relations, for example `connection.table("roster", database=("experiments", "main"))`. Use persisted columns with exact, case-sensitive string comparisons and timezone-aware timestamps. Views, prepared SQL, Ibis expressions over tables, in-memory databases, generated columns, defaults on the input columns, custom collations, remote sources, and other database engines are not qualified for this operation.

Pass your `OverlapPlan`, a producer-supplied `OverlapCapture`, and the four tables to `increment.query.overlap.bind_overlap_warehouse`. That function keeps the plan and coverage declarations, but writes the source IDs, versions, and generation ID from the actual tables:

- Each source ID identifies the resolved local database path and the catalog, schema, and table names recorded by DuckDB. Changing only the ASCII case of a table reference does not change its identity. The receipt contains a hash, not the path.
- Each version hashes the declared columns of that study's rows. A change to a row, or to the number of copies of a row, changes the version. Reordering rows does not. Outcome values are encoded as doubles and timestamps as UTC instants.
- The generation identifies the four source ID and version pairs together.

Use the returned receipt as `capture` and pass the same four qualified tables to `capture_overlap_warehouse`. The warehouse checks that the receipt still matches while counting invalid records and computing the assignment cells in one SQL statement. If any feed has changed, capture refuses with `overlap.capture.invalid` (`role="snapshot"`, `reason="unbound_generation"`). Rebind only if the new contents still match your declared coverage and cutoff. A matching receipt cannot establish that the producer included every eligible unit, that events were logged when they happened, or that the archived randomization law was followed.

Delivery summaries count only events in the fixed outcome window: at or after its start and strictly before its end. Capture still rejects events before the start or after the declared cutoff.

A delivery on a registered target must agree with the recorded first decision,
even if the event names a different experiment. Capture keeps contradictory
events in the delivery diagnostics without changing the assigned groups.

## Work done by the warehouse

Binding and capture both scan the study inputs. DuckDB hashes each projected
row, sorts hashes within 4,096 possible buckets, and hashes those bucket
summaries in order. Only the four final feed digests leave the database.
Capture also checks key uniqueness and joins the roster with each first
decision. It counts delivery events per unit before joining assignments.

For complete additive outcomes, DuckDB groups exact integer first and second
powers by the value's binary exponent. Binary outcomes use exact event counts.
No source rows, unit identifiers or lists of outcomes leave the database.

Transfer is bounded by one summary row, ten delivery groups, four count rows
per metric, and at most 8,184 exponent-bin rows per continuous metric:
`1 + 10 + 4*M + 8184*M_continuous`. This replaces the earlier four-cell-row
transfer bound. Actual bin counts depend on occupied exponents, not enrollment
at fixed outcome support; wider value ranges can require more bins. The saved
evidence still has only four cells per metric. On a data validation failure,
only the proof summary leaves DuckDB, with no delivery, count or bin rows.

For a registered comparison of `k` experiments, the joint moment reduction
transfers at most `1 + 2**k * M + 2046 * 2**k * M_continuous` aggregate rows.
The retained cell count is `2**k` per metric; the same exact integer bins and
validation guards apply.

New captures write format 2, retaining an exact first residual sum and
once-rounded centered variation. This preserves small signed means without
rounding each cell mean before a contrast. Variation outside the supported
floating-point range still refuses with `overlap.numeric.range`.

A saved format-1 receipt retains its original precision and digest. Reading
it does not recalculate its numbers. For corrected results, recapture from
the original tables with the same plan and cutoff; do not relabel old evidence
as format 2.
