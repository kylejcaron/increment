"""Shared raw records determine cohorts and ordinary metric values, not launch claims."""

from __future__ import annotations

import copy
import json
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from hashlib import file_digest, sha256

import ibis
import pytest

from increment import ExperimentReader, from_definitions, load_definitions
from increment.assignment import compile_allocation
from increment.digest import canonical_json_bytes
from increment.errors import CodedError
from increment.kernel.experiment import Experiment
from increment.overlap import prepare_interactions
from increment.query.builders import unit_day_spine_stats, unit_totals
from increment.query.native_source import DefinitionsMomentSource
from increment.query.session import SourceScope, SourceSnapshotEvidence, WarehouseSession
from increment.semantics.interaction_history import InteractionHistory, InteractionTable
from increment.semantics.interaction_scan import (
    CapturedAssignmentPair,
    ExperimentIdentity,
    UnavailablePair,
)
from increment.semantics.models import Definitions
from increment.semantics.models import Experiment as SavedExperiment
from tests._unit_boundary import backend_fixture
from tests.analysis_factory import held_source
from tests.warehouse_io import expected_bin_rows, fetched_bin_rows, observe_fetched_rows


@dataclass(frozen=True)
class _HistoryInput:
    experiment: Experiment
    reader: ExperimentReader
    history: InteractionHistory
    cutoff: datetime
    combinations: tuple[tuple[str, ...], ...]
    definitions: Definitions
    snapshot_evidence: SourceSnapshotEvidence
    semantic_experiment: SavedExperiment


def _prepare_history(source, request):
    attachment = prepare_interactions(
        request.experiment,
        request.reader,
        history=request.history,
        cutoff=request.cutoff,
        combinations=request.combinations,
    )
    capture = source.interaction_history(attachment.request)
    return capture, attachment


def capture_history(source, request):
    capture, _ = _prepare_history(source, request)
    return capture


def _capture_facts(source, request):
    _, attachment = _prepare_history(source, request)
    return attachment.facts


pytestmark = pytest.mark.integration

_COVERED = datetime(2025, 10, 1, tzinfo=UTC)
_START = datetime(2026, 1, 15, tzinfo=UTC)
_END = datetime(2026, 1, 22, tzinfo=UTC)
_CUTOFF = datetime(2026, 1, 23, tzinfo=UTC)
_SCHEMA = {
    "eligibility": {
        "unit_id": "string",
        "experiment_id": "string",
        "revision": "string",
        "eligible": "boolean",
        "eligibility_at": "timestamp('UTC')",
        "entry_at": "timestamp('UTC')",
        "gate": "boolean",
        "gate_at": "timestamp('UTC')",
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
        "decided_at": "timestamp('UTC')",
    },
    "deliveries": {
        "event_id": "string",
        "unit_id": "string",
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
    "events": {
        "account": "string",
        "ts": "timestamp('UTC')",
        "event": "string",
        "amount": "float64",
        "channel": "string",
    },
}


def _archive(name, opening, *, admission="both_guaranteed"):
    payload = canonical_json_bytes(
        {
            "format": 1,
            "scheme": "independent_unit_bernoulli",
            "target": f"target-{name}",
            "experiment_id": name,
            "revision": "r1",
            "unit_namespace": "account",
            "off": "off",
            "on": "on",
            "off_weight": 1,
            "on_weight": 1,
            "arm_draw_id": f"draw-{name}",
            "layer": None,
            "gate_basis": "preassigned_roster",
            "admission": admission,
            "rule_source_id": "publisher-policy",
            "rule_version": "1",
            "independence_ref": "independent-original-draws",
        }
    )
    return {
        "target": f"target-{name}",
        "experiment_id": name,
        "revision": "r1",
        "active_from": datetime(2026, 1, opening, tzinfo=UTC),
        "active_until": datetime(2026, 2, 1, tzinfo=UTC),
        "origin": "external",
        "archive_sha256": sha256(payload).hexdigest(),
        "archive_payload": payload,
    }


def _history_archives(*, staggered, sdk):
    archives = [
        _archive(name, 1 + 2 * index if staggered else 1) for index, name in enumerate("ABCD")
    ]
    if not sdk:
        return archives, None
    raw = canonical_json_bytes(
        {
            "protocol": 1,
            "revision": "sdk-r1",
            "experiments": [
                {
                    "key": name,
                    "enrollment_bps": 8000 if name == "B" else 10000,
                    "arms": [
                        {"key": "off", "weight_bps": 3500},
                        {"key": "on", "weight_bps": 6500},
                    ],
                }
                for name in "ABCD"
            ],
            "layers": [],
            "holdouts": [{"key": "safety", "held_out_bps": 1000, "targets": ["A", "B"]}],
        }
    )
    return [
        {
            **row,
            "target": row["experiment_id"],
            "revision": "sdk-r1",
            "origin": "sdk_v1",
            "archive_payload": raw,
            "archive_sha256": sha256(raw).hexdigest(),
        }
        for row in archives
    ], compile_allocation(json.loads(raw))


def _original_unit_history(rows, unit, index, entry, available, evaluator, *, sdk):
    arms = {}
    for position, name in enumerate("ABCD"):
        archive = rows["archives"][position]
        eligible = position < available
        decision = evaluator.decide(name, unit) if evaluator is not None and eligible else None
        assigned = eligible and (decision is None or decision["status"] == "assigned")
        arm = (
            decision["arm"]
            if decision is not None
            else ("on" if (index >> position) & 1 else "off")
        )
        rows["eligibility"].append(
            {
                "unit_id": unit,
                "experiment_id": name,
                "revision": archive["revision"],
                "eligible": eligible,
                "entry_at": entry,
                "eligibility_at": entry + timedelta(seconds=position + 1),
                "gate": assigned if not sdk else None,
                "gate_at": entry + timedelta(seconds=10 + position) if not sdk else None,
            }
        )
        if not eligible:
            continue
        rows["decisions"].append(
            {
                "event_id": f"{unit}:{name}",
                "unit_id": unit,
                "target": archive["target"],
                "experiment_id": name,
                "revision": archive["revision"],
                "archive_sha256": archive["archive_sha256"],
                "status": decision["status"] if decision is not None else "assigned",
                "selected_experiment": decision["experiment"] if decision is not None else name,
                "arm": arm if assigned else None,
                "assigned_weight": decision["arm_bps"] if decision is not None else 1,
                "decided_at": entry + timedelta(seconds=20 + position),
            }
        )
        if assigned:
            arms[name] = arm
            rows["assignments"].append(
                {
                    "unit_id": unit,
                    "experiment_id": name,
                    "group_id": arm,
                    "ts": _START + timedelta(hours=9),
                }
            )
            rows["deliveries"].append(
                {
                    "event_id": f"delivery:{unit}:{name}",
                    "unit_id": unit,
                    "target": archive["target"],
                    "experiment_id": name,
                    "revision": archive["revision"],
                    "delivered_arm": arm,
                    "delivered_at": _START + timedelta(hours=9, minutes=1),
                }
            )
    return arms


def _metric_events(rows, unit, serial, arms):
    a, b = arms.get("A") == "on", arms.get("B") == "on"
    value = float(10 + 4 * a + 3 * b - 5 * a * b)
    for day_offset, amount in ((0, 2.0), (1, value - 2.0)):
        rows["events"].append(
            {
                "account": unit,
                "ts": _START + timedelta(days=day_offset, hours=10),
                "event": "spend",
                "amount": amount,
                "channel": "keep",
            }
        )
    rows["events"].append(
        {
            "account": unit,
            "ts": _START + timedelta(hours=10),
            "event": "spend",
            "amount": 999.0,
            "channel": "omit",
        }
    )
    if serial % 3 == 0:
        rows["events"].append(
            {
                "account": unit,
                "ts": _START + timedelta(hours=11),
                "event": "purchase",
                "amount": None,
                "channel": "keep",
            }
        )


def _records(*, staggered=False, sdk=False):
    rows = {name: [] for name in _SCHEMA}
    rows["archives"], evaluator = _history_archives(staggered=staggered, sdk=sdk)
    groups = ((40, 4, 2), (40, 6, 3), (80, 8, 4)) if staggered else ((32, 8, 4),)
    serial = 0
    for n, day, available in groups:
        for index in range(n):
            unit = (
                "β:猫"
                if serial == 0
                else "rejection:363575"
                if serial == 1
                else f"account:{serial}"
            )
            entry = datetime(2026, 1, day, tzinfo=UTC)
            arms = _original_unit_history(rows, unit, index, entry, available, evaluator, sdk=sdk)
            _metric_events(rows, unit, serial, arms)
            serial += 1
    return rows


def _definitions(*, missing="skip"):
    return {
        "dialect": "duckdb",
        "fact_sources": [
            {
                "name": "spend_feed",
                "sql": "SELECT * FROM main.events",
                "timestamp_column": "ts",
                "entities": ["account"],
                "facts": [{"name": "spend", "column": "amount", "missing": missing}],
                "properties": [
                    {"name": "channel", "column": "channel", "dtype": "string", "as_of": "static"}
                ],
            },
            {
                "name": "purchase_feed",
                "sql": "SELECT * FROM main.events",
                "timestamp_column": "ts",
                "entities": ["account"],
                "facts": [{"name": "purchase"}],
            },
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
                "filters": [{"property": "channel", "op": "equals", "values": ["keep"]}],
            },
            {
                "name": "purchase",
                "type": "conversion",
                "entity": "account",
                "fact": "purchase",
                "window_days": 2,
            },
        ],
        "experiments": [
            {
                "name": name,
                "exposure": "assignment",
                "unit": "account",
                "start": _START.isoformat(),
                "end": (_END - timedelta(days=1)).isoformat(),
                "control_group": "off",
                "allocation": {"off": 0.5, "on": 0.5},
                "plan": {
                    "alpha": 0.025 if name == "B" else 0.05,
                    "primary": "spend",
                    "secondaries": ["purchase"],
                },
            }
            for name in "ABCD"
        ],
    }


def _add_account_dimension(rows, definitions):
    units = sorted({row["unit_id"] for row in rows["eligibility"]})
    rows["profiles"] = [
        {"account": unit, "tier": "keep" if index % 2 == 0 else "drop"}
        for index, unit in enumerate(units)
    ]
    definitions["dim_sources"] = [
        {
            "name": "profiles",
            "sql": "SELECT * FROM main.profiles",
            "entity": "account",
            "properties": [
                {"name": "tier", "column": "tier", "dtype": "string", "as_of": "static"}
            ],
        }
    ]


def _write_shared_history(directory, *, rows=None, definitions=None, extra_schemas=None):
    directory.mkdir()
    path = directory / "shared_history.duckdb"
    writer = ibis.duckdb.connect(path)
    rows = _records() if rows is None else rows
    try:
        for name, schema in _SCHEMA.items():
            writer.create_table(
                name,
                ibis.memtable(rows[name], schema=ibis.schema(schema)) if rows[name] else None,
                schema=schema,
            )
        for name in sorted(rows.keys() - _SCHEMA.keys()):
            schema = {
                column: "string" if column == "experiment_id" else dtype
                for column, dtype in ibis.memtable(rows[name]).schema().items()
            }
            if extra_schemas is not None and name in extra_schemas:
                schema = extra_schemas[name]
            writer.create_table(name, ibis.memtable(rows[name], schema=schema))
        writer.raw_sql("CHECKPOINT")
    finally:
        writer.disconnect()
    definitions_path = directory / "definitions.yaml"
    definitions_path.write_text(json.dumps(_definitions() if definitions is None else definitions))
    return path, definitions_path, rows


@backend_fixture()
def shared_source(tmp_path):
    opened = []

    @contextmanager
    def open_source(
        rows=None,
        *,
        focal="A",
        definitions=None,
        watermarks=None,
        combinations=(),
        read_only=True,
        extra_schemas=None,
    ):
        index = len(opened)
        opened.append(index)
        path, definitions_path, rows = _write_shared_history(
            tmp_path / f"source_{index}",
            rows=rows,
            definitions=definitions,
            extra_schemas=extra_schemas,
        )
        backend = ibis.duckdb.connect(path, read_only=read_only)
        history = InteractionHistory(
            "shared-assignments",
            "account",
            **{
                role: InteractionTable((path.stem, "main", role), _COVERED)
                for role in ("eligibility", "decisions", "deliveries", "archives")
            },
        )
        marks = {
            f"interaction:shared-assignments:{role}": _CUTOFF
            for role in ("eligibility", "decisions", "deliveries", "archives")
        }
        marks.update(spend_feed=_CUTOFF, purchase_feed=_CUTOFF)
        marks.update(watermarks or {})
        snapshot_evidence = SourceSnapshotEvidence(_CUTOFF, marks)
        definitions_model = load_definitions(definitions_path)
        experiment, reader = from_definitions(
            definitions_path,
            backend,
            experiment_name=focal,
            store="none",
            source_snapshot_evidence=snapshot_evidence,
        )
        source = held_source(reader)
        semantic_experiment = next(
            item for item in definitions_model.experiments if item.name == focal
        )
        request = _HistoryInput(
            experiment,
            reader,
            history,
            _CUTOFF,
            combinations,
            definitions_model,
            snapshot_evidence,
            semantic_experiment,
        )
        try:
            yield source, request, backend, rows, path
        finally:
            reader.close()
            backend.disconnect()

    return open_source


def _pair(capture, other):
    return next(
        pair
        for pair in capture.capture.pairs
        if pair.candidate.key.candidate.experiment_id == other
    )


def _oracle(rows, names, focal):
    opening = max(row["active_from"] for row in rows["archives"] if row["experiment_id"] in names)
    eligibility = {(row["unit_id"], row["experiment_id"]): row for row in rows["eligibility"]}
    decisions = {}
    for row in rows["decisions"]:
        key = row["unit_id"], row["experiment_id"]
        if key not in decisions or row["decided_at"] < decisions[key]["decided_at"]:
            decisions[key] = row
    anchors = {(row["unit_id"], row["experiment_id"]): row["ts"] for row in rows["assignments"]}
    values = defaultdict(list)
    for unit in {row["unit_id"] for row in rows["eligibility"]}:
        entries = [eligibility[unit, name] for name in names]
        entry = min(row["entry_at"] for row in entries)
        if not opening <= entry < _START or not all(row["eligible"] for row in entries):
            continue
        attempts = [decisions[unit, name] for name in names]
        if not all(
            row["status"] == "assigned" and row["selected_experiment"] == name
            for name, row in zip(names, attempts, strict=True)
        ):
            continue
        cell = "".join("1" if row["arm"] == "on" else "0" for row in attempts)
        anchor = anchors[unit, focal]
        admitted = [
            row
            for row in rows["events"]
            if row["account"] == unit
            and anchor < row["ts"] < _END
            and row["ts"].date() < anchor.date() + timedelta(days=2)
        ]
        spend = sum(
            (
                Fraction(row["amount"])
                for row in admitted
                if row["event"] == "spend"
                and row["channel"] == "keep"
                and row["amount"] is not None
            ),
            Fraction(),
        )
        values["spend", cell].append(spend)
        values["purchase", cell].append(
            Fraction(any(row["event"] == "purchase" for row in admitted))
        )
    return values


def _assert_cells(cells, oracle):
    for cell in cells:
        values = oracle.get((cell.metric, cell.cell), [])
        assert cell.n_assigned == cell.n_observed == len(values)
        assert cell.n_missing == cell.n_pending == 0
        if values:
            mean = sum(values) / len(values)
            assert cell.mean_fraction() == mean
            assert cell.m2 == pytest.approx(
                float(sum((value - mean) ** 2 for value in values)), rel=1e-14, abs=0
            )
        else:
            assert cell.anchor is cell.residual_sum is cell.m2 is None


def test_shared_raw_records_reconstruct_all_pairs_and_explicit_four_way(shared_source):
    with shared_source(combinations=(("A", "B", "C", "D"),)) as (
        source,
        request,
        backend,
        rows,
        path,
    ):
        with path.open("rb") as file:
            before = file_digest(file, "sha256").hexdigest()
        capture = capture_history(source, request)
        assert capture.capture.coverage == "complete"
        assert capture.capture.plan.adjustment_size == 72
        assert "interaction_history" not in source.evidence.operations
        for other in "BCD":
            pair = _pair(capture, other)
            assert isinstance(pair.value, CapturedAssignmentPair)
            _assert_cells(pair.value.evidence.cells, _oracle(rows, ("A", other), "A"))
            assert pair.value.evidence.target_count == 32
            assert sum(row.n_matching for row in pair.value.evidence.delivery_counts) == 64
            assert all(
                row.n_inconsistent == row.n_without_delivery == 0
                for row in pair.value.evidence.delivery_counts
            )
        (joint,) = capture.combinations
        assert len(joint.cells) == 32
        _assert_cells(joint.cells, _oracle(rows, ("A", "B", "C", "D"), "A"))
        assert _capture_facts(source, request) == capture.facts
        assert "increment_interaction_generation" not in backend.list_tables()
        assert backend.con.execute("SELECT count(*) FROM main.assignments").fetchone()[0] == 128
        with path.open("rb") as file:
            assert file_digest(file, "sha256").hexdigest() == before


@pytest.mark.parametrize("metric", ["spend", "purchase"])
def test_dimension_metric_filters_reconstruct_pair_and_joint_values(shared_source, metric):
    rows = _records()
    definitions = _definitions()
    _add_account_dimension(rows, definitions)
    index = 0 if metric == "spend" else 1
    definitions["fact_sources"][index]["dims"] = ["profiles"]
    definitions["metrics"][index].setdefault("filters", []).append(
        {"property": "tier", "op": "equals", "values": ["keep"]}
    )
    selected = {row["account"] for row in rows["profiles"] if row["tier"] == "keep"}
    oracle_rows = {
        **rows,
        "events": [
            row for row in rows["events"] if row["event"] != metric or row["account"] in selected
        ],
    }
    with shared_source(rows, definitions=definitions, combinations=(("A", "B", "C", "D"),)) as (
        source,
        request,
        _,
        _,
        _,
    ):
        capture = capture_history(source, request)
        for other in "BCD":
            pair = _pair(capture, other).value
            assert isinstance(pair, CapturedAssignmentPair)
            _assert_cells(pair.evidence.cells, _oracle(oracle_rows, ("A", other), "A"))
        (joint,) = capture.combinations
        _assert_cells(joint.cells, _oracle(oracle_rows, ("A", "B", "C", "D"), "A"))


@pytest.mark.slow
def test_original_pair_admission_keeps_160_120_80_and_joint_80_across_focals(shared_source):
    rows = _records(staggered=True)
    expected = {"AB": 160, "AC": 120, "AD": 80, "BC": 120, "BD": 80, "CD": 80}
    family_ids = set()
    for focal in "ABCD":
        others = tuple(name for name in "ABCD" if name != focal)
        with shared_source(rows, focal=focal, combinations=((focal, *others),)) as (
            source,
            request,
            _,
            raw,
            _,
        ):
            capture = capture_history(source, request)
            family_ids.add(capture.capture.plan.adjustment_family_id)
            for other in others:
                evidence = _pair(capture, other).value.evidence
                assert evidence.target_count == expected["".join(sorted((focal, other)))]
                _assert_cells(evidence.cells, _oracle(raw, tuple(sorted((focal, other))), focal))
            assert (
                sum(
                    cell.n_assigned
                    for cell in capture.combinations[0].cells
                    if cell.metric == "spend"
                )
                == 80
            )
    assert len(family_ids) == 1


@pytest.mark.parametrize(
    "defect",
    ["gate_at_first", "gate_after_first", "eligibility_after_first", "gate_before_eligibility"],
)
def test_every_gate_and_eligibility_precedes_every_original_attempt(shared_source, defect):
    rows = _records()
    record = next(row for row in rows["eligibility"] if row["experiment_id"] == "C")
    first = next(
        row
        for row in rows["decisions"]
        if row["unit_id"] == record["unit_id"] and row["experiment_id"] == "A"
    )["decided_at"]
    if defect == "eligibility_after_first":
        record["eligibility_at"] = first + timedelta(microseconds=1)
    elif defect == "gate_before_eligibility":
        record["gate_at"] = record["eligibility_at"] - timedelta(microseconds=1)
    else:
        record["gate_at"] = first + timedelta(microseconds=defect == "gate_after_first")
    with shared_source(rows) as (source, request, _, _, _):
        capture = capture_history(source, request)
        assert capture.capture.coverage == "complete"
        assert isinstance(_pair(capture, "B").value, CapturedAssignmentPair)
        assert isinstance(_pair(capture, "D").value, CapturedAssignmentPair)
        assert {reason.code for reason in _pair(capture, "C").value.reasons} == {
            "enrollment_timing_unavailable"
        }


def test_negative_decisions_and_identical_retries_never_become_controls(shared_source):
    rows = _records()
    rows["archives"] = [_archive(name, 1, admission="joint_gate_required") for name in "ABCD"]
    for row in rows["decisions"]:
        row["archive_sha256"] = next(
            archive["archive_sha256"]
            for archive in rows["archives"]
            if archive["experiment_id"] == row["experiment_id"]
        )
    unit = rows["decisions"][0]["unit_id"]
    declined = next(
        row for row in rows["decisions"] if row["unit_id"] == unit and row["experiment_id"] == "B"
    )
    declined.update(status="not_enrolled", arm=None, assigned_weight=None)
    next(
        row for row in rows["eligibility"] if row["unit_id"] == unit and row["experiment_id"] == "B"
    )["gate"] = False
    rows["assignments"] = [
        row
        for row in rows["assignments"]
        if not (row["unit_id"] == unit and row["experiment_id"] == "B")
    ]
    for name, status in (("C", "held_out"), ("D", "unallocated")):
        negative = next(
            row
            for row in rows["decisions"]
            if row["unit_id"] == unit and row["experiment_id"] == name
        )
        negative.update(status=status, selected_experiment=None, arm=None, assigned_weight=None)
        next(
            row
            for row in rows["eligibility"]
            if row["unit_id"] == unit and row["experiment_id"] == name
        )["gate"] = False
    other_unit = rows["decisions"][4]["unit_id"]
    other = next(
        row
        for row in rows["decisions"]
        if row["unit_id"] == other_unit and row["experiment_id"] == "B"
    )
    other["selected_experiment"] = "another-selected-experiment"
    next(
        row
        for row in rows["eligibility"]
        if row["unit_id"] == other_unit and row["experiment_id"] == "B"
    )["gate"] = False
    rows["assignments"] = [
        row
        for row in rows["assignments"]
        if not (
            (row["unit_id"] == unit and row["experiment_id"] in "CD")
            or (row["unit_id"] == other_unit and row["experiment_id"] == "B")
        )
    ]
    rows["decisions"] += [copy.deepcopy(row) for row in rows["decisions"]]
    rows["decisions"] += [
        {
            **row,
            "event_id": row["event_id"] + ":retry",
            "decided_at": row["decided_at"] + timedelta(seconds=5),
        }
        for row in rows["decisions"][:8]
    ]
    with shared_source(rows) as (source, request, _, raw, _):
        capture = capture_history(source, request)
        evidence = _pair(capture, "B").value.evidence
        assert evidence.target_count == 30
        assert _pair(capture, "C").value.evidence.target_count == 31
        assert _pair(capture, "D").value.evidence.target_count == 31
        assert sum(evidence.gate_counts) == 32
        _assert_cells(evidence.cells, _oracle(raw, ("A", "B"), "A"))
        assert sum(row.n_inconsistent for row in evidence.delivery_counts) == 2


@pytest.mark.parametrize("delay", [0, 5])
def test_contradictory_tied_or_later_assignment_is_local_not_last_write(shared_source, delay):
    rows = _records()
    original = next(row for row in rows["decisions"] if row["experiment_id"] == "C")
    rows["decisions"].append(
        {
            **original,
            "event_id": "contradictory",
            "arm": "on" if original["arm"] == "off" else "off",
            "decided_at": original["decided_at"] + timedelta(seconds=delay),
        }
    )
    with shared_source(rows) as (source, request, _, _, _):
        capture = capture_history(source, request)
        assert isinstance(_pair(capture, "B").value, CapturedAssignmentPair)
        assert "assignment_history_conflict" in {
            reason.code for reason in _pair(capture, "C").value.reasons
        }


def test_conflicting_event_id_refuses_instead_of_fanning_out(shared_source):
    rows = _records()
    rows["decisions"].append({**rows["decisions"][0], "arm": "on"})
    with shared_source(rows) as (source, request, _, _, _):
        with pytest.raises(CodedError) as caught:
            capture_history(source, request)
        assert caught.value.code == "overlap.evidence.invalid"
        assert dict(caught.value.context) == {
            "role": "decisions",
            "reason": "conflicting_event_id",
            "count": 1,
        }


def test_zero_null_filter_original_anchor_and_pending_match_ordinary_metric_query(shared_source):
    rows = _records()
    units = [row["unit_id"] for row in rows["assignments"] if row["experiment_id"] == "A"]
    zero, skipped, missing, pending = units[:4]
    rows["events"] = [row for row in rows["events"] if row["account"] != zero]
    for row in rows["events"]:
        if row["account"] == skipped and row["event"] == "spend":
            row["amount"] = None
    rows["assignments"] = [
        row
        for row in rows["assignments"]
        if not (row["unit_id"] == missing and row["experiment_id"] == "A")
    ]
    for row in rows["assignments"]:
        if row["unit_id"] == pending and row["experiment_id"] == "A":
            row["ts"] = _END - timedelta(hours=1)
    with shared_source(rows) as (source, request, backend, _, _):
        capture = capture_history(source, request)
        evidence = _pair(capture, "B").value.evidence
        assert sum(cell.n_missing for cell in evidence.cells if cell.metric == "spend") == 1
        assert sum(cell.n_pending for cell in evidence.cells if cell.metric == "spend") == 1
        metric = next(item for item in request.definitions.metrics if item.name == "spend")
        cohort = (
            backend.table("assignments", database=(request.history.decisions.table[0], "main"))
            .filter(lambda table: table.experiment_id == "A")
            .select("unit_id")
            .distinct()
        )
        reconstructed = source._interaction_outcome_relation(
            metric, cohort, start=_START, end=_END, cutoff=_CUTOFF
        )
        values = {row["unit_id"]: row for row in backend.to_pyarrow(reconstructed).to_pylist()}
        assert values[zero]["value"] == values[skipped]["value"] == 0.0
        assert values[pending]["value"] is None and values[pending]["finalized_at"] is None
        anchors = source._get_exposures()
        events = source._metric_primary_events(metric)
        spine, stats = unit_day_spine_stats(
            anchors,
            events,
            request.semantic_experiment,
            metric.name,
            end_date=ibis.literal((_END - timedelta(days=1)).date()),
        )
        ordinary = unit_totals(
            spine,
            stats,
            metric,
            request.semantic_experiment,
            data_as_of=(_END - timedelta(days=1)).date(),
            warn_on_censoring=False,
        )
        for row in backend.to_pyarrow(ordinary.select("unit_id", "y")).to_pylist():
            assert values[row["unit_id"]]["value"] == row["y"]


def test_one_pending_metric_does_not_erase_a_certified_sibling(shared_source):
    with shared_source(watermarks={"spend_feed": _START + timedelta(days=1)}) as (
        source,
        request,
        _,
        _,
        _,
    ):
        evidence = _pair(capture_history(source, request), "B").value.evidence
        assert sum(cell.n_pending for cell in evidence.cells if cell.metric == "spend") == 32
        assert sum(cell.n_observed for cell in evidence.cells if cell.metric == "purchase") == 32


def test_explicit_error_null_policy_retains_ordinary_refusal(shared_source):
    rows = _records()
    rows["events"][0]["amount"] = None
    with shared_source(rows, definitions=_definitions(missing="error")) as (
        source,
        request,
        _,
        _,
        _,
    ):
        with pytest.raises(CodedError) as caught:
            capture_history(source, request)
        assert caught.value.code == "source.native.fact_null_values"
        assert caught.value.context["null_rows"] == 1


def test_sdk_original_replay_uses_multibyte_and_rejection_sampling_draws(shared_source):
    rows = _records(sdk=True)
    definitions = _definitions()
    for experiment in definitions["experiments"]:
        experiment["allocation"] = {"off": 0.35, "on": 0.65}
    with shared_source(rows, definitions=definitions, combinations=(("A", "B", "C", "D"),)) as (
        source,
        request,
        backend,
        raw,
        path,
    ):
        temporary = set(backend.list_tables(database=("temp", "main")))
        with path.open("rb") as file:
            dataset = file_digest(file, "sha256").hexdigest()
        capture = capture_history(source, request)
        assert capture.capture.coverage == "complete"
        for other in "BCD":
            evidence = _pair(capture, other).value.evidence
            assert evidence.study.law.origin == "sdk_v1"
            assert evidence.study.law.rule_source_id == "increment.assignment.protocol-v1"
            _assert_cells(evidence.cells, _oracle(raw, ("A", other), "A"))
        assert set(backend.list_tables(database=("temp", "main"))) == temporary
        assert backend.con.execute("SELECT 1").fetchone() == (1,)
        with path.open("rb") as file:
            assert file_digest(file, "sha256").hexdigest() == dataset
    changed = copy.deepcopy(rows)
    record = next(
        row
        for row in changed["decisions"]
        if row["unit_id"] == "rejection:363575" and row["experiment_id"] == "A"
    )
    assert record["status"] == "assigned" and record["arm"] == "on"
    record["arm"] = "off"
    with shared_source(changed, definitions=definitions) as (source, request, _, _, _):
        assert "assignment_replay_mismatch" in {
            reason.code for reason in _pair(capture_history(source, request), "B").value.reasons
        }


def test_unknown_identity_changes_coverage_without_shrinking_the_family(shared_source):
    rows = _records()
    rows["decisions"].append(
        {
            **rows["decisions"][0],
            "event_id": "outside-registry",
            "target": "unknown",
            "experiment_id": "unknown",
        }
    )
    with shared_source(rows) as (source, request, _, _, _):
        capture = capture_history(source, request)
        assert capture.capture.coverage == "partial"
        assert capture.capture.plan.adjustment_size == 72
        assert isinstance(_pair(capture, "B").value, CapturedAssignmentPair)


def test_missing_archive_preserves_exact_gap_and_explicit_joint_request(shared_source):
    rows = _records()
    rows["archives"] = rows["archives"][:3]
    with shared_source(rows, combinations=(("A", "B", "C", "D"),)) as (source, request, _, _, _):
        capture = capture_history(source, request)
        assert capture.capture.coverage == "partial"
        assert capture.capture.plan.adjustment_size == 72
        unavailable = next(
            pair for pair in capture.capture.pairs if isinstance(pair.value, UnavailablePair)
        )
        assert isinstance(unavailable.value, UnavailablePair)
        assert {reason.code for reason in unavailable.value.reasons} == {"archive_missing"}
        (joint,) = capture.combinations
        assert not joint.cells and joint.study_sha256 is None
        assert {reason.code for reason in joint.reasons} == {"archive_missing"}


def test_reverification_recomputes_file_mapping_definitions_and_cutoff(shared_source):
    with shared_source() as (source, request, backend, _, _):
        capture = capture_history(source, request)
        attachment = prepare_interactions(
            request.experiment,
            request.reader,
            history=request.history,
            cutoff=request.cutoff,
            combinations=request.combinations,
        )
        assert attachment.request is not None
        capture = source.interaction_history(attachment.request)
        assert source.interaction_history_focal_facts(attachment.request) == capture.facts
        changed = replace(request, cutoff=_CUTOFF - timedelta(seconds=1))
        with pytest.raises(CodedError) as caught:
            _capture_facts(source, changed)
        assert caught.value.context["reason"] == "cutoff_mismatch"
        bad_definition = replace(attachment.request, focal_definition_sha256="0" * 64)
        with pytest.raises(CodedError) as caught:
            source.interaction_history_focal_facts(bad_definition)
        assert caught.value.context["reason"] == "definition_mismatch"
        changed_map = replace(
            request.history,
            eligibility=InteractionTable(
                request.history.eligibility.table,
                _COVERED,
                {"unit_id": "experiment_id", "experiment_id": "unit_id"},
            ),
        )
        changed_attachment = prepare_interactions(
            request.experiment,
            request.reader,
            history=changed_map,
            cutoff=request.cutoff,
            combinations=request.combinations,
        )
        changed_facts = changed_attachment.facts
        assert changed_facts is None or changed_facts.generation_id != capture.facts.generation_id
        assert backend.con.execute("SELECT 1").fetchone() == (1,)
        with source.readout_snapshot(
            metrics=request.definitions.metrics, population="assigned", interaction_facts=True
        ) as pinned:
            assert pinned.interaction_history_focal_facts(attachment.request) == capture.facts
            query = request.definitions.fact_sources[0].sql
            from tests.source_conformance import _captured_source_session

            session = _captured_source_session(pinned)
            original = session._source_tables[query]
            session._source_tables[query] = original.filter(original.amount != 2.0)
            try:
                with pytest.raises(CodedError) as caught:
                    pinned.interaction_history_focal_facts(attachment.request)
                assert caught.value.context["reason"] == "focal_projection_unverified"
            finally:
                session._source_tables[query] = original
    rows = _records()
    rows["events"][0]["amount"] += 1
    with shared_source(rows) as (source, request, _, _, _):
        changed_facts = _capture_facts(source, request)
        assert changed_facts is not None
        assert changed_facts.dataset_sha256 != capture.facts.dataset_sha256


def test_exact_transport_sections_are_bounded_aggregates_not_unit_records(shared_source):
    with shared_source() as (source, request, backend, raw, _):
        attachment = prepare_interactions(
            request.experiment,
            request.reader,
            history=request.history,
            cutoff=request.cutoff,
            combinations=request.combinations,
        )
        with observe_fetched_rows(backend) as fetched:
            capture = source.interaction_history(attachment.request)
        section_queries = [(columns, rows) for columns, rows, _ in fetched if "section" in columns]
        assert section_queries
        assert all(
            "unit_id" not in columns and "event_id" not in columns
            for columns, rows, _ in fetched
            if columns
        )
        bins = [
            dict(zip(columns, row, strict=True))
            for columns, rows in section_queries
            for row in rows
            if "signed_sum" in columns
            and dict(zip(columns, row, strict=True))["signed_sum"] is not None
        ]
        assert bins
        assert len(bins) <= 2046
        for row in bins:
            assert type(row["exponent"]) is int
            for name in ("signed_sum", "square_low", "square_cross", "square_high"):
                assert isinstance(row[name], str)
                assert str(int(row[name])) == row[name]
        expected = set()
        for other in "BCD":
            oracle = _oracle(raw, ("A", other), "A")
            expected.add(
                expected_bin_rows(
                    {key: values for key, values in oracle.items() if key[0] == "spend"}
                )
            )
        observed = {
            fetched_bin_rows(columns, rows)
            for columns, rows in section_queries
            if "signed_sum" in columns
        }
        assert observed == expected
        wire = capture.capture.model_dump(mode="json")
        serialized = json.dumps(wire)
        assert "unit_id" not in serialized
        assert "event_id" not in serialized
        assert len(capture.capture.pairs) == 3
        cells = tuple(
            cell
            for pair in capture.capture.pairs
            if isinstance(pair.value, CapturedAssignmentPair)
            for cell in pair.value.evidence.cells
        )
        assert len(cells) == 24
        assert all(cell.n_assigned == 8 for cell in cells)


def test_empty_all_on_cell_and_future_revision_keep_the_requested_joint_keys(shared_source):
    rows = _records()
    by_unit = defaultdict(dict)
    for row in rows["decisions"]:
        by_unit[row["unit_id"]][row["experiment_id"]] = row
    all_on = {
        unit
        for unit, decisions in by_unit.items()
        if all(decisions[name]["arm"] == "on" for name in "ABCD")
    }
    for role, arm_column in (
        ("decisions", "arm"),
        ("assignments", "group_id"),
        ("deliveries", "delivered_arm"),
    ):
        for row in rows[role]:
            if row["unit_id"] in all_on and row["experiment_id"] == "D":
                row[arm_column] = "off"
    later = copy.deepcopy(rows["archives"][-1])
    payload = json.loads(later["archive_payload"])
    payload["revision"] = "r2"
    raw = canonical_json_bytes(payload)
    later.update(
        revision="r2",
        archive_payload=raw,
        archive_sha256=sha256(raw).hexdigest(),
        active_from=datetime(2026, 2, 1, tzinfo=UTC),
        active_until=datetime(2026, 3, 1, tzinfo=UTC),
    )
    rows["archives"].append(later)
    with shared_source(rows, combinations=(("A", "B", "C", "D"),)) as (source, request, _, _, _):
        capture = capture_history(source, request)
        assert capture.capture.coverage == "complete"
        assert isinstance(_pair(capture, "D").value, CapturedAssignmentPair)
        (joint,) = capture.combinations
        assert len(joint.cells) == 32 and not joint.reasons
        all_on_cells = [cell for cell in joint.cells if cell.cell == "1111"]
        assert len(all_on_cells) == 2
        assert all(cell.n_assigned == 0 for cell in all_on_cells)


def test_pair_deliveries_ignore_unrelated_factors_but_retain_related_conflicts(shared_source):
    rows = _records()
    a, b, c = rows["deliveries"][:3]
    rows["deliveries"].extend(
        (
            {**a, "event_id": "wrong-a-revision", "revision": "other-revision"},
            {**b, "event_id": "wrong-b-target", "target": "another-target"},
            {**a, "event_id": "cross-target", "target": b["target"]},
            {**c, "event_id": "c-only-unit", "unit_id": "outside-ab"},
        )
    )
    with shared_source(rows) as (source, request, _, _, _):
        capture = capture_history(source, request)
        pair = _pair(capture, "B").value
        assert isinstance(pair, CapturedAssignmentPair)
        assert pair.evidence.target_count == 32
        for factor, expected in (("A", 1), ("B", 2)):
            deliveries = [row for row in pair.evidence.delivery_counts if row.factor == factor]
            assert sum(row.n_matching for row in deliveries) == 32
            assert sum(row.n_inconsistent for row in deliveries) == expected
            assert sum(row.n_without_delivery for row in deliveries) == 0
        assert isinstance(_pair(capture, "D").value, CapturedAssignmentPair)
        assert {reason.code for reason in _pair(capture, "C").value.reasons} == {
            "eligibility_history_unavailable"
        }


def test_case_distinct_units_use_binary_identity_and_restore_caller_settings(shared_source):
    rows = _records()
    identities = {
        rows["decisions"][0]["unit_id"]: "User",
        rows["decisions"][4]["unit_id"]: "user",
    }
    for role in ("eligibility", "decisions", "deliveries", "assignments"):
        for row in rows[role]:
            row["unit_id"] = identities.get(row["unit_id"], row["unit_id"])
    for row in rows["events"]:
        row["account"] = identities.get(row["account"], row["account"])
    with shared_source(rows) as (source, request, backend, raw, _):
        backend.con.execute("SET default_collation = 'nocase'")
        backend.con.execute("SET TimeZone = 'America/New_York'")
        settings = ("America/New_York", "nocase")

        def current_settings():
            return backend.con.execute(
                "SELECT current_setting('TimeZone'), current_setting('default_collation')"
            ).fetchone()

        capture = capture_history(source, request)
        assert current_settings() == settings
        for name in "BCD":
            pair = _pair(capture, name).value
            assert isinstance(pair, CapturedAssignmentPair)
            assert pair.evidence.target_count == 32
            assert all(row.n_inconsistent == 0 for row in pair.evidence.delivery_counts)
            _assert_cells(pair.evidence.cells, _oracle(raw, ("A", name), "A"))
        attachment = prepare_interactions(
            request.experiment,
            request.reader,
            history=request.history,
            cutoff=request.cutoff,
            combinations=request.combinations,
        )
        assert attachment.request is not None
        assert source.interaction_history_focal_facts(attachment.request) == capture.facts
        assert current_settings() == settings
        with pytest.raises(CodedError) as caught:
            source.interaction_history_focal_facts(
                replace(attachment.request, focal_definition_sha256="0" * 64)
            )
        assert caught.value.context["reason"] == "definition_mismatch"
        assert current_settings() == settings
        assert backend.con.execute("SELECT 1").fetchone() == (1,)


def _remove_original_history(rows, unit, visibility):
    if visibility in ("focal_assignment", "related_delivery"):
        for role in ("eligibility", "decisions"):
            rows[role] = [row for row in rows[role] if row["unit_id"] != unit]
        hidden = "deliveries" if visibility == "focal_assignment" else "assignments"
        rows[hidden] = [row for row in rows[hidden] if row["unit_id"] != unit]
    elif visibility == "logged_ineligible":
        next(
            row
            for row in rows["eligibility"]
            if row["unit_id"] == unit and row["experiment_id"] == "B"
        )["eligible"] = False
        rows["decisions"] = [
            row
            for row in rows["decisions"]
            if not (row["unit_id"] == unit and row["experiment_id"] == "B")
        ]
    else:
        rows["archives"][1] = _archive("B", 3)
        for role in ("eligibility", "decisions"):
            for row in rows[role]:
                if row["unit_id"] == unit:
                    for name in ("entry_at", "eligibility_at", "gate_at", "decided_at"):
                        if name in row:
                            row[name] -= timedelta(days=6)


@pytest.mark.parametrize(
    "visibility",
    ("focal_assignment", "related_delivery", "logged_ineligible", "outside_admission"),
)
def test_source_visible_units_need_original_history_unless_exclusion_is_known(
    shared_source, visibility
):
    rows = _records()
    unit = rows["decisions"][-1]["unit_id"]
    missing = visibility in ("focal_assignment", "related_delivery")
    _remove_original_history(rows, unit, visibility)
    with shared_source(rows, combinations=(("A", "B", "C", "D"),)) as (
        source,
        request,
        backend,
        _,
        _,
    ):
        capture = capture_history(source, request)
        pair = _pair(capture, "B").value
        assert capture.capture.coverage == "complete"
        assert capture.capture.plan.adjustment_size == 72
        assert backend.con.execute(
            "SELECT count(*) FROM main.assignments WHERE experiment_id = 'A'"
        ).fetchone()[0] == (31 if visibility == "related_delivery" else 32)
        (joint,) = capture.combinations
        if missing:
            assert isinstance(pair, UnavailablePair)
            assert {reason.code for reason in pair.reasons} == {"eligibility_history_unavailable"}
            assert not joint.cells
            assert {reason.code for reason in joint.reasons} == {"eligibility_history_unavailable"}
        else:
            assert isinstance(pair, CapturedAssignmentPair)
            assert pair.evidence.target_count == 31
            assert sum(cell.n_assigned for cell in joint.cells if cell.metric == "spend") == 31


@pytest.mark.parametrize("delay", [-1, 0, 1])
def test_negative_eligibility_is_fixed_before_the_first_other_assignment(shared_source, delay):
    rows = _records()
    unit = rows["decisions"][-1]["unit_id"]
    _remove_original_history(rows, unit, "logged_ineligible")
    record = next(
        row for row in rows["eligibility"] if row["unit_id"] == unit and row["experiment_id"] == "B"
    )
    first = min(row["decided_at"] for row in rows["decisions"] if row["unit_id"] == unit)
    record["eligibility_at"] = first + timedelta(microseconds=delay)
    with shared_source(rows, combinations=(("A", "B", "C", "D"),)) as (
        source,
        request,
        _,
        _,
        _,
    ):
        capture = capture_history(source, request)
        pair = _pair(capture, "B").value
        (joint,) = capture.combinations
        if delay < 0:
            assert isinstance(pair, CapturedAssignmentPair)
            assert pair.evidence.target_count == 31
            assert sum(cell.n_assigned for cell in joint.cells if cell.metric == "spend") == 31
        else:
            assert isinstance(pair, UnavailablePair)
            assert {reason.code for reason in pair.reasons} == {"enrollment_timing_unavailable"}
            assert not joint.cells
            assert {reason.code for reason in joint.reasons} == {"enrollment_timing_unavailable"}


@pytest.mark.parametrize("role", ["decisions", "eligibility"])
def test_future_archive_does_not_certify_an_unexpected_observed_revision(shared_source, role):
    rows = _records()
    future = copy.deepcopy(rows["archives"][-1])
    payload = json.loads(future["archive_payload"])
    payload["revision"] = "r2"
    raw = canonical_json_bytes(payload)
    future.update(
        revision="r2",
        archive_payload=raw,
        archive_sha256=sha256(raw).hexdigest(),
        active_from=datetime(2026, 2, 1, tzinfo=UTC),
        active_until=datetime(2026, 3, 1, tzinfo=UTC),
    )
    rows["archives"].append(future)
    observed = copy.deepcopy(next(row for row in rows[role] if row["experiment_id"] == "D"))
    observed["revision"] = "r2"
    if role == "decisions":
        observed.update(event_id="unexpected-revision", archive_sha256=future["archive_sha256"])
    rows[role].append(observed)
    with shared_source(rows) as (source, request, _, _, _):
        capture = capture_history(source, request)
        assert capture.capture.coverage == "partial"
        assert capture.capture.plan.adjustment_size == 72
        pair = _pair(capture, "D").value
        assert isinstance(pair, CapturedAssignmentPair)
        assert pair.evidence.target_count == 32


@pytest.mark.parametrize(
    "timing",
    [
        "on_before_eligibility",
        "on_at_eligibility",
        "on_before_assignment",
        "on_at_assignment",
        "off_before_eligibility",
    ],
)
def test_treatment_delivery_cannot_precede_the_original_population_or_assignment(
    shared_source, timing
):
    rows = _records()
    decision = next(
        row for row in rows["decisions"] if row["experiment_id"] == "B" and row["arm"] == "on"
    )
    eligibility = next(
        row
        for row in rows["eligibility"]
        if row["unit_id"] == decision["unit_id"] and row["experiment_id"] == "B"
    )
    delivery = dict(
        next(
            row
            for row in rows["deliveries"]
            if row["unit_id"] == decision["unit_id"] and row["experiment_id"] == "B"
        )
    )
    delivery["event_id"] = "early-treatment"
    if timing.endswith("eligibility"):
        delivery["delivered_at"] = eligibility["eligibility_at"] - timedelta(
            microseconds=timing != "on_at_eligibility"
        )
    else:
        delivery["delivered_at"] = decision["decided_at"] - timedelta(
            microseconds=timing == "on_before_assignment"
        )
    if timing == "off_before_eligibility":
        delivery["delivered_arm"] = "off"
    rows["deliveries"].append(delivery)
    invalid = timing not in ("on_at_assignment", "off_before_eligibility")
    with shared_source(rows, combinations=(("A", "B", "C", "D"),)) as (
        source,
        request,
        _,
        _,
        _,
    ):
        capture = capture_history(source, request)
        pair = _pair(capture, "B").value
        (joint,) = capture.combinations
        assert isinstance(_pair(capture, "C").value, CapturedAssignmentPair)
        assert isinstance(_pair(capture, "D").value, CapturedAssignmentPair)
        if invalid:
            assert isinstance(pair, UnavailablePair)
            assert {reason.code for reason in pair.reasons} == {"enrollment_timing_unavailable"}
            assert not joint.cells
            assert {reason.code for reason in joint.reasons} == {"enrollment_timing_unavailable"}
        else:
            assert isinstance(pair, CapturedAssignmentPair)
            assert pair.evidence.target_count == 32
            assert sum(cell.n_assigned for cell in joint.cells if cell.metric == "spend") == 32


@pytest.mark.parametrize("prior_arm", ["on", "off", "renamed_on"])
def test_prior_revision_treatment_cannot_precede_current_eligibility(shared_source, prior_arm):
    rows = _records(sdk=True)
    definitions = _definitions()
    for experiment in definitions["experiments"]:
        experiment["allocation"] = {"off": 0.35, "on": 0.65}
    decision = next(
        row for row in rows["decisions"] if row["experiment_id"] == "B" and row["arm"] == "on"
    )
    older = dict(rows["archives"][1])
    config = json.loads(older["archive_payload"])
    config["revision"] = "sdk-r0"
    if prior_arm == "renamed_on":
        config["experiments"][1]["arms"][1]["key"] = "old-on"
    previous_on = "old-on" if prior_arm == "renamed_on" else "on"
    assert compile_allocation(config).decide("B", decision["unit_id"])["arm"] == previous_on
    payload = canonical_json_bytes(config)
    older.update(
        revision="sdk-r0",
        active_from=_COVERED,
        active_until=older["active_from"],
        archive_payload=payload,
        archive_sha256=sha256(payload).hexdigest(),
    )
    rows["archives"].append(older)
    delivery = dict(
        next(
            row
            for row in rows["deliveries"]
            if row["unit_id"] == decision["unit_id"] and row["experiment_id"] == "B"
        )
    )
    delivery.update(
        event_id="prior-revision-delivery",
        revision="sdk-r0",
        delivered_arm=previous_on if prior_arm == "renamed_on" else prior_arm,
        delivered_at=older["active_until"] - timedelta(microseconds=1),
    )
    rows["deliveries"].append(delivery)
    assigned = {
        name: {
            row["unit_id"]
            for row in rows["decisions"]
            if row["experiment_id"] == name and row["status"] == "assigned"
        }
        for name in "ABCD"
    }
    with shared_source(rows, definitions=definitions, combinations=(("A", "B", "C", "D"),)) as (
        source,
        request,
        _,
        _,
        _,
    ):
        capture = capture_history(source, request)
        pair = _pair(capture, "B").value
        (joint,) = capture.combinations
        assert isinstance(_pair(capture, "C").value, CapturedAssignmentPair)
        assert isinstance(_pair(capture, "D").value, CapturedAssignmentPair)
        if prior_arm != "off":
            assert isinstance(pair, UnavailablePair)
            assert {reason.code for reason in pair.reasons} == {"enrollment_timing_unavailable"}
            assert not joint.cells
            assert {reason.code for reason in joint.reasons} == {"enrollment_timing_unavailable"}
        else:
            assert isinstance(pair, CapturedAssignmentPair)
            assert pair.evidence.target_count == len(assigned["A"] & assigned["B"])
            assert sum(cell.n_assigned for cell in joint.cells if cell.metric == "spend") == len(
                set.intersection(*assigned.values())
            )


@pytest.mark.parametrize(
    "timing",
    [
        "before_admission",
        "before_eligibility",
        "at_gate",
        "after_gate",
        "naive_early",
        "naive_valid",
        "nano_valid",
    ],
)
def test_native_ledger_allocation_must_follow_population_and_gate_decisions(shared_source, timing):
    rows = _records()
    decision = next(
        row for row in rows["decisions"] if row["experiment_id"] == "A" and row["arm"] == "off"
    )
    entries = [row for row in rows["eligibility"] if row["unit_id"] == decision["unit_id"]]
    nano = timing == "nano_valid"
    naive = timing.startswith("naive_") or nano
    if naive:
        timing = "before_eligibility" if timing == "naive_early" else "after_gate"
    allocated_at = {
        "before_admission": rows["archives"][0]["active_from"] - timedelta(microseconds=1),
        "before_eligibility": min(row["eligibility_at"] for row in entries)
        - timedelta(microseconds=1),
        "at_gate": max(row["gate_at"] for row in entries),
        "after_gate": decision["decided_at"] - timedelta(microseconds=1),
    }[timing]
    if nano:
        from pandas import Timedelta, Timestamp

        allocated_at = Timestamp(max(row["gate_at"] for row in entries)).tz_localize(None)
        allocated_at += Timedelta(1, unit="ns")
    rows["ledger"] = [
        *rows["assignments"],
        {
            "unit_id": decision["unit_id"],
            "experiment_id": "A",
            "group_id": "off",
            "ts": allocated_at,
        },
    ]
    if naive:
        rows["ledger"] = [{**row, "ts": row["ts"].replace(tzinfo=None)} for row in rows["ledger"]]
    definitions = _definitions()
    definitions["experiments"][0]["assignment_ledger"] = {
        "sql": "SELECT * FROM main.ledger",
        "roles": {
            "experiment": "experiment_id",
            "unit": "unit_id",
            "arm": "group_id",
            "allocated_at": "ts",
        },
    }
    extra_schemas = {"ledger": {**_SCHEMA["assignments"], "ts": "timestamp(9)"}} if nano else None
    with shared_source(
        rows,
        definitions=definitions,
        combinations=(("A", "B", "C", "D"),),
        extra_schemas=extra_schemas,
    ) as (
        source,
        request,
        backend,
        _,
        _,
    ):
        backend.con.execute("SET TimeZone='Pacific/Auckland'")
        capture = capture_history(source, request)
        (joint,) = capture.combinations
        if timing == "after_gate":
            assert all(
                isinstance(pair.value, CapturedAssignmentPair) for pair in capture.capture.pairs
            )
            assert sum(cell.n_assigned for cell in joint.cells if cell.metric == "spend") == 32
        else:
            assert not joint.cells
            assert {reason.code for reason in joint.reasons} == {"enrollment_timing_unavailable"}
            # At D's gate, the earlier pair gates remain valid.
            invalid = ("D",) if timing == "at_gate" else ("B", "C", "D")
            for other in invalid:
                pair = _pair(capture, other).value
                assert isinstance(pair, UnavailablePair)
                assert {reason.code for reason in pair.reasons} == {"enrollment_timing_unavailable"}
            if timing == "at_gate":
                assert all(
                    isinstance(_pair(capture, other).value, CapturedAssignmentPair)
                    for other in ("B", "C")
                )


@pytest.mark.slow
def test_candidate_ledger_keeps_unsafe_pair_and_joint_unavailable_from_either_focal(shared_source):
    rows = _records()
    allocation = next(
        row
        for row in rows["assignments"]
        if row["experiment_id"] == "B" and row["group_id"] == "off"
    )
    rows["ledger"] = [
        *rows["assignments"],
        {**allocation, "ts": rows["archives"][1]["active_from"] - timedelta(microseconds=1)},
    ]
    definitions = _definitions()
    definitions["experiments"][1]["assignment_ledger"] = {
        "sql": "SELECT * FROM main.ledger",
        "roles": {
            "experiment": "experiment_id",
            "unit": "unit_id",
            "arm": "group_id",
            "allocated_at": "ts",
        },
    }
    for focal, other in (("A", "B"), ("B", "A")):
        combination = (focal, *(name for name in "ABCD" if name != focal))
        with shared_source(
            rows, definitions=definitions, focal=focal, combinations=(combination,)
        ) as (source, request, _, _, _):
            capture = capture_history(source, request)
            pair = _pair(capture, other).value
            assert isinstance(pair, UnavailablePair)
            assert {reason.code for reason in pair.reasons} == {"enrollment_timing_unavailable"}
            (joint,) = capture.combinations
            assert not joint.cells
            assert {reason.code for reason in joint.reasons} == {"enrollment_timing_unavailable"}
            assert capture.capture.plan.adjustment_size == 72
            if focal == "A":
                assert all(
                    isinstance(_pair(capture, name).value, CapturedAssignmentPair)
                    for name in ("C", "D")
                )


def test_all_null_optional_experiment_keys_do_not_hide_an_earlier_assignment(shared_source):
    rows = _records()
    exposures = [
        {**row, "experiment_id": None} for row in rows["assignments"] if row["experiment_id"] == "A"
    ]
    baseline = next(row for row in exposures if row["group_id"] == "off")
    rows["optional_keys"] = [
        *exposures,
        {**baseline, "ts": rows["archives"][0]["active_from"] - timedelta(microseconds=1)},
    ]
    definitions = _definitions()
    definitions["exposures"].append({"name": "optional", "sql": "SELECT * FROM main.optional_keys"})
    definitions["experiments"][0]["exposure"] = "optional"
    with shared_source(rows, definitions=definitions) as (source, request, _, _, _):
        capture = capture_history(source, request)
        for pair in capture.capture.pairs:
            assert isinstance(pair.value, UnavailablePair)
            assert {reason.code for reason in pair.value.reasons} == {
                "enrollment_timing_unavailable"
            }


def test_outcome_scoping_cannot_discard_candidate_assignment_history(shared_source):
    rows = _records()
    assignment = next(
        row
        for row in rows["assignments"]
        if row["experiment_id"] == "B" and row["group_id"] == "off"
    )
    rows["events"].append(
        {
            "account": assignment["unit_id"],
            "event": "B",
            "channel": "off",
            "amount": None,
            "ts": rows["archives"][1]["active_from"] - timedelta(microseconds=1),
        }
    )
    definitions = _definitions()
    definitions["experiments"][1]["assignment_ledger"] = {
        "sql": "SELECT * FROM main.events",
        "roles": {"experiment": "event", "unit": "account", "arm": "channel", "allocated_at": "ts"},
    }
    with shared_source(rows, definitions=definitions, combinations=(("A", "B", "C", "D"),)) as (
        source,
        request,
        backend,
        _,
        _,
    ):
        queries = ("SELECT * FROM main.assignments", "SELECT * FROM main.events")
        session = WarehouseSession(
            backend,
            request.definitions,
            source_snapshot_evidence=request.snapshot_evidence,
        )
        enrolled = session.source_sql(queries[0]).select("unit_id", "experiment_id").distinct()
        scoped = session.pin_sources(
            queries,
            column_hints=dict.fromkeys(queries, (None, "ts")),
            scope=SourceScope(enrolled, _START),
            retain_snapshot_inputs=True,
        )
        try:
            pinned = DefinitionsMomentSource(
                scoped,
                request.semantic_experiment,
                request.definitions.metrics,
                store="none",
                on_mixed_assignment="error",
                backend="duckdb",
                design=source.context.design,
                plan=source.context.plan,
            )
            capture = capture_history(pinned, request)
            pair = _pair(capture, "B").value
            assert isinstance(pair, UnavailablePair)
            assert {reason.code for reason in pair.reasons} == {"enrollment_timing_unavailable"}
            (joint,) = capture.combinations
            assert not joint.cells
            assert {reason.code for reason in joint.reasons} == {"enrollment_timing_unavailable"}
            assert isinstance(_pair(capture, "C").value, CapturedAssignmentPair)
            assert isinstance(_pair(capture, "D").value, CapturedAssignmentPair)
        finally:
            scoped.drop_materialized()


@pytest.mark.parametrize(
    "shape",
    [
        "missing_entity",
        "missing_group",
        "valid",
        "dimension",
        "dimension_duplicate",
        "dimension_missing_column",
    ],
)
def test_candidate_fact_exposure_schema_failure_does_not_abort_valid_siblings(shared_source, shape):
    rows = _records()
    rows["candidate_exposure"] = [
        {
            "account": row["unit_id"],
            "ts": row["ts"],
            "event": "admit_b",
            "experiment_id": "B",
            "group_id": row["group_id"],
        }
        for row in rows["assignments"]
        if row["experiment_id"] == "B"
    ]
    missing = {"missing_entity": "account", "missing_group": "group_id"}.get(shape)
    if missing is not None:
        for row in rows["candidate_exposure"]:
            row.pop(missing)
    definitions = _definitions()
    definitions["fact_sources"].append(
        {
            "name": "candidate_admission",
            "sql": "SELECT * FROM main.candidate_exposure",
            "timestamp_column": "ts",
            "entities": ["account"],
            "facts": [{"name": "admit_b"}],
        }
    )
    definitions["exposures"].append({"name": "b_admission", "fact": "admit_b"})
    definitions["experiments"][1]["exposure"] = "b_admission"
    if shape.startswith("dimension"):
        _add_account_dimension(rows, definitions)
        for row in rows["profiles"]:
            row["tier"] = "keep"
        if shape == "dimension_duplicate":
            rows["profiles"].append(dict(rows["profiles"][0]))
        if shape == "dimension_missing_column":
            definitions["dim_sources"][0]["properties"][0]["column"] = "segment"
        definitions["fact_sources"][-1]["dims"] = ["profiles"]
        definitions["exposures"][-1]["filters"] = [
            {"property": "tier", "op": "equals", "values": ["keep"]}
        ]
    with shared_source(rows, definitions=definitions, combinations=(("A", "B", "C", "D"),)) as (
        source,
        request,
        _,
        _,
        _,
    ):
        capture = capture_history(source, request)
        assert capture.capture.plan.adjustment_size == 72
        assert isinstance(_pair(capture, "C").value, CapturedAssignmentPair)
        assert isinstance(_pair(capture, "D").value, CapturedAssignmentPair)
        pair = _pair(capture, "B").value
        (joint,) = capture.combinations
        if shape in ("valid", "dimension"):
            assert isinstance(pair, CapturedAssignmentPair)
            assert pair.evidence.target_count == 32
            assert sum(cell.n_assigned for cell in joint.cells if cell.metric == "spend") == 32
        else:
            assert isinstance(pair, UnavailablePair)
            assert {reason.code for reason in pair.reasons} == {"assignment_history_unavailable"}
            assert not joint.cells
            assert {reason.code for reason in joint.reasons} == {"assignment_history_unavailable"}


@pytest.mark.parametrize("arm", ["on", "off"])
def test_prior_revision_decision_alone_cannot_precede_current_eligibility(shared_source, arm):
    rows = _records(sdk=True)
    definitions = _definitions()
    for experiment in definitions["experiments"]:
        experiment["allocation"] = {"off": 0.35, "on": 0.65}
    original = next(
        row
        for row in rows["decisions"]
        if row["experiment_id"] == "B" and row["status"] == "assigned" and row["arm"] == arm
    )
    older = dict(rows["archives"][1])
    config = json.loads(older["archive_payload"])
    config["revision"] = "sdk-r0"
    payload = canonical_json_bytes(config)
    older.update(
        revision="sdk-r0",
        active_from=_COVERED,
        active_until=older["active_from"],
        archive_payload=payload,
        archive_sha256=sha256(payload).hexdigest(),
    )
    rows["archives"].append(older)
    rows["decisions"].append(
        {
            **original,
            "event_id": "earlier-original-decision",
            "revision": "sdk-r0",
            "archive_sha256": older["archive_sha256"],
            "decided_at": older["active_until"] - timedelta(microseconds=1),
        }
    )
    with shared_source(rows, definitions=definitions, combinations=(("A", "B", "C", "D"),)) as (
        source,
        request,
        _,
        _,
        _,
    ):
        capture = capture_history(source, request)
        pair = _pair(capture, "B").value
        assert isinstance(pair, UnavailablePair)
        assert {reason.code for reason in pair.reasons} == {"enrollment_timing_unavailable"}
        (joint,) = capture.combinations
        assert not joint.cells
        assert {reason.code for reason in joint.reasons} == {"enrollment_timing_unavailable"}
        assert isinstance(_pair(capture, "C").value, CapturedAssignmentPair)
        assert isinstance(_pair(capture, "D").value, CapturedAssignmentPair)


def test_unsupported_retention_feed_does_not_block_public_mean_interactions(shared_source):

    rows = _records()
    rows["retention_events"] = copy.deepcopy(rows["events"])
    definitions = _definitions()
    definitions["fact_sources"].append(
        {
            "name": "retention_feed",
            "sql": "SELECT * FROM main.retention_events",
            "timestamp_column": "ts",
            "entities": ["account"],
            "facts": [{"name": "return_visit"}],
        }
    )
    definitions["metrics"].append(
        {
            "name": "retained",
            "type": "retention",
            "entity": "account",
            "fact": "return_visit",
            "threshold_days": [1, 3],
        }
    )
    definitions["experiments"][0]["plan"]["secondaries"].append("retained")
    with shared_source(rows, definitions=definitions) as (source, request, backend, _, path):
        experiment, reader = from_definitions(
            path.parent / "definitions.yaml",
            backend,
            experiment_name="A",
            store="none",
            source_snapshot_evidence=request.snapshot_evidence,
        )
        try:
            attachment = prepare_interactions(
                experiment, reader, history=request.history, cutoff=request.cutoff
            )
            scan = attachment.value.scan
            estimates = tuple(
                row.estimate
                for row in scan.rows
                if row.key.metric == "spend"
                and isinstance(row.key.pair.candidate, ExperimentIdentity)
                and row.key.pair.candidate.experiment_id == "B"
            )
            assert estimates == pytest.approx((4.0, -1.0, -5.0))
            assert scan.plan.adjustment_size == 72
        finally:
            reader.close()
