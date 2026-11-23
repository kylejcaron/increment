"""DuckDB capture egress, revision integrity and source generation."""

from __future__ import annotations

import copy
import json
import math
import struct
from datetime import datetime
from fractions import Fraction
from pathlib import Path

import duckdb
import ibis
import numpy as np
import pyarrow as pa
import pytest
import sqlglot
from sqlglot import exp

from increment._overlap_evidence import CELL_IDS, OverlapMomentCell
from increment.errors import CodedError
from increment.overlap import capture_overlap_frame
from increment.power.overlap import prepare_overlap_scenario
from increment.query import _artifact_float as artifact_float
from increment.query import overlap as overlap_query
from increment.query.overlap import bind_overlap_warehouse, capture_overlap_warehouse
from increment.semantics.overlap import OverlapCapture, OverlapPlan
from tests._unit_boundary import backend_fixture

pytestmark = pytest.mark.integration

_SCHEMAS = {
    "roster": {
        "study_id": "string",
        "unit_id": "string",
        "entry_at": "timestamp('UTC')",
        "eligible_a": "boolean",
        "eligible_b": "boolean",
        "eligibility_at_a": "timestamp('UTC')",
        "eligibility_at_b": "timestamp('UTC')",
        "gate_a": "boolean",
        "gate_b": "boolean",
        "gate_at_a": "timestamp('UTC')",
        "gate_at_b": "timestamp('UTC')",
    },
    "decisions": {
        "study_id": "string",
        "unit_id": "string",
        "target": "string",
        "decided_at": "timestamp('UTC')",
        "revision": "string",
        "archive_sha256": "string",
        "selected_experiment": "string",
        "status": "string",
        "arm": "string",
        "assigned_weight": "int64",
    },
    "deliveries": {
        "study_id": "string",
        "event_id": "string",
        "unit_id": "string",
        "target": "string",
        "experiment": "string",
        "revision": "string",
        "delivered_arm": "string",
        "delivered_at": "timestamp('UTC')",
    },
    "outcomes": {
        "study_id": "string",
        "unit_id": "string",
        "metric": "string",
        "definition_sha256": "string",
        "window_start": "timestamp('UTC')",
        "window_end": "timestamp('UTC')",
        "value": "float64",
        "finalized_at": "timestamp('UTC')",
    },
}


@backend_fixture()
def warehouse(tmp_path):
    path = tmp_path / "overlap.duckdb"
    backend = ibis.duckdb.connect(path)
    fixture = json.loads(
        (Path(__file__).resolve().parents[1] / "fixtures/overlap/contract_v1.json").read_text()
    )
    for role, fields in _SCHEMAS.items():
        rows = [
            {
                key: datetime.fromisoformat(value)
                if value is not None and fields[key].startswith("timestamp")
                else value
                for key, value in row.items()
            }
            for row in fixture["external"][role]
        ]
        schema = ibis.schema(fields)
        backend.create_table(
            role, ibis.memtable(rows, schema=schema) if rows else None, schema=schema
        )
    bindings = {role: backend.table(role, database=("overlap", "main")) for role in _SCHEMAS}
    plan = OverlapPlan.model_validate(fixture["evidence"]["plan"])
    template = OverlapCapture.model_validate(fixture["evidence"]["capture"])
    yield backend, path, plan, template, bindings, fixture["evidence"]
    backend.disconnect()


def test_native_encoding_preserves_unicode_and_embedded_nulls(warehouse):
    backend, *_ = warehouse
    value = "雪\x00'; DROP TABLE decisions; --"
    query = exp.select(
        exp.Encode(
            this=exp.Literal.string(value),
            charset=exp.Literal.string("utf-8"),
        )
    )
    actual = overlap_query._execute_sql(backend.con, backend, query).fetchone()
    assert actual == (value.encode("utf-8"),)


def test_mixed_ascii_case_uses_the_same_source_identity(warehouse):
    backend, _, plan, template, bindings, _ = warehouse
    capture = bind_overlap_warehouse(plan, capture=template, **bindings)
    aliases = {
        **bindings,
        "roster": backend.table("RoSTer", database=("OVERLAP", "MaIn")),
        "decisions": backend.table("DECISIONS", database=("OverLap", "MAIN")),
    }
    assert bind_overlap_warehouse(plan, capture=template, **aliases) == capture
    assert capture_overlap_warehouse(plan, capture=capture, **aliases).target_count == 2


def test_catalog_collation_check_distinguishes_ddl_syntax_from_quoted_text(warehouse):
    backend, _, plan, template, bindings, _ = warehouse
    backend.raw_sql(
        """CREATE TABLE "input COLLATE label" AS SELECT * FROM roster;
        CREATE TABLE collated_roster (unit_id VARCHAR COLLATE NOCASE);
        CREATE TABLE checked_delivery (
            study_id VARCHAR, event_id VARCHAR CHECK(event_id <> ' COLLATE '),
            unit_id VARCHAR, target VARCHAR, experiment VARCHAR, revision VARCHAR,
            delivered_arm VARCHAR, delivered_at TIMESTAMPTZ
        )"""
    )
    qualified = {
        **bindings,
        "roster": backend.table("input COLLATE label", database=("overlap", "main")),
        "deliveries": backend.table("checked_delivery", database=("overlap", "main")),
    }
    capture = bind_overlap_warehouse(plan, capture=template, **qualified)
    assert capture_overlap_warehouse(plan, capture=capture, **qualified).target_count == 2
    rejected = {
        **qualified,
        "roster": backend.table("collated_roster", database=("overlap", "main")),
    }
    with pytest.raises(CodedError) as caught:
        bind_overlap_warehouse(plan, capture=template, **rejected)
    assert dict(caught.value.context) == {"role": "snapshot", "reason": "unbound_generation"}


def test_text_identities_with_nul_round_trip_through_capture(warehouse):
    backend, _, plan, template, bindings, _ = warehouse
    study, target, experiment, revision, on, metric = (
        "study\0one",
        "target\0a",
        "experiment\0a",
        "revision\0a",
        "arm\0on",
        "metric\0orders",
    )
    a = plan.a.model_copy(
        update={"target": target, "experiment": experiment, "revision": revision, "on": on}
    )
    changed_metric = plan.metrics[0].model_copy(update={"name": metric})
    claims = tuple(
        claim.model_copy(update={"metric": metric}) if claim.metric == "orders" else claim
        for claim in plan.claims
    )
    plan = plan.model_copy(
        update={
            "study_id": study,
            "a": a,
            "metrics": (changed_metric, plan.metrics[1]),
            "claims": claims,
        }
    )
    template = template.model_copy(update={"law_sha256": plan.law_sha256})
    for table in ("roster", "decisions", "outcomes"):
        backend.raw_sql(f"UPDATE {table} SET study_id=?", parameters=(study,))
    backend.raw_sql(
        """UPDATE decisions SET target=?, selected_experiment=?, revision=?,
            arm=CASE arm WHEN 'on' THEN ? ELSE arm END WHERE target='target-a'""",
        parameters=(target, experiment, revision, on),
    )
    backend.raw_sql("UPDATE outcomes SET metric=? WHERE metric='orders'", parameters=(metric,))
    backend.raw_sql(
        """INSERT INTO deliveries VALUES (?, 'a1', '001', ?, ?, ?, ?,
            TIMESTAMPTZ '2026-01-01 00:00:04+00')""",
        parameters=(study, target, experiment, revision, on),
    )
    capture = bind_overlap_warehouse(plan, capture=template, **bindings)
    evidence = capture_overlap_warehouse(plan, capture=capture, **bindings)
    assert (evidence.cells[1].metric, evidence.cells[1].anchor) == (metric, 14.0)
    assert evidence.delivery_counts[2].n_matching == 1


def test_common_entry_duckdb_fixture(warehouse):
    backend, _, plan, template, bindings, expected = warehouse
    backend.raw_sql(
        """INSERT INTO decisions SELECT * REPLACE ('unrelated-study' AS study_id,
            'wrong-revision' AS revision, 'off' AS arm) FROM decisions;
        INSERT INTO deliveries VALUES
            ('common-entry-v1', 'a1', '001', 'target-a', 'experiment-a', 'rev-a',
             'on', TIMESTAMPTZ '2026-01-01 00:00:04+00'),
            ('common-entry-v1', 'a2', '001', 'target-a', 'experiment-a', 'rev-a',
             'on', TIMESTAMPTZ '2026-01-01 00:00:04+00'),
            ('common-entry-v1', 'a3', '001', 'target-a', 'unregistered', 'rev-a',
             'off', TIMESTAMPTZ '2026-01-01 00:00:04+00'),
            ('common-entry-v1', 'z1', '001', 'elsewhere', 'unregistered', 'rev-a',
             'off', TIMESTAMPTZ '2026-01-01 00:00:04+00'),
            ('common-entry-v1', 'b1', '001', 'target-b', 'experiment-b', 'wrong-revision',
             'off', TIMESTAMPTZ '2026-01-01 00:00:04+00'),
            ('common-entry-v1', 'b2', 'x', 'target-b', 'experiment-b', 'rev-b',
             'off', TIMESTAMPTZ '2026-01-01 00:00:04+00')"""
    )
    capture = bind_overlap_warehouse(plan, capture=template, **bindings)
    evidence = capture_overlap_warehouse(plan, capture=capture, **bindings)
    assert evidence.ingress == "warehouse"
    assert evidence.eligibility_counts == tuple(expected["eligibility_counts"])
    assert evidence.gate_counts == tuple(expected["gate_counts"])
    for cell, saved in zip(evidence.cells, expected["cells"], strict=True):
        assert {key: getattr(cell, key) for key in saved if key != "mean_delta"} == {
            key: value for key, value in saved.items() if key != "mean_delta"
        }
        if saved["anchor"] is not None:
            assert cell.mean_fraction() == Fraction(saved["anchor"]) + Fraction(saved["mean_delta"])
    deliveries = [row.model_dump() for row in evidence.delivery_counts]
    expected["delivery_counts"][2].update(n_without_delivery=0, n_matching=2, n_inconsistent=1)
    expected["delivery_counts"][3].update(n_without_delivery=0, n_inconsistent=1)
    assert deliveries == expected["delivery_counts"]


def _seed_legacy_variation(backend):
    backend.raw_sql("""
        INSERT INTO roster SELECT roster.* REPLACE (id AS unit_id)
            FROM roster, (VALUES ('first'), ('second'), ('third')) AS ids(id)
            WHERE unit_id='001';
        INSERT INTO decisions SELECT decisions.* REPLACE (id AS unit_id)
            FROM decisions, (VALUES ('first'), ('second'), ('third')) AS ids(id)
            WHERE unit_id='001';
        UPDATE outcomes SET value=0 WHERE unit_id='001' AND metric='orders';
        INSERT INTO outcomes SELECT outcomes.* REPLACE (id AS unit_id,
            CASE WHEN metric='orders' THEN amount ELSE value END AS value)
            FROM outcomes, (VALUES ('first', 1::DOUBLE), ('second', 1e16), ('third', 2))
                 AS inputs(id, amount)
            WHERE unit_id='001';
        CREATE TEMP TABLE same_outcomes AS SELECT * FROM outcomes;
        """)


def test_mean_cell_moments_do_not_depend_on_warehouse_row_order(warehouse):
    backend, _, plan, template, bindings, _ = warehouse
    _seed_legacy_variation(backend)

    def capture_in_order(order):
        backend.raw_sql("DELETE FROM outcomes")
        backend.raw_sql(
            f"INSERT INTO outcomes SELECT * FROM same_outcomes ORDER BY unit_id {order}"
        )
        capture = bind_overlap_warehouse(plan, capture=template, **bindings)
        return capture_overlap_warehouse(plan, capture=capture, **bindings)

    before = capture_in_order("ASC")
    after = capture_in_order("DESC")
    orders = next(cell for cell in before.cells if cell.metric == "orders" and cell.cell == "10")
    assert orders.n_observed == 4
    values = [Fraction(value) for value in (0, 1, 1e16, 2)]
    mean = sum(values) / len(values)
    assert orders.mean_fraction() == mean
    assert orders.m2 == float(sum((value - mean) ** 2 for value in values))
    assert before.evidence_sha256 == after.evidence_sha256


def test_delivery_at_or_after_window_end_does_not_count(warehouse):
    backend, _, plan, template, bindings, expected = warehouse
    backend.raw_sql(
        """INSERT INTO deliveries VALUES
            ('common-entry-v1', 'end', '001', 'target-a', 'experiment-a', 'rev-a',
             'on', TIMESTAMPTZ '2026-01-01 00:00:10+00'),
            ('common-entry-v1', 'after-end', '1', 'target-b', 'experiment-b', 'wrong-revision',
             'off', TIMESTAMPTZ '2026-01-01 00:00:10.5+00')"""
    )
    capture = bind_overlap_warehouse(plan, capture=template, **bindings)
    evidence = capture_overlap_warehouse(plan, capture=capture, **bindings)
    assert [row.model_dump() for row in evidence.delivery_counts] == expected["delivery_counts"]


def test_both_eligibility_times_must_precede_a_focal_delivery_without_attempts(warehouse):
    backend, _, plan, template, bindings, _ = warehouse
    backend.raw_sql(
        """UPDATE roster SET eligible_b=FALSE,
            eligibility_at_a=TIMESTAMPTZ '2026-01-01 00:00:03.000001+00',
            eligibility_at_b=TIMESTAMPTZ '2026-01-01 00:00:03.000001+00' WHERE unit_id='x';
        DELETE FROM decisions WHERE unit_id='x';
        INSERT INTO deliveries VALUES
            ('common-entry-v1', 'at-eligibility', 'x', 'target-a', 'experiment-a', 'rev-a',
             'on', TIMESTAMPTZ '2026-01-01 00:00:03.000001+00')"""
    )
    capture = bind_overlap_warehouse(plan, capture=template, **bindings)
    with pytest.raises(CodedError) as caught:
        capture_overlap_warehouse(plan, capture=capture, **bindings)
    assert caught.value.code == "overlap.evidence.invalid"
    assert dict(caught.value.context) == {
        "role": "deliveries",
        "reason": "eligibility_not_before_delivery",
        "count": 1,
    }


def test_standalone_sdk_refuses_layer_only_dispositions(warehouse):
    backend, _, plan, template, bindings, _ = warehouse
    digest = "6f4b58f9ca7c00ddde42717a64210a36a93c36a83a4fc940c0dacc25e3480d32"
    law = plan.law.model_copy(
        update={
            "origin": "sdk_v1",
            "gate_basis": "common_entry_archived_draws",
            "rule_source_id": "increment.assignment.protocol-v1",
            "rule_version": "1",
            "archive_sha256": (digest, digest),
        }
    )
    a = plan.a.model_copy(update={"target": "A", "experiment": "A", "revision": "archive-v1"})
    b = plan.b.model_copy(
        update={
            "target": "B",
            "experiment": "B",
            "revision": "archive-v1",
            "off_weight": 7500,
            "on_weight": 2500,
        }
    )
    plan = plan.model_copy(update={"a": a, "b": b, "law": law})
    template = template.model_copy(
        update={
            "origin": "sdk_v1",
            "law_sha256": plan.law_sha256,
            "archive_sha256": (digest, digest),
        }
    )
    backend.raw_sql(
        """UPDATE decisions SET
            target=CASE target WHEN 'target-a' THEN 'A' ELSE 'B' END,
            selected_experiment=CASE target WHEN 'target-a' THEN 'A' ELSE 'B' END,
            revision=?, archive_sha256=?,
            assigned_weight=CASE assigned_weight WHEN 3 THEN 7500 WHEN 1 THEN 2500
                            ELSE assigned_weight END""",
        parameters=("archive-v1", digest),
    )
    backend.raw_sql(
        """UPDATE decisions SET status='unallocated',
            selected_experiment=NULL, arm=NULL, assigned_weight=NULL
            WHERE unit_id='001' AND target='A';
        UPDATE decisions SET selected_experiment='sibling' WHERE unit_id='1' AND target='B'"""
    )
    capture = bind_overlap_warehouse(plan, capture=template, **bindings)
    with pytest.raises(CodedError) as caught:
        capture_overlap_warehouse(plan, capture=capture, **bindings)
    assert caught.value.code == "overlap.evidence.invalid"
    assert dict(caught.value.context) == {
        "role": "decisions",
        "reason": "invalid_disposition",
        "count": 2,
    }


def _install_groups(backend, plan, bindings, groups):
    original = {role: backend.to_pyarrow(table) for role, table in bindings.items()}
    templates = {role: table.to_pylist() for role, table in original.items()}
    rows = {role: [] for role in bindings}
    for cell, values in zip(CELL_IDS, groups, strict=True):
        for index, pair in enumerate(values):
            unit = f"{cell}-{index}"
            rows["roster"].append({**templates["roster"][0], "unit_id": unit})
            for factor, template, bit in zip(
                (plan.a, plan.b), templates["decisions"][:2], cell, strict=True
            ):
                rows["decisions"].append(
                    {
                        **template,
                        "unit_id": unit,
                        "arm": factor.on if bit == "1" else factor.off,
                        "assigned_weight": factor.on_weight if bit == "1" else factor.off_weight,
                    }
                )
            for template, value in zip(
                (templates["outcomes"][0], templates["outcomes"][3]), pair, strict=True
            ):
                rows["outcomes"].append({**template, "unit_id": unit, "value": value})
    frames = {
        role: pa.Table.from_pylist(rows[role], schema=table.schema)
        for role, table in original.items()
    }
    for role, table in frames.items():
        backend.create_table(role, table, overwrite=True)
    return frames


@pytest.mark.parametrize(
    "values",
    [
        [-1.0, 1.0, 0.01] * 10,
        [-1e16, 1e16, 1.0, 0.0],
        [1e16, math.nextafter(1e16, math.inf)],
        [1e160, math.nextafter(1e160, math.inf)],
    ],
    ids=["signed", "large-cancellation", "adjacent", "raw-square-overflow"],
)
def test_exact_moments_and_binary_counts_match_frame_and_planning(warehouse, values):
    backend, _, plan, template, bindings, _ = warehouse
    support = [(value, float(value == min(values))) for value in sorted(set(values))]
    frequencies = {
        2: ((13, 8), (30, 37), (5, 5), (7, 15)),
        3: ((10, 5, 6), (21, 24, 22), (1, 4, 5), (14, 5, 3)),
        4: ((8, 4, 4, 5), (18, 11, 17, 21), (7, 1, 1, 1), (6, 3, 6, 7)),
    }[len(support)]
    groups = [
        [pair for pair, count in zip(support, counts, strict=True) for _ in range(count)]
        for counts in frequencies
    ]
    inputs = {
        cell: pa.table(
            {"orders": values, "complaint": [float(value == min(values)) for value in values]}
        )
        for cell in CELL_IDS
    }
    draw = next(
        prepare_overlap_scenario(plan, n_target=120, cell_outcomes=inputs).draws(
            replications=1, seed=718
        )
    )
    frames = _install_groups(backend, plan, bindings, groups)
    capture = bind_overlap_warehouse(plan, capture=template, **bindings)
    evidence = capture_overlap_warehouse(plan, capture=capture, **bindings)
    for column in (0, 1):
        for cell, group in zip(evidence.cells[column * 4 : (column + 1) * 4], groups, strict=True):
            exact = [Fraction(pair[column]) for pair in group]
            mean = sum(exact) / len(exact)
            assert cell.mean_fraction() == mean
            assert cell.m2 == float(sum((value - mean) ** 2 for value in exact))
    assert evidence.cells == capture_overlap_frame(plan, capture=capture, **frames).cells
    assert evidence.cells == draw.cells
    assert evidence.format == 2 and draw.counts == (21, 67, 10, 22)


def test_query_refuses_underflowing_and_overflowing_centered_variation(warehouse):
    backend, _, plan, template, bindings, _ = warehouse
    for values in ([0.0, 2**-1074], [-np.finfo(float).max, np.finfo(float).max]):
        _install_groups(backend, plan, bindings, [[(value, 0.0) for value in values]] * 4)
        capture = bind_overlap_warehouse(plan, capture=template, **bindings)
        with pytest.raises(CodedError) as caught:
            capture_overlap_warehouse(plan, capture=capture, **bindings)
        assert caught.value.code == "overlap.numeric.range"
        assert caught.value.context == {"metric": "orders", "quantity": "m2"}


def test_missing_and_pending_outcomes_do_not_shrink_the_cells(warehouse):
    backend, _, plan, template, bindings, _ = warehouse
    backend.raw_sql(
        """UPDATE outcomes SET finalized_at=NULL WHERE unit_id='001' AND metric='orders';
        DELETE FROM outcomes WHERE unit_id='1' AND metric='orders'"""
    )
    capture = bind_overlap_warehouse(plan, capture=template, **bindings)
    evidence = capture_overlap_warehouse(plan, capture=capture, **bindings)
    pending, missing = evidence.cells[1:3]
    assert (pending.n_assigned, pending.n_observed, pending.n_pending, pending.anchor) == (
        1,
        0,
        1,
        None,
    )
    assert (missing.n_assigned, missing.n_observed, missing.n_missing, missing.anchor) == (
        1,
        0,
        1,
        None,
    )


def test_guaranteed_admission_refuses_a_negative_gate_even_for_the_enrolled_target(warehouse):
    backend, _, plan, template, bindings, _ = warehouse
    plan = plan.model_copy(update={"target": "jointly_eligible_and_enrolled"})
    backend.raw_sql(
        """UPDATE roster SET gate_b=FALSE WHERE eligible_a AND eligible_b;
        UPDATE decisions SET status='not_enrolled', arm=NULL, assigned_weight=NULL
        WHERE unit_id IN ('001', '1') AND target='target-b'"""
    )
    capture = bind_overlap_warehouse(plan, capture=template, **bindings)
    with pytest.raises(CodedError) as caught:
        capture_overlap_warehouse(plan, capture=capture, **bindings)
    assert caught.value.code == "overlap.evidence.invalid"
    assert dict(caught.value.context) == {
        "role": "decisions",
        "reason": "admission_count_mismatch",
        "count": 2,
    }


@pytest.mark.parametrize(
    ("sql", "code", "context"),
    [
        (
            "DELETE FROM decisions WHERE unit_id='001' AND target='target-b'",
            "evidence.assignment.invalid",
            {"reason": "missing_decision", "details": ("B", 1)},
        ),
        (
            "UPDATE roster SET eligibility_at_b='2026-01-01 00:00:01+00' WHERE unit_id='001'",
            "overlap.evidence.invalid",
            {"role": "roster", "reason": "eligibility_not_before_either_decision", "count": 1},
        ),
        (
            "UPDATE decisions SET revision='unverified revision' WHERE target='target-b'",
            "overlap.evidence.invalid",
            {"role": "decisions", "reason": "revision_mismatch", "count": 3},
        ),
    ],
)
def test_bad_joins_have_frame_codes(warehouse, sql, code, context):
    backend, _, plan, template, bindings, _ = warehouse
    backend.raw_sql(sql)
    capture = bind_overlap_warehouse(plan, capture=template, **bindings)
    with pytest.raises(CodedError) as caught:
        capture_overlap_warehouse(plan, capture=capture, **bindings)
    assert caught.value.code == code
    assert dict(caught.value.context) == context


class _CursorCensus:
    def __init__(self, cursor, executed, fetched):
        self._cursor = cursor
        self._executed = executed
        self._fetched = fetched
        self._sql = ""

    def __enter__(self):
        self._cursor.__enter__()
        return self

    def __exit__(self, *args):
        return self._cursor.__exit__(*args)

    def execute(self, sql, parameters=None):
        self._sql = sql
        self._cursor.execute(sql, parameters)
        if self._cursor.description:
            self._executed(self._columns())
        return self

    def _columns(self):
        return tuple(col[0] for col in self._cursor.description)

    def fetchall(self):
        rows = self._cursor.fetchall()
        self._fetched(self._columns(), rows, self._sql)
        return rows

    def __getattr__(self, key):
        return getattr(self._cursor, key)


def _instrument(backend, monkeypatch, *, executed=lambda _: None, fetched=lambda *_: None):
    def cursor():
        return _CursorCensus(real.cursor(), executed, fetched)

    real = backend.con
    monkeypatch.setattr(backend, "con", _CursorCensus(real, executed, fetched))
    monkeypatch.setattr(backend.con, "cursor", cursor, raising=False)
    return real


def _assert_census_bins(columns, rows, n):
    bins = [dict(zip(columns, row, strict=True)) for row in rows if row[0] == 3]
    fields = ("signed_sum", "square_low", "square_cross", "square_high")
    for row in bins:
        assert type(row["exponent"]) is int
        for field in fields:
            value = row[field]
            assert isinstance(value, str) and str(int(value)) == value
            assert len(value.removeprefix("-")) <= 33
    if bins:
        (row,) = (row for row in bins if (row["metric"], row["cell"]) == ("orders", "10"))
        assert row["exponent"] == -52
        assert tuple(int(row[field]) for field in fields) == (
            n * (2**52 + 1),
            n,
            n * 2**27,
            n * 2**52,
        )


def test_query_egress_is_aggregate_only(warehouse, monkeypatch):
    backend, _, plan, template, bindings, _ = warehouse
    executed = []
    materialized = []
    expected_n = 1

    def record(columns, rows, sql):
        if "column_name" in columns:
            assert len(rows) <= 11
        elif "section" in columns:
            allowed = {
                "section",
                "cell",
                "factor",
                "metric",
                "n_without_delivery",
                "n_inconsistent",
                "n_matching",
                "n_assigned",
                "n_observed",
                "n_pending",
                "n_success",
                "anchor",
                "exponent",
                "signed_sum",
                "square_low",
                "square_cross",
                "square_high",
                *(f"version_{role}" for role in _SCHEMAS),
                *(f"violation_{i}" for i in range(37)),
                *(f"gate_{i}" for i in range(25)),
                *(f"eligibility_{cell}" for cell in ("00", "10", "01", "11")),
            }
            assert set(columns) <= allowed
            continuous = sum(metric.kind == "mean" for metric in plan.metrics)
            assert len(rows) <= 1 + 10 + 4 * len(plan.metrics) + 8184 * continuous
            _assert_census_bins(columns, rows, expected_n)
            assert all(
                value is None or isinstance(value, (int, str, float))
                for row in rows
                for value in row
            )
            query = sqlglot.parse_one(sql, dialect="duckdb")
            assert not list(query.find_all(exp.ArrayAgg))
            assert all(node.sql_name() != "LIST" for node in query.find_all(exp.Func))
            groups = len(list(query.find_all(exp.Group)))
            joins = sorted(
                {
                    " ".join(filter(None, (join.side, join.kind))) or "INNER"
                    for join in query.find_all(exp.Join)
                }
            )
            materialized.append((len(rows), len(columns), groups, joins))
        else:
            assert set(columns) == {f"version_{role}" for role in _SCHEMAS}
            assert len(rows) == 1

    real = _instrument(backend, monkeypatch, executed=executed.append, fetched=record)
    real.execute(
        "UPDATE outcomes SET value=? WHERE unit_id='001' AND metric='orders'",
        (math.nextafter(1.0, 2.0),),
    )
    for units in (3, 1003):
        expected_n = 1 if units == 3 else 1001
        if units > 3:
            real.execute(
                """INSERT INTO roster SELECT roster.* REPLACE (concat('private-', i) AS unit_id)
                FROM roster CROSS JOIN range(1000) AS n(i) WHERE unit_id='001';
                INSERT INTO decisions SELECT decisions.* REPLACE (concat('private-', i) AS unit_id)
                FROM decisions CROSS JOIN range(1000) AS n(i) WHERE unit_id='001';
                INSERT INTO outcomes SELECT outcomes.* REPLACE (concat('private-', i) AS unit_id)
                FROM outcomes CROSS JOIN range(1000) AS n(i) WHERE unit_id='001'"""
            )
        capture = bind_overlap_warehouse(plan, capture=template, **bindings)
        assert (
            capture_overlap_warehouse(plan, capture=capture, **bindings).target_count
            == expected_n + 1
        )
        print(
            f"DuckDB {duckdb.__version__}, Ibis {ibis.__version__}, {units} units: {materialized[-1]}"
        )
    assert materialized[0] == materialized[1]
    assert materialized[0][0] == 11

    real.execute("INSERT INTO roster SELECT * FROM roster WHERE unit_id='private-826'")
    capture = bind_overlap_warehouse(plan, capture=template, **bindings)
    with pytest.raises(CodedError) as caught:
        capture_overlap_warehouse(plan, capture=capture, **bindings)
    assert dict(caught.value.context) == {"role": "roster", "reason": "duplicate_key", "count": 1}
    assert "private-826" not in repr(caught.value)
    assert caught.value.__context__ is None
    assert caught.value.__cause__ is None
    real.execute(
        """DELETE FROM roster WHERE rowid=(SELECT max(rowid) FROM roster WHERE unit_id='private-826');
        UPDATE outcomes SET value='NaN'::DOUBLE WHERE unit_id='001' AND metric='orders'"""
    )
    capture = bind_overlap_warehouse(plan, capture=template, **bindings)
    with pytest.raises(CodedError) as nonfinite:
        capture_overlap_warehouse(plan, capture=capture, **bindings)
    assert nonfinite.value.context == {"role": "outcomes", "reason": "invalid_value", "count": 1}
    assert sum("section" in columns for columns in executed) == 4
    assert all("unit_id" not in columns and "event_id" not in columns for columns in executed)
    assert materialized[2][0] == materialized[3][0] == 1
    print(f"DuckDB {duckdb.__version__}, Ibis {ibis.__version__}, duplicate: {materialized[2]}")


def test_same_capture_used_for_checks_and_reduction(warehouse, monkeypatch):
    backend, _, plan, template, bindings, _ = warehouse
    capture = bind_overlap_warehouse(plan, capture=template, **bindings)
    with backend.con.cursor() as writer:
        statements = []

        def write_before_statement(columns, _rows, _sql):
            if "column_name" in columns:
                statements.append(columns)
                if len(statements) == 4:
                    writer.execute("UPDATE outcomes SET value=99 WHERE metric='orders'")

        with monkeypatch.context() as patch:
            _instrument(backend, patch, fetched=write_before_statement)
            original = capture_overlap_warehouse(plan, capture=capture, **bindings)
        assert len(statements) == 4
        assert original.cells[1].anchor == 14.0
        with pytest.raises(CodedError) as caught:
            capture_overlap_warehouse(plan, capture=capture, **bindings)
        assert caught.value.code == "overlap.capture.invalid"
        assert dict(caught.value.context) == {"role": "snapshot", "reason": "unbound_generation"}


def test_source_locator_and_native_snapshot_are_required(warehouse, monkeypatch):
    backend, _, plan, template, bindings, _ = warehouse
    backend.raw_sql(
        """CREATE TABLE roster_other AS SELECT * FROM roster;
        CREATE VIEW roster_view AS SELECT * FROM roster;
        CREATE TABLE roster_volatile (
            study_id VARCHAR, unit_id VARCHAR, entry_at TIMESTAMPTZ,
            eligible_a BOOLEAN GENERATED ALWAYS AS (random() > 0.5),
            eligible_b BOOLEAN, eligibility_at_a TIMESTAMPTZ, eligibility_at_b TIMESTAMPTZ,
            gate_a BOOLEAN, gate_b BOOLEAN, gate_at_a TIMESTAMPTZ, gate_at_b TIMESTAMPTZ
        )"""
    )
    capture = bind_overlap_warehouse(plan, capture=template, **bindings)
    executed = []
    _instrument(backend, monkeypatch, executed=executed.append)
    for table in ("roster_other", "roster_view"):
        changed = {**bindings, "roster": backend.table(table, database=("overlap", "main"))}
        with pytest.raises(CodedError) as caught:
            capture_overlap_warehouse(plan, capture=capture, **changed)
        assert caught.value.code == "overlap.capture.invalid"
        assert dict(caught.value.context) == {"role": "snapshot", "reason": "unbound_generation"}
    assert not any("section" in cols for cols in executed)
    volatile = {
        **bindings,
        "roster": backend.table("roster_volatile", database=("overlap", "main")),
    }
    with pytest.raises(CodedError) as caught:
        bind_overlap_warehouse(plan, capture=template, **volatile)
    assert dict(caught.value.context) == {"role": "snapshot", "reason": "unbound_generation"}


def test_float_parts_match_pinned_binary64_bits(warehouse):
    backend, *_ = warehouse
    fixture = json.loads(
        (Path(__file__).parents[1] / "fixtures/artifact_float64_cases.json").read_text()
    )
    values, expected = [], []
    for case in fixture["cases"]:
        bits = int(case["bits"], 16)
        stored_exponent = (bits >> 52) & 0x7FF
        if stored_exponent == 0x7FF:
            continue
        significand = bits & (2**52 - 1)
        if stored_exponent:
            significand |= 2**52
        if bits >> 63:
            significand = -significand
        exponent = stored_exponent - 1075 if stored_exponent else -1074
        values.append(struct.unpack(">d", bytes.fromhex(case["bits"]))[0])
        expected.append((significand, exponent if significand else 0))
    source = backend.create_table("float_parts", pa.table({"value": values}))
    significand, exponent = artifact_float.float64_parts(source.value)
    actual = backend.to_pyarrow(source.select(significand=significand, exponent=exponent))
    assert all(type(value) is int for row in actual.to_pylist() for value in row.values())
    assert [(row["significand"], row["exponent"]) for row in actual.to_pylist()] == expected


def test_private_replay_retains_frozen_v1_moments_and_checks_pinned_receipt(warehouse):
    backend, _, plan, template, bindings, expected = warehouse
    _seed_legacy_variation(backend)
    capture = bind_overlap_warehouse(plan, capture=template, **bindings)
    raw = copy.deepcopy(expected)
    raw.pop("evidence_sha256")
    raw.update(ingress="warehouse", capture=capture.model_dump(mode="json"))
    raw["eligibility_counts"][3] = raw["gate_counts"][0] = 5
    raw["cells"][1].update(
        n_assigned=4,
        n_observed=4,
        anchor=0.0,
        mean_delta=2500000000000001.0,
        m2=7.499999999999999e31,
    )
    raw["cells"][5].update(n_assigned=4, n_observed=4)
    for row in raw["delivery_counts"][2:4]:
        row["n_without_delivery"] = 4
    legacy = overlap_query.OverlapEvidence.model_validate(raw)
    wire = legacy.to_json()
    restored = overlap_query.OverlapEvidence.from_json(wire, expected_sha256=legacy.evidence_sha256)
    assert overlap_query._replay_overlap_warehouse(restored, **bindings).to_json() == wire
    exact = capture_overlap_warehouse(plan, capture=capture, **bindings)
    assert exact.format == 2 and isinstance(exact.cells[1], OverlapMomentCell)
    assert exact.cells[1].mean_fraction() == Fraction(10**16 + 3, 4)
    assert exact.cells[1].mean_fraction() != restored.cells[1].mean_fraction()
    assert overlap_query._replay_overlap_warehouse(exact, **bindings).to_json() == exact.to_json()
    raw["cells"][1]["anchor"] = 1.0
    damaged = overlap_query.OverlapEvidence.model_validate(raw)
    with pytest.raises(CodedError) as mismatch:
        overlap_query._replay_overlap_warehouse(damaged, **bindings)
    assert mismatch.value.context == {"field": "evidence_sha256", "reason": "digest_mismatch"}
    backend.raw_sql("UPDATE outcomes SET value=101 WHERE unit_id='x' AND metric='orders'")
    with pytest.raises(CodedError) as changed:
        overlap_query._replay_overlap_warehouse(restored, **bindings)
    assert changed.value.context == {"role": "snapshot", "reason": "unbound_generation"}
