"""Assignment identity conformance: legacy row oracle against the private SQL projection.

The legacy oracle reproduces the native collector's per-version reduction. The projection
is compared as UTF-8 multisets on the proved DuckDB domain. Dtypes outside that domain are
named as uncovered, never skipped.
"""

from __future__ import annotations

import ibis
import pyarrow as pa
import pytest

from increment.errors import CapabilityError
from increment.query._assignment_identity import (
    project_assignment_identity,
    uncovered_reasons,
)
from integration.warehouse_execution._assignment_identity import (
    ROLES,
    IdentityCase,
    create_identity_table,
    drop_identity_table,
    legacy_wire_rows,
    run_assignment_identity_probe,
)
from tests._unit_boundary import backend_fixture

pytestmark = pytest.mark.integration


@backend_fixture()
def con():
    connection = ibis.duckdb.connect()
    yield connection
    connection.disconnect()


def test_assignment_identity_legacy_bigint_null_period_witness(con):
    case = IdentityCase(
        "witness_bigint_null",
        pa.string(),
        pa.int64(),
        [("exp", "u1", 1, 7, "A"), ("exp", "u2", 1, None, "B")],
    )
    table = create_identity_table(con, "w18_bigint_null", case)
    try:
        assert legacy_wire_rows(table, experiment="exp") == (
            ("exp", "u2", "1", "null", "B"),
            ("exp", "u1", "1", '"7"', "A"),
        )
    finally:
        drop_identity_table(con, "w18_bigint_null")


def test_assignment_identity_legacy_null_in_other_version_keeps_period_text(con):
    case = IdentityCase(
        "witness_other_version",
        pa.string(),
        pa.int64(),
        [("exp", "u1", 1, 7, "A"), ("exp", "u2", 2, None, "B")],
    )
    table = create_identity_table(con, "w18_other_version", case)
    try:
        assert legacy_wire_rows(table, experiment="exp") == (
            ("exp", "u1", "1", '"7"', "A"),
            ("exp", "u2", "2", "null", "B"),
        )
    finally:
        drop_identity_table(con, "w18_other_version")


def test_assignment_identity_large_integer_periods_stay_distinct(con):
    case = IdentityCase(
        "witness_large_integer",
        pa.string(),
        pa.int64(),
        [("exp", "u1", 1, 2**53, "A"), ("exp", "u2", 1, 2**53 + 1, "B")],
    )
    table = create_identity_table(con, "w18_large_integer", case)
    try:
        rows = legacy_wire_rows(table, experiment="exp")
        assert sorted(row[3] for row in rows) == ['"9007199254740992"', '"9007199254740993"']
    finally:
        drop_identity_table(con, "w18_large_integer")


def test_assignment_identity_probe_passes_on_duckdb(con):
    run_assignment_identity_probe(con)


def test_assignment_identity_uncovered_dtypes_are_named_not_skipped(con):
    case = IdentityCase(
        "uncovered_date_period",
        pa.string(),
        pa.date32(),
        [("exp", "u1", 1, None, "A")],
    )
    table = create_identity_table(con, "w18_uncovered_date", case)
    try:
        reasons = uncovered_reasons(table.schema(), ROLES)
        assert reasons, "a date period must be reported as uncovered"
        assert any("period" in reason for reason in reasons)
    finally:
        drop_identity_table(con, "w18_uncovered_date")


def test_uncovered_reasons_names_unsigned_version():
    schema = ibis.schema(
        {
            "experiment": "string",
            "unit": "string",
            "version": "uint64",
            "period": "string",
            "arm": "string",
        }
    )
    reasons = uncovered_reasons(schema, ROLES)
    assert any("version" in reason for reason in reasons)


def test_uncovered_reasons_names_absent_period_role():
    schema = ibis.schema(
        {"experiment": "string", "unit": "string", "version": "int64", "arm": "string"}
    )
    roles = {"experiment": "experiment", "unit": "unit", "version": "version", "arm": "arm"}
    assert len(uncovered_reasons(schema, roles)) == 1


def test_uncovered_reasons_names_absent_unit_role():
    schema = ibis.schema(
        {
            "experiment": "string",
            "cluster": "string",
            "version": "int64",
            "period": "string",
            "arm": "string",
        }
    )
    roles = {
        "experiment": "experiment",
        "cluster": "cluster",
        "version": "version",
        "period": "period",
        "arm": "arm",
    }
    reasons = uncovered_reasons(schema, roles)
    assert any("unit" in reason for reason in reasons)


def test_null_boolean_unit_projects_to_null_not_false(con):
    case = IdentityCase(
        "null_boolean_unit",
        pa.bool_(),
        pa.string(),
        [("exp", None, 1, "p", "A")],
    )
    table = create_identity_table(con, "w18_null_boolean_unit", case)
    try:
        frame = project_assignment_identity(table, experiment="exp", roles=ROLES).execute()
        assert len(frame) == 1
        assert frame["unit_id"].isna().all()
    finally:
        drop_identity_table(con, "w18_null_boolean_unit")


@pytest.mark.parametrize(
    ("column", "value", "arrow_type"),
    [
        ("version", 1.5, pa.float64()),
        ("arm", 1, pa.int64()),
        ("experiment", 1, pa.int64()),
    ],
)
def test_projection_refuses_unproved_dtypes_instead_of_casting(con, column, value, arrow_type):
    columns = {
        "experiment": pa.array(["exp"]),
        "unit": pa.array(["u1"]),
        "version": pa.array([1]),
        "period": pa.array(["p"]),
        "arm": pa.array(["A"]),
    }
    columns[column] = pa.array([value], type=arrow_type)
    name = f"w18_refuse_{column}"
    table = con.create_table(name, obj=pa.table(columns), overwrite=True)
    try:
        with pytest.raises(CapabilityError) as refused:
            project_assignment_identity(table, experiment="exp", roles=ROLES)
        assert refused.value.code == "query.assignment_identity.dtype_uncovered"
    finally:
        drop_identity_table(con, name)


def test_projection_refuses_when_unit_role_is_absent(con):
    case = IdentityCase("no_unit_role", pa.string(), pa.string(), [("exp", "u1", 1, "p", "A")])
    table = create_identity_table(con, "w18_no_unit_role", case)
    roles = {key: value for key, value in ROLES.items() if key != "unit"}
    try:
        with pytest.raises(CapabilityError) as refused:
            project_assignment_identity(table, experiment="exp", roles=roles)
        assert refused.value.code == "query.assignment_identity.dtype_uncovered"
    finally:
        drop_identity_table(con, "w18_no_unit_role")
