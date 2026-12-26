"""Snapshot of the public behaviour of unit-day artifacts in ``increment``.

Saved at commit 1c259b6eb (tag ``answer-key-2026-12-25``) as
``pilot/cases/artifacts_old.json.xz``; a path ending in ``.xz`` is written and read
compressed. Recording, comparing and the command line are shared with the other reference
scripts: ``_record.py`` beside this file.

    python artifacts_old.py write <path.json>    record every call's public output
    python artifacts_old.py compare <path>       recompute and print every difference; exit 1 if any
    python artifacts_old.py list                 print the call ids and what each exercises

``compare`` accepts ``--ignore-digests`` to skip fields whose saved and current values are
both opaque content digests (``sha256:...`` or a 64-hex string).

An artifact is published from warehouse definitions bound with ``increment.from_definitions``
on an in-memory DuckDB connection, stored by ``WarehouseArtifactStore`` in that same database
and read back with ``increment.from_unit_day_artifact``. Only public entry points are
imported: ``increment``, ``increment.artifacts``, ``increment.digest``, ``increment.workflows``,
``increment.query`` and ``increment.estimators``. Inputs are literal or seeded; the only files
are the definitions and exports written to a temporary directory.

A call that publishes is registered with ``acall``: its whole result, refusals included, is
passed through ``scrub`` with every reference published during the call. Each result is
recorded beside the definitions route's on the same warehouse (``agreement``): the columns
that differ by more than 1e-9 relative are named, the last-digit differences are not.

Three things are fixed by the script because today's package gives no public way to fix them:

* DuckDB runs on one thread (``SET threads=1``). With more, two runs of the same call differ
  in the last digit of a float, on the definitions route and the artifact route alike.
* Every publication draws a random artifact and generation identifier. ``scrub`` replaces
  them, the relation names and manifest digest built from them, by ``<artifact0>``,
  ``<generation0>`` and ``<manifest0>``.
* Result digests that follow those identifiers (``family_id``, ``identity_hash``,
  ``source_snapshot_id``, ``source_content_digest``, ``source_sha256`` of an exported
  evidence envelope, ``snapshot_id``) are recorded as
  ``<follows the generation>``; lists today's package orders by such a digest are sorted by
  their scrubbed content.

Run it with the working directory (or ``PYTHONPATH``) at the checkout to measure; the
package directory in use is printed on stderr and never recorded.
"""

from __future__ import annotations

import copy
import json
import math
import pickle
import re
import sys
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from typing import Any

import ibis
import pyarrow as pa
import pyarrow.parquet as pq

from increment import (
    Method,
    MetricSpec,
    View,
    from_definitions,
    from_frame,
    from_moments,
    from_unit_day_artifact,
    query,
    run,
    workflows,
)
from increment.artifacts import (
    ArtifactContext,
    ArtifactRelationRef,
    AssignmentCountsRequest,
    BaseRelations,
    BreakoutDimensionRequest,
    ClusterIdentityRequest,
    CupedPreperiodRequest,
    EncouragementUptakeRequest,
    FactorDimensionRequest,
    Freshness,
    MeasureManifest,
    RatioMetricMeasure,
    RelationLocator,
    SimpleMetricMeasure,
    SiteVolumeRequest,
    SourceSnapshotEvidence,
    TriggerMeasureStatsRequest,
    TriggerPopulationRequest,
    UnitCovariateLevelRequest,
    UnitCovariateRequest,
    UnitDayArtifactManifest,
    UnitDayArtifactRef,
    WarehouseArtifactStore,
    artifact_context,
    publish_unit_day_artifact,
    unit_day_artifact_extension_catalog,
)
from increment.digest import (
    DigestType,
    FieldSpec,
    canonical_json_bytes,
    canonical_row_bytes,
    canonical_rows_bytes,
    canonical_schema_bytes,
    content_sha256,
    context_sha256,
    digest_relation,
    extension_definition_sha256,
    extension_source_provenance_sha256,
    manifest_sha256,
    request_sha256,
    schema_sha256,
)

# The script is also executed from other directories, where its own is not on the path.
# The comparison tests read ``norm``, ``flatten`` and ``record`` from this module.
sys.path.append(str(Path(__file__).parent))
from _record import attempt, flatten, main, norm, raised, record, registry  # noqa: F401

CALLS, call = registry()


def table(cases: Mapping[str, Callable[[], Any]]) -> dict[str, Any]:
    """Each named sub-result, or the error it raised."""
    return {name: attempt(thunk) for name, thunk in cases.items()}


# --------------------------------------------------------------------------------------
# The canonical codec: increment.digest
# --------------------------------------------------------------------------------------

LEDGER_SCHEMA = (
    ("unit_id", "STRING"),
    ("ds", "DATE"),
    ("n_events", "INT64"),
    ("sum_value", "FLOAT64", True),
    ("seen_at", "TIMESTAMP_UTC_US", True),
    ("flag", "BOOLEAN"),
)
LEDGER_KEY = ("unit_id", "ds")


def ledger_rows() -> list[dict[str, Any]]:
    """Six literal rows covering every physical type, a NULL in each nullable field."""
    stamp = datetime(2025, 1, 10, 9, 30, 15, 123456, tzinfo=UTC)
    return [
        _ledger("u1", date(2025, 1, 10), 3, 12.5, stamp, True),
        _ledger("u1", date(2025, 1, 11), 1, None, stamp + timedelta(days=1), False),
        _ledger("u2", date(2025, 1, 10), 0, -0.0, None, False),
        _ledger("u10", date(2025, 1, 10), 2**53 + 1, 1e-300, stamp, True),
        _ledger("ü", date(1969, 12, 31), -7, 0.1 + 0.2, stamp, True),
        _ledger("", date(2025, 1, 10), 5, 3, datetime(1970, 1, 1, tzinfo=UTC), False),
    ]


def _ledger(unit: str, ds: date, n: int, total: Any, seen: Any, flag: bool) -> dict[str, Any]:  # noqa: FBT001
    return {
        "unit_id": unit,
        "ds": ds,
        "n_events": n,
        "sum_value": total,
        "seen_at": seen,
        "flag": flag,
    }


@dataclass(frozen=True)
class DeclaredField:
    """A field declaration that is neither a mapping nor a sequence: read by attribute."""

    name: str
    type: str
    nullable: bool = False


@call("digest.types", "DigestType tags, FieldSpec and the RelationDigests record")
def _() -> Any:
    relation = digest_relation("measure_stats", LEDGER_SCHEMA, ledger_rows()[:1])
    spec = FieldSpec("x", DigestType.FLOAT64, True)
    return {
        "tags": {tag.name: int(tag) for tag in DigestType},
        "field_spec": {"name": spec.name, "type_tag": spec.type_tag, "type": spec.type},
        "field_spec_default_nullable": FieldSpec("x", DigestType.STRING).nullable,
        "relation": relation,
        "as_dict": relation.as_dict(),
        "schema_digest": relation.schema_digest,
        "content_digest": relation.content_digest,
    }


@call("digest.schema.forms", "one schema declared six ways gives one byte string")
def _() -> Any:
    forms: dict[str, Any] = {
        "tuples": LEDGER_SCHEMA,
        "lists": [list(item) for item in LEDGER_SCHEMA],
        "field_specs": [
            FieldSpec(item[0], DigestType[item[1]], item[2] if len(item) == 3 else False)
            for item in LEDGER_SCHEMA
        ],
        "mappings_type": [
            {"name": item[0], "type": item[1], "nullable": len(item) == 3} for item in LEDGER_SCHEMA
        ],
        "mappings_type_tag": [
            {"name": item[0], "type_tag": int(DigestType[item[1]]), "nullable": len(item) == 3}
            for item in LEDGER_SCHEMA
        ],
        "mappings_dtype": [
            {"name": item[0], "dtype": item[1].lower(), "nullable": len(item) == 3}
            for item in LEDGER_SCHEMA
        ],
        "fields_key": {"fields": [list(item) for item in LEDGER_SCHEMA]},
        "attributes": [DeclaredField(item[0], item[1], len(item) == 3) for item in LEDGER_SCHEMA],
    }
    encoded = {
        name: attempt(lambda f=form: canonical_schema_bytes(f)) for name, form in forms.items()
    }
    return {
        "bytes": encoded["tuples"],
        "same_as_tuples": {name: value == encoded["tuples"] for name, value in encoded.items()},
        # A name-to-type mapping cannot say nullable, so its bytes differ.
        "name_to_type": attempt(
            lambda: canonical_schema_bytes({item[0]: item[1] for item in LEDGER_SCHEMA})
        ),
        "empty": attempt(lambda: canonical_schema_bytes(())),
        "empty_mapping": attempt(lambda: canonical_schema_bytes({})),
        "sha256": attempt(lambda: schema_sha256("measure_stats", LEDGER_SCHEMA)),
        "sha256_other_role": attempt(lambda: schema_sha256("exposures", LEDGER_SCHEMA)),
    }


@call("digest.schema.aliases", "every accepted spelling of a physical type, and its tag")
def _() -> Any:
    spellings = (
        "STRING VARCHAR TEXT CHAR UTF8 INT64 BIGINT INTEGER INT FLOAT64 DOUBLE REAL DATE "
        "TIMESTAMP_UTC_US TIMESTAMPTZ BOOLEAN BOOL"
    ).split() + ["TIMESTAMP WITH TIME ZONE", " varchar ", "Double", "timestamptz"]
    out = {name: attempt(lambda n=name: canonical_schema_bytes([("c", n)])) for name in spellings}
    out.update(
        {
            f"tag:{tag}": attempt(lambda t=tag: canonical_schema_bytes([("c", t)]))
            for tag in range(8)
        }
    )
    out["enum"] = attempt(lambda: canonical_schema_bytes([("c", DigestType.DATE)]))
    for name in ("FLOAT", "TIMESTAMP", "NULL", "DECIMAL", "", "bytes"):
        out[f"refused:{name}"] = attempt(lambda n=name: canonical_schema_bytes([("c", n)]))
    return out


@call("digest.row.types", "one row of every physical type, cell by cell")
def _() -> Any:
    rows = ledger_rows()
    return {
        "rows": [attempt(lambda r=row: canonical_row_bytes(LEDGER_SCHEMA, r)) for row in rows],
        "cells": {
            f"{name}:{index}": attempt(
                lambda f=field, r=row: canonical_row_bytes([f], {f[0]: r[f[0]]})
            )
            for index, row in enumerate(rows)
            for field in LEDGER_SCHEMA
            for name in [field[0]]
        },
        "extra_keys_ignored": attempt(
            lambda: (
                canonical_row_bytes(LEDGER_SCHEMA, {**rows[0], "other": 1})
                == canonical_row_bytes(LEDGER_SCHEMA, rows[0])
            )
        ),
        "dataclass_row_refused": attempt(
            lambda: canonical_row_bytes([("name", "STRING")], DeclaredField("a", "STRING"))
        ),
        # A model row is read by alias: the locator's ``schema_name`` is ``schema``.
        "model_row": attempt(
            lambda: canonical_row_bytes(
                [("schema", "STRING"), ("name", "STRING")],
                RelationLocator(schema_name="artifacts", name="relation"),
            )
        ),
        "model_row_by_field_name": attempt(
            lambda: canonical_row_bytes(
                [("schema_name", "STRING"), ("name", "STRING")],
                RelationLocator(schema_name="artifacts", name="relation"),
            )
        ),
    }


def _cell(kind: str, value: Any, nullable: bool = False) -> Any:  # noqa: FBT001, FBT002
    return attempt(lambda: canonical_row_bytes([("c", kind, nullable)], {"c": value}))


@call(
    "digest.row.float_edges", "FLOAT64 cells: zeros, subnormals, extremes, integers given as floats"
)
def _() -> Any:
    values = {
        "zero": 0.0,
        "negative_zero": -0.0,
        "smallest_subnormal": 5e-324,
        "smallest_normal": 2.2250738585072014e-308,
        "largest": 1.7976931348623157e308,
        "negative_largest": -1.7976931348623157e308,
        "one_third": 1 / 3,
        "sum_of_tenths": 0.1 + 0.2,
        "integer": 3,
        "integer_2**53": 2**53,
        "integer_2**53+1": 2**53 + 1,
        "float_2**53+2": float(2**53 + 2),
        "integer_10**308": 10**308,
        "integer_10**400": 10**400,
        "nan": math.nan,
        "infinity": math.inf,
        "negative_infinity": -math.inf,
        "decimal": Decimal("1.5"),
        "bool": True,
        "text": "1.5",
    }
    return {name: _cell("FLOAT64", value) for name, value in values.items()}


@call("digest.row.int_edges", "INT64 cells at the signed 64-bit ends and next to 2**53")
def _() -> Any:
    values = {
        "zero": 0,
        "minus_one": -1,
        "2**53-1": 2**53 - 1,
        "2**53": 2**53,
        "2**53+1": 2**53 + 1,
        "2**63-1": 2**63 - 1,
        "-2**63": -(2**63),
        "2**63": 2**63,
        "-2**63-1": -(2**63) - 1,
        "bool": False,
        "float": 1.0,
        "text": "1",
    }
    return {name: _cell("INT64", value) for name, value in values.items()}


@call(
    "digest.row.time_edges", "DATE and TIMESTAMP_UTC_US cells: epoch, before it, the ends, offsets"
)
def _() -> Any:
    plus_two = timezone(timedelta(hours=2))
    return {
        "date": {
            "epoch": _cell("DATE", date(1970, 1, 1)),
            "day_before": _cell("DATE", date(1969, 12, 31)),
            "first": _cell("DATE", date.min),
            "last": _cell("DATE", date.max),
            "leap_day": _cell("DATE", date(2024, 2, 29)),
            "datetime": _cell("DATE", datetime(2025, 1, 1, tzinfo=UTC)),
            "text": _cell("DATE", "2025-01-01"),
        },
        "timestamp": {
            "epoch": _cell("TIMESTAMP_UTC_US", datetime(1970, 1, 1, tzinfo=UTC)),
            "microsecond_before": _cell(
                "TIMESTAMP_UTC_US", datetime(1969, 12, 31, 23, 59, 59, 999999, tzinfo=UTC)
            ),
            "first": _cell("TIMESTAMP_UTC_US", datetime.min.replace(tzinfo=UTC)),
            "last": _cell("TIMESTAMP_UTC_US", datetime.max.replace(tzinfo=UTC)),
            "zero_offset_not_utc_object": _cell(
                "TIMESTAMP_UTC_US", datetime(2025, 1, 1, tzinfo=timezone(timedelta(0)))
            ),
            "naive": _cell("TIMESTAMP_UTC_US", datetime(2025, 1, 1)),
            "offset": _cell("TIMESTAMP_UTC_US", datetime(2025, 1, 1, tzinfo=plus_two)),
            "fold": _cell("TIMESTAMP_UTC_US", datetime(2025, 1, 1, tzinfo=UTC, fold=1)),
            "date": _cell("TIMESTAMP_UTC_US", date(2025, 1, 1)),
            "text": _cell("TIMESTAMP_UTC_US", "2025-01-01T00:00:00Z"),
        },
    }


@call(
    "digest.row.text_and_flags", "STRING and BOOLEAN cells, NULL in a nullable and a required field"
)
def _() -> Any:
    return {
        "string": {
            "empty": _cell("STRING", ""),
            "ascii": _cell("STRING", "control"),
            "accented": _cell("STRING", "é"),
            "decomposed": _cell("STRING", "e\u0301"),
            "astral": _cell("STRING", "\U0001f600"),
            "nul": _cell("STRING", "a\x00b"),
            "backslash": _cell("STRING", "a\\b"),
            "lone_surrogate": _cell("STRING", "a\ud800"),
            "bytes": _cell("STRING", b"a"),
            "int": _cell("STRING", 1),
        },
        "boolean": {
            "true": _cell("BOOLEAN", True),
            "false": _cell("BOOLEAN", False),
            "int": _cell("BOOLEAN", 1),
            "text": _cell("BOOLEAN", "true"),
        },
        "null": {
            kind: {"nullable": _cell(kind, None, True), "required": _cell(kind, None)}
            for kind in ("STRING", "INT64", "FLOAT64", "DATE", "TIMESTAMP_UTC_US", "BOOLEAN")
        },
    }


@call("digest.rows.order", "rows are sorted by primary key: input order does not change the bytes")
def _() -> Any:
    rows = ledger_rows()
    shuffled = list(rows)
    Random(3).shuffle(shuffled)
    encoded = canonical_rows_bytes(LEDGER_SCHEMA, rows, primary_key=LEDGER_KEY)

    def order(schema: Any, items: Sequence[Mapping[str, Any]], key: Sequence[str]) -> Any:
        """The key values in the order the codec writes them."""
        width = len(canonical_rows_bytes(schema, items[:1], primary_key=key))
        raw = canonical_rows_bytes(schema, items, primary_key=key)
        each = {canonical_row_bytes(schema, item): item for item in items}
        chunks, position = [], 0
        while position < len(raw):
            match = next(b for b in each if raw.startswith(b, position))
            chunks.append([each[match][name] for name in key])
            position += len(match)
        return {"first_row_width": width, "order": chunks}

    signed = [{"k": value} for value in (3, -1, 0, -(2**63), 2**63 - 1, 2**53, 2**53 + 1)]
    texts = [{"k": value} for value in ("b", "a", "B", "", "é", "z", "aa", "\U0001f600", "\uffff")]
    floats = [{"k": value} for value in (1.5, -2.0, 0.0, 5e-324, -1e308, 1e308)]
    flags = [{"k": True}, {"k": False}]
    days = [{"k": date(2025, 1, 2)}, {"k": date(1969, 1, 1)}, {"k": date(2025, 1, 1)}]
    return {
        "bytes": encoded,
        "shuffled_same": canonical_rows_bytes(LEDGER_SCHEMA, shuffled, primary_key=LEDGER_KEY)
        == encoded,
        "tuple_same": canonical_rows_bytes(LEDGER_SCHEMA, tuple(rows), primary_key=LEDGER_KEY)
        == encoded,
        "key_reversed": attempt(lambda: order(LEDGER_SCHEMA, rows, ("ds", "unit_id"))["order"]),
        "key_order": attempt(lambda: order(LEDGER_SCHEMA, rows, LEDGER_KEY)["order"]),
        "int_keys": attempt(lambda: order([("k", "INT64")], signed, ("k",))["order"]),
        "text_keys": attempt(lambda: order([("k", "STRING")], texts, ("k",))["order"]),
        "float_keys": attempt(lambda: order([("k", "FLOAT64")], floats, ("k",))["order"]),
        "bool_keys": attempt(lambda: order([("k", "BOOLEAN")], flags, ("k",))["order"]),
        "date_keys": attempt(lambda: order([("k", "DATE")], days, ("k",))["order"]),
        "empty": attempt(lambda: canonical_rows_bytes(LEDGER_SCHEMA, [], primary_key=LEDGER_KEY)),
        "empty_no_key": attempt(lambda: canonical_rows_bytes(LEDGER_SCHEMA, [])),
        "single_no_key": attempt(lambda: canonical_rows_bytes(LEDGER_SCHEMA, rows[:1])),
        "zero_keys_equal": attempt(
            lambda: canonical_rows_bytes(
                [("k", "FLOAT64")], [{"k": 0.0}, {"k": -0.0}], primary_key=("k",)
            )
        ),
    }


@call("digest.relation", "schema and content digests of a relation; what moves them")
def _() -> Any:
    rows = ledger_rows()
    base = digest_relation("measure_stats", LEDGER_SCHEMA, rows, primary_key=LEDGER_KEY)
    changed = [dict(row) for row in rows]
    changed[0]["sum_value"] = 12.500000000000002
    renamed = [("unit", *LEDGER_SCHEMA[0][1:]), *LEDGER_SCHEMA[1:]]

    def content(role: str, schema: Any, items: Any, key: Any = LEDGER_KEY) -> Any:
        return attempt(lambda: content_sha256(role, schema, items, primary_key=key))

    return {
        "relation": base,
        "schema_sha256": schema_sha256("measure_stats", LEDGER_SCHEMA),
        "content_sha256": content("measure_stats", LEDGER_SCHEMA, rows),
        "shuffled": content("measure_stats", LEDGER_SCHEMA, rows[::-1]),
        "other_role": content("exposures", LEDGER_SCHEMA, rows),
        "one_ulp": content("measure_stats", LEDGER_SCHEMA, changed),
        "one_row_fewer": content("measure_stats", LEDGER_SCHEMA, rows[:-1]),
        "other_key_same_rows": content("measure_stats", LEDGER_SCHEMA, rows, ("ds", "unit_id")),
        "renamed_field": content(
            "measure_stats",
            renamed,
            [{**row, "unit": row["unit_id"]} for row in rows],
            ("unit", "ds"),
        ),
        "nullable_flag_flipped": content(
            "measure_stats", [(*LEDGER_SCHEMA[0], True), *LEDGER_SCHEMA[1:]], rows
        ),
        "empty": attempt(lambda: digest_relation("exposures", LEDGER_SCHEMA, [])),
        "single": attempt(lambda: digest_relation("exposures", LEDGER_SCHEMA, rows[:1])),
        "negative_zero_same_as_zero": content(
            "r", [("k", "INT64"), ("x", "FLOAT64")], [{"k": 1, "x": -0.0}], ("k",)
        )
        == content("r", [("k", "INT64"), ("x", "FLOAT64")], [{"k": 1, "x": 0.0}], ("k",)),
        "int_same_as_float": content("r", [("x", "FLOAT64")], [{"x": 3}], ())
        == content("r", [("x", "FLOAT64")], [{"x": 3.0}], ()),
    }


@call("digest.json.canonical", "canonical JSON bytes: key order, numbers, text, dates, models")
def _() -> Any:
    values: dict[str, Any] = {
        "scalars": [None, True, False, 0, -1, "a"],
        "key_order_utf16": {"b": 1, "a": 2, "B": 3, "é": 4, "\U0001f600": 5, "\uffff": 6, "": 7},
        "nested": {"z": {"b": [1, {"y": 2, "x": 3}], "a": ()}, "a": {}},
        "tuple_as_list": (1, (2, 3)),
        "floats": [0.0, -0.0, 1.0, 1.5, 0.1, 1e21, 1e-7, 123456789012345680000.0, 5e-324, 1e308],
        "float_integers": [1e15, 1e16, 9007199254740992.0, 1e20, 1.0e22],
        "ints": [2**53 - 1, -(2**53) + 1],
        "text": ['"', "\\", "\n", "\x00", "\u2028", "é", "\U0001f600"],
        "aware_datetime": datetime(2025, 1, 10, 9, 30, tzinfo=UTC),
        "offset_datetime": datetime(2025, 1, 10, 9, 30, tzinfo=timezone(timedelta(hours=-5))),
        "microseconds": datetime(2025, 1, 10, 9, 30, 15, 250, tzinfo=UTC),
        "date": date(2025, 1, 10),
        "uuid": uuid.UUID(int=7),
        "model": RelationLocator(schema_name="artifacts", name="relation"),
        "request": BreakoutDimensionRequest(property_name="country", source_name="events"),
        "enum": DigestType.DATE,
        "decimal": Decimal("1.50"),
        "bytes": b"ab",
    }
    return {
        name: attempt(lambda v=value: canonical_json_bytes(v)) for name, value in values.items()
    }


@call("digest.json.refused", "values canonical JSON does not accept, each with its code")
def _() -> Any:
    values: dict[str, Any] = {
        "int_2**53": 2**53,
        "int_-2**53": -(2**53),
        "int_10**30": 10**30,
        "nan": math.nan,
        "infinity": math.inf,
        "nested_nan": {"a": [1, {"b": math.nan}]},
        "naive_datetime": datetime(2025, 1, 10),
        "set": {1, 2},
        "frozenset": frozenset({"a"}),
        "int_key": {1: "a"},
        "tuple_key": {("a", "b"): 1},
        "none_key": {None: 1},
        "lone_surrogate": "a\ud800",
        "lone_surrogate_key": {"a\ud800": 1},
        "complex": 1j,
    }
    return {
        name: attempt(lambda v=value: canonical_json_bytes(v)) for name, value in values.items()
    }


CONTEXT_PAYLOAD = '{"context_format":2,"experiment_name":"exp"}'


@call("digest.hashes", "manifest, context, request and extension digests of literal payloads")
def _() -> Any:
    body = {"experiment_id": "exp", "first_ds": date(2025, 1, 10), "manifest_sha256": "x" * 64}
    request = BreakoutDimensionRequest(property_name="country", source_name="events")
    definition = '{"kind":"breakout_dimension","property":"country"}'
    return {
        "manifest": attempt(lambda: manifest_sha256(body)),
        "manifest_ignores_its_own_digest": attempt(
            lambda: manifest_sha256({**body, "manifest_sha256": "y" * 64}) == manifest_sha256(body)
        ),
        "manifest_without_digest_field": attempt(
            lambda: (
                manifest_sha256({k: v for k, v in body.items() if k != "manifest_sha256"})
                == manifest_sha256(body)
            )
        ),
        "manifest_other_body": attempt(lambda: manifest_sha256({**body, "experiment_id": "other"})),
        "manifest_not_a_mapping": attempt(lambda: manifest_sha256([1, 2])),
        "context_from_canonical_json": attempt(
            lambda: context_sha256({"canonical_json": CONTEXT_PAYLOAD, "sha256": "0" * 64})
        ),
        "context_from_fields": attempt(
            lambda: context_sha256(
                {"context_format": 2, "experiment_name": "exp", "sha256": "0" * 64}
            )
        ),
        "context_model": attempt(
            lambda: context_sha256(
                ArtifactContext(
                    canonical_json=CONTEXT_PAYLOAD,
                    sha256=context_sha256({"canonical_json": CONTEXT_PAYLOAD}),
                )
            )
        ),
        "context_not_a_mapping": attempt(lambda: context_sha256("text")),
        "request_model": attempt(lambda: request_sha256(request)),
        "request_mapping": attempt(lambda: request_sha256(request.model_dump(mode="json"))),
        "request_other": attempt(
            lambda: request_sha256(
                FactorDimensionRequest(property_name="country", source_name="events")
            )
        ),
        "request_text": attempt(lambda: request_sha256("breakout_dimension")),
        "definition": attempt(
            lambda: extension_definition_sha256("breakout_dimension", definition)
        ),
        "definition_other_kind": attempt(
            lambda: extension_definition_sha256("factor_dimension", definition)
        ),
        "source": attempt(
            lambda: extension_source_provenance_sha256("breakout_dimension", definition)
        ),
        "definition_empty_object": attempt(
            lambda: extension_definition_sha256("site_volume", "{}")
        ),
        "definition_scalar": attempt(lambda: extension_definition_sha256("site_volume", "1")),
        "refused": {
            "whitespace": attempt(lambda: extension_definition_sha256("site_volume", '{"a": 1}')),
            "key_order": attempt(
                lambda: extension_source_provenance_sha256("site_volume", '{"b":1,"a":2}')
            ),
            "float_spelling": attempt(
                lambda: extension_definition_sha256("site_volume", '{"a":1.50}')
            ),
            "exponent_spelling": attempt(
                lambda: extension_definition_sha256("site_volume", '{"a":1E5}')
            ),
            "duplicate_key": attempt(
                lambda: extension_definition_sha256("site_volume", '{"a":1,"a":1}')
            ),
            "not_json": attempt(lambda: extension_definition_sha256("site_volume", "{")),
            "nan": attempt(lambda: extension_definition_sha256("site_volume", '{"a":NaN}')),
            "big_integer": attempt(
                lambda: extension_definition_sha256("site_volume", '{"a":9007199254740993}')
            ),
            "float_printed_integer": attempt(
                lambda: extension_definition_sha256("site_volume", '{"a":10000000000000000}')
            ),
            "not_text": attempt(lambda: extension_definition_sha256("site_volume", {"a": 1})),  # type: ignore[arg-type]
            "bytes": attempt(lambda: extension_definition_sha256("site_volume", b'{"a":1}')),  # type: ignore[arg-type]
        },
    }


@call("digest.refuse.schema", "schema declarations refused, by rule")
def _() -> Any:
    cases: dict[str, Any] = {
        "one_item": [("a",)],
        "four_items": [("a", "STRING", False, 1)],
        "empty_name": [("", "STRING")],
        "name_not_text": [(1, "STRING")],
        "mapping_without_name": [{"type": "STRING"}],
        "unknown_type": [("a", "DECIMAL")],
        "type_none": [("a", None)],
        "type_out_of_range": [("a", 7)],
        "type_bool": [("a", True)],
        "null_type": [("a", "NULL")],
        "null_tag": [("a", 0)],
        "nullable_not_bool": [("a", "STRING", 1)],
        "nullable_text": [{"name": "a", "type": "STRING", "nullable": "yes"}],
        "duplicate": [("a", "STRING"), ("b", "INT64"), ("a", "INT64")],
        "text": "a:STRING",
        "bytes": b"a",
        "number": 3,
        "none": None,
        "fields_not_a_sequence": {"fields": "a"},
        "item_is_text": ["a"],
        "item_is_number": [3],
        "lone_surrogate_name": [("a\ud800", "STRING")],
    }
    return {
        name: attempt(lambda s=schema: canonical_schema_bytes(s)) for name, schema in cases.items()
    }


@call("digest.refuse.rows", "rows, keys and roles refused, by rule")
def _() -> Any:
    rows = ledger_rows()
    pair = [{"k": 1, "x": 1.0}, {"k": 2, "x": 2.0}]
    schema = [("k", "INT64"), ("x", "FLOAT64", True)]

    def encode(items: Any, key: Any = ("k",), declared: Any = schema) -> Any:
        return attempt(lambda: canonical_rows_bytes(declared, items, primary_key=key))

    return {
        "row": {
            "not_a_mapping": attempt(lambda: canonical_row_bytes(schema, [1, 1.0])),
            "none": attempt(lambda: canonical_row_bytes(schema, None)),
            "missing_field": attempt(lambda: canonical_row_bytes(schema, {"k": 1})),
            "in_rows": encode([{"k": 1, "x": 1.0}, {"k": 2}]),
        },
        "rows": {
            "text": encode("rows"),
            "bytes": encode(b"rows"),
            # An iterator's text holds its memory address, so a view stands for "not a sequence".
            "dict_view": encode(dict(enumerate(pair)).values()),
            "mapping": encode({"k": 1, "x": 1.0}),
            "none": encode(None),
        },
        "primary_key": {
            "missing_for_two_rows": encode(pair, ()),
            "repeated_field": encode(pair, ("k", "k")),
            "undeclared_field": encode(pair, ("k", "other")),
            "undeclared_on_empty": encode([], ("other",)),
            "null": encode([{"k": 1, "x": None}, {"k": 2, "x": 2.0}], ("x",)),
            "duplicate_values": encode([{"k": 1, "x": 1.0}, {"k": 1, "x": 2.0}]),
            "duplicate_composite": attempt(
                lambda: canonical_rows_bytes(
                    LEDGER_SCHEMA, [rows[0], dict(rows[0])], primary_key=LEDGER_KEY
                )
            ),
            "zeros_collide": encode([{"k": 1, "x": 0.0}, {"k": 2, "x": -0.0}], ("x",)),
            "text_key": encode(pair, "k"),
        },
        "cells": {
            "type_in_rows": encode([{"k": "1", "x": 1.0}, {"k": 2, "x": 2.0}]),
            "nonfinite_in_rows": encode([{"k": 1, "x": math.inf}, {"k": 2, "x": 2.0}]),
            "null_required": encode([{"k": None, "x": 1.0}], ()),
        },
        "role": {
            "empty": attempt(lambda: schema_sha256("", schema)),
            "not_text": attempt(lambda: schema_sha256(3, schema)),  # type: ignore[arg-type]
            "none": attempt(lambda: content_sha256(None, schema, pair, primary_key=("k",))),  # type: ignore[arg-type]
            "not_ascii": attempt(
                lambda: digest_relation("mesure_é", schema, pair, primary_key=("k",))
            ),
            "with_nul": attempt(lambda: schema_sha256("a\x00b", schema)),
            "with_space": attempt(lambda: schema_sha256("measure stats", schema)),
        },
    }


@call(
    "digest.refusal_survives_copy",
    "a digest refusal keeps its code and context through pickle and deepcopy",
)
def _() -> Any:
    try:
        canonical_row_bytes([("x", "FLOAT64")], {"x": math.nan})
    except Exception as error:
        return {
            "raised": {"$raised": raised(error)},
            "pickled": {"$raised": raised(pickle.loads(pickle.dumps(error)))},
            "deep_copied": {"$raised": raised(copy.deepcopy(error))},
            "is_value_error": isinstance(error, ValueError),
            "bases": [base.__name__ for base in type(error).__mro__[:-1]],
        }
    return "accepted"


# --------------------------------------------------------------------------------------
# An in-memory warehouse: one seeded event table and the definitions that read it
# --------------------------------------------------------------------------------------

START = datetime(2025, 1, 10)
CUTOFF = datetime(2025, 3, 1, tzinfo=UTC)
HALF = {"control": 0.5, "treatment": 0.5}
CUPED = {"name": "cuped", "variance_reduction": "cuped"}
COUNTRIES = ("US", "CA", "MX")

EVENT_SCHEMA = pa.schema(
    [
        ("event_at", pa.timestamp("us")),
        ("user_id", pa.string()),
        ("event", pa.string()),
        ("revenue", pa.float64()),
        ("duration_s", pa.float64()),
        ("country_code", pa.string()),
        ("store_id", pa.string()),
        ("tenure", pa.float64()),
        ("plan_code", pa.string()),
        ("group_id", pa.string()),
    ]
)


def event_rows(
    seed: int = 7, users: int = 80, arms: Sequence[str] = ("control", "treatment")
) -> list[dict[str, Any]]:
    """Seeded events of ``users`` units enrolled over four days, arms alternating.

    Each unit has an ``exposure`` row carrying its arm, purchases before it (the CUPED
    lookback) and in the six days after, one to three ``session_end`` rows, a return
    ``page_view`` in days 7 to 11 for about half, a ``saw_surface`` trigger for about 70%, and
    a ``clicked`` uptake for about 60% of the treated. A store holds units of one arm.
    """
    rng = Random(seed)
    rows: list[dict[str, Any]] = []
    for index in range(users):
        arm = arms[index % len(arms)]
        at = START + timedelta(
            days=index % 4, hours=rng.randrange(1, 20), minutes=rng.randrange(60)
        )
        unit = {
            "user_id": f"u{index:03d}",
            "country_code": COUNTRIES[index % 3],
            "store_id": f"s{index % (10 * len(arms)):02d}",
            "tenure": float(rng.randrange(1, 60)),
            "plan_code": ("free", "pro")[index // 2 % 2],
        }

        def add(event: str, when: datetime, unit: dict[str, Any] = unit, **more: Any) -> None:
            rows.append({**unit, "event_at": when, "event": event, **more})

        for k in range(rng.randrange(0, 3)):
            add(
                "purchase",
                at - timedelta(days=rng.randrange(1, 10), hours=k),
                revenue=round(rng.uniform(5, 60), 2),
            )
        add("exposure", at, group_id=arm)
        lift = 4.0 * arms.index(arm)
        for k in range(rng.randrange(0, 4)):
            add(
                "purchase",
                at + timedelta(days=rng.randrange(0, 6), hours=1 + k),
                revenue=round(rng.uniform(5, 60) + lift, 2),
            )
        for k in range(rng.randrange(1, 4)):
            add(
                "session_end",
                at + timedelta(days=rng.randrange(0, 6), hours=2 + k),
                duration_s=float(rng.randrange(30, 600)),
            )
        if rng.random() < 0.5:
            add("page_view", at + timedelta(days=rng.randrange(7, 12), hours=3))
        if rng.random() < 0.7:
            add("saw_surface", at + timedelta(hours=rng.randrange(1, 30)))
        if arm != arms[0] and rng.random() < 0.6:
            add("clicked", at + timedelta(hours=rng.randrange(1, 40)))
    return rows


METRICS: dict[str, dict[str, Any]] = {
    "revenue": {
        "type": "mean",
        "name": "revenue",
        "entity": "user_id",
        "fact": "purchase",
        "aggregation": "sum",
        "window_days": 7,
        "preferred_direction": "increase",
    },
    "orders": {
        "type": "mean",
        "name": "orders",
        "entity": "user_id",
        "fact": "purchase",
        "aggregation": "count",
        "window_days": 7,
        "preferred_direction": "increase",
    },
    "purchase_rate": {
        "type": "conversion",
        "name": "purchase_rate",
        "entity": "user_id",
        "fact": "purchase",
        "window_days": 7,
        "preferred_direction": "increase",
    },
    "d7_retention": {
        "type": "retention",
        "name": "d7_retention",
        "entity": "user_id",
        "fact": "page_view",
        "threshold_days": [7, 14],
        "preferred_direction": "increase",
    },
    "revenue_per_session": {
        "type": "ratio",
        "name": "revenue_per_session",
        "entity": "user_id",
        "preferred_direction": "increase",
        "numerator": {"fact": "purchase", "aggregation": "sum", "window_days": 7},
        "denominator": {"fact": "session_end", "aggregation": "count", "window_days": 7},
    },
}
# Unwindowed sums and counts: the only metrics site volume serves.
METRICS["spend"] = {**METRICS["revenue"], "name": "spend", "window_days": None}
METRICS["visits"] = {
    **METRICS["orders"],
    "name": "visits",
    "fact": "session_end",
    "window_days": None,
}
METRICS["spend_per_visit"] = {
    "type": "ratio",
    "name": "spend_per_visit",
    "entity": "user_id",
    "preferred_direction": "increase",
    "numerator": {"fact": "purchase", "aggregation": "sum"},
    "denominator": {"fact": "session_end", "aggregation": "count"},
}
FOUR = ("revenue", "purchase_rate", "d7_retention", "revenue_per_session")
FOUR_PLAN = {
    "primary": "revenue",
    "secondaries": ["purchase_rate", "revenue_per_session"],
    "guardrails": [{"metric": "d7_retention", "margin": 0.02}],
}


def definitions(
    *,
    metrics: Sequence[str | Mapping[str, Any]] = FOUR,
    plan: Mapping[str, Any] | None = None,
    facts: Mapping[str, Mapping[str, Any]] | None = None,
    sql: str = "SELECT * FROM analytics.events",
    **experiment: Any,
) -> dict[str, Any]:
    """Warehouse definitions over the event table; keywords override the experiment's fields.

    ``facts`` adds keys to a fact's declaration (its ``missing`` rule, say).
    """
    declared = [
        {"name": "exposure", "column": None},
        {"name": "purchase", "column": "revenue"},
        {"name": "session_end", "column": "duration_s"},
        {"name": "page_view", "column": None},
        {"name": "saw_surface", "column": None},
        {"name": "clicked", "column": None},
    ]
    for fact in declared:
        fact.update((facts or {}).get(fact["name"], {}))
    return {
        "dialect": "duckdb",
        "fact_sources": [
            {
                "name": "events",
                "sql": sql,
                "timestamp_column": "event_at",
                "entities": ["user_id"],
                "facts": declared,
                "properties": [
                    {
                        "name": "country",
                        "column": "country_code",
                        "dtype": "string",
                        "as_of": "static",
                    },
                    {"name": "tenure", "column": "tenure", "dtype": "float", "as_of": "static"},
                    {"name": "plan", "column": "plan_code", "dtype": "string", "as_of": "static"},
                ],
            }
        ],
        "exposures": [
            {"name": "assignment", "fact": "exposure"},
            {"name": "saw_surface", "fact": "saw_surface"},
        ],
        "metrics": [METRICS[m] if isinstance(m, str) else dict(m) for m in metrics],
        "experiments": [
            {
                "name": "exp",
                "exposure": "assignment",
                "unit": "user_id",
                "start": "2025-01-10",
                "end": "2025-01-31",
                "control_group": "control",
                "allocation": HALF,
                "plan": dict(FOUR_PLAN if plan is None else plan),
                **experiment,
            }
        ],
    }


def one(metric: str = "revenue", **experiment: Any) -> dict[str, Any]:
    """Definitions declaring a single primary metric."""
    experiment.setdefault("plan", {"primary": metric})
    return definitions(metrics=(metric,), **experiment)


# The named experiments most calls publish; each is a fresh mapping on every use.
SCENARIOS: dict[str, Callable[[], dict[str, Any]]] = {
    "plain": lambda: definitions(),
    "dimensions": lambda: definitions(
        breakouts=[{"property": "country"}], factors=[{"property": "country"}]
    ),
    "cuped": lambda: definitions(
        metrics=("revenue", "purchase_rate", "revenue_per_session"),
        n_pre_periods=14,
        plan={
            "primary": {"metric": "revenue", "sensitivity_methods": [CUPED]},
            "secondaries": [
                {"metric": "revenue_per_session", "sensitivity_methods": [CUPED]},
                {"metric": "purchase_rate", "sensitivity_methods": [CUPED]},
            ],
        },
    ),
    "cluster": lambda: definitions(cluster="store_id"),
    "trigger": lambda: definitions(trigger="saw_surface"),
    "encouragement": lambda: one(
        design={
            "mechanism": "encouragement",
            "uptake": {"fact": "clicked"},
            "one_sided": True,
            "exclusion_restriction": {"justification": "assignment moves revenue only via uptake"},
        }
    ),
    "observational": lambda: one(
        design={
            "mechanism": "observational",
            "covariates": [
                {"property": "tenure", "source": "events"},
                {"property": "country", "source": "events"},
            ],
        }
    ),
    "sitewide": lambda: definitions(
        metrics=("spend", "visits", "spend_per_visit", "purchase_rate"),
        plan={"secondaries": ["spend", "visits", "spend_per_visit", "purchase_rate"]},
    ),
    "ledger": lambda: definitions(
        allocation_scheme="independent",
        assignment_ledger={
            "sql": "SELECT * FROM analytics.ledger",
            "roles": {
                "unit": "user_id",
                "experiment": "experiment_id",
                "arm": "arm",
                "version": "version",
                "allocated_at": "allocated_at",
                "exposed_at": "exposed_at",
            },
        },
    ),
    "sequential": lambda: one(
        plan={
            "primary": "revenue",
            "inference": {"kind": "asymptotic_mean", "expected_decision_sample_size": 100},
        }
    ),
    # CUPED on several covariates: two pre-period measures and two properties.
    "mixed": lambda: one(
        n_pre_periods=14,
        plan={
            "primary": {
                "metric": "revenue",
                "decision_method": {
                    "name": "mixed",
                    "variance_reduction": "cuped_multicovariate",
                    "covariates": [
                        {
                            "name": "pre_revenue",
                            "kind": "continuous",
                            "missing": "impute-indicator",
                            "measure": {"fact": "purchase", "aggregation": "sum"},
                        },
                        {
                            "name": "pre_orders",
                            "kind": "continuous",
                            "missing": "impute-indicator",
                            "measure": {"fact": "purchase", "aggregation": "count"},
                        },
                        {
                            "name": "pre_tenure",
                            "kind": "continuous",
                            "property": "tenure",
                            "source": "events",
                        },
                        {
                            "name": "pre_country",
                            "kind": "categorical",
                            "property": "country",
                            "source": "events",
                        },
                    ],
                },
            }
        },
    ),
}
ENCOURAGEMENT = {
    "mechanism": "encouragement",
    "uptake": {"fact": "clicked"},
    "one_sided": True,
    "exclusion_restriction": {"justification": "assignment moves revenue only via uptake"},
}
SCENARIOS["encouragement_window"] = lambda: one(
    design={**ENCOURAGEMENT, "uptake": {"fact": "clicked", "window_days": 1}}
)
SCENARIOS["encouragement_cluster"] = lambda: one(design=ENCOURAGEMENT, cluster="store_id")
SCENARIOS["encouragement_open_ended"] = lambda: one(design=ENCOURAGEMENT, end=None)
SCENARIOS["encouragement_sequential"] = lambda: one(
    design=ENCOURAGEMENT,
    plan={
        "primary": "revenue",
        "inference": {"kind": "asymptotic_mean", "expected_decision_sample_size": 100},
    },
)


@contextmanager
def warehouse(
    rows: Sequence[Mapping[str, Any]] | pa.Table | None = None, *statements: str
) -> Iterator[Any]:
    """A fresh single-threaded DuckDB database holding ``analytics.events``."""
    con = ibis.duckdb.connect()
    try:
        con.raw_sql("SET threads=1")
        con.raw_sql("CREATE SCHEMA analytics")
        data = (
            rows
            if isinstance(rows, pa.Table)
            else pa.Table.from_pylist(
                list(event_rows() if rows is None else rows), schema=EVENT_SCHEMA
            )
        )
        con.create_table("events", data, database="analytics")
        for statement in statements:
            con.raw_sql(statement)
        yield con
    finally:
        con.disconnect()


def evidence(cutoff: datetime = CUTOFF, **feeds: datetime | None) -> Any:
    """A pinned event-time cutoff; the ``events`` feed is certified through it unless given."""
    return SourceSnapshotEvidence(cutoff, {"events": cutoff, **feeds})


@contextmanager
def bound(
    con: Any, declared: Mapping[str, Any], *, snapshot: Any = "certified", **options: Any
) -> Iterator[Any]:
    """Write the definitions (JSON, which YAML reads) and bind them; closes the reader."""
    with TemporaryDirectory() as directory:
        _DIRECTORIES.extend({str(Path(directory).resolve()), directory})
        Path(directory, "definitions.yaml").write_text(json.dumps(declared, indent=1), "utf-8")
        if snapshot == "certified":
            snapshot = evidence()
        if snapshot is not None:
            options["source_snapshot_evidence"] = snapshot
        pair = from_definitions(directory, con, **{"experiment_name": "exp", **options})
        try:
            yield pair
        finally:
            pair[1].close()


def catalog_requests(context: Any, kinds: Sequence[str] | None = None) -> list[Any]:
    """The context's catalogued extension requests, all of them or those of ``kinds``."""
    return [
        entry.request
        for entry in unit_day_artifact_extension_catalog(context)
        if kinds is None or entry.request.kind in kinds
    ]


# Every reference published during the call in progress, in order, and every temporary
# directory it wrote definitions to; ``acall`` scrubs its result with them.
_PINS: list[Any] = []
_DIRECTORIES: list[str] = []


def pin(ref: Any) -> Any:
    """Note a published reference, so the call's result is recorded without its identifiers."""
    _PINS.append(ref)
    return ref


def acall(call_id: str, about: str) -> Callable[[Callable[[], Any]], Callable[[], Any]]:
    """``call`` for a function that publishes: its result is scrubbed of what was drawn."""

    def register(function: Callable[[], Any]) -> Callable[[], Any]:
        @call(call_id, about)
        def scrubbed() -> Any:
            del _PINS[:], _DIRECTORIES[:]
            return scrub(attempt(function), *_PINS)

        return function

    return register


@dataclass
class Published:
    """One publication: its warehouse, the definitions pair that made it, and its pins."""

    con: Any
    native: Any
    context: Any
    store: Any
    ref: Any


@contextmanager
def published(
    declared: Mapping[str, Any] | str = "plain",
    *,
    rows: Sequence[Mapping[str, Any]] | pa.Table | None = None,
    kinds: Sequence[str] | None = None,
    statements: Sequence[str] = (),
    schema: str = "artifacts",
    **bind_options: Any,
) -> Iterator[Published]:
    """Publish ``declared`` (definitions, or a scenario's name) with its catalogued extensions."""
    if isinstance(declared, str):
        statements = (*statements, *(LEDGER if declared == "ledger" else ()))
        declared = SCENARIOS[declared]()
    with warehouse(rows, *statements) as con, bound(con, declared, **bind_options) as native:
        context = artifact_context(*native)
        store = WarehouseArtifactStore(con, schema_name=schema)
        ref = pin(
            publish_unit_day_artifact(*native, store, extensions=catalog_requests(context, kinds))
        )
        yield Published(con, native, context, store, ref)


# One ledger row per enrolled unit, allocated an hour before its first exposure.
LEDGER = (
    "CREATE TABLE analytics.ledger AS SELECT user_id, 'exp' AS experiment_id, group_id AS arm, "
    "1 AS version, event_at - INTERVAL 1 HOUR AS allocated_at, event_at AS exposed_at "
    "FROM analytics.events WHERE event = 'exposure'",
)


@contextmanager
def adopted(pub: Published, ref: Any = None, **options: Any) -> Iterator[Any]:
    """Reopen a publication through ``from_unit_day_artifact``; closes the reader."""
    options.setdefault("expected_context", pub.context)
    pair = from_unit_day_artifact(pub.store, ref or pub.ref, **options)
    try:
        yield pair
    finally:
        pair[1].close()


# --------------------------------------------------------------------------------------
# Recording: identifiers drawn at publication are replaced, the rest is kept
# --------------------------------------------------------------------------------------

FOLLOWS_GENERATION = frozenset(
    {
        "family_id",
        "identity_hash",
        "source_snapshot_id",
        "source_content_digest",
        "source_sha256",
        "snapshot_id",
        "artifact_manifest_sha256",
        "$key",
    }
)
_OPAQUE = re.compile(r"^(sha256:)?[0-9a-f]{64}$")
_UNPINNED_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}")
_UNPINNED_NAME = re.compile(r"ud_[0-9a-f]{12}_[0-9a-f]{12}_")
_SCRATCH_NAME = re.compile(r"(ud_snap_|ibis_\w+?_memtable_)[0-9a-z]{16,}")
FOLLOWS = "<follows the generation>"


def scrub(value: Any, *refs: Any) -> Any:
    """``norm(value)`` with the identifiers of ``refs`` replaced by stable tokens.

    Artifacts are numbered in order of first appearance among ``refs``, generations and
    manifest digests by position. Digests under a ``FOLLOWS_GENERATION`` key are replaced
    whole, and a list of records carrying such a digest is sorted by its scrubbed content.
    """
    tokens: dict[str, str] = {}
    artifacts: list[uuid.UUID] = []
    for index, ref in enumerate(refs):
        if ref.artifact_id not in artifacts:
            artifacts.append(ref.artifact_id)
        named = (
            (ref.artifact_id, f"<artifact{artifacts.index(ref.artifact_id)}>"),
            (ref.generation_id, f"<generation{index}>"),
        )
        for identifier, token in named:
            tokens.setdefault(str(identifier), token)
            tokens.setdefault(identifier.hex, token)
            tokens.setdefault(identifier.hex[:12], token)
        tokens.setdefault(ref.manifest_sha256, f"<manifest{index}>")
    tokens.update({identifier.upper(): token for identifier, token in list(tokens.items())})
    tokens.update(dict.fromkeys(_DIRECTORIES, "<definitions>"))
    longest_first = sorted(tokens, key=len, reverse=True)

    def text(string: str) -> str:
        for identifier in longest_first:
            if identifier in string:
                string = string.replace(identifier, tokens[identifier])
        # A publication that failed drew identifiers too, and returned no reference.
        string = _UNPINNED_NAME.sub("ud_<unpinned>_<unpinned>_", string)
        string = _SCRATCH_NAME.sub(r"\1<scratch>", string)
        return _UNPINNED_UUID.sub("<unpinned>", string)

    def walk(node: Any, key: str | None = None) -> Any:
        if isinstance(node, dict):
            return {text(name): walk(item, name) for name, item in node.items()}
        if isinstance(node, list):
            items = [walk(item, key) for item in node]
            if items and all(isinstance(item, dict) and "family_id" in item for item in items):
                items.sort(key=lambda item: json.dumps(item, sort_keys=True))
            return items
        if isinstance(node, str):
            if key in FOLLOWS_GENERATION and _OPAQUE.match(node):
                return FOLLOWS
            return text(node)
        return node

    return walk(norm(value))


def wire(model: Any) -> Any:
    """A model as it is saved: its JSON dump, identifiers as text."""
    return model.model_dump(mode="json")


def reading(
    pair: Any,
    *,
    scope: Any = None,
    backend: str = "polars",
    metadata: bool = False,
    **run_options: Any,
) -> dict[str, Any]:
    """Run the pair and record its readout, effects and decisions; ``scope`` is one view."""
    experiment, reader = pair
    try:
        if scope is None:
            result = run(experiment, reader, **run_options)
        else:
            result = run(experiment.with_views(scope), reader, views=(scope,), **run_options)
    except Exception as error:
        return {"run": {"$raised": raised(error)}}
    readout = (lambda: result.readout()) if scope is None else (lambda: result.readout(scope))
    out = {
        "readout": attempt(lambda: readout().to_frame(backend=backend)),
        "effects": attempt(lambda: result.effects),
        "decisions": attempt(lambda: result.decisions),
    }
    if metadata:
        out["metadata"] = attempt(lambda: result.metadata)
    return out


def compact(frame: Any) -> Any:
    """A recorded frame with each column that holds one value in every row listed once.

    Nothing is dropped: ``$constant`` holds those columns' values and ``$rows`` the rest. A
    nested cell (a parsed JSON column) is written once under ``$shared`` and named by its
    position there, in order of first appearance.
    """
    if not isinstance(frame, dict) or len(frame.get("$rows", ())) < 2:
        return frame
    rows = frame["$rows"]
    spelled = [
        {name: json.dumps(value, sort_keys=True) for name, value in row.items()} for row in rows
    ]
    constant = {
        name: rows[0][name]
        for name in frame["$columns"]
        if all(row[name] == spelled[0][name] for row in spelled)
    }
    shared: list[Any] = []
    positions: dict[str, int] = {}
    kept = []
    for row, texts in zip(rows, spelled, strict=True):
        cells = {}
        for name, value in row.items():
            if name in constant:
                continue
            if isinstance(value, (dict, list)) and value:
                if texts[name] not in positions:
                    positions[texts[name]] = len(shared)
                    shared.append(value)
                value = {"$shared": positions[texts[name]]}
            cells[name] = value
        kept.append(cells)
    return {"$columns": frame["$columns"], "$constant": constant, "$shared": shared, "$rows": kept}


# Readout columns that name the route or its capture, not the analysis.
ROUTE_COLUMNS = frozenset(
    {
        "source_snapshot_id",
        "family_id",
        "effective_modes",
        "retained_family",
        "coherence",
        "roster_source",
        "roster_complete",
        "provenance",
    }
)


def _number(leaf: Any) -> float | None:
    if isinstance(leaf, str) and leaf.startswith("float:"):
        return float(leaf[6:])
    return None


def agreement(mine: Mapping[str, Any], theirs: Mapping[str, Any]) -> dict[str, Any]:
    """How the artifact's readout compares with the definitions route's on the same data.

    Rows are matched by position after both are sorted on their non-float cells.
    ``beyond_1e-9`` lists the columns with a cell that is not identical and not a float within
    1e-9 relative. Which cells differ in the last digit is not recorded: the definitions route
    does not repeat it from one run to the next. When either route refused, the two refusals
    are named instead.
    """

    def refusal(read: Mapping[str, Any]) -> Any:
        for key in ("run", "readout"):
            part = read.get(key)
            if isinstance(part, dict) and "$raised" in part:
                return part["$raised"].get("code", part["$raised"]["class"])
        return None

    if refusal(mine) is not None or refusal(theirs) is not None:
        return {"artifact_refusal": refusal(mine), "definitions_refusal": refusal(theirs)}
    left, right = mine["readout"], theirs["readout"]
    shared = [name for name in left["$columns"] if name in right["$columns"]]
    compared = [name for name in shared if name not in ROUTE_COLUMNS]

    def ordered(frame: Mapping[str, Any]) -> list[Mapping[str, Any]]:
        def key(row: Mapping[str, Any]) -> str:
            cells = {
                n: v for n in compared for p, v in flatten(row[n], n).items() if _number(v) is None
            }
            return json.dumps(cells, sort_keys=True)

        return sorted(frame["$rows"], key=key)

    beyond: set[str] = set()
    for a_row, b_row in zip(ordered(left), ordered(right), strict=False):
        for name in compared:
            a, b = flatten(a_row[name], name), flatten(b_row[name], name)
            for path in a.keys() | b.keys():
                x, y = a.get(path, "<absent>"), b.get(path, "<absent>")
                if type(x) is type(y) and x == y:
                    continue
                p, q = _number(x), _number(y)
                if p is None or q is None or not (math.isfinite(p) and math.isfinite(q)):
                    beyond.add(path)
                elif abs(p - q) > 1e-9 * max(abs(p), abs(q), 1e-300):
                    beyond.add(path)
    return {
        "rows_artifact": len(left["$rows"]),
        "rows_definitions": len(right["$rows"]),
        "columns_compared": len(compared),
        "columns_only_artifact": [n for n in left["$columns"] if n not in right["$columns"]],
        "columns_only_definitions": [n for n in right["$columns"] if n not in left["$columns"]],
        "beyond_1e-9": sorted(beyond),
    }


def manifest_of(pub: Published, ref: Any = None) -> Any:
    """The stored manifest of a publication, read back through a snapshot."""
    ref = ref or pub.ref
    with pub.store.open_snapshot(ref) as snapshot:
        return snapshot.read_manifest(ref.manifest, expected_sha256=ref.manifest_sha256)


def relation_refs(manifest: Any) -> list[Any]:
    """Every relation a manifest references: the two base relations, then each extension's."""
    refs = [manifest.base.exposures, manifest.base.measure_stats]
    for extension in manifest.extensions:
        refs.append(extension.relation)
        identity = getattr(extension, "identity_relation", None)
        if identity is not None:
            refs.append(identity)
    return refs


def stored(pub: Published, ref: Any = None, *, rows: bool = True) -> dict[str, Any]:
    """What a publication stored: the pin, the manifest as saved and each relation's rows."""
    ref = ref or pub.ref
    out: dict[str, Any] = {"ref": wire(ref)}
    with pub.store.open_snapshot(ref) as snapshot:
        try:
            manifest = snapshot.read_manifest(ref.manifest, expected_sha256=ref.manifest_sha256)
        except Exception as error:
            return out | {"manifest": {"$raised": raised(error)}}
        saved = wire(manifest)
        # The context is recorded once, by ``context_summary``; here only that it is the same.
        saved["context"] = {key: saved["context"][key] for key in ("context_format", "sha256")}
        out["manifest"] = saved
        out["manifest_digest_recomputes"] = attempt(
            lambda: manifest_sha256(manifest) == ref.manifest_sha256 == manifest.manifest_sha256
        )
        out["context_is_the_pinned_one"] = manifest.context == pub.context
        if rows:
            relations = {}
            for relation in relation_refs(manifest):
                relations[relation.role] = attempt(
                    lambda r=relation: snapshot.execute(
                        snapshot.verify_relation(r, expected_role=r.role)
                    )
                )
            out["relations"] = relations
    return out


def context_summary(context: Any) -> dict[str, Any]:
    """A context as recorded: its payload, digest and the catalogue it carries."""
    return {
        "context": norm(context),
        "digest_recomputes": attempt(lambda: context_sha256(context) == context.sha256),
        "catalog_requests": attempt(lambda: catalog_requests(context)),
    }


# --------------------------------------------------------------------------------------
# Publishing: what each kind of experiment stores
# --------------------------------------------------------------------------------------


def _publish_call(name: str, about: str, *, rows: bool = True) -> None:
    @acall(f"publish.{name}", about)
    def _() -> Any:
        with published(name) as pub:
            return {"context": context_summary(pub.context), **stored(pub, rows=rows)}


_publish_call(
    "plain",
    "four metric kinds, no optional evidence: context, manifest, exposures and unit-day rows",
)
_publish_call("dimensions", "a breakout and a factor property: their per-unit relations")
_publish_call("cuped", "CUPED bindings: one pre-period relation per metric, and site volume")
_publish_call("cluster", "a declared cluster: the unit-to-cluster relation")
_publish_call(
    "trigger",
    "a declared trigger: trigger population, triggered counts and per-metric triggered rows",
)
_publish_call(
    "encouragement",
    "an encouragement design: the uptake relation, published without being requested",
)
_publish_call("observational", "an observational design: numeric and string covariate relations")
_publish_call("sitewide", "metrics that support site volume: the daily site-volume relation")
_publish_call("sequential", "a sequential plan: the registration bound into the context")


# --------------------------------------------------------------------------------------
# Analysing from the copy, beside the definitions route on the same warehouse
# --------------------------------------------------------------------------------------


def both(
    declared: Mapping[str, Any] | str,
    *,
    rows: Sequence[Mapping[str, Any]] | pa.Table | None = None,
    kinds: Sequence[str] | None = None,
    scope: Any = None,
    metadata: bool = False,
    then: Callable[[Any, Published], Any] | None = None,
    bind: Mapping[str, Any] | None = None,
    compacted: bool = False,
    **run_options: Any,
) -> dict[str, Any]:
    """Publish, reopen and run; record the artifact's results and how the definitions' compare.

    ``then(pair, pub)`` adds whatever else the call reads while the adopted reader is open.
    ``compacted`` records the readout through ``compact`` and leaves out effects and decisions,
    which repeat it.
    """
    try:
        with published(declared, rows=rows, kinds=kinds, **dict(bind or {})) as pub:
            theirs = reading(pub.native, scope=scope, **run_options)
            with adopted(pub) as pair:
                mine = reading(pair, scope=scope, metadata=metadata, **run_options)
                out = {"artifact": mine, "agreement": agreement(mine, theirs)}
                if compacted and "readout" in mine:
                    out["artifact"] = {"readout": compact(mine["readout"])}
                if then is not None:
                    out["then"] = attempt(lambda: then(pair, pub))
                return out
    except Exception as error:
        return {"publish": {"$raised": raised(error)}}


def _adopt_call(name: str, about: str, **options: Any) -> None:
    @acall(f"adopt.{name}", about)
    def _() -> Any:
        return both(name, **options)


_adopt_call(
    "plain", "mean, conversion, retention and ratio from the copy; run metadata", metadata=True
)
_adopt_call("dimensions", "the whole-window readout when breakout and factor relations are stored")
_adopt_call(
    "cuped",
    "CUPED sensitivity rows for a mean, a ratio and a conversion from stored pre-period rows",
)
_adopt_call("cluster", "cluster-robust rows from the stored cluster relation")
_adopt_call("trigger", "the assigned population when a trigger is declared")
_adopt_call("encouragement", "ITT, compliance and LATE from the stored uptake relation")
_adopt_call("observational", "IPTW rows from the stored covariate relations")
_adopt_call("sitewide", "secondaries only, with site volume stored")
_adopt_call("ledger", "a declared assignment ledger: identity rows beside the counts")
_adopt_call("mixed", "CUPED on two stored pre-period measures and two stored properties")
_publish_call(
    "mixed", "CUPED on several covariates: one relation per pre-period measure and per property"
)
_adopt_call("encouragement_window", "encouragement with an uptake window of one day")
_publish_call(
    "encouragement_window", "encouragement with an uptake window: the windowed uptake relation"
)
_adopt_call("encouragement_cluster", "encouragement under a declared cluster")
_publish_call("ledger", "a declared assignment ledger: counts and the identity rows relation")


# --------------------------------------------------------------------------------------
# The trusted context
# --------------------------------------------------------------------------------------


def context_for(declared: Mapping[str, Any], rows: Any = None, **bind_options: Any) -> Any:
    """The context a binding of ``declared`` compiles, or the refusal."""
    with warehouse(rows) as con, bound(con, declared, **bind_options) as native:
        return artifact_context(*native)


def edited(context: Any, edit: Callable[[dict[str, Any]], Any]) -> Any:
    """A context whose payload was edited and re-encoded canonically, with a matching digest."""
    payload = json.loads(context.canonical_json)
    edit(payload)
    text = canonical_json_bytes(payload).decode()
    return ArtifactContext(
        context_format=2, canonical_json=text, sha256=context_sha256({"canonical_json": text})
    )


@acall("context.identity", "which declarations move the context digest, and which do not")
def _() -> Any:
    base = context_for(definitions())
    variants: dict[str, Callable[[], Any]] = {
        "same_again": lambda: context_for(definitions()),
        "other_rows": lambda: context_for(definitions(), event_rows(seed=8, users=40)),
        "no_snapshot_evidence": lambda: context_for(definitions(), snapshot=None),
        "other_cutoff": lambda: context_for(
            definitions(), snapshot=evidence(datetime(2025, 2, 1, tzinfo=UTC))
        ),
        "aware_edges": lambda: context_for(
            definitions(start="2025-01-10T00:00:00+00:00", end="2025-01-31T00:00:00+00:00")
        ),
        "edges_other_offset_same_instant": lambda: context_for(
            definitions(start="2025-01-09T19:00:00-05:00", end="2025-01-30T19:00:00-05:00")
        ),
        "naive_datetime_edges": lambda: context_for(
            definitions(start="2025-01-10T00:00:00", end="2025-01-31T00:00:00")
        ),
        "start_at_noon": lambda: context_for(definitions(start="2025-01-10T12:00:00+00:00")),
        "on_mixed_assignment_warn": lambda: context_for(definitions(), on_mixed_assignment="warn"),
        "on_mixed_assignment_exclude": lambda: context_for(
            definitions(), on_mixed_assignment="exclude"
        ),
        "store_none": lambda: context_for(definitions(), store="none"),
        "other_source_sql": lambda: context_for(
            definitions(sql="SELECT * FROM analytics.events WHERE event_at >= '2024-01-01'")
        ),
        "source_sql_whitespace": lambda: context_for(
            definitions(sql="SELECT  *  FROM  analytics.events")
        ),
        "alpha_0.01": lambda: context_for(definitions(plan={**FOUR_PLAN, "alpha": 0.01})),
        "q_default_spelled_out": lambda: context_for(definitions(plan={**FOUR_PLAN, "q": 0.1})),
        "q_0.2": lambda: context_for(definitions(plan={**FOUR_PLAN, "q": 0.2})),
        "metric_order": lambda: context_for(definitions(metrics=FOUR[::-1])),
        "plan_secondaries_order": lambda: context_for(
            definitions(plan={**FOUR_PLAN, "secondaries": ["revenue_per_session", "purchase_rate"]})
        ),
        "undeclared_metric_in_catalog": lambda: context_for(definitions(metrics=(*FOUR, "orders"))),
        "description": lambda: context_for(definitions(description="words")),
        "pre_periods": lambda: context_for(definitions(n_pre_periods=14)),
        "allocation_60_40": lambda: context_for(
            definitions(allocation={"control": 0.6, "treatment": 0.4})
        ),
        "no_allocation": lambda: context_for(definitions(allocation=None)),
        "day_boundary": lambda: context_for(definitions(day_boundary="UTC-05:00")),
        "observation_end": lambda: context_for(definitions(observation_end="2025-02-10")),
        "open_ended": lambda: context_for(definitions(end=None)),
    }
    out: dict[str, Any] = {"base": base.sha256}
    for name, build in variants.items():
        try:
            other = build()
        except Exception as error:
            out[name] = {"$raised": raised(error)}
            continue
        payload = json.loads(other.canonical_json)
        out[name] = {
            "sha256": other.sha256,
            "same_as_base": other.sha256 == base.sha256,
            "window_days": payload["window_days"],
            "source_mapping": payload["source_mapping"]["recipe_sha256"],
            "start": payload["experiment"]["start"],
            "end": payload["experiment"]["end"],
            "plan_q_explicit": payload.get("plan_q_explicit", "<absent>"),
            "catalog_kinds": [entry["request"]["kind"] for entry in payload["extension_catalog"]],
        }
    return out


@acall("context.catalog", "the extension catalogue each kind of experiment carries")
def _() -> Any:
    out = {}
    for name, build in SCENARIOS.items():
        statements = LEDGER if name == "ledger" else ()
        try:
            with warehouse(None, *statements) as con, bound(con, build()) as native:
                context = artifact_context(*native)
                out[name] = attempt(lambda c=context: list(unit_day_artifact_extension_catalog(c)))
        except Exception as error:
            out[name] = {"$raised": raised(error)}
    out["breakout_two_properties"] = attempt(
        lambda: catalog_requests(
            context_for(
                definitions(
                    breakouts=[{"property": "plan"}, {"property": "country"}],
                    factors=[{"property": "country", "source": "events"}],
                )
            )
        )
    )
    out["trigger_and_cluster"] = attempt(
        lambda: catalog_requests(context_for(one(trigger="saw_surface", cluster="store_id")))
    )
    out["cluster_and_pre_periods"] = attempt(
        lambda: catalog_requests(context_for(one(cluster="store_id", n_pre_periods=7)))
    )
    out["cuped_decision_method"] = attempt(
        lambda: catalog_requests(
            context_for(
                one(
                    plan={"primary": {"metric": "revenue", "decision_method": CUPED}},
                    n_pre_periods=7,
                )
            )
        )
    )
    out["cuped_without_pre_periods"] = attempt(
        lambda: catalog_requests(
            context_for(
                one(plan={"primary": {"metric": "revenue", "sensitivity_methods": [CUPED]}})
            )
        )
    )
    out["pre_periods_without_cuped"] = attempt(
        lambda: catalog_requests(context_for(one(n_pre_periods=7)))
    )
    out["retention_only"] = attempt(lambda: catalog_requests(context_for(one("d7_retention"))))
    out["open_ended"] = attempt(lambda: catalog_requests(context_for(one(end=None))))
    return out


@acall("context.refused", "experiments that have no artifact context")
def _() -> Any:
    def frame_pair() -> Any:
        frame = pa.table(
            {
                "user_id": [f"u{i}" for i in range(8)],
                "variant": ["control", "treatment"] * 4,
                "revenue": [1.0, 2.0, 3.0, 4.0, 4.0, 5.0, 6.0, 7.0],
            }
        )
        return from_frame(
            frame,
            shape="summary",
            unit="user_id",
            group="variant",
            control="control",
            metrics=[MetricSpec(name="revenue", type="mean")],
        )

    def closed() -> Any:
        with warehouse() as con, bound(con, definitions()) as native:
            native[1].close()
            return artifact_context(*native)

    def from_adopted() -> Any:
        with published("plain") as pub, adopted(pub) as pair:
            return artifact_context(*pair) == pub.context

    def other_reader() -> Any:
        with warehouse() as con, bound(con, definitions()) as first, bound(con, one()) as second:
            return artifact_context(first[0], second[1])

    switchback = {
        "mechanism": "switchback",
        "calendar": {"start": "2025-01-10T00:00:00+00:00", "step": "1d", "steps": 8},
    }
    return {
        "frame_experiment": attempt(lambda: artifact_context(*frame_pair())),
        "frame_publish": attempt(
            lambda: publish_unit_day_artifact(*frame_pair(), object())  # type: ignore[arg-type]
        ),
        "closed_reader": attempt(closed),
        "adopted_artifact": attempt(from_adopted),
        "reader_of_another_experiment": attempt(other_reader),
        "switchback_design": attempt(lambda: context_for(one(design=switchback))),
        "no_reader": attempt(lambda: artifact_context(None, None)),  # type: ignore[arg-type]
    }


def _context_edits() -> dict[str, Callable[[dict[str, Any]], Any]]:
    def entry(payload: dict[str, Any]) -> dict[str, Any]:
        return payload["extension_catalog"][0]

    return {
        "unchanged": lambda p: None,
        "no_window_days": lambda p: p.pop("window_days"),
        "window_days_not_object": lambda p: p.update(window_days="2025-01-10"),
        "window_days_extra_edge": lambda p: p["window_days"].update(other=None),
        "window_start_null": lambda p: p["window_days"].update(start=None),
        "window_start_not_iso": lambda p: p["window_days"].update(start="2025-1-10"),
        "window_start_number": lambda p: p["window_days"].update(start=20250110),
        "window_end_before_start": lambda p: p["window_days"].update(end="2025-01-09"),
        "window_end_without_horizon": lambda p: p["window_days"].update(observation_horizon=None),
        "window_horizon_before_end": lambda p: p["window_days"].update(
            observation_horizon="2025-01-30"
        ),
        "window_open_ended": lambda p: p["window_days"].update(end=None, observation_horizon=None),
        "context_format_1_in_payload": lambda p: p.update(context_format=1),
        "no_catalog": lambda p: p.pop("extension_catalog"),
        "catalog_not_array": lambda p: p.update(extension_catalog={}),
        "catalog_entry_not_object": lambda p: p.update(extension_catalog=[1]),
        "catalog_duplicate": lambda p: p["extension_catalog"].append(entry(p)),
        "catalog_unknown_kind": lambda p: entry(p)["request"].update(kind="other"),
        "catalog_definition_hash": lambda p: entry(p).update(definition_sha256="0" * 64),
        "catalog_source_hash": lambda p: entry(p).update(source_provenance_sha256="0" * 64),
        "catalog_definition_not_canonical": lambda p: entry(p).update(
            canonical_definition_json='{"populations": ["assigned"], "kind": "assignment_counts"}'
        ),
        "catalog_recipe_not_hash_only": lambda p: entry(p).update(
            canonical_source_recipe_json='{"sql":"SELECT 1"}'
        ),
        "catalog_recipe_format_1": lambda p: entry(p).update(
            canonical_source_recipe_json=json.dumps(
                {"recipe_sha256": "0" * 64, "source_recipe_format": 1}, separators=(",", ":")
            )
        ),
        "switchback_design": lambda p: p["experiment"].update(design={"mechanism": "switchback"}),
        "exclusion_acknowledged": lambda p: p["experiment"].update(
            design={"mechanism": "encouragement", "exclusion_restriction": {"acknowledged": True}}
        ),
        "other_experiment_name": lambda p: p.update(experiment_name="other"),
        "source_mapping_not_digest": lambda p: p.update(source_mapping={"sql": "SELECT 1"}),
    }


@acall(
    "context.edited",
    "a pinned context whose payload was edited: the catalogue and the reopening it allows",
)
def _() -> Any:
    out = {}
    with published("dimensions") as pub:
        for name, edit in _context_edits().items():
            try:
                context = edited(pub.context, edit)
            except Exception as error:
                out[name] = {"model": {"$raised": raised(error)}}
                continue
            out[name] = {
                "catalog_kinds": attempt(
                    lambda c=context: [
                        e.request.kind for e in unit_day_artifact_extension_catalog(c)
                    ]
                ),
                "reopen": attempt(
                    lambda c=context: (
                        from_unit_day_artifact(pub.store, pub.ref, expected_context=c)[1].close()
                        or "opened"
                    )
                ),
            }
    return out


@call("context.model", "ArtifactContext as a model: what its own validation refuses")
def _() -> Any:
    digest_of = lambda text: context_sha256({"canonical_json": text})  # noqa: E731
    format_1 = '{"context_format":1,"experiment_name":"exp"}'

    def build(text: str, sha: Any = None, **more: Any) -> Any:
        return attempt(
            lambda: ArtifactContext(
                canonical_json=text, sha256=digest_of(text) if sha is None else sha, **more
            )
        )

    return {
        "valid": build(CONTEXT_PAYLOAD),
        "default_format": attempt(
            lambda: (
                ArtifactContext(
                    canonical_json=CONTEXT_PAYLOAD, sha256=digest_of(CONTEXT_PAYLOAD)
                ).context_format
            )
        ),
        "wrong_digest": build(CONTEXT_PAYLOAD, "0" * 64),
        "uppercase_digest": build(CONTEXT_PAYLOAD, digest_of(CONTEXT_PAYLOAD).upper()),
        "short_digest": build(CONTEXT_PAYLOAD, "abc"),
        "digest_not_text": build(CONTEXT_PAYLOAD, 5),
        "whitespace": build('{"context_format": 2}'),
        "key_order": build('{"experiment_name":"exp","context_format":2}'),
        "not_json": build("{"),
        "array": build("[]"),
        "scalar": build("2"),
        "empty": build(""),
        "nan": build('{"a":NaN,"context_format":2}'),
        "big_integer": build('{"a":9007199254740993,"context_format":2}'),
        "float_spelling": build('{"a":1.50,"context_format":2}'),
        "duplicate_key": build('{"context_format":2,"context_format":2}'),
        "payload_without_format": build('{"experiment_name":"exp"}'),
        "payload_format_1_model_2": build(format_1),
        "format_1": build(format_1, context_format=1),
        "format_3": build(CONTEXT_PAYLOAD, context_format=3),
        "format_true": build(CONTEXT_PAYLOAD, context_format=True),
        "extra_field": build(CONTEXT_PAYLOAD, other=1),
        "frozen": attempt(
            lambda: setattr(
                ArtifactContext(canonical_json=CONTEXT_PAYLOAD, sha256=digest_of(CONTEXT_PAYLOAD)),
                "sha256",
                "0" * 64,
            )
        ),
        "format_1_catalog": attempt(
            lambda: unit_day_artifact_extension_catalog(
                ArtifactContext(
                    context_format=1, canonical_json=format_1, sha256=digest_of(format_1)
                )
            )
        ),
        "minimal_catalog": attempt(
            lambda: unit_day_artifact_extension_catalog(
                ArtifactContext(canonical_json=CONTEXT_PAYLOAD, sha256=digest_of(CONTEXT_PAYLOAD))
            )
        ),
        "catalog_of_none": attempt(lambda: unit_day_artifact_extension_catalog(None)),  # type: ignore[arg-type]
    }


@call(
    "context.unvalidated",
    "contexts built without the model's own validation: what reading the catalogue refuses",
)
def _() -> Any:
    digest_of = lambda text: context_sha256({"canonical_json": text})  # noqa: E731
    cases: dict[str, dict[str, Any]] = {
        "valid": {"canonical_json": CONTEXT_PAYLOAD, "sha256": digest_of(CONTEXT_PAYLOAD)},
        "payload_not_text": {"canonical_json": 5, "sha256": SHA},
        "payload_none": {"canonical_json": None, "sha256": SHA},
        "invalid_json": {"canonical_json": "{", "sha256": digest_of("{")},
        "not_canonical": {
            "canonical_json": '{"context_format": 2}',
            "sha256": digest_of('{"context_format": 2}'),
        },
        "array": {"canonical_json": "[]", "sha256": digest_of("[]")},
        "payload_without_format": {
            "canonical_json": '{"experiment_name":"exp"}',
            "sha256": digest_of('{"experiment_name":"exp"}'),
        },
        "wrong_digest": {"canonical_json": CONTEXT_PAYLOAD, "sha256": "0" * 64},
        "digest_not_hex": {"canonical_json": CONTEXT_PAYLOAD, "sha256": "xyz"},
        "digest_none": {"canonical_json": CONTEXT_PAYLOAD, "sha256": None},
        "format_text": {
            "context_format": "2",
            "canonical_json": CONTEXT_PAYLOAD,
            "sha256": digest_of(CONTEXT_PAYLOAD),
        },
        "format_missing": {
            "context_format": None,
            "canonical_json": CONTEXT_PAYLOAD,
            "sha256": SHA,
        },
    }
    return {
        name: attempt(
            lambda f=fields: unit_day_artifact_extension_catalog(
                ArtifactContext.model_construct(**{"context_format": 2, **f})
            )
        )
        for name, fields in cases.items()
    }


@acall(
    "models.extension_edits",
    "each kind of extension record edited field by field: what its model refuses",
)
def _() -> Any:
    def records(scenario: str) -> dict[str, Any]:
        with published(scenario) as pub:
            return {extension.kind: extension for extension in manifest_of(pub).extensions}

    naive = datetime(2025, 3, 1)
    offset = datetime(2025, 3, 1, tzinfo=timezone(timedelta(hours=2)))
    edits: dict[str, tuple[str, dict[str, dict[str, Any]]]] = {
        "cuped_preperiod": (
            "cuped",
            {
                "window_start_bool": {"window_start_days": True},
                "window_end_positive": {"window_end_days": 1},
                "window_empty": {"window_start_days": 0},
                "window_start_text": {"window_start_days": "-14"},
                "aggregation_max": {"aggregation": "max"},
                "metric_blank": {"metric_name": ""},
                "version_2": {"extension_version": 2},
                "version_4": {"extension_version": 4},
            },
        ),
        "cuped_measure_covariate": (
            "mixed",
            {
                "window_start_bool": {"window_start_days": True},
                "window_end_positive": {"window_end_days": 1},
                "window_empty": {"window_start_days": 0},
                "aggregation_median": {"aggregation": "median"},
                "covariate_padded": {"covariate_name": " pre_revenue"},
                "version_3": {"extension_version": 3},
            },
        ),
        "assignment_counts": (
            "ledger",
            {
                "version_1_with_rows": {"extension_version": 1},
                "version_4": {"extension_version": 4},
                "version_2": {"extension_version": 2},
                "rows_removed": {"identity_relation": None},
                "negative_mixed": {"mixed_unit_count": -1},
                "mixed_as_float": {"mixed_unit_count": 1.0},
                "populations_reversed": {"populations": ("triggered", "assigned")},
                "populations_empty": {"populations": ()},
                "fingerprint_short": {"assignment_fingerprint_sha256": "ab"},
            },
        ),
        "trigger_population": (
            "trigger",
            {
                "cutoff_naive": {"observation_cutoff_ts": naive},
                "cutoff_offset": {"observation_cutoff_ts": offset},
                "cutoff_none": {"observation_cutoff_ts": None},
                "complete_through_none": {"complete_through_ts": None},
                "complete_through_naive": {"complete_through_ts": naive},
                "version_1": {"extension_version": 1},
                "trigger_blank": {"trigger_name": ""},
            },
        ),
        "trigger_measure_stats": (
            "trigger",
            {
                "two_metrics": {"metric_names": ("revenue", "purchase_rate")},
                "no_metric": {"metric_names": ()},
                "metric_padded": {"metric_names": (" revenue",)},
                "cutoff_naive": {"observation_cutoff_ts": naive},
                "complete_through_none": {"complete_through_ts": None},
                "trigger_version_2": {"trigger_extension_version": 2},
                "population_digest_short": {"trigger_population_content_sha256": "ab"},
            },
        ),
        "encouragement_uptake": (
            "encouragement",
            {
                "window_zero": {"window_days": 0},
                "window_bool": {"window_days": True},
                "window_one": {"window_days": 1},
                "window_none": {"window_days": None},
                "one_sided_text": {"one_sided": "yes"},
                "version_1": {"extension_version": 1},
                "version_3": {"extension_version": 3},
                "observation_edge_none": {"observation_edge": None},
            },
        ),
        "site_volume": (
            "sitewide",
            {
                "no_measure_keys": {"measure_keys": ()},
                "repeated_measure_keys": {"measure_keys": ("a", "a")},
                "unsorted_measure_keys": {"measure_keys": ("b", "a")},
                "first_after_last": {"first_ds": date(2025, 2, 1)},
                "freshness_missing": {"freshness": {}},
            },
        ),
        "unit_covariate": (
            "observational",
            {"property_blank": {"covariate_name": ""}, "version_2": {"extension_version": 2}},
        ),
        "cluster_identity": ("cluster", {"cluster_padded": {"cluster_name": " store_id"}}),
        "breakout_dimension": (
            "dimensions",
            {
                "as_of_event_time": {"as_of": "event_time"},
                "dimension_blank": {"dimension_name": ""},
            },
        ),
    }
    out: dict[str, Any] = {}
    cache: dict[str, dict[str, Any]] = {}
    for kind, (scenario, changes) in edits.items():
        if scenario not in cache:
            cache[scenario] = records(scenario)
        saved = cache[scenario].get(kind)
        if saved is None:
            out[kind] = "not stored"
            continue
        body = saved.model_dump(mode="python")
        out[kind] = {
            "saved": wire(saved),
            "edits": {
                name: attempt(
                    lambda c=change, r=saved, b=body: wire(type(r).model_validate({**b, **c}))
                )
                for name, change in changes.items()
            },
        }
    return out


# --------------------------------------------------------------------------------------
# The models of the saved format
# --------------------------------------------------------------------------------------

SHA = "ab" * 32
ARTIFACT, GENERATION = uuid.UUID(int=1), uuid.UUID(int=2)


@call("models.requests", "every extension request: its fields, saved form, and what it refuses")
def _() -> Any:
    def made(build: Callable[[], Any]) -> Any:
        return attempt(
            lambda: {"model": build(), "saved": wire(build()), "digest": request_sha256(build())}
        )

    return {
        "breakout_dimension": made(
            lambda: BreakoutDimensionRequest(property_name="country", source_name="events")
        ),
        "factor_dimension": made(
            lambda: FactorDimensionRequest(property_name="country", source_name="events")
        ),
        "cluster_identity": made(lambda: ClusterIdentityRequest(cluster_name="store_id")),
        "cuped_preperiod": made(lambda: CupedPreperiodRequest(metric_name="revenue")),
        "assignment_counts": made(lambda: AssignmentCountsRequest()),
        "assignment_counts_both": made(
            lambda: AssignmentCountsRequest(populations=("triggered", "assigned"))
        ),
        "trigger_population": made(lambda: TriggerPopulationRequest(trigger_name="saw_surface")),
        "trigger_measure_stats": made(
            lambda: TriggerMeasureStatsRequest(
                trigger_name="saw_surface", metric_names=("revenue",)
            )
        ),
        "encouragement_uptake": made(lambda: EncouragementUptakeRequest(uptake_name="clicked")),
        "site_volume": made(lambda: SiteVolumeRequest(metric_names=("spend", "orders"))),
        "unit_covariate": made(
            lambda: UnitCovariateRequest(property_name="tenure", source_name="events")
        ),
        "unit_covariate_level": made(
            lambda: UnitCovariateLevelRequest(property_name="country", source_name="events")
        ),
        "refused": {
            "wrong_kind": attempt(
                lambda: BreakoutDimensionRequest(
                    kind="factor_dimension", property_name="country", source_name="events"
                )
            ),
            "blank_name": attempt(
                lambda: BreakoutDimensionRequest(property_name="", source_name="events")
            ),
            "padded_name": attempt(
                lambda: BreakoutDimensionRequest(property_name=" country", source_name="events")
            ),
            "name_with_newline": attempt(lambda: ClusterIdentityRequest(cluster_name="a\nb")),
            "name_with_nul": attempt(lambda: CupedPreperiodRequest(metric_name="a\x00b")),
            "name_not_text": attempt(lambda: CupedPreperiodRequest(metric_name=3)),  # type: ignore[arg-type]
            "missing_field": attempt(lambda: BreakoutDimensionRequest(property_name="country")),  # type: ignore[call-arg]
            "extra_field": attempt(
                lambda: ClusterIdentityRequest(cluster_name="store_id", other=1)  # type: ignore[call-arg]
            ),
            "no_populations": attempt(lambda: AssignmentCountsRequest(populations=())),
            "unknown_population": attempt(
                lambda: AssignmentCountsRequest(populations=("assigned", "exposed"))  # type: ignore[arg-type]
            ),
            "repeated_population": attempt(
                lambda: AssignmentCountsRequest(populations=("assigned", "assigned"))
            ),
            "triggered_only": attempt(lambda: AssignmentCountsRequest(populations=("triggered",))),
            "two_trigger_metrics": attempt(
                lambda: TriggerMeasureStatsRequest(
                    trigger_name="saw_surface", metric_names=("revenue", "orders")
                )
            ),
            "no_trigger_metric": attempt(
                lambda: TriggerMeasureStatsRequest(trigger_name="saw_surface", metric_names=())
            ),
            "site_volume_no_metric": attempt(lambda: SiteVolumeRequest(metric_names=())),
            "site_volume_unsorted": attempt(
                lambda: wire(SiteVolumeRequest(metric_names=("spend", "orders", "é")))
            ),
            "site_volume_repeated": attempt(
                lambda: SiteVolumeRequest(metric_names=("spend", "spend"))
            ),
            "frozen": attempt(
                lambda: setattr(
                    ClusterIdentityRequest(cluster_name="store_id"), "cluster_name", "x"
                )
            ),
        },
    }


def _relation(role: str = "exposures", **more: Any) -> dict[str, Any]:
    keys = {
        "exposures": ("experiment_id", "unit_id"),
        "measure_stats": ("experiment_id", "unit_id", "ds", "measure_key"),
    }
    return {
        "digest_format": 4,
        "artifact_id": ARTIFACT,
        "generation_id": GENERATION,
        "role": role,
        "relation": {"schema": "artifacts", "name": f"ud_{role}"},
        "schema_sha256": SHA,
        "content_sha256": SHA,
        "row_count": 2,
        "primary_key": keys.get(role, ("experiment_id", "unit_id")),
        **more,
    }


@call("models.references", "locators, the pinned reference and relation references: validation")
def _() -> Any:
    def locator(**fields: Any) -> Any:
        return attempt(lambda: wire(RelationLocator(**fields)))

    def ref(**more: Any) -> Any:
        fields = {
            "artifact_id": ARTIFACT,
            "generation_id": GENERATION,
            "manifest": {"schema": "artifacts", "name": "ud_manifest"},
            "manifest_sha256": SHA,
            **more,
        }
        return attempt(lambda: wire(UnitDayArtifactRef(**fields)))

    def relation(**more: Any) -> Any:
        return attempt(lambda: wire(ArtifactRelationRef(**_relation(**more))))

    def round_trip() -> Any:
        original = UnitDayArtifactRef(
            artifact_id=ARTIFACT,
            generation_id=GENERATION,
            manifest=RelationLocator(catalog="memory", schema_name="artifacts", name="m"),
            manifest_sha256=SHA,
        )
        return {
            "json": original.model_dump_json(),
            "from_json": UnitDayArtifactRef.model_validate_json(original.model_dump_json())
            == original,
            "from_python": UnitDayArtifactRef.model_validate(original.model_dump()) == original,
            "pickle": pickle.loads(pickle.dumps(original)) == original,
            "deepcopy": copy.deepcopy(original) == original,
            "hashable": len({original, copy.deepcopy(original)}),
        }

    return {
        "locator": {
            "name_only": locator(name="relation"),
            "by_alias": locator(schema="artifacts", name="relation"),
            "by_field_name": locator(schema_name="artifacts", name="relation"),
            "with_catalog": locator(catalog="memory", schema_name="artifacts", name="relation"),
            "empty_name": locator(name=""),
            "long_name": locator(name="n" * 256),
            "longest_name": attempt(lambda: len(RelationLocator(name="n" * 255).name)),
            "dotted_name": locator(name="a.b"),
            "quoted_name": locator(name='a"b'),
            "spaced_name": locator(name="a b"),
            "padded_name": locator(name=" a"),
            "semicolon": locator(name="a;drop"),
            "newline": locator(name="a\nb"),
            "nul": locator(name="a\x00b"),
            "unicode_name": locator(name="é"),
            "uppercase_name": locator(name="Relation"),
            "hyphen": locator(name="a-b"),
            "leading_digit": locator(name="1a"),
            "schema_with_dot": locator(schema="a.b", name="r"),
            "empty_schema": locator(schema="", name="r"),
            "name_not_text": locator(name=3),
            "extra_field": locator(name="r", table="t"),
        },
        "reference": {
            "valid": ref(),
            "text_identifiers": ref(artifact_id=str(ARTIFACT), generation_id=GENERATION.hex),
            "round_trip": attempt(round_trip),
            "uppercase_digest": ref(manifest_sha256=SHA.upper()),
            "prefixed_digest": ref(manifest_sha256="sha256:" + SHA),
            "short_digest": ref(manifest_sha256=SHA[:-1]),
            "digest_not_text": ref(manifest_sha256=None),
            "bad_artifact_id": ref(artifact_id="not-a-uuid"),
            "missing_generation": ref(generation_id=None),
            "locator_as_text": ref(manifest="artifacts.ud_manifest"),
            "extra_field": ref(note="x"),
        },
        "relation": {
            "valid": relation(),
            "default_digest_format": attempt(
                lambda: (
                    ArtifactRelationRef(
                        **{k: v for k, v in _relation().items() if k != "digest_format"}
                    ).digest_format
                )
            ),
            "digest_formats": {
                str(value): relation(digest_format=value) for value in (0, 1, 2, 3, 4, 5, "4", True)
            },
            "unknown_role": relation(role="other"),
            "row_count_negative": relation(row_count=-1),
            "row_count_zero": relation(row_count=0),
            "row_count_bool": relation(row_count=True),
            "row_count_float": relation(row_count=2.0),
            "row_count_text": relation(row_count="2"),
            "row_count_2**63": relation(row_count=2**63),
            "no_primary_key": relation(primary_key=()),
            "repeated_primary_key": relation(primary_key=("unit_id", "unit_id")),
            "unsafe_primary_key": relation(primary_key=("unit id",)),
            "primary_key_text": relation(primary_key="unit_id"),
            "schema_digest_uppercase": relation(schema_sha256=SHA.upper()),
            "content_digest_short": relation(content_sha256="ab"),
        },
        "base": {
            "valid": attempt(
                lambda: wire(
                    BaseRelations(exposures=_relation(), measure_stats=_relation("measure_stats"))
                )
            ),
            "swapped": attempt(
                lambda: BaseRelations(
                    exposures=_relation("measure_stats"), measure_stats=_relation()
                )
            ),
            "stats_role": attempt(
                lambda: BaseRelations(exposures=_relation(), measure_stats=_relation())
            ),
            "other_artifact": attempt(
                lambda: BaseRelations(
                    exposures=_relation(),
                    measure_stats=_relation("measure_stats", artifact_id=uuid.UUID(int=9)),
                )
            ),
            "other_generation": attempt(
                lambda: BaseRelations(
                    exposures=_relation(),
                    measure_stats=_relation("measure_stats", generation_id=uuid.UUID(int=9)),
                )
            ),
            "exposures_key": attempt(
                lambda: BaseRelations(
                    exposures=_relation(primary_key=("unit_id",)),
                    measure_stats=_relation("measure_stats"),
                )
            ),
            "stats_key": attempt(
                lambda: BaseRelations(
                    exposures=_relation(),
                    measure_stats=_relation("measure_stats", primary_key=("unit_id", "ds")),
                )
            ),
        },
    }


@call(
    "models.measures", "measure records, metric bindings and freshness: validation and saved form"
)
def _() -> Any:
    def measure(**more: Any) -> Any:
        fields = {
            "measure_key": "measure_a",
            "source_provenance_sha256": SHA,
            "freshness": {"loaded_through": date(2025, 1, 24)},
            **more,
        }
        return attempt(lambda: wire(MeasureManifest(**fields)))

    return {
        "measure": {
            "minimal": measure(),
            "explicit_none_edges": measure(
                event_horizon=None, certified_edge=None, observed_edge=None
            ),
            "edges": measure(
                event_horizon=date(2025, 1, 20),
                certified_edge=date(2025, 1, 31),
                observed_edge=date(2025, 2, 1),
                outcome_domain="continuous",
            ),
            "domain_unknown_explicit": measure(outcome_domain="unknown"),
            "domain_other": measure(outcome_domain="binary"),
            "blank_key": measure(measure_key=""),
            "padded_key": measure(measure_key=" a"),
            "bad_digest": measure(source_provenance_sha256="x"),
            "freshness_text_date": measure(freshness={"loaded_through": "2025-01-24"}),
            "freshness_datetime": measure(freshness={"loaded_through": datetime(2025, 1, 24, 12)}),
            "freshness_missing": measure(freshness={}),
        },
        "freshness": {
            "default": attempt(lambda: wire(Freshness(loaded_through=date(2025, 1, 24)))),
            "complete": attempt(
                lambda: wire(Freshness(loaded_through=date(2025, 1, 24), declared_complete=True))
            ),
            "complete_not_bool": attempt(
                lambda: wire(Freshness(loaded_through=date(2025, 1, 24), declared_complete="yes"))  # type: ignore[arg-type]
            ),
        },
        "simple": {
            "valid": attempt(
                lambda: wire(SimpleMetricMeasure(metric_name="revenue", measure_key="measure_a"))
            ),
            "blank_metric": attempt(
                lambda: SimpleMetricMeasure(metric_name="", measure_key="measure_a")
            ),
            "kind_ratio": attempt(
                lambda: SimpleMetricMeasure(kind="ratio", metric_name="m", measure_key="a")  # type: ignore[arg-type]
            ),
        },
        "ratio": {
            "valid": attempt(
                lambda: wire(
                    RatioMetricMeasure(
                        metric_name="r", numerator_measure_key="a", denominator_measure_key="b"
                    )
                )
            ),
            "same_measure": attempt(
                lambda: RatioMetricMeasure(
                    metric_name="r", numerator_measure_key="a", denominator_measure_key="a"
                )
            ),
            "same_measure_allowed": attempt(
                lambda: wire(
                    RatioMetricMeasure(
                        metric_name="r",
                        numerator_measure_key="a",
                        denominator_measure_key="a",
                        allow_same_measure=True,
                    )
                )
            ),
        },
    }


def _manifest_edits() -> dict[str, Callable[[dict[str, Any]], Any]]:
    """Edits of a saved manifest; unless named ``*_resealed`` the digest is left stale."""

    def extension(body: dict[str, Any], kind: str) -> dict[str, Any]:
        return next(item for item in body["extensions"] if item["kind"] == kind)

    return {
        "unchanged": lambda b: None,
        "digest_zeroed": lambda b: b.update(manifest_sha256="0" * 64),
        "experiment_renamed": lambda b: b.update(experiment_id="other"),
        "experiment_blank": lambda b: b.update(experiment_id=""),
        "artifact_format_2": lambda b: b.update(artifact_format=2),
        "created_at_naive": lambda b: b.update(created_at=datetime(2025, 1, 1)),
        "created_at_offset": lambda b: b.update(
            created_at=datetime(2025, 1, 1, tzinfo=timezone(timedelta(hours=2)))
        ),
        "day_boundary_named_zone": lambda b: b.update(day_boundary="America/New_York"),
        "day_boundary_offset": lambda b: b.update(day_boundary="UTC-05:00"),
        "first_after_last": lambda b: b.update(first_ds=date(2025, 2, 1)),
        "other_artifact_id": lambda b: b.update(artifact_id=uuid.UUID(int=5)),
        "other_generation_id": lambda b: b.update(generation_id=uuid.UUID(int=5)),
        "exposures_row_count": lambda b: b["base"]["exposures"].update(row_count=79),
        "exposures_role": lambda b: b["base"]["exposures"].update(role="measure_stats"),
        "exposures_other_generation": lambda b: b["base"]["exposures"].update(
            generation_id=uuid.UUID(int=5)
        ),
        "exposures_key": lambda b: b["base"]["exposures"].update(primary_key=("unit_id",)),
        "measures_reordered": lambda b: b.update(measures=b["measures"][::-1]),
        "measure_removed": lambda b: b.update(measures=b["measures"][:-1]),
        "measure_repeated": lambda b: b.update(measures=(*b["measures"], b["measures"][0])),
        "measure_domain": lambda b: b["measures"][0].update(outcome_domain="continuous"),
        "metric_measures_reordered": lambda b: b.update(metric_measures=b["metric_measures"][::-1]),
        "metric_binding_removed": lambda b: b.update(metric_measures=b["metric_measures"][1:]),
        "metric_binding_unknown_measure": lambda b: b["metric_measures"][0].update(
            measure_key="measure_other"
        ),
        "metric_binding_renamed": lambda b: b["metric_measures"][0].update(metric_name="other"),
        "metric_binding_repeated": lambda b: b.update(
            metric_measures=(*b["metric_measures"], b["metric_measures"][0])
        ),
        "extensions_reordered": lambda b: b.update(extensions=b["extensions"][::-1]),
        "extension_removed": lambda b: b.update(extensions=b["extensions"][:-1]),
        "extension_repeated": lambda b: b.update(extensions=(*b["extensions"], b["extensions"][0])),
        "extension_definition_digest": lambda b: b["extensions"][0].update(
            definition_sha256="0" * 64
        ),
        "extension_source_digest": lambda b: b["extensions"][0].update(
            source_provenance_sha256="0" * 64
        ),
        "extension_version_2": lambda b: b["extensions"][0].update(extension_version=2),
        "extension_version_4_without_rows": lambda b: extension(b, "assignment_counts").update(
            extension_version=4
        ),
        "extension_kind_relabelled": lambda b: extension(b, "breakout_dimension").update(
            kind="factor_dimension", factor_name="country"
        ),
        "extension_relation_role": lambda b: extension(b, "breakout_dimension")["relation"].update(
            role="factor_dimension"
        ),
        "extension_other_generation": lambda b: extension(b, "breakout_dimension")[
            "relation"
        ].update(generation_id=uuid.UUID(int=5)),
        "extension_dimension_renamed": lambda b: extension(b, "breakout_dimension").update(
            dimension_name="tenure"
        ),
        "assignment_populations": lambda b: extension(b, "assignment_counts").update(
            populations=("assigned", "triggered")
        ),
        "context_other": lambda b: b.update(
            context={
                "context_format": 2,
                "canonical_json": CONTEXT_PAYLOAD,
                "sha256": context_sha256({"canonical_json": CONTEXT_PAYLOAD}),
            }
        ),
        "context_digest": lambda b: b["context"].update(sha256="0" * 64),
        "cutoff_removed": lambda b: b.pop("observation_cutoff_ts"),
        "cutoff_naive": lambda b: b.update(observation_cutoff_ts=datetime(2025, 3, 1)),
        "cutoff_other": lambda b: b.update(observation_cutoff_ts=datetime(2025, 2, 1, tzinfo=UTC)),
        "last_ds_later": lambda b: b.update(last_ds=date(2025, 3, 1)),
        "measure_freshness": lambda b: b["measures"][0]["freshness"].update(declared_complete=True),
        "measure_edge_removed": lambda b: b["measures"][0].pop("certified_edge"),
        "extra_field": lambda b: b.update(note="x"),
    }


@acall(
    "models.manifest_edits",
    "a saved manifest edited field by field: what the model refuses, stale and resealed",
)
def _() -> Any:
    with published("dimensions") as pub:
        manifest = manifest_of(pub)
    # Edits are made on the Python dump, the form whose canonical JSON the digest covers.
    saved = manifest.model_dump(mode="python")
    out: dict[str, Any] = {}
    for name, edit in _manifest_edits().items():
        stale = copy.deepcopy(saved)
        try:
            edit(stale)
        except Exception as error:
            out[name] = {"edit": {"$raised": raised(error)}}
            continue
        resealed = copy.deepcopy(stale)
        try:
            resealed["manifest_sha256"] = manifest_sha256(resealed)
            seal = None
        except Exception as error:
            # The refusal's context repeats the whole body, creation time included.
            seal = {"$raised": {key: raised(error).get(key) for key in ("class", "code")}}
        out[name] = {
            "stale": attempt(
                lambda body=stale: (
                    UnitDayArtifactManifest.model_validate(body).manifest_sha256 and "accepted"
                )
            ),
            "resealed": seal
            if seal is not None
            else attempt(
                lambda body=resealed: (
                    UnitDayArtifactManifest.model_validate(body).manifest_sha256 and "accepted"
                )
            ),
        }
    out["json_round_trip"] = attempt(
        lambda: UnitDayArtifactManifest.model_validate_json(manifest.model_dump_json()) == manifest
    )
    out["saved_json_digest_recomputes"] = attempt(
        lambda: manifest_sha256(wire(manifest)) == manifest.manifest_sha256
    )
    return out


# --------------------------------------------------------------------------------------
# Choosing what a publication stores
# --------------------------------------------------------------------------------------


def stored_kinds(pub: Published, ref: Any = None) -> list[str]:
    return [extension.kind for extension in manifest_of(pub, ref).extensions]


def publish_with(
    declared: Mapping[str, Any] | str,
    choose: Callable[[Any], Sequence[Any]],
    *,
    snapshot: Any = "certified",
    **publish_options: Any,
) -> Any:
    """Publish with the extensions ``choose(context)`` returns; the kinds stored, or the refusal."""
    statements = LEDGER if declared == "ledger" else ()
    if isinstance(declared, str):
        declared = SCENARIOS[declared]()
    with warehouse(None, *statements) as con, bound(con, declared, snapshot=snapshot) as native:
        context = artifact_context(*native)
        store = WarehouseArtifactStore(con, schema_name="artifacts")
        ref = pin(
            publish_unit_day_artifact(*native, store, extensions=choose(context), **publish_options)
        )
        return stored_kinds(Published(con, native, context, store, ref))


@acall("select.requests", "the forms a requested extension may take, and the ones refused")
def _() -> Any:
    country = BreakoutDimensionRequest(property_name="country", source_name="events")

    @dataclass
    class Wrapper:
        request: Any

    return {
        "none": attempt(lambda: publish_with("dimensions", lambda c: ())),
        "omitted": attempt(
            lambda: (
                publish_with("dimensions", lambda c: (), extensions=())
                if False
                else publish_with("dimensions", lambda c: [])
            )
        ),
        "typed": attempt(lambda: publish_with("dimensions", lambda c: [country])),
        "mapping": attempt(lambda: publish_with("dimensions", lambda c: [wire(country)])),
        "wrapped": attempt(lambda: publish_with("dimensions", lambda c: [Wrapper(country)])),
        "catalog_entry": attempt(
            lambda: publish_with("dimensions", lambda c: unit_day_artifact_extension_catalog(c)[:1])
        ),
        "tuple": attempt(lambda: publish_with("dimensions", lambda c: (country,))),
        "generator": attempt(lambda: publish_with("dimensions", lambda c: iter([country]))),
        "reversed_order": attempt(
            lambda: publish_with("dimensions", lambda c: catalog_requests(c)[::-1])
        ),
        "twice": attempt(lambda: publish_with("dimensions", lambda c: [country, country])),
        "twice_typed_and_mapping": attempt(
            lambda: publish_with("dimensions", lambda c: [country, wire(country)])
        ),
        "not_in_catalog": attempt(
            lambda: publish_with(
                "dimensions",
                lambda c: [BreakoutDimensionRequest(property_name="plan", source_name="events")],
            )
        ),
        "other_source": attempt(
            lambda: publish_with(
                "dimensions",
                lambda c: [BreakoutDimensionRequest(property_name="country", source_name="other")],
            )
        ),
        "kind_absent_from_experiment": attempt(
            lambda: publish_with(
                "plain", lambda c: [ClusterIdentityRequest(cluster_name="store_id")]
            )
        ),
        "mapping_with_extra_key": attempt(
            lambda: publish_with("dimensions", lambda c: [{**wire(country), "note": 1}])
        ),
        "mapping_unknown_kind": attempt(
            lambda: publish_with("dimensions", lambda c: [{"kind": "other"}])
        ),
        "text": attempt(lambda: publish_with("dimensions", lambda c: ["breakout_dimension"])),
        "none_item": attempt(lambda: publish_with("dimensions", lambda c: [None])),
        "not_a_sequence": attempt(lambda: publish_with("dimensions", lambda c: 5)),  # type: ignore[arg-type,return-value]
        "both_populations_without_trigger": attempt(
            lambda: publish_with(
                "plain", lambda c: [AssignmentCountsRequest(populations=("assigned", "triggered"))]
            )
        ),
        "assigned_only_under_trigger": attempt(
            lambda: publish_with("trigger", lambda c: [AssignmentCountsRequest()])
        ),
        "site_volume_subset_of_metrics": attempt(
            lambda: publish_with("sitewide", lambda c: [SiteVolumeRequest(metric_names=("spend",))])
        ),
    }


@acall("select.added", "extensions a publication stores although they were not requested")
def _() -> Any:
    def kinds(scenario: str, *wanted: str, **options: Any) -> Any:
        return attempt(
            lambda: publish_with(scenario, lambda c: catalog_requests(c, wanted), **options)
        )

    return {
        "plain_nothing": kinds("plain"),
        "encouragement_nothing": kinds("encouragement"),
        "observational_nothing": kinds("observational"),
        "ledger_nothing": kinds("ledger"),
        "cluster_nothing": kinds("cluster"),
        "cuped_nothing": kinds("cuped"),
        "trigger_nothing": kinds("trigger"),
        "trigger_one_metric": attempt(
            lambda: publish_with(
                "trigger",
                lambda c: [
                    TriggerMeasureStatsRequest(
                        trigger_name="saw_surface", metric_names=("revenue",)
                    )
                ],
            )
        ),
        "trigger_population_only": kinds("trigger", "trigger_population"),
        "trigger_without_cutoff": kinds("trigger", "trigger_population", snapshot=None),
        "triggered_counts_without_cutoff": kinds("trigger", "assignment_counts", snapshot=None),
        "trigger_stats_without_cutoff": kinds("trigger", "trigger_measure_stats", snapshot=None),
        "trigger_nothing_without_cutoff": kinds("trigger", snapshot=None),
        "plain_without_cutoff": kinds("plain", "assignment_counts", snapshot=None),
    }


# --------------------------------------------------------------------------------------
# What an adopted artifact can be asked
# --------------------------------------------------------------------------------------


def asked(pair: Any, *, metric: str = "revenue", scopes: bool = True) -> dict[str, Any]:
    """Every workflow and query that takes ``(experiment, reader)``, on one adopted pair."""
    out = table(
        {
            "unit_counts": lambda: workflows.unit_counts(*pair),
            "srm": lambda: workflows.srm(*pair),
            "srm_fixed": lambda: workflows.srm(*pair, inference="fixed"),
            "srm_triggered": lambda: workflows.srm(*pair, population="triggered"),
            "trigger_rates": lambda: workflows.trigger_rates(*pair),
            "health": lambda: workflows.health_check(*pair).checks,
            "allocation_history": lambda: workflows.allocation_history(*pair),
            "breakout_summaries": lambda: workflows.breakout_summaries(*pair),
            "factor_summaries": lambda: workflows.factor_summaries(*pair),
            "planning_baseline": lambda: workflows.planning_baseline(*pair, metric),
            "metrics": lambda: [m.name for m in workflows.metrics(*pair)],
            "available_metrics": lambda: workflows.available_metrics(*pair),
            "experiment_definition": lambda: workflows.experiment_definition(*pair),
            "compiled_decision_plan": lambda: workflows.compiled_decision_plan(*pair).path,
            "materialize": lambda: workflows.materialize(*pair),
            "panel_sql": lambda: query.panel_sql(*pair),
            "summary_sql": lambda: query.summary_sql(*pair),
            "build_panel_for_metric": lambda: query.build_panel_for_metric(
                *pair, workflows.metrics(*pair)[0]
            ),
            "sequential_snapshot": lambda: workflows.sequential_snapshot(*pair),
            "assignment_diagnostic": lambda: workflows.assignment_diagnostic(*pair),
            "artifact_context": lambda: artifact_context(*pair),
            "publish_again": lambda: publish_unit_day_artifact(*pair, object()),  # type: ignore[arg-type]
        }
    )
    if scopes:
        out["views"] = {
            name: _rows_or_refusal(reading(pair, scope=scope))
            for name, scope in {
                "breakout": View(view="breakout"),
                "daily": View(view="daily", grain="daily"),
                "asof": View(view="asof", grain="asof"),
                "daily_values": View(view="daily", grain="daily", values=True),
                "triggered": View(view="run", population="triggered"),
            }.items()
        }
    return out


def _rows_or_refusal(read: Mapping[str, Any]) -> Any:
    """The number of readout rows of a reading, or the refusal it holds."""
    for key in ("run", "readout"):
        part = read.get(key)
        if isinstance(part, dict) and "$raised" in part:
            return part
    return {"rows": len(read["readout"]["$rows"]), "columns": len(read["readout"]["$columns"])}


def _asked_call(name: str, about: str, scenario: str, kinds: Sequence[str] | None) -> None:
    @acall(f"ask.{name}", about)
    def _() -> Any:
        with published(scenario, kinds=kinds) as pub, adopted(pub) as pair:
            return {"stored": stored_kinds(pub), **asked(pair)}


_asked_call("bare", "every operation on an artifact with no extension", "plain", ())
_asked_call("counts", "every operation with assignment counts only", "plain", None)
_asked_call("dimensions", "every operation with breakout and factor relations", "dimensions", None)
_asked_call(
    "dimensions_bare", "a declared breakout whose relation was not published", "dimensions", ()
)
_asked_call("trigger", "every operation with full trigger evidence", "trigger", None)
_asked_call(
    "trigger_population_only",
    "trigger membership without counts or triggered outcomes",
    "trigger",
    ("trigger_population",),
)
_asked_call(
    "trigger_without_outcomes",
    "trigger membership and counts without per-metric triggered rows",
    "trigger",
    ("trigger_population", "assignment_counts"),
)
_asked_call("cluster", "every operation with the cluster relation", "cluster", None)
_asked_call("cluster_bare", "a declared cluster whose relation was not published", "cluster", ())
_asked_call("ledger", "every operation with assignment identity rows", "ledger", None)
_asked_call(
    "cuped_bare", "CUPED bindings whose pre-period relations were not published", "cuped", ()
)


@acall(
    "ask.breakout",
    "the breakout view and the per-segment moment tables, beside the definitions route",
)
def _() -> Any:
    def more(pair: Any, pub: Published) -> Any:
        return {
            "breakout_summaries": workflows.breakout_summaries(*pair),
            "factor_summaries": workflows.factor_summaries(*pair),
            "summaries_one_metric": list(workflows.breakout_summaries(*pair, metrics=["revenue"])),
            "summaries_unknown_metric": attempt(
                lambda: workflows.breakout_summaries(*pair, metrics=["other"])
            ),
        }

    return both("dimensions", scope=View(view="breakout"), then=more, compacted=True)


def _view_call(name: str, about: str, scenario: str, scope: Any, **options: Any) -> None:
    @acall(f"ask.{name}", about)
    def _() -> Any:
        return both(scenario, scope=scope, compacted=True, **options)


_view_call(
    "daily",
    "per-day lift from the stored unit-day rows",
    "plain",
    View(view="daily", grain="daily"),
)
_view_call("asof", "cumulative lift as of each day", "plain", View(view="asof", grain="asof"))
_view_call(
    "daily_values",
    "per-day arm values",
    "plain",
    View(view="daily", grain="daily", values=True),
)
_view_call(
    "asof_values",
    "cumulative arm values as of each day",
    "plain",
    View(view="asof", grain="asof", values=True),
)
_view_call(
    "daily_one_metric",
    "a per-day view narrowed to one metric",
    "plain",
    View(view="daily", grain="daily"),
    metrics=["purchase_rate"],
)
_view_call(
    "triggered",
    "the triggered population from the stored trigger relations",
    "trigger",
    View(view="run", population="triggered"),
)
_view_call(
    "triggered_daily",
    "per-day lift of the triggered population",
    "trigger",
    View(view="daily", grain="daily", population="triggered"),
)
_view_call(
    "triggered_asof",
    "cumulative lift of the triggered population",
    "trigger",
    View(view="asof", grain="asof", population="triggered"),
)
_view_call(
    "cuped_breakout",
    "CUPED rows per segment",
    "cuped_dimensions",
    View(view="breakout"),
)
_view_call(
    "cluster_daily",
    "per-day lift under a declared cluster",
    "cluster",
    View(view="daily", grain="daily"),
)
SCENARIOS["cuped_dimensions"] = lambda: {
    **SCENARIOS["cuped"](),
    "experiments": [
        {**SCENARIOS["cuped"]()["experiments"][0], "breakouts": [{"property": "country"}]}
    ],
}


_view_call(
    "compliance_daily",
    "per-day compliance of an encouragement design from the stored uptake relation",
    "encouragement",
    View(view="daily", grain="daily"),
    estimands=["compliance"],
)
_view_call(
    "compliance_asof",
    "cumulative compliance of an encouragement design",
    "encouragement",
    View(view="asof", grain="asof"),
    estimands=["compliance"],
)
_view_call(
    "compliance_asof_windowed",
    "cumulative compliance with an uptake window",
    "encouragement_window",
    View(view="asof", grain="asof"),
    estimands=["compliance"],
)
_view_call(
    "encouragement_daily",
    "per-day ITT and LATE of an encouragement design",
    "encouragement",
    View(view="daily", grain="daily"),
)
_view_call(
    "encouragement_daily_itt",
    "per-day ITT of an encouragement design",
    "encouragement",
    View(view="daily", grain="daily"),
    estimands=["itt"],
)
_view_call(
    "compliance_daily_values",
    "per-day uptake values of an encouragement design",
    "encouragement",
    View(view="daily", grain="daily", values=True),
    estimands=["compliance"],
)
_view_call(
    "encouragement_open_ended",
    "encouragement with no declared end and no pinned cutoff: the uptake relation bounds the days",
    "encouragement_open_ended",
    View(view="asof", grain="asof"),
    estimands=["compliance"],
    bind={"snapshot": None},
)
_view_call(
    "open_ended_without_cutoff",
    "no declared end and no pinned cutoff: the stored rows bound the days",
    "open_ended",
    View(view="daily", grain="daily"),
    bind={"snapshot": None},
)
SCENARIOS["open_ended"] = lambda: definitions(end=None)
SCENARIOS["encouragement_trigger"] = lambda: one(design=ENCOURAGEMENT, trigger="saw_surface")
_view_call(
    "encouragement_open_ended_itt",
    "cumulative ITT of an encouragement design with no declared end and no pinned cutoff",
    "encouragement_open_ended",
    View(view="asof", grain="asof"),
    estimands=["itt"],
    bind={"snapshot": None},
)
_view_call(
    "triggered_compliance_asof",
    "cumulative compliance of the triggered population of an encouragement design",
    "encouragement_trigger",
    View(view="asof", grain="asof", population="triggered"),
    estimands=["compliance"],
)
_view_call(
    "triggered_encouragement",
    "ITT, compliance and LATE on the triggered population of an encouragement design",
    "encouragement_trigger",
    View(view="run", population="triggered"),
)


@acall(
    "ask.exports",
    "export_moments from adopted artifacts of other kinds: CUPED, several covariates, encouragement, a sequential checkpoint",
)
def _() -> Any:
    def exported(scenario: str, prepare: Callable[[Any], Any] | None = None) -> Any:
        def build() -> Any:
            with (
                published(scenario) as pub,
                adopted(pub) as pair,
                TemporaryDirectory() as directory,
            ):
                if prepare is not None:
                    prepare(pair)
                path, native_path = Path(directory, "a.parquet"), Path(directory, "n.parquet")
                workflows.export_moments(*pair, path)
                rows = pq.read_table(path).to_pylist()
                theirs = attempt(
                    lambda: (
                        prepare(pub.native) if prepare is not None else None,
                        workflows.export_moments(*pub.native, native_path),
                        pq.read_table(native_path).to_pylist(),
                    )[2]
                )
                return {
                    "rows": compact({"$columns": list(rows[0]), "$rows": norm(rows)}),
                    "definitions_export": {
                        "rows": len(theirs) if isinstance(theirs, list) else theirs,
                        "same_columns": isinstance(theirs, list)
                        and sorted(theirs[0]) == sorted(rows[0]),
                    },
                }

        return attempt(build)

    def checkpoint(pair: Any) -> Any:
        return workflows.capture_sequential(*pair, finalized=True, as_of=date(2025, 1, 31))

    return {
        "cuped": exported("cuped"),
        "mixed": exported("mixed"),
        "encouragement": exported("encouragement"),
        "cluster": exported("cluster"),
        "trigger": exported("trigger"),
        "dimensions": exported("dimensions"),
        "observational": exported("observational"),
        "sequential_before_capture": exported("sequential"),
        "sequential_after_capture": exported("sequential", checkpoint),
    }


@acall("ask.two_scopes", "the whole-window readout and a per-day view from one run")
def _() -> Any:
    with published("plain") as pub, adopted(pub) as pair:
        daily = View(view="daily", grain="daily")
        whole = View(view="run")
        # The whole-window view is declared by the artifact's experiment already.
        experiment = pair[0].with_views(daily)
        result = run(experiment, pair[1], views=(whole, daily))
        return {
            "views_declared": [wire(view) for view in experiment.views],
            "declared_again": attempt(lambda: pair[0].with_views(whole)),
            "whole": result.readout(whole).to_frame(backend="polars"),
            "daily": compact(norm(result.readout(daily).to_frame(backend="polars"))),
            "undeclared_view": attempt(
                lambda: run(pair[0], pair[1], views=(daily,)).readout(daily)
            ),
        }


@acall(
    "ask.run_options",
    "options of run() on an adopted artifact: methods, metrics, estimands, exploratory metrics",
)
def _() -> Any:
    with published("cuped") as pub, adopted(pub) as pair:

        def rows(**options: Any) -> Any:
            read = reading(pair, **options)
            if "readout" not in read or "$rows" not in read["readout"]:
                return read
            return [
                {
                    key: row[key]
                    for key in ("metric", "method", "method_role", "lift", "lb", "ub", "p_value")
                }
                for row in read["readout"]["$rows"]
            ]

        return {
            "default": rows(),
            "decision_method_cuped": rows(decision_method=Method(**CUPED)),
            "no_sensitivity": rows(sensitivity_methods=[]),
            "one_metric": rows(metrics=["revenue"]),
            "unknown_metric": rows(metrics=["other"]),
            "undeclared_catalog_metric": rows(metrics=["orders"]),
            "exploratory_metrics": rows(exploratory_metrics=["orders"]),
            "estimands_itt": rows(estimands=["itt"]),
            "estimands_late": rows(estimands=["late"]),
            "value_scale_absolute": rows(value_scale={"revenue": "absolute"}),
            "population_keyword": rows(population="triggered"),
            "run_id": attempt(
                lambda: run(*pair, run_id="fixed").metadata.scope.snapshot_id is not None
            ),
        }


@acall("ask.sitewide", "site-wide impact from the stored site-volume relation")
def _() -> Any:
    from increment import estimators

    with published("sitewide") as pub, adopted(pub) as pair:
        return {
            "stored": stored_kinds(pub),
            "spend": attempt(lambda: estimators.sitewide(*pair, "spend")),
            "visits": attempt(lambda: estimators.sitewide(*pair, "visits")),
            "ratio": attempt(lambda: estimators.sitewide(*pair, "spend_per_visit")),
            "conversion": attempt(lambda: estimators.sitewide(*pair, "purchase_rate")),
            "alpha_0.1": attempt(lambda: estimators.sitewide(*pair, "spend", alpha=0.1)),
            "named_arm": attempt(lambda: estimators.sitewide(*pair, "spend", arm="treatment")),
            "unknown_metric": attempt(lambda: estimators.sitewide(*pair, "other")),
            "definitions": attempt(lambda: estimators.sitewide(*pub.native, "spend")),
        }


@acall(
    "ask.sitewide_not_stored", "site-wide impact when the site-volume relation was not published"
)
def _() -> Any:
    from increment import estimators

    with published("sitewide", kinds=("assignment_counts",)) as pub, adopted(pub) as pair:
        return {
            "stored": stored_kinds(pub),
            "spend": attempt(lambda: estimators.sitewide(*pair, "spend")),
            "run": _rows_or_refusal(reading(pair)),
        }


@acall("ask.export_moments", "exporting an adopted artifact to a moments file and replaying it")
def _() -> Any:
    specs = [
        MetricSpec(name="revenue", type="mean", preferred_direction="increase"),
        MetricSpec(name="purchase_rate", type="conversion", preferred_direction="increase"),
        MetricSpec(
            name="d7_retention",
            type="retention",
            threshold_days=(7, 14),
            preferred_direction="increase",
        ),
    ]
    with published("plain") as pub, adopted(pub) as pair, TemporaryDirectory() as directory:
        path = Path(directory, "moments.parquet")
        workflows.export_moments(*pair, path)
        exported = pq.read_table(path).to_pylist()
        native_path = Path(directory, "native.parquet")
        workflows.export_moments(*pub.native, native_path)
        from_native = pq.read_table(native_path).to_pylist()
        mine = reading(pair, metrics=[spec.name for spec in specs])
        replayed = attempt(
            lambda: reading(from_moments(exported, metrics=specs, control="control"))
        )
        return {
            "rows": exported,
            "definitions_export_columns_same": sorted(exported[0]) == sorted(from_native[0]),
            "definitions_export_rows": len(from_native),
            "replay_agreement": attempt(lambda: agreement(replayed, mine)),
            "export_twice_same": attempt(
                lambda: (
                    (workflows.export_moments(*pair, path), pq.read_table(path).to_pylist())[1]
                    == exported
                )
            ),
            "export_to_directory": attempt(lambda: workflows.export_moments(*pair, directory)),
            "guide_replay_by_name": attempt(
                lambda: summary_rows(
                    reading(
                        from_moments(
                            exported,
                            metrics={"revenue": "mean"},
                            control="control",
                            experiment_id="exp",
                        )
                    )
                )
            ),
        }


@acall(
    "ask.after_close",
    "an adopted reader after close(): every request refuses, and close is repeatable",
)
def _() -> Any:
    with published("plain") as pub:
        experiment, reader = from_unit_day_artifact(
            pub.store, pub.ref, expected_context=pub.context
        )
        before = reader.closed
        reader.close()
        return {
            "closed_before": before,
            "closed_after": reader.closed,
            "close_again": attempt(reader.close),
            "run": attempt(lambda: run(experiment, reader)),
            "unit_counts": attempt(lambda: workflows.unit_counts(experiment, reader)),
            "export": attempt(
                lambda: workflows.export_moments(experiment, reader, "unused.parquet")
            ),
            "reopened_runs": _rows_or_refusal(
                reading(from_unit_day_artifact(pub.store, pub.ref, expected_context=pub.context))
            ),
            "as_context_manager": attempt(_closes_on_exit(pub)),
        }


def _closes_on_exit(pub: Published) -> Callable[[], Any]:
    def use() -> Any:
        experiment, reader = from_unit_day_artifact(
            pub.store, pub.ref, expected_context=pub.context
        )
        with reader:
            inside = reader.closed
        return {"inside": inside, "after": reader.closed}

    return use


# --------------------------------------------------------------------------------------
# The store: namespaces, pinned generations, dropping, and what tampering is refused
# --------------------------------------------------------------------------------------


def tables(con: Any, schema: str = "artifacts") -> dict[str, str]:
    """The tables and views of a schema, keyed by name: recorded in scrubbed-name order."""
    found = con.raw_sql(
        "SELECT table_name, table_type FROM information_schema.tables "
        f"WHERE table_schema = '{schema}'"
    ).fetchall()
    return {row[0]: row[1] for row in found}


def visible(store: Any) -> dict[str, Any]:
    """The manifests a store lists, keyed by manifest name."""
    return {item.manifest.name: wire(item) for item in store.visible_manifests}


def reopen(pub: Published, ref: Any = None, **options: Any) -> Any:
    """Reopen and run: the number of readout rows, or the refusal at either step."""
    try:
        with adopted(pub, ref, **options) as pair:
            return _rows_or_refusal(reading(pair))
    except Exception as error:
        return {"open": {"$raised": raised(error)}}


@acall(
    "store.lifecycle",
    "publish, list, verify, drop: each step and what the namespace holds after it",
)
def _() -> Any:
    with published("dimensions") as pub:
        store, ref = pub.store, pub.ref
        manifest = manifest_of(pub)
        steps: dict[str, Any] = {
            "tables": tables(pub.con),
            "visible": visible(store),
            "index_columns": pub.con.raw_sql(
                "SELECT table_name, column_name, data_type FROM information_schema.columns "
                "WHERE table_schema = 'artifacts' AND table_name LIKE 'ud_manifest%' "
                "ORDER BY table_name, ordinal_position"
            ).fetchall(),
            "index_row": pub.con.raw_sql(
                "SELECT artifact_id, generation_id, manifest_name, manifest_sha256 "
                "FROM artifacts.ud_manifest_index"
            ).fetchall(),
            "stored_manifest_json_is": {
                "canonical_json_of_the_model": pub.con.raw_sql(
                    "SELECT manifest_json FROM artifacts.ud_manifest_index"
                ).fetchall()[0][0]
                == canonical_json_bytes(manifest.model_dump(mode="python")).decode(),
                "the_model_json_dump": pub.con.raw_sql(
                    "SELECT manifest_json FROM artifacts.ud_manifest_index"
                ).fetchall()[0][0]
                == manifest.model_dump_json(),
                "parses_to_the_model": UnitDayArtifactManifest.model_validate_json(
                    pub.con.raw_sql(
                        "SELECT manifest_json FROM artifacts.ud_manifest_index"
                    ).fetchall()[0][0]
                )
                == manifest,
            },
        }
        with store.open_snapshot(ref) as snapshot:
            steps["snapshot"] = {
                "artifact_matches": snapshot.artifact_id == ref.artifact_id,
                "generation_matches": snapshot.generation_id == ref.generation_id,
                "manifest_wrong_digest": attempt(
                    lambda: snapshot.read_manifest(ref.manifest, expected_sha256="0" * 64)
                ),
                "manifest_other_locator": attempt(
                    lambda: snapshot.read_manifest(
                        RelationLocator(schema_name="artifacts", name="other"),
                        expected_sha256=ref.manifest_sha256,
                    )
                ),
                "verify_wrong_role": attempt(
                    lambda: snapshot.verify_relation(
                        manifest.base.exposures, expected_role="measure_stats"
                    )
                ),
                "verify_edited_ref": attempt(
                    lambda: snapshot.verify_relation(
                        manifest.base.exposures.model_copy(update={"content_sha256": "0" * 64}),
                        expected_role="exposures",
                    )
                ),
                "verify_edited_count": attempt(
                    lambda: snapshot.verify_relation(
                        manifest.base.exposures.model_copy(update={"row_count": 79}),
                        expected_role="exposures",
                    )
                ),
                "verify_edited_schema": attempt(
                    lambda: snapshot.verify_relation(
                        manifest.base.exposures.model_copy(update={"schema_sha256": "0" * 64}),
                        expected_role="exposures",
                    )
                ),
                "verified_columns": attempt(
                    lambda: list(
                        snapshot.verify_relation(
                            manifest.base.exposures, expected_role="exposures"
                        ).columns
                    )
                ),
            }
        with adopted(pub) as held:
            steps["drop"] = attempt(
                lambda: store.drop_generation(ref.artifact_id, ref.generation_id)
            )
            steps["after_drop"] = {
                "tables": tables(pub.con),
                "visible": visible(store),
                "tombstones": [
                    row[:2]
                    for row in pub.con.raw_sql(
                        "SELECT * FROM artifacts.ud_manifest_dropped"
                    ).fetchall()
                ],
                "index_rows": pub.con.raw_sql(
                    "SELECT count(*) FROM artifacts.ud_manifest_index"
                ).fetchall(),
                "reader_opened_before": _rows_or_refusal(reading(held)),
                "reopen": reopen(pub),
                "open_snapshot": attempt(lambda: store.open_snapshot(ref).__enter__()),
                "fresh_store_visible": visible(
                    WarehouseArtifactStore(pub.con, schema_name="artifacts")
                ),
                "refresh_of_dropped": attempt(
                    lambda: publish_unit_day_artifact(*pub.native, store, refresh_of=ref)
                ),
            }
        steps["drop_again"] = attempt(
            lambda: store.drop_generation(ref.artifact_id, ref.generation_id)
        )
        steps["drop_never_published"] = attempt(lambda: store.drop_generation(ARTIFACT, GENERATION))
        steps["abandon_never_published"] = attempt(
            lambda: store.abandon_generation(ARTIFACT, GENERATION)
        )
        steps["after_abandon"] = {
            "tombstones": len(
                pub.con.raw_sql("SELECT * FROM artifacts.ud_manifest_dropped").fetchall()
            ),
            "abandon_again": attempt(lambda: store.abandon_generation(ARTIFACT, GENERATION)),
            "tombstones_after": len(
                pub.con.raw_sql("SELECT * FROM artifacts.ud_manifest_dropped").fetchall()
            ),
        }
        steps["drop_text_identifiers"] = attempt(
            lambda: store.drop_generation(str(ARTIFACT), str(GENERATION))  # type: ignore[arg-type]
        )
        steps["publish_after_drop"] = attempt(
            lambda: stored_kinds(
                Published(
                    pub.con,
                    pub.native,
                    pub.context,
                    store,
                    pin(publish_unit_day_artifact(*pub.native, store)),
                ),
            )
        )
        steps["visible_at_end"] = visible(store)
        return steps


@acall("store.namespace", "where a store keeps its tables: schema, catalog and names it refuses")
def _() -> Any:
    def make(**where: Any) -> Any:
        def build() -> Any:
            with warehouse() as con, bound(con, one()) as native:
                store = WarehouseArtifactStore(con, **where)
                ref = pin(publish_unit_day_artifact(*native, store))
                schemas = con.raw_sql(
                    "SELECT DISTINCT table_schema FROM information_schema.tables "
                    "WHERE table_name = 'ud_manifest_index'"
                ).fetchall()
                return {"locator": wire(ref.manifest), "index_in": schemas}

        return attempt(build)

    def preexisting(statement: str) -> Any:
        def build() -> Any:
            with warehouse(None, "CREATE SCHEMA artifacts", statement) as con:
                WarehouseArtifactStore(con, schema_name="artifacts")
                return "constructed"

        return attempt(build)

    index = (
        "artifact_id VARCHAR, generation_id VARCHAR, manifest_name VARCHAR, manifest_sha256 VARCHAR"
    )
    return {
        "schema_name": make(schema_name="artifacts"),
        "namespace": make(namespace="artifacts"),
        "default": make(),
        "catalog_and_schema": make(catalog="memory", schema_name="artifacts"),
        "catalog_only": make(catalog="memory"),
        "unknown_catalog": make(catalog="other", schema_name="artifacts"),
        "schema_and_namespace": make(schema_name="artifacts", namespace="other"),
        "uppercase_schema": make(schema_name="Artifacts"),
        "schema_with_space": make(schema_name="my artifacts"),
        "schema_with_quote": make(schema_name='a"b'),
        "schema_with_dot": make(schema_name="a.b"),
        "schema_with_semicolon": make(schema_name="a; DROP TABLE analytics.events"),
        "empty_schema": make(schema_name=""),
        "source_schema": make(schema_name="analytics"),
        "no_connection": attempt(lambda: WarehouseArtifactStore(None, schema_name="artifacts")),  # type: ignore[arg-type]
        "index_missing_column": preexisting(f"CREATE TABLE artifacts.ud_manifest_index ({index})"),
        "index_extra_column": preexisting(
            f"CREATE TABLE artifacts.ud_manifest_index ({index}, manifest_json VARCHAR, note VARCHAR)"
        ),
        "index_wrong_type": preexisting(
            f"CREATE TABLE artifacts.ud_manifest_index ({index}, manifest_json INTEGER)"
        ),
        "index_reordered": preexisting(
            f"CREATE TABLE artifacts.ud_manifest_index (manifest_json VARCHAR, {index})"
        ),
        "index_is_a_view": preexisting(
            "CREATE VIEW artifacts.ud_manifest_index AS SELECT 'a' AS artifact_id, "
            "'b' AS generation_id, 'c' AS manifest_name, 'd' AS manifest_sha256, 'e' AS manifest_json"
        ),
        "tombstones_wrong_shape": preexisting(
            "CREATE TABLE artifacts.ud_manifest_dropped (artifact_id VARCHAR)"
        ),
    }


@acall("store.locators", "validate_locator: the names a store accepts for a generation's relations")
def _() -> Any:
    with published("plain") as pub:
        ref = pub.ref
        manifest = manifest_of(pub)

        def check(locator: Any, role: str = "manifest", **ids: Any) -> Any:
            ids = {"artifact_id": ref.artifact_id, "generation_id": ref.generation_id, **ids}
            return attempt(
                lambda: pub.store.validate_locator(locator, role=role, **ids) or "accepted"
            )

        name = ref.manifest.name
        return {
            "manifest": check(ref.manifest),
            "exposures": check(manifest.base.exposures.relation, "exposures"),
            "manifest_name_as_exposures": check(ref.manifest, "exposures"),
            "exposures_name_as_manifest": check(manifest.base.exposures.relation),
            "other_schema": check(RelationLocator(schema_name="analytics", name=name)),
            "no_schema": check(RelationLocator(name=name)),
            "with_catalog": check(
                RelationLocator(catalog="memory", schema_name="artifacts", name=name)
            ),
            "other_catalog": check(
                RelationLocator(catalog="other", schema_name="artifacts", name=name)
            ),
            "other_generation": check(ref.manifest, generation_id=GENERATION),
            "other_artifact": check(ref.manifest, artifact_id=ARTIFACT),
            "free_name": check(RelationLocator(schema_name="artifacts", name="events")),
            "index_table": check(
                RelationLocator(schema_name="artifacts", name="ud_manifest_index")
            ),
            "unknown_role": check(ref.manifest, "other"),
            "not_a_locator": check("artifacts." + name),
        }


def _tampered(statement: Callable[[Any], str] | None, **more: Any) -> Any:
    """Publish, change the stored tables with one statement, then reopen and run."""
    with published("dimensions") as pub:
        manifest = manifest_of(pub)
        if statement is not None:
            pub.con.raw_sql(statement(manifest))
        fresh = Published(pub.con, pub.native, pub.context, None, pub.ref)
        return {
            "publishing_store": reopen(pub, **more),
            "fresh_store": attempt(
                lambda: (
                    setattr(
                        fresh, "store", WarehouseArtifactStore(pub.con, schema_name="artifacts")
                    )
                    or reopen(fresh, **more)
                )
            ),
        }


def _name(manifest: Any, role: str) -> str:
    relation = next(r for r in relation_refs(manifest) if r.role == role)
    return f'artifacts."{relation.relation.name}"'


@acall("store.tampered_relations", "stored rows changed after publication: what reopening refuses")
def _() -> Any:
    edits: dict[str, Callable[[Any], str]] = {
        "exposure_arm_flipped": lambda m: (
            f"UPDATE {_name(m, 'exposures')} SET group_id = 'control' WHERE unit_id = 'u001'"
        ),
        "exposure_deleted": lambda m: f"DELETE FROM {_name(m, 'exposures')} WHERE unit_id = 'u001'",
        "exposure_added": lambda m: (
            f"INSERT INTO {_name(m, 'exposures')} SELECT experiment_id, 'u999', group_id, "
            f"first_exposure_ts, first_exposure_date FROM {_name(m, 'exposures')} LIMIT 1"
        ),
        "exposure_duplicated": lambda m: (
            f"INSERT INTO {_name(m, 'exposures')} SELECT * FROM {_name(m, 'exposures')} LIMIT 1"
        ),
        "exposure_swapped_same_count": lambda m: (
            f"UPDATE {_name(m, 'exposures')} SET unit_id = 'u999' WHERE unit_id = 'u001'"
        ),
        "stat_one_ulp": lambda m: (
            f"UPDATE {_name(m, 'measure_stats')} SET sum_value = nextafter(sum_value, 1e308) "
            f"WHERE unit_id = (SELECT min(unit_id) FROM {_name(m, 'measure_stats')})"
        ),
        "stat_sign": lambda m: (
            f"UPDATE {_name(m, 'measure_stats')} SET sum_value = -sum_value, "
            f"min_value = -max_value, max_value = -min_value"
        ),
        "stats_emptied": lambda m: f"DELETE FROM {_name(m, 'measure_stats')}",
        "stat_null": lambda m: f"UPDATE {_name(m, 'measure_stats')} SET sum_value = NULL",
        "column_added": lambda m: f"ALTER TABLE {_name(m, 'exposures')} ADD COLUMN note VARCHAR",
        "column_dropped": lambda m: (
            f"ALTER TABLE {_name(m, 'exposures')} DROP COLUMN first_exposure_date"
        ),
        "column_renamed": lambda m: (
            f"ALTER TABLE {_name(m, 'exposures')} RENAME COLUMN group_id TO arm"
        ),
        "column_retyped": lambda m: (
            f"ALTER TABLE {_name(m, 'measure_stats')} ALTER n_events TYPE DOUBLE"
        ),
        "relation_dropped": lambda m: f"DROP TABLE {_name(m, 'measure_stats')}",
        "relation_replaced_by_view": lambda m: (
            f"ALTER TABLE {_name(m, 'exposures')} RENAME TO moved; "
            f"CREATE VIEW {_name(m, 'exposures')} AS SELECT * FROM artifacts.moved"
        ),
        "breakout_value_changed": lambda m: (
            f"UPDATE {_name(m, 'breakout_dimension')} SET dimension_value = 'US'"
        ),
        "assignment_count_changed": lambda m: (
            f"UPDATE {_name(m, 'assignment_counts')} SET n_units = n_units + 1"
        ),
        "factor_dropped": lambda m: f"DROP TABLE {_name(m, 'factor_dimension')}",
        "rewritten_unchanged": lambda m: f"UPDATE {_name(m, 'exposures')} SET group_id = group_id",
        "rows_reinserted_in_other_order": lambda m: (
            f"CREATE TABLE artifacts.copy AS SELECT * FROM {_name(m, 'exposures')} "
            f"ORDER BY unit_id DESC; DELETE FROM {_name(m, 'exposures')}; "
            f"INSERT INTO {_name(m, 'exposures')} SELECT * FROM artifacts.copy; "
            f"DROP TABLE artifacts.copy"
        ),
    }
    out = {"untouched": attempt(lambda: _tampered(None))}
    out.update({name: attempt(lambda e=edit: _tampered(e)) for name, edit in edits.items()})
    return out


@acall(
    "store.tampered_index", "the manifest index changed after publication: what reopening refuses"
)
def _() -> Any:
    def index(change: str) -> Callable[[Any], str]:
        return lambda manifest: f"UPDATE artifacts.ud_manifest_index SET {change}"

    edits: dict[str, Callable[[Any], str]] = {
        "manifest_json_one_character": index(
            'manifest_json = replace(manifest_json, \'"experiment_id":"exp"\', \'"experiment_id":"exq"\')'
        ),
        "manifest_json_whitespace": index("manifest_json = manifest_json || ' '"),
        "manifest_json_key_order": index(
            "manifest_json = '{\"manifest_sha256\":\"' || manifest_sha256 || '\",' "
            "|| substr(replace(manifest_json, ',\"manifest_sha256\":\"' || manifest_sha256 || '\"', ''), 2)"
        ),
        "manifest_json_not_json": index("manifest_json = '{'"),
        "manifest_json_empty_object": index("manifest_json = '{}'"),
        "manifest_json_null": index("manifest_json = NULL"),
        "stored_digest_zeroed": index("manifest_sha256 = repeat('0', 64)"),
        "stored_name_changed": index("manifest_name = 'other'"),
        "generation_changed": index(f"generation_id = '{GENERATION}'"),
        "artifact_changed": index(f"artifact_id = '{ARTIFACT}'"),
        "row_deleted": lambda manifest: "DELETE FROM artifacts.ud_manifest_index",
        "row_duplicated": lambda manifest: (
            "INSERT INTO artifacts.ud_manifest_index SELECT * FROM artifacts.ud_manifest_index"
        ),
        "second_row_same_generation_other_manifest": lambda manifest: (
            "INSERT INTO artifacts.ud_manifest_index SELECT artifact_id, generation_id, "
            "manifest_name, repeat('0', 64), manifest_json FROM artifacts.ud_manifest_index"
        ),
        "index_dropped": lambda manifest: "DROP TABLE artifacts.ud_manifest_index",
        "tombstones_dropped": lambda manifest: "DROP TABLE artifacts.ud_manifest_dropped",
        "tombstone_written_by_hand": lambda manifest: (
            "INSERT INTO artifacts.ud_manifest_dropped SELECT artifact_id, generation_id, "
            "'2025-01-01T00:00:00+00:00' FROM artifacts.ud_manifest_index"
        ),
        "tombstone_for_another_generation": lambda manifest: (
            "INSERT INTO artifacts.ud_manifest_dropped SELECT artifact_id, "
            f"'{GENERATION}', '2025-01-01T00:00:00+00:00' FROM artifacts.ud_manifest_index"
        ),
    }
    return {name: attempt(lambda e=edit: _tampered(e)) for name, edit in edits.items()}


@acall(
    "store.edited_reference",
    "a pinned reference edited before reopening: what is refused, and where",
)
def _() -> Any:
    with published("dimensions") as pub, published("dimensions") as other:
        ref = pub.ref

        def open_with(**changes: Any) -> Any:
            return attempt(lambda: reopen(pub, ref.model_copy(update=changes)))

        return {
            "unchanged": open_with(),
            "digest_zeroed": open_with(manifest_sha256="0" * 64),
            "digest_uppercase": open_with(manifest_sha256=ref.manifest_sha256.upper()),
            "generation": open_with(generation_id=GENERATION),
            "artifact": open_with(artifact_id=ARTIFACT),
            "locator_name": open_with(
                manifest=RelationLocator(schema_name="artifacts", name="other")
            ),
            "locator_schema": open_with(
                manifest=RelationLocator(schema_name="analytics", name=ref.manifest.name)
            ),
            "locator_without_schema": open_with(manifest=RelationLocator(name=ref.manifest.name)),
            "locator_padded": open_with(
                manifest=RelationLocator.model_construct(
                    catalog=None, schema_name="artifacts", name=" " + ref.manifest.name
                )
            ),
            "text_identifier": open_with(artifact_id=str(ref.artifact_id)),
            "reference_from_another_warehouse": attempt(lambda: reopen(pub, other.ref)),
            "another_warehouse_with_its_own_context": attempt(
                lambda: reopen(pub, other.ref, expected_context=other.context)
            ),
            "mapping": attempt(lambda: reopen(pub, wire(ref))),
            "none": attempt(
                lambda: from_unit_day_artifact(pub.store, None, expected_context=pub.context)  # type: ignore[arg-type]
            ),
        }


@acall(
    "store.reopen_arguments",
    "from_unit_day_artifact's own arguments: context pins, verification, wrong types",
)
def _() -> Any:
    with published("dimensions") as pub, published("plain") as plain:

        def open_with(**options: Any) -> Any:
            return attempt(lambda: reopen(pub, **options))

        return {
            "pinned_context": open_with(),
            "context_of_another_experiment": open_with(expected_context=plain.context),
            "context_rebuilt_from_its_fields": open_with(
                expected_context=ArtifactContext(
                    canonical_json=pub.context.canonical_json, sha256=pub.context.sha256
                )
            ),
            "context_as_mapping": open_with(expected_context=wire(pub.context)),
            "context_none": open_with(expected_context=None),
            "context_omitted": attempt(
                lambda: from_unit_day_artifact(pub.store, pub.ref)  # type: ignore[call-arg]
            ),
            "verification_lazy_digest": open_with(verification="lazy_digest"),
            "context_format_1": open_with(
                expected_context=ArtifactContext(
                    context_format=1,
                    canonical_json='{"context_format":1,"experiment_name":"exp"}',
                    sha256=context_sha256(
                        {"canonical_json": '{"context_format":1,"experiment_name":"exp"}'}
                    ),
                )
            ),
            "verification_eager": open_with(verification="eager"),
            "verification_none": open_with(verification=None),
            "store_none": attempt(
                lambda: from_unit_day_artifact(None, pub.ref, expected_context=pub.context)  # type: ignore[arg-type]
            ),
            "store_is_the_connection": attempt(
                lambda: from_unit_day_artifact(pub.con, pub.ref, expected_context=pub.context)
            ),
            "store_of_another_warehouse": attempt(
                lambda: reopen(Published(plain.con, None, pub.context, plain.store, pub.ref))
            ),
            "second_store_object_same_namespace": attempt(
                lambda: reopen(
                    Published(
                        pub.con,
                        None,
                        pub.context,
                        WarehouseArtifactStore(pub.con, schema_name="artifacts"),
                        pub.ref,
                    )
                )
            ),
            "store_of_another_schema": attempt(
                lambda: reopen(
                    Published(
                        pub.con,
                        None,
                        pub.context,
                        WarehouseArtifactStore(pub.con, schema_name="elsewhere"),
                        pub.ref,
                    )
                )
            ),
            "positional_context": attempt(
                lambda: from_unit_day_artifact(pub.store, pub.ref, pub.context)  # type: ignore[misc]
            ),
        }


def resealed(pub: Published, edit: Callable[[dict[str, Any]], Any]) -> Published:
    """Rewrite a stored manifest as the store's owner could, and pin the rewritten one.

    The edited body gets a fresh digest, replaces the index row, and is read through a store
    object that did not publish it. What the model itself refuses is raised here.
    """
    body = manifest_of(pub).model_dump(mode="python")
    edit(body)
    body["manifest_sha256"] = manifest_sha256(body)
    changed = UnitDayArtifactManifest.model_validate(body)
    saved = changed.model_dump_json().replace("'", "''")
    pub.con.raw_sql(
        f"UPDATE artifacts.ud_manifest_index SET manifest_json = '{saved}', "
        f"manifest_sha256 = '{changed.manifest_sha256}' "
        f"WHERE generation_id = '{pub.ref.generation_id}'"
    )
    ref = pin(pub.ref.model_copy(update={"manifest_sha256": changed.manifest_sha256}))
    store = WarehouseArtifactStore(pub.con, schema_name="artifacts")
    return Published(pub.con, pub.native, pub.context, store, ref)


def after_resealing(
    scenario: str,
    edit: Callable[[dict[str, Any]], Any],
    *,
    scope: Any = None,
    then: Callable[[Any], Any] | None = None,
) -> Any:
    """Publish, reseal the manifest with ``edit``, reopen and run: estimates or the refusal."""
    with published(scenario) as pub:
        try:
            changed = resealed(pub, edit)
        except Exception as error:
            return {"reseal": {"$raised": raised(error)}}
        try:
            with adopted(changed) as pair:
                out = {"results": summary_rows(reading(pair, scope=scope))}
                if then is not None:
                    out["then"] = attempt(lambda: then(pair))
                return out
        except Exception as error:
            return {"open": {"$raised": raised(error)}}


def _every_relation(body: dict[str, Any], **fields: Any) -> None:
    body["base"]["exposures"].update(fields)
    body["base"]["measure_stats"].update(fields)
    for extension in body["extensions"]:
        extension["relation"].update(fields)


def _extension(body: dict[str, Any], kind: str) -> dict[str, Any]:
    return next(item for item in body["extensions"] if item["kind"] == kind)


@acall(
    "store.digest_formats", "a manifest whose relations are labelled with an older digest format"
)
def _() -> Any:
    out = {
        f"format_{value}": attempt(
            lambda v=value: after_resealing(
                "dimensions", lambda b: _every_relation(b, digest_format=v)
            )
        )
        for value in (1, 2, 3, 4)
    }
    out["only_exposures_format_1"] = attempt(
        lambda: after_resealing(
            "dimensions", lambda b: b["base"]["exposures"].update(digest_format=1)
        )
    )
    out["only_an_extension_format_3"] = attempt(
        lambda: after_resealing(
            "dimensions",
            lambda b: _extension(b, "breakout_dimension")["relation"].update(digest_format=3),
        )
    )
    return out


@acall(
    "store.resealed_manifest",
    "a manifest rewritten and resealed by the store's owner: what reopening still refuses, and what moves",
)
def _() -> Any:
    def swap_measures(body: dict[str, Any]) -> None:
        bindings = [dict(item) for item in body["metric_measures"]]
        simple = [item for item in bindings if item["kind"] == "simple"]
        simple[0]["measure_key"], simple[1]["measure_key"] = (
            simple[1]["measure_key"],
            simple[0]["measure_key"],
        )
        body["metric_measures"] = tuple(bindings)

    def each_measure(**fields: Any) -> Callable[[dict[str, Any]], None]:
        def edit(body: dict[str, Any]) -> None:
            body["measures"] = tuple({**item, **fields} for item in body["measures"])

        return edit

    def without(*keys: str) -> Callable[[dict[str, Any]], None]:
        def edit(body: dict[str, Any]) -> None:
            body["measures"] = tuple(
                {k: v for k, v in item.items() if k not in keys} for item in body["measures"]
            )

        return edit

    edits: dict[str, Callable[[dict[str, Any]], Any]] = {
        "unchanged": lambda b: None,
        "metric_measures_swapped": swap_measures,
        "ratio_parts_swapped": lambda b: b.update(
            metric_measures=tuple(
                {
                    **item,
                    "numerator_measure_key": item["denominator_measure_key"],
                    "denominator_measure_key": item["numerator_measure_key"],
                }
                if item["kind"] == "ratio"
                else item
                for item in b["metric_measures"]
            )
        ),
        "metric_binding_dropped": lambda b: b.update(metric_measures=b["metric_measures"][1:]),
        "first_ds_later": lambda b: b.update(first_ds=date(2025, 1, 12)),
        "last_ds_earlier": lambda b: b.update(last_ds=date(2025, 1, 15)),
        "last_ds_later": lambda b: b.update(last_ds=date(2025, 3, 1)),
        "day_boundary": lambda b: b.update(day_boundary="UTC-05:00"),
        "experiment_id": lambda b: b.update(experiment_id="other"),
        "cutoff_removed": lambda b: b.pop("observation_cutoff_ts"),
        "cutoff_mid_enrollment": lambda b: b.update(
            observation_cutoff_ts=datetime(2025, 1, 11, 12, tzinfo=UTC)
        ),
        "cutoff_before_start": lambda b: b.update(
            observation_cutoff_ts=datetime(2025, 1, 1, tzinfo=UTC)
        ),
        "certified_edges_earlier": each_measure(certified_edge=date(2025, 1, 16)),
        "certified_edges_removed": without("certified_edge"),
        "edges_and_horizon_removed": without("certified_edge", "event_horizon"),
        "observed_edges_instead": lambda b: b.update(
            measures=tuple(
                {
                    **{k: v for k, v in item.items() if k != "certified_edge"},
                    "observed_edge": date(2025, 1, 16),
                }
                for item in b["measures"]
            )
        ),
        "event_horizon_none": each_measure(event_horizon=None),
        "freshness_earlier": each_measure(
            freshness={"loaded_through": date(2025, 1, 12), "declared_complete": False}
        ),
        "freshness_declared_complete": lambda b: b.update(
            measures=tuple(
                {**item, "freshness": {**item["freshness"], "declared_complete": True}}
                for item in b["measures"]
            )
        ),
        "outcome_domains_unknown": each_measure(outcome_domain="unknown"),
        "outcome_domains_continuous": each_measure(outcome_domain="continuous"),
        "measure_provenance": each_measure(source_provenance_sha256="0" * 64),
        "extension_dropped": lambda b: b.update(extensions=b["extensions"][:1]),
        "exposures_points_at_stats_table": lambda b: b["base"]["exposures"]["relation"].update(
            name=b["base"]["measure_stats"]["relation"]["name"]
        ),
        "exposures_row_count": lambda b: b["base"]["exposures"].update(row_count=79),
        "exposures_content_digest": lambda b: b["base"]["exposures"].update(
            content_sha256="0" * 64
        ),
        "exposures_schema_digest": lambda b: b["base"]["exposures"].update(schema_sha256="0" * 64),
        "extension_content_digest": lambda b: _extension(b, "breakout_dimension")[
            "relation"
        ].update(content_sha256="0" * 64),
        "relation_in_another_schema": lambda b: b["base"]["exposures"]["relation"].update(
            schema="analytics"
        ),
    }
    scope = View(view="breakout")
    with_breakout = ("extension_dropped", "extension_content_digest")
    return {
        name: attempt(
            lambda e=edit, n=name: {
                **after_resealing("dimensions", e),
                "breakout": after_resealing("dimensions", e, scope=scope)
                if n in with_breakout
                else None,
            }
        )
        for name, edit in edits.items()
    }


@acall(
    "store.extension_versions",
    "extensions relabelled with another version of their record: what each can still serve",
)
def _() -> Any:
    def version(kind: str, value: int, **more: Any) -> Callable[[dict[str, Any]], None]:
        return lambda body: _extension(body, kind).update(extension_version=value, **more)

    triggered = View(view="run", population="triggered")
    return {
        "trigger_population": {
            str(value): attempt(
                lambda v=value: after_resealing(
                    "trigger", version("trigger_population", v), scope=triggered
                )
            )
            for value in (1, 2, 3)
        },
        "trigger_population_assigned_run": {
            str(value): attempt(
                lambda v=value: after_resealing("trigger", version("trigger_population", v))
            )
            for value in (1, 3)
        },
        "encouragement_uptake": {
            str(value): attempt(
                lambda v=value: after_resealing("encouragement", version("encouragement_uptake", v))
            )
            for value in (1, 2, 3)
        },
        "assignment_counts": {
            str(value): attempt(
                lambda v=value: after_resealing(
                    "plain",
                    version("assignment_counts", v),
                    then=lambda pair: workflows.srm(*pair, inference="fixed"),
                )
            )
            for value in (1, 2, 3, 4)
        },
        "assignment_rows": {
            str(value): attempt(
                lambda v=value: after_resealing(
                    "ledger",
                    version("assignment_counts", v),
                    then=lambda pair: workflows.allocation_history(*pair),
                )
            )
            for value in (1, 4)
        },
        "assignment_rows_removed": attempt(
            lambda: after_resealing(
                "ledger",
                lambda body: _extension(body, "assignment_counts").pop("identity_relation", None),
                then=lambda pair: workflows.allocation_history(*pair),
            )
        ),
        "breakout_dimension": {
            str(value): attempt(
                lambda v=value: after_resealing(
                    "dimensions", version("breakout_dimension", v), scope=View(view="breakout")
                )
            )
            for value in (1, 2)
        },
    }


@acall(
    "guide.publish_and_reopen",
    "the calls of the guide's 'Publish an immutable generation', as written",
)
def _() -> Any:
    with warehouse() as con, bound(con, definitions()) as (experiment, reader):
        store = WarehouseArtifactStore(con, schema_name="artifacts")
        context = artifact_context(experiment, reader)
        ref = pin(
            publish_unit_day_artifact(experiment, reader, store, extensions=(), refresh_of=None)
        )
        artifact_experiment, artifact_reader = from_unit_day_artifact(
            store, ref, expected_context=context, verification="lazy_digest"
        )
        with artifact_reader:
            first = reading((artifact_experiment, artifact_reader))
        refreshed = pin(
            publish_unit_day_artifact(experiment, reader, store, extensions=(), refresh_of=ref)
        )
        return {
            "ref": wire(ref),
            "ref_type": type(ref).__name__,
            "results": first,
            "refresh_keeps_artifact_id": refreshed.artifact_id == ref.artifact_id,
            "refresh_new_generation_id": refreshed.generation_id != ref.generation_id,
            "visible": visible(store),
        }


@call(
    "guide.digest_construction",
    "the guide's 'Context and digest construction': the digests recomputed from its formulas",
)
def _() -> Any:
    import hashlib

    root = b"increment.unit-day-artifact\x00v1\x00"
    text = CONTEXT_PAYLOAD
    rows = ledger_rows()
    schema_bytes = canonical_schema_bytes(LEDGER_SCHEMA)
    rows_bytes = canonical_rows_bytes(LEDGER_SCHEMA, rows, primary_key=LEDGER_KEY)
    schema_digest = hashlib.sha256(root + b"measure_stats\x00schema\x00" + schema_bytes)
    content = hashlib.sha256(
        root
        + b"measure_stats\x00content\x00"
        + schema_digest.digest()
        + len(rows).to_bytes(8, "big")
        + rows_bytes
    ).hexdigest()
    body = {"experiment_id": "exp", "first_ds": date(2025, 1, 10), "manifest_sha256": "x" * 64}
    request = BreakoutDimensionRequest(property_name="country", source_name="events")
    definition = '{"kind":"breakout_dimension","property":"country"}'
    return {
        "context": context_sha256({"canonical_json": text})
        == hashlib.sha256(root + b"context\x00" + text.encode()).hexdigest(),
        "schema": schema_sha256("measure_stats", LEDGER_SCHEMA) == schema_digest.hexdigest(),
        "content": content_sha256("measure_stats", LEDGER_SCHEMA, rows, primary_key=LEDGER_KEY)
        == content,
        "manifest": manifest_sha256(body)
        == hashlib.sha256(
            root
            + b"manifest\x00"
            + canonical_json_bytes({k: v for k, v in body.items() if k != "manifest_sha256"})
        ).hexdigest(),
        "request": request_sha256(request)
        == hashlib.sha256(root + b"request\x00" + canonical_json_bytes(request)).hexdigest(),
        "extension_definition": extension_definition_sha256("breakout_dimension", definition)
        == hashlib.sha256(
            root + b"extension-definition\x00breakout_dimension\x00" + definition.encode()
        ).hexdigest(),
        "extension_source": extension_source_provenance_sha256("breakout_dimension", definition)
        == hashlib.sha256(
            root + b"extension-source\x00breakout_dimension\x00" + definition.encode()
        ).hexdigest(),
        "canonical_json_examples": {
            "1e16": canonical_json_bytes(1e16),
            "2**53-1": canonical_json_bytes(2**53 - 1),
            "2**53": attempt(lambda: canonical_json_bytes(2**53)),
        },
    }


# --------------------------------------------------------------------------------------
# State between calls: generations of one artifact, and sequential checkpoints on them
# --------------------------------------------------------------------------------------

LOOKS = (
    datetime(2025, 1, 14, tzinfo=UTC),
    datetime(2025, 1, 19, tzinfo=UTC),
    datetime(2025, 1, 24, tzinfo=UTC),
    CUTOFF,
)


def summary_rows(read: Mapping[str, Any]) -> Any:
    """A reading reduced to its estimates: one short record per readout row, or the refusal."""
    for key in ("run", "readout"):
        part = read.get(key)
        if isinstance(part, dict) and "$raised" in part:
            return part
    keys = (
        "metric",
        "group_id",
        "method",
        "inference",
        "estimand",
        "analysis_population",
        "n_control",
        "n_treat",
        "mean_control",
        "mean_treat",
        "lift",
        "lb",
        "ub",
        "p_value",
        "abs_diff",
        "abs_se",
        "sampling_available",
        "sampling_reason_code",
        "relative_error_code",
        "absolute_error_code",
        "failure_code",
        "decision",
    )
    return [{key: row[key] for key in keys if key in row} for row in read["readout"]["$rows"]]


def manifest_summary(manifest: Any) -> dict[str, Any]:
    """What differs between generations of one artifact: coverage, edges, counts and digests."""
    return {
        "first_ds": manifest.first_ds,
        "last_ds": manifest.last_ds,
        "observation_cutoff_ts": getattr(manifest, "observation_cutoff_ts", None),
        "measures": [wire(measure) for measure in manifest.measures],
        "relations": [
            {
                "role": relation.role,
                "row_count": relation.row_count,
                "content_sha256": relation.content_sha256,
                "schema_sha256": relation.schema_sha256,
                "digest_format": relation.digest_format,
            }
            for relation in relation_refs(manifest)
        ],
        "extensions": [extension.kind for extension in manifest.extensions],
        "assignment_audit": [
            {
                "populations": extension.populations,
                "mixed_unit_count": extension.mixed_unit_count,
                "unassigned_unit_count": extension.unassigned_unit_count,
                "fingerprint": extension.assignment_fingerprint_sha256,
            }
            for extension in manifest.extensions
            if extension.kind == "assignment_counts"
        ],
    }


@contextmanager
def generations(
    declared: Mapping[str, Any], cutoffs: Sequence[datetime], *, kinds: Sequence[str] | None = None
) -> Iterator[tuple[Any, Any, list[Published]]]:
    """One warehouse and store; a generation per cutoff, each a refresh of the one before."""
    with warehouse() as con, ExitStack() as stack:
        store = WarehouseArtifactStore(con, schema_name="artifacts")
        made: list[Published] = []
        for cutoff in cutoffs:
            native = stack.enter_context(bound(con, declared, snapshot=evidence(cutoff)))
            context = artifact_context(*native)
            ref = pin(
                publish_unit_day_artifact(
                    *native,
                    store,
                    extensions=catalog_requests(context, kinds),
                    refresh_of=made[-1].ref if made else None,
                )
            )
            made.append(Published(con, native, context, store, ref))
        yield con, store, made


@acall(
    "state.refresh_chain",
    "four generations of one artifact at later cutoffs: each pin, its coverage and its results",
)
def _() -> Any:
    with generations(SCENARIOS["dimensions"](), LOOKS) as (con, store, made):
        steps = []
        for pub in made:
            manifest = manifest_of(pub)
            with adopted(pub) as pair:
                steps.append(
                    {
                        "ref": wire(pub.ref),
                        "same_artifact_as_first": pub.ref.artifact_id == made[0].ref.artifact_id,
                        "context_same_as_first": pub.context == made[0].context,
                        "manifest": manifest_summary(manifest),
                        "results": summary_rows(reading(pair)),
                        "unit_counts": attempt(lambda p=pair: workflows.unit_counts(*p)),
                    }
                )
        again = []
        for pub in made:
            with adopted(pub) as pair:
                again.append(summary_rows(reading(pair)))
        return {
            "steps": steps,
            "each_pin_still_reads_its_own_generation": [
                again[i] == steps[i]["results"] for i in range(len(made))
            ],
            "visible": visible(store),
            "tables": tables(con),
            "drop_second": attempt(
                lambda: store.drop_generation(made[1].ref.artifact_id, made[1].ref.generation_id)
            ),
            "after_drop": {
                "visible": visible(store),
                "reopen": [reopen(pub) for pub in made],
                "tables": tables(con),
                "refresh_of_dropped": attempt(
                    lambda: publish_unit_day_artifact(
                        *made[-1].native, store, refresh_of=made[1].ref
                    )
                ),
                "refresh_of_first": attempt(
                    lambda: wire(
                        pin(
                            publish_unit_day_artifact(
                                *made[-1].native, store, refresh_of=made[0].ref
                            )
                        )
                    )
                ),
            },
        }


@acall("state.refresh_refused", "a refresh whose previous generation or context does not fit")
def _() -> Any:
    with generations(SCENARIOS["dimensions"](), LOOKS[:1]) as (con, store, made):
        first = made[0]

        def refresh(
            declared: Mapping[str, Any], previous: Any, target: Any = store, **options: Any
        ) -> Any:
            def build() -> Any:
                with bound(con, declared, **options) as native:
                    ref = pin(publish_unit_day_artifact(*native, target, refresh_of=previous))
                    return {
                        "same_artifact": ref.artifact_id == first.ref.artifact_id,
                        "new_generation": ref.generation_id != first.ref.generation_id,
                    }

            return attempt(build)

        same = SCENARIOS["dimensions"]()
        with published("dimensions") as elsewhere:
            foreign = elsewhere.ref
        return {
            "same_definitions": refresh(same, first.ref),
            "same_definitions_no_cutoff": refresh(same, first.ref, snapshot=None),
            "other_metrics": refresh(SCENARIOS["plain"](), first.ref),
            "other_alpha": refresh(
                definitions(
                    breakouts=[{"property": "country"}],
                    factors=[{"property": "country"}],
                    plan={**FOUR_PLAN, "alpha": 0.01},
                ),
                first.ref,
            ),
            "other_mixed_policy": refresh(same, first.ref, on_mixed_assignment="warn"),
            "other_source_sql": refresh(
                {
                    **same,
                    "fact_sources": [
                        {
                            **same["fact_sources"][0],
                            "sql": "SELECT * FROM analytics.events WHERE event_at >= '2024-01-01'",
                        }
                    ],
                },
                first.ref,
            ),
            "edited_digest": refresh(
                same, first.ref.model_copy(update={"manifest_sha256": "0" * 64})
            ),
            "edited_generation": refresh(
                same, first.ref.model_copy(update={"generation_id": GENERATION})
            ),
            "edited_artifact": refresh(
                same, first.ref.model_copy(update={"artifact_id": ARTIFACT})
            ),
            "reference_from_another_warehouse": refresh(same, foreign),
            "reference_as_mapping": refresh(same, wire(first.ref)),
            "reference_as_text": refresh(same, str(first.ref.generation_id)),
            "into_another_schema": refresh(
                same, first.ref, WarehouseArtifactStore(con, schema_name="elsewhere")
            ),
            "visible_at_end": len(store.visible_manifests),
        }


@acall(
    "state.pinned_copy",
    "a reader holds its own copy: later writes to the source or the stored relations do not move it",
)
def _() -> Any:
    with published("dimensions") as pub:
        manifest = manifest_of(pub)
        with adopted(pub) as held:
            before = summary_rows(reading(held))
            pub.con.raw_sql(
                "INSERT INTO analytics.events SELECT event_at, user_id || 'x', event, revenue * 3, "
                "duration_s, country_code, store_id, tenure, plan_code, group_id FROM analytics.events"
            )
            after_source_write = summary_rows(reading(held))
            native_after = summary_rows(reading(pub.native))
            second = pin(publish_unit_day_artifact(*pub.native, pub.store, refresh_of=pub.ref))
            after_refresh = summary_rows(reading(held))
            pub.con.raw_sql(
                f"UPDATE {_name(manifest, 'measure_stats')} SET sum_value = sum_value * 2"
            )
            after_relation_write = summary_rows(reading(held))
            with adopted(pub, second) as newer:
                newer_rows = summary_rows(reading(newer))
            out = {
                "before": before,
                "same_after_source_write": after_source_write == before,
                "definitions_route_moved": native_after != before,
                "same_after_refresh": after_refresh == before,
                "same_after_stored_rows_changed": after_relation_write == before,
                "fresh_reader_of_changed_rows": reopen(pub),
                "fresh_store_reader_of_changed_rows": attempt(
                    lambda: reopen(
                        Published(
                            pub.con,
                            None,
                            pub.context,
                            WarehouseArtifactStore(pub.con, schema_name="artifacts"),
                            pub.ref,
                        )
                    )
                ),
                "second_generation": newer_rows,
                "second_generation_units": manifest_of(pub, second).base.exposures.row_count,
                "scratch_tables_while_open": sorted(
                    {name[:8] for name in tables(pub.con, "main") if name.startswith("ud_snap_")}
                ),
            }
        out["scratch_tables_after_close"] = len(
            [name for name in tables(pub.con, "main") if name.startswith("ud_snap_")]
        )
        return out


def snapshot_summary(snapshot: Any) -> dict[str, Any]:
    """A sequential checkpoint as recorded: its registration, and each cell's retained state."""
    return norm(snapshot)


@acall(
    "state.sequential.one_artifact",
    "five finalized checkpoints on one adopted artifact, the last past the end; run after each",
)
def _() -> Any:
    days = (
        date(2025, 1, 13),
        date(2025, 1, 17),
        date(2025, 1, 22),
        date(2025, 1, 31),
        date(2025, 2, 5),
    )
    with published("sequential") as pub, adopted(pub) as pair:
        steps: list[Any] = [{"before_any_capture": summary_rows(reading(pair))}]
        previous = None
        for day in days:
            try:
                snapshot = workflows.capture_sequential(
                    *pair, finalized=True, as_of=day, previous=previous
                )
            except Exception as error:
                steps.append({"as_of": day, "capture": {"$raised": raised(error)}})
                continue
            previous = snapshot
            steps.append(
                {
                    "as_of": day,
                    "snapshot": snapshot_summary(snapshot),
                    "held_snapshot_is_the_same": attempt(
                        lambda s=snapshot: workflows.sequential_snapshot(*pair) == s
                    ),
                    "results": reading(pair),
                }
            )
        native_steps = []
        previous = None
        for day in days:
            try:
                previous = workflows.capture_sequential(
                    *pub.native, finalized=True, as_of=day, previous=previous
                )
                native_steps.append(reading(pub.native))
            except Exception as error:
                native_steps.append({"run": {"$raised": raised(error)}})
        return {
            "steps": steps,
            "agreement_with_definitions": [
                attempt(lambda a=step, b=theirs: agreement(a["results"], b))
                for step, theirs in zip(steps[1:], native_steps, strict=False)
                if "results" in step
            ],
        }


@acall(
    "state.sequential.across_generations",
    "a checkpoint per generation, each continuing the one before; then a look past the end",
)
def _() -> Any:
    with generations(SCENARIOS["sequential"](), LOOKS) as (con, store, made):
        steps = []
        previous = None
        for pub, cutoff in zip(made, LOOKS, strict=True):
            as_of = min(cutoff.date() - timedelta(days=1), date(2025, 1, 31))
            with adopted(pub) as pair:
                try:
                    snapshot = workflows.capture_sequential(
                        *pair, finalized=True, as_of=as_of, previous=previous
                    )
                except Exception as error:
                    steps.append({"as_of": as_of, "capture": {"$raised": raised(error)}})
                    continue
                previous = snapshot
                steps.append(
                    {
                        "as_of": as_of,
                        "snapshot": snapshot_summary(snapshot),
                        "results": summary_rows(reading(pair)),
                    }
                )
        last = made[-1]
        with adopted(last) as pair:
            past = attempt(
                lambda: snapshot_summary(
                    workflows.capture_sequential(
                        *pair, finalized=True, as_of=date(2025, 2, 10), previous=previous
                    )
                )
            )
            return {
                "steps": steps,
                "past_the_end": past,
                "results_past_the_end": summary_rows(reading(pair)),
            }


@acall(
    "state.sequential.refused",
    "checkpoint sequences an artifact refuses: order, other data, edited or foreign state",
)
def _() -> Any:
    out: dict[str, Any] = {}
    with published("sequential") as pub, adopted(pub) as pair:

        def capture(day: date, **options: Any) -> Any:
            return workflows.capture_sequential(*pair, finalized=True, as_of=day, **options)

        out["run_before_capture"] = summary_rows(reading(pair))
        out["snapshot_before_capture"] = attempt(lambda: workflows.sequential_snapshot(*pair))
        out["not_finalized"] = attempt(
            lambda: (
                workflows.capture_sequential(*pair, finalized=False, as_of=date(2025, 1, 13))
                and "captured"
            )
        )
        out["as_of_missing"] = attempt(
            lambda: workflows.capture_sequential(*pair, finalized=True) and "captured"
        )
        out["as_of_before_start"] = attempt(lambda: capture(date(2025, 1, 5)) and "captured")
        out["as_of_text"] = attempt(lambda: capture("2025-01-13") and "captured")  # type: ignore[arg-type]
        out["as_of_datetime"] = attempt(
            lambda: capture(datetime(2025, 1, 13, tzinfo=UTC)) and "captured"  # type: ignore[arg-type]
        )
        first = capture(date(2025, 1, 17))
        out["earlier_day_after_later"] = attempt(
            lambda: capture(date(2025, 1, 13), previous=first) and "captured"
        )
        out["same_day_again"] = attempt(lambda: capture(date(2025, 1, 17), previous=first) == first)
        out["later_without_previous"] = attempt(lambda: capture(date(2025, 1, 22)) and "captured")
        out["previous_not_a_snapshot"] = attempt(
            lambda: capture(date(2025, 1, 24), previous={"version": 3}) and "captured"
        )
        out["edited_previous"] = attempt(
            lambda: (
                capture(date(2025, 1, 24), previous=first.model_copy(update={"version": 2}))
                and "captured"
            )
        )
        out["freeze_unknown_metric"] = attempt(
            lambda: capture(date(2025, 1, 26), freeze=("other",)) and "captured"
        )
        with published("sequential", rows=event_rows(seed=8)) as other, adopted(other) as elsewhere:
            foreign = workflows.capture_sequential(
                *elsewhere, finalized=True, as_of=date(2025, 1, 13)
            )
            out["previous_from_other_data"] = attempt(
                lambda: capture(date(2025, 1, 28), previous=foreign) and "captured"
            )
    with published("plain") as plain, adopted(plain) as fixed:
        out["fixed_horizon_experiment"] = attempt(
            lambda: (
                workflows.capture_sequential(*fixed, finalized=True, as_of=date(2025, 1, 13))
                and "captured"
            )
        )
        out["foreign_registration"] = attempt(
            lambda: (
                workflows.capture_sequential(
                    *fixed, finalized=True, as_of=date(2025, 1, 20), previous=first
                )
                and "captured"
            )
        )
    return out


def _sequential(
    name: str, about: str, declared: Callable[[], dict[str, Any]], **options: Any
) -> None:
    @acall(f"state.sequential.{name}", about)
    def _() -> Any:
        days = (date(2025, 1, 17), date(2025, 1, 24), date(2025, 1, 31))
        with published(declared()) as pub, adopted(pub) as pair:
            mine, theirs = [], []
            for target, results in ((pair, mine), (pub.native, theirs)):
                previous = None
                for day in days:
                    try:
                        previous = workflows.capture_sequential(
                            *target, finalized=True, as_of=day, previous=previous
                        )
                    except Exception as error:
                        results.append({"run": {"$raised": raised(error)}})
                        continue
                    results.append(reading(target, **options))
            return {
                "stored": stored_kinds(pub),
                "steps": [
                    {"as_of": day, "results": summary_rows(read)}
                    for day, read in zip(days, mine, strict=True)
                ],
                "last": mine[-1],
                "agreement_with_definitions": [
                    attempt(lambda a=a, b=b: agreement(a, b))
                    for a, b in zip(mine, theirs, strict=True)
                ],
            }


_INFERENCE = {"kind": "asymptotic_mean", "expected_decision_sample_size": 100}
_sequential(
    "ratio",
    "a ratio metric under a sequential plan, from the copy",
    lambda: one(
        "revenue_per_session", plan={"primary": "revenue_per_session", "inference": _INFERENCE}
    ),
)
_sequential(
    "cuped",
    "CUPED under a sequential plan, from the stored pre-period rows",
    lambda: one(
        plan={"primary": {"metric": "revenue", "decision_method": CUPED}, "inference": _INFERENCE},
        n_pre_periods=14,
    ),
)
_sequential(
    "conversion",
    "a conversion metric under a sequential plan (asymptotic mean)",
    lambda: one("purchase_rate", plan={"primary": "purchase_rate", "inference": _INFERENCE}),
)
_sequential(
    "always_valid",
    "an always-valid sequential plan on a conversion",
    lambda: one(
        "purchase_rate", plan={"primary": "purchase_rate", "inference": {"kind": "always_valid"}}
    ),
)
_sequential(
    "triggered",
    "a sequential plan with a declared trigger: assigned and triggered chains",
    lambda: one(plan={"primary": "revenue", "inference": _INFERENCE}, trigger="saw_surface"),
)
_sequential(
    "encouragement",
    "an encouragement design under a sequential plan: ITT only",
    SCENARIOS["encouragement_sequential"],
    estimands=["itt"],
)
_sequential(
    "encouragement_default_estimands",
    "an encouragement design under a sequential plan with the default estimands: refused",
    SCENARIOS["encouragement_sequential"],
)
_sequential(
    "encouragement_compliance",
    "an encouragement design under a sequential plan: compliance only",
    SCENARIOS["encouragement_sequential"],
    estimands=["compliance"],
)
_sequential(
    "several_metrics",
    "primary, secondary and retention guardrail under one sequential plan",
    lambda: definitions(plan={**FOUR_PLAN, "inference": _INFERENCE}),
)


# --------------------------------------------------------------------------------------
# Metric declarations: what each stores and gives back
# --------------------------------------------------------------------------------------


def _metric(kind: str = "mean", **fields: Any) -> dict[str, Any]:
    base = {"type": kind, "name": "m", "entity": "user_id", "preferred_direction": "increase"}
    return {**base, **fields}


METRIC_VARIANTS: dict[str, dict[str, Any]] = {
    "mean_sum": _metric(fact="purchase", aggregation="sum", window_days=7),
    "mean_sum_one_day": _metric(fact="purchase", aggregation="sum", window_days=1),
    "mean_sum_unwindowed": _metric(fact="purchase", aggregation="sum"),
    "mean_count": _metric(fact="purchase", aggregation="count", window_days=7),
    "mean_count_occurrence_fact": _metric(fact="page_view", aggregation="count", window_days=14),
    "mean_avg_event": _metric(fact="purchase", aggregation="avg_event", window_days=7),
    "mean_avg_calendar_day": _metric(
        fact="session_end", aggregation="avg_calendar_day", window_days=7
    ),
    "mean_max": _metric(fact="purchase", aggregation="max", window_days=7),
    "mean_min": _metric(fact="purchase", aggregation="min", window_days=7),
    "mean_count_distinct": _metric(fact="purchase", aggregation="count_distinct", window_days=7),
    "mean_filtered": _metric(
        fact="purchase",
        aggregation="sum",
        window_days=7,
        filters=[{"property": "country", "op": "equals", "values": ["US"]}],
    ),
    "mean_winsorized_fixed": _metric(
        fact="purchase", aggregation="sum", window_days=7, winsorization={"upper_value": 100.0}
    ),
    "mean_winsorized_percentile": _metric(
        fact="purchase", aggregation="sum", window_days=7, winsorization={"upper_percentile": 0.95}
    ),
    "mean_decrease": _metric(
        fact="purchase", aggregation="sum", window_days=7, preferred_direction="decrease"
    ),
    "conversion": _metric("conversion", fact="purchase", window_days=7),
    "conversion_unwindowed": _metric("conversion", fact="purchase"),
    "conversion_filtered": _metric(
        "conversion",
        fact="purchase",
        window_days=7,
        filters=[{"property": "tenure", "op": "gte", "values": [30]}],
    ),
    "retention_band": _metric("retention", fact="page_view", threshold_days=[7, 14]),
    "retention_unbounded": _metric("retention", fact="page_view", threshold_days=7),
    "retention_day_one": _metric("retention", fact="session_end", threshold_days=[1, 3]),
    "ratio": _metric(
        "ratio",
        numerator={"fact": "purchase", "aggregation": "sum", "window_days": 7},
        denominator={"fact": "session_end", "aggregation": "count", "window_days": 7},
    ),
    "ratio_same_fact": _metric(
        "ratio",
        numerator={"fact": "purchase", "aggregation": "sum", "window_days": 7},
        denominator={"fact": "purchase", "aggregation": "count", "window_days": 7},
    ),
    "ratio_same_measure": _metric(
        "ratio",
        numerator={"fact": "purchase", "aggregation": "sum", "window_days": 7},
        denominator={"fact": "purchase", "aggregation": "sum", "window_days": 7},
    ),
    "ratio_windows_differ": _metric(
        "ratio",
        numerator={"fact": "purchase", "aggregation": "sum", "window_days": 7},
        denominator={"fact": "session_end", "aggregation": "count", "window_days": 3},
    ),
    "quantile": _metric("quantile", fact="purchase", aggregation="sum", quantile=0.5),
    "quantile_windowed": _metric(
        "quantile", fact="purchase", aggregation="sum", window_days=7, quantile=0.5
    ),
}


def _metric_call(name: str, declared: dict[str, Any]) -> None:
    @acall(f"metric.{name}", f"publish and analyse one metric declared as {name.replace('_', ' ')}")
    def _() -> Any:
        build = definitions(metrics=(declared,), plan={"primary": "m"})
        try:
            with published(build) as pub:
                manifest = manifest_of(pub)
                theirs = reading(pub.native)
                with adopted(pub) as pair:
                    mine = reading(pair)
                return {
                    "stored": stored_kinds(pub),
                    "measures": [wire(measure) for measure in manifest.measures],
                    "metric_measures": [wire(binding) for binding in manifest.metric_measures],
                    "unit_day_rows": manifest.base.measure_stats.row_count,
                    "unit_day_digest": manifest.base.measure_stats.content_sha256,
                    "readout": mine.get("readout", mine),
                    "agreement": agreement(mine, theirs),
                }
        except Exception as error:
            return {"publish": {"$raised": raised(error)}}


for _variant, _declared in METRIC_VARIANTS.items():
    _metric_call(_variant, _declared)


# --------------------------------------------------------------------------------------
# Data at the edges: values, types, assignment, cutoffs, row order
# --------------------------------------------------------------------------------------


def with_revenue(change: Callable[[int, float], Any], seed: int = 7) -> list[dict[str, Any]]:
    """The seeded events with every purchase's revenue replaced by ``change(position, value)``."""
    rows = event_rows(seed)
    position = 0
    for row in rows:
        if row["event"] == "purchase":
            row["revenue"] = change(position, row["revenue"])
            position += 1
    return rows


def edge(
    declared: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]] | pa.Table | None = None,
    *,
    relations: bool = False,
    **bind_options: Any,
) -> dict[str, Any]:
    """Publish and reopen edge data: what was stored, the artifact's rows, and the agreement."""
    try:
        with published(declared, rows=rows, **bind_options) as pub:
            manifest = manifest_of(pub)
            theirs = reading(pub.native)
            with adopted(pub) as pair:
                mine = reading(pair)
                counts = attempt(lambda: workflows.unit_counts(*pair))
            out = {
                "manifest": manifest_summary(manifest),
                "unit_counts": counts,
                "readout": compact(mine["readout"]) if "readout" in mine else mine,
                "agreement": agreement(mine, theirs),
            }
            if relations:
                out["relations"] = stored(pub)["relations"]
            return out
    except Exception as error:
        return {"publish": {"$raised": raised(error)}}


REVENUE_EDGES: dict[str, Callable[[int, float], Any]] = {
    "constant": lambda i, v: 10.0,
    "zero": lambda i, v: 0.0,
    "negative": lambda i, v: -v,
    "mixed_sign_summing_to_zero_in_pairs": lambda i, v: 5.0 if i % 2 else -5.0,
    "large_offset": lambda i, v: 1e12 + v,
    "large_offset_1e15": lambda i, v: 1e15 + round(v),
    "integers_above_2**53": lambda i, v: float(2**53 + 2 * (i % 5)),
    "near_overflow": lambda i, v: 1e300 * (1 + i % 3),
    "sum_overflows": lambda i, v: 1.7e308,
    "tiny": lambda i, v: v * 1e-300,
    "subnormal": lambda i, v: 5e-324 * (1 + i % 3),
    "negative_zero": lambda i, v: -0.0,
    "some_null": lambda i, v: None if i % 7 == 0 else v,
    "all_null": lambda i, v: None,
    "some_nan": lambda i, v: math.nan if i % 7 == 0 else v,
    "some_infinity": lambda i, v: math.inf if i % 7 == 0 else v,
    "some_negative_infinity": lambda i, v: -math.inf if i % 7 == 0 else v,
}


def _revenue_edge(name: str, change: Callable[[int, float], Any]) -> None:
    @acall(f"edge.revenue.{name}", f"purchase values replaced: {name.replace('_', ' ')}")
    def _() -> Any:
        return edge(
            definitions(
                metrics=("revenue", "revenue_per_session"),
                plan={"primary": "revenue", "secondaries": ["revenue_per_session"]},
            ),
            with_revenue(change),
        )


for _variant, _change in REVENUE_EDGES.items():
    _revenue_edge(_variant, _change)


@acall("edge.null_policy", "a NULL purchase value under each rule of the fact: error, zero, skip")
def _() -> Any:
    rows = with_revenue(lambda i, v: None if i % 7 == 0 else v)
    declared = lambda rule: definitions(  # noqa: E731
        metrics=("revenue", "orders", "purchase_rate"),
        plan={"primary": "revenue", "secondaries": ["orders", "purchase_rate"]},
        facts={"purchase": {"missing": rule}} if rule else None,
    )
    return {
        "default": edge(declared(None), rows),
        "error": edge(declared("error"), rows),
        "zero": edge(declared("zero"), rows),
        "skip": edge(declared("skip"), rows),
    }


@acall(
    "edge.row_order",
    "the same events in another order: the stored relations and the results are the same",
)
def _() -> Any:
    rows = event_rows()
    shuffled = list(rows)
    Random(11).shuffle(shuffled)
    declared = SCENARIOS["dimensions"]()
    first, second = edge(declared, rows), edge(declared, shuffled)
    again = edge(declared, rows)
    return {
        "in_order": first,
        "same_stored_relations": first["manifest"] == second["manifest"],
        "same_readout": first["readout"] == second["readout"],
        "same_readout_on_a_second_publication": first["readout"] == again["readout"],
        "reversed_same_readout": first["readout"] == edge(declared, rows[::-1])["readout"],
    }


def retyped(**types: pa.DataType) -> pa.Table:
    """The seeded events with some columns cast to another type."""
    events = pa.Table.from_pylist(event_rows(), schema=EVENT_SCHEMA)
    for name, kind in types.items():
        position = events.schema.get_field_index(name)
        events = events.set_column(position, name, events[name].cast(kind))
    return events


@acall(
    "edge.column_types",
    "source columns of other types: decimals, integers, 32-bit floats, zoned timestamps",
)
def _() -> Any:
    declared = definitions(
        metrics=("revenue", "revenue_per_session"),
        plan={"primary": "revenue", "secondaries": ["revenue_per_session"]},
    )
    integral = [
        {**row, "revenue": None if row.get("revenue") is None else float(round(row["revenue"]))}
        for row in event_rows()
    ]
    as_table = lambda rows: pa.Table.from_pylist(rows, schema=EVENT_SCHEMA)  # noqa: E731

    def cast(events: pa.Table, **types: pa.DataType) -> pa.Table:
        for name, kind in types.items():
            position = events.schema.get_field_index(name)
            events = events.set_column(position, name, events[name].cast(kind))
        return events

    return {
        "double": edge(declared),
        "decimal_18_2": edge(declared, retyped(revenue=pa.decimal128(18, 2))),
        "decimal_38_10": edge(declared, retyped(revenue=pa.decimal128(38, 10))),
        "float32": edge(declared, retyped(revenue=pa.float32())),
        "integer_values_as_double": edge(declared, as_table(integral)),
        "bigint": edge(declared, cast(as_table(integral), revenue=pa.int64())),
        "duration_integer": edge(declared, retyped(duration_s=pa.int32())),
        "timestamp_with_zone": edge(declared, retyped(event_at=pa.timestamp("us", tz="UTC"))),
        "timestamp_seconds": edge(declared, retyped(event_at=pa.timestamp("s"))),
        "timestamp_nanoseconds": edge(declared, retyped(event_at=pa.timestamp("ns"))),
        "large_string_unit": edge(declared, retyped(user_id=pa.large_string())),
    }


def with_units(change: Callable[[list[dict[str, Any]]], Any]) -> list[dict[str, Any]]:
    rows = event_rows()
    change(rows)
    return rows


def _exposures(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if row["event"] == "exposure"]


@acall(
    "edge.assignment",
    "units and arms at the edges: mixed arms, missing labels, one arm, three arms, no units",
)
def _() -> Any:  # noqa: C901
    declared = one()

    def second_arm(rows: list[dict[str, Any]]) -> None:
        first = _exposures(rows)[0]
        rows.append(
            {**first, "event_at": first["event_at"] + timedelta(hours=5), "group_id": "treatment"}
        )

    def repeated_same_arm(rows: list[dict[str, Any]]) -> None:
        first = _exposures(rows)[0]
        rows.append({**first, "event_at": first["event_at"] + timedelta(hours=5)})

    def null_arm(rows: list[dict[str, Any]]) -> None:
        _exposures(rows)[0]["group_id"] = None

    def null_unit(rows: list[dict[str, Any]]) -> None:
        _exposures(rows)[0]["user_id"] = None

    def empty_unit(rows: list[dict[str, Any]]) -> None:
        unit = _exposures(rows)[0]["user_id"]
        for row in rows:
            if row["user_id"] == unit:
                row["user_id"] = ""

    def unicode_units(rows: list[dict[str, Any]]) -> None:
        for row in rows:
            row["user_id"] = row["user_id"].replace("u0", "ü\\'\"")

    def one_arm(rows: list[dict[str, Any]]) -> None:
        for row in _exposures(rows):
            row["group_id"] = "control"

    def no_control(rows: list[dict[str, Any]]) -> None:
        for row in _exposures(rows):
            row["group_id"] = "variant_" + row["group_id"]

    def late(rows: list[dict[str, Any]]) -> None:
        for row in rows:
            row["event_at"] += timedelta(days=60)

    def before_start(rows: list[dict[str, Any]]) -> None:
        unit = _exposures(rows)[0]["user_id"]
        for row in rows:
            if row["user_id"] == unit:
                row["event_at"] -= timedelta(days=30)

    def one_per_arm(rows: list[dict[str, Any]]) -> None:
        keep = {row["user_id"] for row in _exposures(rows)[:2]}
        rows[:] = [row for row in rows if row["user_id"] in keep]

    def two_per_arm(rows: list[dict[str, Any]]) -> None:
        keep = {row["user_id"] for row in _exposures(rows)[:4]}
        rows[:] = [row for row in rows if row["user_id"] in keep]

    def unit_without_outcomes(rows: list[dict[str, Any]]) -> None:
        rows.append({**_exposures(rows)[0], "user_id": "lonely"})

    def outcomes_without_unit(rows: list[dict[str, Any]]) -> None:
        rows.append(
            {
                **_exposures(rows)[0],
                "user_id": "ghost",
                "event": "purchase",
                "revenue": 1e6,
                "group_id": None,
            }
        )

    def midnight(rows: list[dict[str, Any]]) -> None:
        for row in _exposures(rows):
            row["event_at"] = row["event_at"].replace(hour=0, minute=0)

    return {
        "mixed_arms_error": edge(declared, with_units(second_arm)),
        "mixed_arms_warn": edge(declared, with_units(second_arm), on_mixed_assignment="warn"),
        "mixed_arms_exclude": edge(declared, with_units(second_arm), on_mixed_assignment="exclude"),
        "exposed_twice_same_arm": edge(declared, with_units(repeated_same_arm)),
        "null_arm": edge(declared, with_units(null_arm)),
        "null_unit": edge(declared, with_units(null_unit)),
        "empty_unit_id": edge(declared, with_units(empty_unit)),
        "unit_ids_with_quotes": edge(declared, with_units(unicode_units)),
        "one_arm": edge(declared, with_units(one_arm)),
        "no_control_arm": edge(declared, with_units(no_control)),
        "three_arms": edge(
            one(allocation={"control": 0.34, "treatment": 0.33, "other": 0.33}),
            event_rows(arms=("control", "treatment", "other")),
        ),
        "no_units_in_window": edge(declared, with_units(late)),
        "no_rows": edge(declared, []),
        "one_unit_exposed_before_start": edge(declared, with_units(before_start)),
        "one_unit_per_arm": edge(declared, with_units(one_per_arm)),
        "two_units_per_arm": edge(declared, with_units(two_per_arm)),
        "unit_without_outcomes": edge(declared, with_units(unit_without_outcomes)),
        "outcomes_of_an_unenrolled_unit": edge(declared, with_units(outcomes_without_unit)),
        "exposed_at_midnight": edge(declared, with_units(midnight), relations=False),
    }


@acall(
    "edge.cutoff",
    "the pinned cutoff and feed certifications: what each stores as edges, and what it refuses",
)
def _() -> Any:
    declared = definitions()
    at = lambda *day: datetime(2025, *day, tzinfo=UTC)  # noqa: E731

    def made(build: Callable[[], Any]) -> Any:
        try:
            return edge(declared, snapshot=build())
        except Exception as error:
            return {"evidence": {"$raised": raised(error)}}

    return {
        "none": edge(declared, snapshot=None),
        "certified_after_everything": made(lambda: evidence()),
        "cutoff_only": made(lambda: SourceSnapshotEvidence(CUTOFF)),
        "feed_null": made(lambda: SourceSnapshotEvidence(CUTOFF, {"events": None})),
        "other_feed_only": made(lambda: SourceSnapshotEvidence(CUTOFF, {"other": CUTOFF})),
        "mid_window_certified": made(lambda: evidence(at(1, 18))),
        "mid_window_uncertified": made(lambda: SourceSnapshotEvidence(at(1, 18))),
        "mid_window_noon": made(lambda: evidence(at(1, 18, 12))),
        "watermark_before_cutoff": made(lambda: evidence(CUTOFF, events=at(1, 18))),
        "watermark_after_cutoff": made(lambda: evidence(at(1, 18), events=CUTOFF)),
        "on_the_first_day": made(lambda: evidence(at(1, 10, 12))),
        "before_start": made(lambda: evidence(at(1, 1))),
        "at_end": made(lambda: evidence(at(1, 31))),
        "other_offset_same_instant": made(
            lambda: evidence(datetime(2025, 2, 28, 19, tzinfo=timezone(timedelta(hours=-5))))
        ),
        "naive_cutoff": made(lambda: SourceSnapshotEvidence(datetime(2025, 3, 1))),
        "naive_watermark": made(
            lambda: SourceSnapshotEvidence(CUTOFF, {"events": datetime(2025, 3, 1)})
        ),
        "empty_feed_name": made(lambda: SourceSnapshotEvidence(CUTOFF, {"": CUTOFF})),
        "feed_name_with_nul": made(lambda: SourceSnapshotEvidence(CUTOFF, {"a\x00b": CUTOFF})),
        "feed_name_not_text": made(lambda: SourceSnapshotEvidence(CUTOFF, {1: CUTOFF})),  # type: ignore[dict-item]
        "cutoff_as_date": made(lambda: SourceSnapshotEvidence(date(2025, 3, 1))),  # type: ignore[arg-type]
        "evidence_fields": attempt(
            lambda: {
                "cutoff": evidence(
                    datetime(2025, 2, 28, 19, tzinfo=timezone(timedelta(hours=-5)))
                ).observation_cutoff_ts,
                "feeds": dict(evidence(CUTOFF, other=None).complete_through_by_feed),
            }
        ),
    }


@acall("edge.window", "the experiment window: a day boundary, a later observation end, an open end")
def _() -> Any:
    return {
        "utc": edge(definitions(), relations=False),
        "day_boundary_utc_minus_5": edge(definitions(day_boundary="UTC-05:00")),
        "day_boundary_utc_plus_14": edge(definitions(day_boundary="UTC+14:00")),
        "observation_end": edge(definitions(observation_end="2025-02-10")),
        "observation_end_before_end": edge(definitions(observation_end="2025-01-20")),
        "open_ended": edge(definitions(end=None)),
        "ends_mid_enrollment": edge(definitions(end="2025-01-11")),
        "starts_mid_enrollment": edge(definitions(start="2025-01-12")),
        "one_day": edge(definitions(start="2025-01-10", end="2025-01-10")),
        "end_before_start": edge(definitions(start="2025-01-20", end="2025-01-10")),
        "retention_not_yet_mature": edge(
            definitions(), snapshot=evidence(datetime(2025, 1, 20, tzinfo=UTC))
        ),
    }


@acall(
    "edge.exposure_relation",
    "the exposures relation under a day boundary: first-exposure instants and local days",
)
def _() -> Any:
    def first_rows(**experiment: Any) -> Any:
        with published(one(**experiment)) as pub:
            relation = stored(pub)["relations"]["exposures"]
            return {"columns": relation["$columns"], "rows": relation["$rows"][:6]}

    return {
        "utc": attempt(first_rows),
        "utc_minus_5": attempt(lambda: first_rows(day_boundary="UTC-05:00")),
        "utc_plus_5_30": attempt(lambda: first_rows(day_boundary="UTC+05:30")),
    }


# --------------------------------------------------------------------------------------
# Dataframe libraries out, and arguments of the wrong type
# --------------------------------------------------------------------------------------


@acall(
    "frames.backends", "the readout of an adopted artifact as a polars, pandas and pyarrow frame"
)
def _() -> Any:
    with published(one()) as pub, adopted(pub) as pair:
        result = run(*pair)
        frames = {
            name: attempt(lambda n=name: result.readout().to_frame(backend=n))
            for name in ("polars", "pandas", "pyarrow")
        }
        with pub.store.open_snapshot(pub.ref) as snapshot:
            manifest = snapshot.read_manifest(
                pub.ref.manifest, expected_sha256=pub.ref.manifest_sha256
            )
            relation = snapshot.execute(
                snapshot.verify_relation(manifest.base.exposures, expected_role="exposures")
            )
        return {
            **frames,
            "types": {
                name: type(result.readout().to_frame(backend=name)).__module__.split(".")[0]
                for name in ("polars", "pandas", "pyarrow")
            },
            "default_type": attempt(
                lambda: type(result.readout().to_frame()).__module__.split(".")[0]
            ),
            "unknown_backend": attempt(lambda: result.readout().to_frame(backend="other")),
            "result_frame": attempt(lambda: compact(norm(result.to_frame(backend="polars")))),
            "stored_relation_type": type(relation).__module__.split(".")[0],
            "summaries_type": attempt(lambda: type(workflows.unit_counts(*pair)).__name__),
        }


@acall(
    "refuse.publish_arguments", "publish_unit_day_artifact with arguments of the wrong type or kind"
)
def _() -> Any:
    with warehouse() as con, bound(con, one()) as native:
        store = WarehouseArtifactStore(con, schema_name="artifacts")

        def publish(*args: Any, **options: Any) -> Any:
            return attempt(
                lambda: wire(pin(publish_unit_day_artifact(*args, **options))) and "published"
            )

        with warehouse() as other_con:
            other_store = WarehouseArtifactStore(other_con, schema_name="artifacts")
            elsewhere = publish(*native, other_store)
            listed_elsewhere = len(other_store.visible_manifests)
        return {
            "valid": publish(*native, store),
            "again_from_the_same_binding": publish(*native, store),
            "visible": len(store.visible_manifests),
            "store_on_another_database": elsewhere,
            "listed_on_the_other_database": listed_elsewhere,
            "store_none": publish(*native, None),
            "store_is_the_connection": publish(*native, con),
            "store_is_text": publish(*native, "artifacts"),
            "no_store": publish(*native),
            "extensions_none": publish(*native, store, extensions=None),
            "extensions_positional": publish(*native, store, ()),
            "refresh_of_none": publish(*native, store, refresh_of=None),
            "unknown_keyword": publish(*native, store, verify=True),
            "experiment_only": publish(native[0], None, store),
            "reader_only": publish(None, native[1], store),
            "swapped": publish(native[1], native[0], store),
        }


@acall(
    "refuse.unpublishable",
    "experiments that bind from definitions but cannot be published, and what the store holds after",
)
def _() -> Any:
    def outcome(declared: Mapping[str, Any], rows: Any = None, **options: Any) -> Any:
        def build() -> Any:
            with warehouse(rows) as con, bound(con, declared, **options) as native:
                store = WarehouseArtifactStore(con, schema_name="artifacts")
                try:
                    ref = pin(publish_unit_day_artifact(*native, store))
                except Exception as error:
                    return {
                        "publish": {"$raised": raised(error)},
                        "tables_left": tables(con),
                        "visible": len(store.visible_manifests),
                    }
                return {"published": stored_kinds(Published(con, native, None, store, ref))}

        return attempt(build)

    return {
        "nan_value": outcome(one(), with_revenue(lambda i, v: math.nan if i % 7 == 0 else v)),
        "null_value_error_rule": outcome(
            one(), with_revenue(lambda i, v: None if i % 7 == 0 else v)
        ),
        "infinite_value": outcome(one(), with_revenue(lambda i, v: math.inf if i % 7 == 0 else v)),
        "value_sum_overflows": outcome(one(), with_revenue(lambda i, v: 1.7e308)),
        "mixed_arms": outcome(
            one(),
            with_units(lambda rows: rows.append({**_exposures(rows)[0], "group_id": "treatment"})),
        ),
        "no_rows": outcome(one(), []),
        "store_none_binding": outcome(one(), store="none"),
        "store_always_binding": outcome(one(), store="always"),
        "encouragement_retention": outcome(
            definitions(
                metrics=("d7_retention",),
                plan={"primary": "d7_retention"},
                design=SCENARIOS["encouragement"]()["experiments"][0]["design"],
            )
        ),
        "source_table_missing": outcome(definitions(sql="SELECT * FROM analytics.missing")),
        "source_sql_writes": outcome(definitions(sql="DELETE FROM analytics.events")),
    }


# --------------------------------------------------------------------------------------
# Directed cases: behaviours the calls above see once, or only through a digest
# --------------------------------------------------------------------------------------


@acall(
    "directed.stored_floats",
    "extreme binary64 values stored and hashed in the warehouse: the rows read back and their digest",
)
def _() -> Any:
    values = [
        0.1 + 0.2,
        5e-324,
        2.2250738585072014e-308,
        -2.2250738585072014e-308,
        1e300,
        -1e300,
        float(2**53),
        float(2**53 + 2),
        1 / 3,
        -0.0,
        1e-7,
        123456789.123456789,
    ]
    rows = with_revenue(lambda i, v: values[i % len(values)])
    declared = definitions(
        metrics=({**METRICS["revenue"], "name": "largest", "aggregation": "max"},),
        plan={"primary": "largest"},
    )
    with published(declared, rows=rows, kinds=("assignment_counts",)) as pub:
        manifest = manifest_of(pub)
        relation = stored(pub)["relations"]["measure_stats"]
        cells = sorted(
            {cell for row in relation["$rows"] for cell in (row["min_value"], row["max_value"])}
        )
        return {
            "distinct_stored_values": cells,
            "rows": len(relation["$rows"]),
            "relation": wire(manifest.base.measure_stats),
            "reopens": reopen(pub),
        }


@acall(
    "directed.cutoff_is_inclusive",
    "a cutoff at a unit's first exposure, and one microsecond before it",
)
def _() -> Any:
    last = max(row["event_at"] for row in event_rows() if row["event"] == "exposure")
    at = last.replace(tzinfo=UTC)

    def cohort(cutoff: datetime) -> Any:
        with published(one("spend"), snapshot=evidence(cutoff)) as pub, adopted(pub) as pair:
            manifest = manifest_of(pub)
            return {
                "exposure_rows": manifest.base.exposures.row_count,
                "cutoff": manifest.observation_cutoff_ts,
                "unit_counts": attempt(lambda: workflows.unit_counts(*pair)),
                "results": summary_rows(reading(pair)),
            }

    return {
        "last_first_exposure": at,
        "at_the_exposure": attempt(lambda: cohort(at)),
        "one_microsecond_before": attempt(lambda: cohort(at - timedelta(microseconds=1))),
        "one_microsecond_after": attempt(lambda: cohort(at + timedelta(microseconds=1))),
    }


@acall(
    "directed.snapshot_edges",
    "the certified and observed day a cutoff gives each measure, around midnight and under a day boundary",
)
def _() -> Any:
    def edges(snapshot: Any, **experiment: Any) -> Any:
        def build() -> Any:
            with published(one(**experiment), snapshot=snapshot) as pub:
                return [
                    {
                        key: value
                        for key, value in wire(measure).items()
                        if key in ("certified_edge", "observed_edge", "event_horizon", "freshness")
                    }
                    for measure in manifest_of(pub).measures
                ]

        return attempt(build)

    midnight = datetime(2025, 1, 20, tzinfo=UTC)
    before = midnight - timedelta(microseconds=1)
    return {
        "certified_at_midnight": edges(evidence(midnight)),
        "certified_before_midnight": edges(evidence(before)),
        "uncertified_at_midnight": edges(SourceSnapshotEvidence(midnight)),
        "uncertified_before_midnight": edges(SourceSnapshotEvidence(before)),
        "watermark_a_day_earlier": edges(evidence(midnight, events=midnight - timedelta(days=1))),
        "certified_at_midnight_utc_minus_5": edges(evidence(midnight), day_boundary="UTC-05:00"),
        "certified_at_local_midnight_utc_minus_5": edges(
            evidence(midnight + timedelta(hours=5)), day_boundary="UTC-05:00"
        ),
        "certified_past_the_end": edges(evidence()),
        "certified_past_the_observation_end": edges(evidence(), observation_end="2025-02-10"),
        "open_ended": edges(evidence(midnight), end=None),
    }


@acall(
    "directed.cutoff_cohort",
    "an uncertified cutoff at the last unit's exposure and one microsecond before: who is counted",
)
def _() -> Any:
    last = max(row["event_at"] for row in event_rows() if row["event"] == "exposure")
    at = last.replace(tzinfo=UTC)

    def cohort(cutoff: datetime, **experiment: Any) -> Any:
        snapshot = SourceSnapshotEvidence(cutoff)
        with published(one("spend", **experiment), snapshot=snapshot) as pub, adopted(pub) as pair:
            return {
                "exposure_rows": manifest_of(pub).base.exposures.row_count,
                "unit_counts": attempt(lambda: workflows.unit_counts(*pair)),
                "results": summary_rows(reading(pair)),
                "agreement": agreement(reading(pair), reading(pub.native)),
            }

    return {
        "at_the_exposure": attempt(lambda: cohort(at)),
        "one_microsecond_before": attempt(lambda: cohort(at - timedelta(microseconds=1))),
        "one_microsecond_before_encouragement": attempt(
            lambda: cohort(at - timedelta(microseconds=1), design=ENCOURAGEMENT)
        ),
    }


@call(
    "directed.module_names",
    "the names increment.artifacts and increment.digest export, and a name they do not",
)
def _() -> Any:
    from increment import artifacts, digest

    return {
        "artifacts": dir(artifacts),
        "digest": dir(digest),
        "artifacts_unknown": attempt(lambda: artifacts.no_such_name),
        "digest_unknown": attempt(lambda: digest.no_such_name),
    }


def _uptake_without(*fields: str) -> Callable[[dict[str, Any]], None]:
    """An edit that drops fields older releases did not write from the uptake record and measures."""

    def edit(body: dict[str, Any]) -> None:
        for field in fields:
            _extension(body, "encouragement_uptake").pop(field, None)
        _drop_edges(body)

    return edit


def _drop_edges(body: dict[str, Any], *also: str) -> None:
    gone = {"certified_edge", "observed_edge", *also}
    body["measures"] = tuple(
        {key: value for key, value in measure.items() if key not in gone}
        for measure in body["measures"]
    )


@acall(
    "directed.older_manifests",
    "manifests without the fields older releases did not write: where the last day comes from then",
)
def _() -> Any:
    asof = View(view="asof", grain="asof")
    both_edges = ("observation_edge", "certified_edge")

    def null_edge(body: dict[str, Any]) -> None:
        _extension(body, "encouragement_uptake").update(observation_edge=None)
        _drop_edges(body)

    cases: dict[str, tuple[str, Callable[[dict[str, Any]], Any], Any, dict[str, Any]]] = {
        "triggered_without_edges": (
            "trigger",
            _drop_edges,
            View(view="run", population="triggered"),
            {},
        ),
        "open_ended_without_edges": ("open_ended", _drop_edges, None, {}),
        "open_ended_without_edges_or_horizon": (
            "open_ended",
            lambda body: _drop_edges(body, "event_horizon"),
            None,
            {},
        ),
        "uptake_open_ended_itt": (
            "encouragement_open_ended",
            _uptake_without(*both_edges),
            asof,
            {"estimands": ["itt"]},
        ),
        "uptake_open_ended_edge_null": (
            "encouragement_open_ended",
            null_edge,
            asof,
            {"estimands": ["itt"]},
        ),
        "uptake_open_ended_edge_kept": (
            "encouragement_open_ended",
            _drop_edges,
            asof,
            {"estimands": ["itt"]},
        ),
        "uptake_compliance": (
            "encouragement",
            _uptake_without(*both_edges),
            asof,
            {"estimands": ["compliance"]},
        ),
        "uptake_compliance_edge_null": (
            "encouragement",
            null_edge,
            asof,
            {"estimands": ["compliance"]},
        ),
        "triggered_uptake_compliance": (
            "encouragement_trigger",
            _uptake_without(*both_edges),
            View(view="asof", grain="asof", population="triggered"),
            {"estimands": ["compliance"]},
        ),
    }

    def outcome(scenario: str, edit: Any, scope: Any, options: dict[str, Any]) -> Any:
        with published(scenario) as pub:
            try:
                changed = resealed(pub, edit)
            except Exception as error:
                return {"reseal": {"$raised": raised(error)}}
            with adopted(changed) as pair:
                return summary_rows(reading(pair, scope=scope, **options))

    return {name: attempt(lambda c=case: outcome(*c)) for name, case in cases.items()}


@acall(
    "directed.resealed_context",
    "a manifest rewritten with an edited context and pinned to it: what the reader refuses",
)
def _() -> Any:
    def metric(payload: dict[str, Any], name: str) -> dict[str, Any]:
        return next(m for m in payload["definitions"]["metrics"] if m["name"] == name)

    edits: dict[str, tuple[str, Callable[[dict[str, Any]], Any]]] = {
        "unchanged": ("plain", lambda p: None),
        "source_mapping_sql": (
            "sequential",
            lambda p: p.update(source_mapping={"sql": "SELECT 1"}),
        ),
        "source_mapping_format_1": (
            "sequential",
            lambda p: p["source_mapping"].update(source_mapping_format=1),
        ),
        "metric_dropped": ("plain", lambda p: p["definitions"]["metrics"].pop()),
        "no_metrics": ("plain", lambda p: p["definitions"].pop("metrics")),
        "metric_window_changed": ("plain", lambda p: metric(p, "revenue").update(window_days=3)),
        "metric_type_changed": ("plain", lambda p: metric(p, "purchase_rate").update(type="mean")),
        "ratio_windows_differ": (
            "plain",
            lambda p: metric(p, "revenue_per_session")["denominator"].update(window_days=3),
        ),
        "alpha_changed": ("plain", lambda p: p["experiment"]["plan"].update(alpha=0.2)),
        "horizon_day_earlier": (
            "plain",
            lambda p: p["window_days"].update(end="2025-01-16", observation_horizon="2025-01-16"),
        ),
    }

    def outcome(scenario: str, edit: Callable[[dict[str, Any]], Any]) -> Any:
        with published(scenario) as pub:
            context = edited(pub.context, edit)
            changed = resealed(
                pub, lambda body: body.update(context=context.model_dump(mode="python"))
            )
            with adopted(changed, expected_context=context) as pair:
                if scenario == "sequential":
                    workflows.capture_sequential(*pair, finalized=True, as_of=date(2025, 1, 31))
                return summary_rows(reading(pair))

    return {name: attempt(lambda c=case: outcome(*c)) for name, case in edits.items()}


@acall(
    "directed.manifest_edits_by_kind",
    "resealed manifests whose CUPED, trigger, uptake, site-volume or cluster records disagree with the catalogue",
)
def _() -> Any:
    def change(kind: str, **fields: Any) -> Callable[[dict[str, Any]], Any]:
        return lambda body: _extension(body, kind).update(fields)

    def drop(kind: str) -> Callable[[dict[str, Any]], Any]:
        return lambda body: body.update(
            extensions=tuple(item for item in body["extensions"] if item["kind"] != kind)
        )

    def wrong_key(kind: str) -> Callable[[dict[str, Any]], Any]:
        return lambda body: _extension(body, kind)["relation"].update(primary_key=("unit_id",))

    def drop_measures(body: dict[str, Any]) -> None:
        body["metric_measures"] = body["metric_measures"][:1]

    edits: dict[str, dict[str, Callable[[dict[str, Any]], Any]]] = {
        "cuped": {
            "metric_renamed": change("cuped_preperiod", metric_name="other"),
            "window_changed": change("cuped_preperiod", window_start_days=-7),
            "aggregation_changed": change("cuped_preperiod", aggregation="count"),
            "primary_key": wrong_key("cuped_preperiod"),
            "site_volume_measures": change("site_volume", measure_keys=("measure_other",)),
        },
        "mixed": {
            "covariate_renamed": change("cuped_measure_covariate", covariate_name="other"),
            "window_changed": change("cuped_measure_covariate", window_start_days=-7),
        },
        "sitewide": {
            "measures_other": change("site_volume", measure_keys=("measure_other",)),
            "days_other": change("site_volume", last_ds=date(2025, 1, 30)),
            "freshness_other": change(
                "site_volume",
                freshness={"loaded_through": date(2025, 1, 12), "declared_complete": False},
            ),
            "metric_bindings_dropped": drop_measures,
        },
        "trigger": {
            "trigger_renamed": change("trigger_population", trigger_name="other"),
            "stats_metric_renamed": change("trigger_measure_stats", metric_names=("other",)),
            "stats_other_population": change(
                "trigger_measure_stats", trigger_population_content_sha256="0" * 64
            ),
            "stats_other_cutoff": change(
                "trigger_measure_stats", observation_cutoff_ts=datetime(2025, 2, 1, tzinfo=UTC)
            ),
            "population_dropped": drop("trigger_population"),
            "metric_bindings_dropped": drop_measures,
        },
        "encouragement": {
            "uptake_renamed": change("encouragement_uptake", uptake_name="other"),
            "window_changed": change("encouragement_uptake", window_days=3),
            "one_sided_changed": change("encouragement_uptake", one_sided=False),
        },
        "cluster": {"cluster_renamed": change("cluster_identity", cluster_name="other")},
        "observational": {
            "covariate_renamed": change("unit_covariate", covariate_name="other"),
            "level_source": change("unit_covariate_level", source_name="other"),
        },
        "ledger": {
            "identity_role": lambda body: _extension(body, "assignment_counts")[
                "identity_relation"
            ].update(role="exposures"),
        },
        "plain": {"cutoff_null": lambda body: body.update(observation_cutoff_ts=None)},
    }
    out: dict[str, Any] = {}
    for scenario, changes in edits.items():
        with published(scenario) as pub:
            saved = manifest_of(pub).model_dump(mode="python")
        out[scenario] = {}
        for name, edit in changes.items():
            body = copy.deepcopy(saved)
            edit(body)

            def reseal(body: dict[str, Any] = body) -> str:
                body["manifest_sha256"] = manifest_sha256(body)
                UnitDayArtifactManifest.model_validate(body)
                return "accepted"

            out[scenario][name] = attempt(reseal)
    return out


@acall(
    "directed.assignment_audit",
    "a resealed manifest whose assignment-count record was edited: what counts and checks still answer",
)
def _() -> Any:
    def counted(pair: Any) -> Any:
        return table(
            {
                "unit_counts": lambda: workflows.unit_counts(*pair),
                "srm": lambda: workflows.srm(*pair, inference="fixed"),
                "health": lambda: workflows.health_check(*pair).checks,
            }
        )

    def change(**fields: Any) -> Callable[[dict[str, Any]], Any]:
        return lambda body: _extension(body, "assignment_counts").update(fields)

    return {
        name: attempt(lambda e=edit: after_resealing("plain", e, then=counted))
        for name, edit in {
            "fingerprint": change(assignment_fingerprint_sha256="0" * 64),
            "mixed_units": change(mixed_unit_count=5),
            "unassigned_units": change(unassigned_unit_count=5),
            "dropped": lambda body: body.update(extensions=()),
        }.items()
    }


@acall(
    "directed.covariate_measures",
    "pre-period covariates aggregated every way, on a mean and on a ratio",
)
def _() -> Any:
    aggregations = ("sum", "count", "count_distinct", "avg_event", "avg_calendar_day", "min", "max")

    def outcome(metric: str, *covariates: Mapping[str, Any]) -> Any:
        method = {
            "name": "mixed",
            "variance_reduction": "cuped_multicovariate",
            "covariates": list(covariates),
        }
        declared = one(
            metric,
            n_pre_periods=14,
            plan={"primary": {"metric": metric, "decision_method": method}},
        )
        with published(declared) as pub, adopted(pub) as pair:
            relations = stored(pub)["relations"]
            return {
                "stored": stored_kinds(pub),
                "covariate_rows": relations.get("cuped_measure_covariate"),
                "results": summary_rows(reading(pair)),
                "agreement": agreement(reading(pair), reading(pub.native)),
            }

    def measured(aggregation: str) -> dict[str, Any]:
        return {
            "name": f"pre_{aggregation}",
            "kind": "continuous",
            "missing": "impute-indicator",
            "measure": {"fact": "purchase", "aggregation": aggregation},
        }

    tenure = {"name": "tenure", "kind": "continuous", "property": "tenure", "source": "events"}
    return {
        **{name: attempt(lambda n=name: outcome("revenue", measured(n))) for name in aggregations},
        "ratio": attempt(lambda: outcome("revenue_per_session", measured("sum"), tenure)),
        "one_property_twice": attempt(
            lambda: outcome("revenue", tenure, {**tenure, "name": "tenure_again"})
        ),
    }


@acall(
    "directed.trigger_edges", "a trigger declared by SQL, and a trigger no enrolled unit reaches"
)
def _() -> Any:
    triggered = View(view="run", population="triggered")

    def outcome(
        declared: dict[str, Any], rows: Any = None, scope: Any = triggered, **options: Any
    ) -> Any:
        with published(declared, rows=rows) as pub, adopted(pub) as pair:
            return {
                "stored": [
                    {k: v for k, v in wire(extension).items() if k not in ("relation", "context")}
                    for extension in manifest_of(pub).extensions
                ],
                "rates": attempt(lambda: workflows.trigger_rates(*pair)),
                "results": summary_rows(reading(pair, scope=scope, **options)),
                "agreement": agreement(
                    reading(pair, scope=scope, **options),
                    reading(pub.native, scope=scope, **options),
                ),
            }

    by_sql = SCENARIOS["trigger"]()
    by_sql["exposures"][1] = {
        "name": "saw_surface",
        "sql": "SELECT user_id AS unit_id, event_at AS ts, NULL AS group_id "
        "FROM analytics.events WHERE event = 'saw_surface'",
    }
    unreached = [row for row in event_rows() if row["event"] != "saw_surface"]
    one_arm = [
        row
        for row in event_rows()
        if row["event"] != "saw_surface" or int(row["user_id"][1:]) % 2 == 0
    ]
    asof = View(view="asof", grain="asof", population="triggered")
    return {
        "by_sql": attempt(lambda: outcome(by_sql)),
        "unreached": attempt(lambda: outcome(SCENARIOS["trigger"](), unreached)),
        "reached_in_one_arm": attempt(lambda: outcome(SCENARIOS["trigger"](), one_arm)),
        "unreached_compliance": attempt(
            lambda: outcome(
                SCENARIOS["encouragement_trigger"](), unreached, asof, estimands=["compliance"]
            )
        ),
    }


@acall(
    "directed.sequential_feeds",
    "sequential checkpoints whose feeds are not certified far enough, and a declared compliance policy",
)
def _() -> Any:
    def outcome(
        declared: dict[str, Any],
        snapshot: Any,
        as_of: date,
        rows: Any = None,
        **options: Any,
    ) -> Any:
        with published(declared, rows=rows, snapshot=snapshot) as pub, adopted(pub) as pair:

            def looked(target: Any) -> dict[str, Any]:
                try:
                    workflows.capture_sequential(*target, finalized=True, as_of=as_of)
                except Exception as error:
                    return {"run": {"$raised": raised(error)}}
                return reading(target, **options)

            mine, theirs = looked(pair), looked(pub.native)
            return {"results": summary_rows(mine), "agreement": agreement(mine, theirs)}

    triggered = lambda: one(  # noqa: E731
        plan={"primary": "revenue", "inference": _INFERENCE}, trigger="saw_surface"
    )
    compliance = lambda one_sided: one(  # noqa: E731
        design={
            **ENCOURAGEMENT,
            "uptake": {"fact": "clicked", "window_days": 7},
            "one_sided": one_sided,
        },
        plan={"primary": "revenue", "inference": _INFERENCE, "compliance": {"alpha": 0.05}},
    )
    # A sequential compliance claim needs uptake in both arms: every fifth control clicks too.
    both_arms = event_rows()
    both_arms += [
        {
            **row,
            "event": "clicked",
            "group_id": None,
            "event_at": row["event_at"] + timedelta(hours=2),
        }
        for index, row in enumerate(_exposures(both_arms))
        if index % 2 == 0 and index % 5 == 0
    ]
    early = datetime(2025, 1, 20, tzinfo=UTC)
    last = date(2025, 1, 31)
    return {
        "assigned_edge_too_early": attempt(
            lambda: outcome(SCENARIOS["sequential"](), evidence(early), last)
        ),
        "assigned_uncertified": attempt(
            lambda: outcome(SCENARIOS["sequential"](), SourceSnapshotEvidence(CUTOFF), last)
        ),
        "triggered_edge_too_early": attempt(lambda: outcome(triggered(), evidence(early), last)),
        "triggered_uncertified": attempt(
            lambda: outcome(triggered(), SourceSnapshotEvidence(CUTOFF), last)
        ),
        "compliance_one_sided": attempt(
            lambda: outcome(compliance(True), evidence(), last, estimands=["compliance"])
        ),
        "compliance": attempt(
            lambda: outcome(
                compliance(False), evidence(), last, both_arms, estimands=["compliance"]
            )
        ),
        "compliance_and_itt": attempt(
            lambda: outcome(
                compliance(False), evidence(), last, both_arms, estimands=["itt", "compliance"]
            )
        ),
        "compliance_edge_too_early": attempt(
            lambda: outcome(
                compliance(False), evidence(early), last, both_arms, estimands=["compliance"]
            )
        ),
    }


@acall(
    "directed.export_without_counts",
    "export_moments from an artifact that stores no assignment counts",
)
def _() -> Any:
    with (
        published("plain", kinds=()) as pub,
        adopted(pub) as pair,
        TemporaryDirectory() as directory,
    ):
        path = Path(directory, "moments.parquet")
        workflows.export_moments(*pair, path)
        rows = pq.read_table(path).to_pylist()
        return {
            "stored": stored_kinds(pub),
            "rows": len(rows),
            "columns": list(rows[0]),
            "assignment_counts": [row.get("assignment_counts", "<absent>") for row in rows],
        }


@acall(
    "directed.day_view_options",
    "per-day and cumulative views with each option set: completed windows, cohort days, a last day, a day list, a segment",
)
def _() -> Any:
    from increment.evidence import BreakoutIdentity

    country = (BreakoutIdentity("country", None),)
    days = (date(2025, 1, 12), date(2025, 1, 15))
    compliance: dict[str, Any] = {"estimands": ["compliance"]}
    one_metric: dict[str, Any] = {"metrics": ["revenue"]}
    triggered: dict[str, Any] = {"population": "triggered"}
    cases: dict[str, tuple[str, Callable[[], View], dict[str, Any]]] = {
        "completed_windows": ("plain", lambda: View.asof(completion_policy=True), {}),
        "completed_windows_values": (
            "plain",
            lambda: View.asof(completion_policy=True, values=True),
            {},
        ),
        "completed_windows_triggered": (
            "trigger",
            lambda: View.asof(completion_policy=True, **triggered),
            {},
        ),
        "completed_windows_itt": (
            "encouragement",
            lambda: View.asof(completion_policy=True),
            {"estimands": ["itt"]},
        ),
        "completed_windows_uptake": (
            "encouragement_window",
            lambda: View.asof(completion_policy=True),
            compliance,
        ),
        "completed_windows_uptake_without_window": (
            "encouragement",
            lambda: View.asof(completion_policy=True),
            compliance,
        ),
        "uptake_under_cluster": ("encouragement_cluster", lambda: View.asof(), compliance),
        "cohort_days": ("plain", lambda: View.daily(time_basis="cohort"), {}),
        "cohort_asof": ("plain", lambda: View.asof(time_basis="cohort"), {}),
        "through_day_daily": ("plain", lambda: View.daily(through_day=days[1]), {}),
        "through_day_asof": ("plain", lambda: View.asof(through_day=days[1]), {}),
        "day_list_daily": ("plain", lambda: View.daily(day_domain=days), {}),
        "day_list_asof": ("plain", lambda: View.asof(day_domain=days), {}),
        "segment_daily": ("dimensions", lambda: View.daily(segment=country), one_metric),
        "segment_asof": ("dimensions", lambda: View.asof(segment=country), one_metric),
        "segment_daily_values": (
            "dimensions",
            lambda: View.daily(segment=country, values=True),
            one_metric,
        ),
    }
    return {
        name: attempt(lambda c=case: both(c[0], scope=c[1](), compacted=True, **c[2]))
        for name, case in cases.items()
    }


@acall(
    "directed.sequential_populations",
    "sequential checkpoints with a unit seen in both arms, and uptake among triggered units",
)
def _() -> Any:
    def outcome(declared: dict[str, Any], rows: Any, scope: Any = None, **options: Any) -> Any:
        bind = {key: options.pop(key) for key in ("on_mixed_assignment",) if key in options}
        with published(declared, rows=rows, **bind) as pub, adopted(pub) as pair:

            def looked(target: Any) -> dict[str, Any]:
                try:
                    workflows.capture_sequential(*target, finalized=True, as_of=date(2025, 1, 31))
                except Exception as error:
                    return {"run": {"$raised": raised(error)}}
                return reading(target, scope=scope, **options)

            mine, theirs = looked(pair), looked(pub.native)
            return {
                "results": summary_rows(mine),
                "srm": attempt(lambda: workflows.srm(*pair)),
                "agreement": agreement(mine, theirs),
            }

    rows = event_rows()
    first = _exposures(rows)[0]
    other = "treatment" if first["group_id"] == "control" else "control"
    both_seen = [
        *rows,
        {**first, "group_id": other, "event_at": first["event_at"] + timedelta(hours=1)},
    ]
    clicks = [
        {
            **row,
            "event": "clicked",
            "group_id": None,
            "event_at": row["event_at"] + timedelta(hours=2),
        }
        for index, row in enumerate(_exposures(rows))
        if index % 2 == 0 and index % 5 == 0
    ]
    uptake = lambda: one(  # noqa: E731
        design={
            **ENCOURAGEMENT,
            "uptake": {"fact": "clicked", "window_days": 7},
            "one_sided": False,
        },
        plan={"primary": "revenue", "inference": _INFERENCE, "compliance": {"alpha": 0.05}},
        trigger="saw_surface",
    )
    triggered = View(view="run", population="triggered")
    return {
        "unit_in_both_arms": attempt(
            lambda: outcome(SCENARIOS["sequential"](), both_seen, on_mixed_assignment="exclude")
        ),
        "uptake_assigned": attempt(
            lambda: outcome(uptake(), [*rows, *clicks], estimands=["compliance"])
        ),
        "uptake_triggered": attempt(
            lambda: outcome(uptake(), [*rows, *clicks], triggered, estimands=["compliance"])
        ),
    }


@acall(
    "directed.uncertified_older_manifests",
    "an uncertified capture without the stored days, and an uptake export without assignment counts",
)
def _() -> Any:
    triggered = View(view="run", population="triggered")

    def without_edges(scenario: str, scope: Any) -> Any:
        with published(scenario, snapshot=SourceSnapshotEvidence(CUTOFF)) as pub:
            with adopted(resealed(pub, _drop_edges)) as pair:
                return summary_rows(reading(pair, scope=scope))

    def exported() -> Any:
        with (
            published("encouragement", kinds=()) as pub,
            adopted(pub) as pair,
            TemporaryDirectory() as directory,
        ):
            path = Path(directory, "moments.parquet")
            workflows.export_moments(*pair, path)
            rows = pq.read_table(path).to_pylist()
            return {
                "stored": stored_kinds(pub),
                "assignment_counts": [row.get("assignment_counts", "<absent>") for row in rows],
                "compliance": [row.get("compliance", "<absent>") for row in rows],
            }

    return {
        "triggered": attempt(lambda: without_edges("trigger", triggered)),
        "triggered_asof": attempt(
            lambda: without_edges("trigger", View.asof(population="triggered"))
        ),
        "uptake_export": attempt(exported),
    }


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], CALLS, __doc__))
