"""Assignment identity fixtures, the legacy row oracle, and a test-local digest framing.

The legacy oracle reproduces the per-version wire rows that the native assignment
collector publishes, using only the public ledger reduction. The digest framing here
is written independently of the artifact digest module so that a candidate projection
is never compared against itself.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import pyarrow as pa

from increment.query._assignment_identity import (
    project_assignment_identity,
    uncovered_reasons,
)
from increment.query.ledger import Ledger

ROLES = {
    "experiment": "experiment",
    "unit": "unit",
    "version": "version",
    "period": "period",
    "arm": "arm",
}

WireRow = tuple[str, str, str, str, str]
_DIGEST_DOMAIN = b"assignment-identity-oracle/v1\x00"
_BUCKET_HEX = 3


@dataclass(frozen=True, slots=True)
class IdentityCase:
    """One assignment table: explicit Arrow types and the raw rows."""

    name: str
    unit_type: pa.DataType
    period_type: pa.DataType
    rows: Sequence[tuple[Any, ...]]


PROVED_CASES: tuple[IdentityCase, ...] = (
    IdentityCase(
        "string_units_string_periods",
        pa.string(),
        pa.string(),
        [("exp", "u1", 1, "2026-01-01", "A"), ("exp", "u2", 1, "2026-01-02", "B")],
    ),
    IdentityCase(
        "string_escapes",
        pa.string(),
        pa.string(),
        [
            ("exp", "u1", 1, 'a"b\\c\n\t\x01\u2028é', "A"),
            ("exp", "u2", 1, "x\x08\x0c\r", "B"),
            ("exp", "u3", 1, "null", "A"),
        ],
    ),
    IdentityCase(
        "null_period_and_integer_units",
        pa.int64(),
        pa.string(),
        [("exp", 7, 1, "p", "A"), ("exp", 8, 1, None, "B")],
    ),
    IdentityCase(
        "integer_periods_with_null",
        pa.string(),
        pa.int64(),
        [("exp", "u1", 1, 7, "A"), ("exp", "u2", 1, None, "B"), ("exp", "u3", 2, 2**53, "A")],
    ),
    IdentityCase(
        "boolean_units",
        pa.bool_(),
        pa.string(),
        [("exp", True, 1, "p", "A"), ("exp", False, 1, "p", "B")],
    ),
)


def create_identity_table(con: Any, name: str, case: IdentityCase) -> Any:
    """Create the raw assignment table with the case's explicit column types."""
    columns = list(zip(*case.rows, strict=True)) if case.rows else [[], [], [], [], []]
    table = pa.table(
        {
            "experiment": pa.array(columns[0], type=pa.string()),
            "unit": pa.array(columns[1], type=case.unit_type),
            "version": pa.array(columns[2], type=pa.int64()),
            "period": pa.array(columns[3], type=case.period_type),
            "arm": pa.array(columns[4], type=pa.string()),
        }
    )
    con.create_table(name, obj=table, overwrite=True)
    return con.table(name)


def drop_identity_table(con: Any, name: str) -> None:
    con.drop_table(name, force=True)


def legacy_wire_rows(relation: Any, *, experiment: str) -> tuple[WireRow, ...]:
    """Publish unclustered rows as the native collector does: distinct versions, then per-version reduction.

    Clustered experiments reduce with key="cluster" and are not reproduced here.
    """
    ledger = Ledger(relation, ROLES)
    out: list[WireRow] = []
    for version in ledger.versions(experiment):
        reduced = ledger.rows(
            experiment=experiment,
            population="assigned",
            version=version,
            all_periods=True,
            key=None,
        )
        out.extend(
            (
                row.experiment,
                row.unit,
                str(row.version),
                json.dumps(row.period, ensure_ascii=False),
                row.arm,
            )
            for row in reduced.rows
        )
    return tuple(out)


def projected_rows(con: Any, relation: Any, *, experiment: str) -> tuple[WireRow, ...]:
    """Execute the private SQL projection and return wire rows as text."""
    frame = project_assignment_identity(relation, experiment=experiment, roles=ROLES).execute()
    return tuple(tuple(str(value) for value in row) for row in frame.itertuples(index=False))


def utf8_multiset(rows: Iterable[Sequence[str]]) -> Counter[tuple[bytes, ...]]:
    """Compare rows as multisets of UTF-8 bytes, so order and duplicates both count."""
    return Counter(tuple(field.encode("utf-8") for field in row) for row in rows)


def _token(tag: str, payload: str | None) -> str:
    if payload is None:
        return "00" + "0" * 16
    return tag + f"{len(payload):016d}" + payload


def framing_digest(rows: Iterable[Sequence[str]]) -> str:
    """Count, bucket and row-hash framing over the five wire fields (string tag 01)."""
    hashes = []
    for row in rows:
        token = "".join(_token("01", field) for field in row)
        hashes.append(hashlib.sha256(token.encode("utf-8")).hexdigest())
    buckets: dict[str, list[str]] = {}
    for digest in hashes:
        buckets.setdefault(digest[:_BUCKET_HEX], []).append(digest)
    pairs = bytearray()
    for bucket in sorted(buckets):
        bucket_digest = hashlib.sha256("".join(sorted(buckets[bucket])).encode("ascii")).hexdigest()
        pairs.extend(f"{bucket}:{bucket_digest}".encode("ascii"))
    count = f"{len(hashes):016d}".encode("ascii")
    return hashlib.sha256(_DIGEST_DOMAIN + count + bytes(pairs)).hexdigest()


def run_assignment_identity_probe(con: Any) -> None:
    """Compare the private projection with the legacy oracle on every proved case.

    Each case is created, compared as UTF-8 multisets and framing digests, and dropped.
    Every case must be fully covered by the projection's classifier; uncovered dtypes
    are a failure here, never a skip.
    """
    for case in PROVED_CASES:
        name = f"w18_probe_{case.name}_{uuid4().hex[:10]}"
        table = create_identity_table(con, name, case)
        try:
            reasons = uncovered_reasons(table.schema(), ROLES)
            assert not reasons, reasons
            oracle = legacy_wire_rows(table, experiment="exp")
            projected = projected_rows(con, table, experiment="exp")
            assert utf8_multiset(projected) == utf8_multiset(oracle), case.name
            assert framing_digest(projected) == framing_digest(oracle), case.name
        finally:
            drop_identity_table(con, name)
