"""UTC timestamp expressions and backend lowering."""

from __future__ import annotations

import datetime as dt
from typing import Any, Never, cast

import ibis
import ibis.expr.datatypes as ibis_dt
import ibis.expr.operations as ops
import ibis.expr.rules as rlz
import ibis.expr.types as ir
import sqlglot.expressions as sge
from ibis.common.annotations import attribute


def _utc_timestamp_literal(ts: ir.TimestampColumn, value: dt.datetime) -> ir.Scalar:
    """Bind an instant as UTC; naive calendar timestamps are UTC, never host-local."""
    normalized = (
        value.replace(tzinfo=dt.UTC)
        if value.tzinfo is None or value.utcoffset() is None
        else value.astimezone(dt.UTC)
    )
    if getattr(ts.type(), "timezone", None) is None:
        normalized = normalized.replace(tzinfo=None)
    return ibis.literal(normalized, type=ts.type())


class _NaiveUtc(ops.Value):
    """The naive UTC wall clock of a time-zone-aware instant, at the instant's precision."""

    arg: ops.Value[ibis_dt.Timestamp]

    shape = rlz.shape_like("arg")

    @attribute
    def dtype(self) -> ibis_dt.Timestamp:
        return ibis_dt.Timestamp(scale=self.arg.dtype.scale)


_NAIVE_UTC_UNTRANSLATED = (
    "converting event times that carry a time zone to UTC "
    "(convert them to UTC timestamps without a time zone in the source SQL)"
)


def _register_naive_utc() -> None:
    """Compile :class:`_NaiveUtc` to each backend's own time-zone conversion.

    Each reads the stored instant; a cast or an epoch difference would instead
    pass through the session time zone or drop sub-microsecond digits. Every
    other SQL compiler, including one loaded later, refuses in the analyst's terms.
    """
    from ibis.backends.sql.compilers.base import SQLGlotCompiler
    from ibis.backends.sql.compilers.bigquery import BigQueryCompiler
    from ibis.backends.sql.compilers.duckdb import DuckDBCompiler
    from ibis.backends.sql.compilers.postgres import PostgresCompiler
    from ibis.backends.sql.compilers.snowflake import SnowflakeCompiler
    from ibis.common.exceptions import OperationNotDefinedError

    def duckdb(compiler: Any, _op: _NaiveUtc, *, arg: Any) -> Any:
        return compiler.f.timezone("UTC", arg)

    def postgres(_compiler: Any, _op: _NaiveUtc, *, arg: Any) -> Any:
        return sge.paren(sge.AtTimeZone(this=arg, zone=sge.convert("UTC")), copy=False)

    def snowflake(compiler: Any, op: _NaiveUtc, *, arg: Any) -> Any:
        # Named NTZ type: plain TIMESTAMP follows the account's type mapping.
        scale = cast("ibis_dt.Timestamp", op.dtype).scale
        naive = "TIMESTAMP_NTZ" if scale is None else f"TIMESTAMP_NTZ({scale})"
        to = sge.DataType.build(naive, dialect="snowflake")
        return sge.Cast(this=compiler.f.convert_timezone("UTC", arg), to=to)

    def bigquery(compiler: Any, _op: _NaiveUtc, *, arg: Any) -> Any:
        return compiler.f.datetime(arg, "UTC")

    def untranslated(_compiler: Any, _op: _NaiveUtc, **_: Any) -> Never:
        raise OperationNotDefinedError(_NAIVE_UTC_UNTRANSLATED)

    native = {
        DuckDBCompiler: duckdb,
        PostgresCompiler: postgres,
        SnowflakeCompiler: snowflake,
        BigQueryCompiler: bigquery,
    }
    # Ibis finds a rule as the compiler attribute `visit_<op class name>`, with no public
    # registry. `SQLGlotCompiler.__init_subclass__` gives a new subclass Ibis's undefined-rule
    # method for each operation known when Ibis first loaded its compilers, unless one is
    # inherited: existing subclasses may hold it, so the walk replaces it; later ones inherit.
    SQLGlotCompiler.visit__NaiveUtc = untranslated  # ty: ignore[unresolved-attribute]
    pending = list(SQLGlotCompiler.__subclasses__())
    while pending:
        compiler = pending.pop()
        pending.extend(compiler.__subclasses__())
        if not issubclass(compiler, tuple(native)):
            compiler.visit__NaiveUtc = untranslated  # ty: ignore[unresolved-attribute]
    for compiler, visit in native.items():
        compiler.visit__NaiveUtc = visit  # ty: ignore[invalid-assignment]


_register_naive_utc()


def _naive_utc(ts: ir.TimestampValue) -> ir.TimestampValue:
    """A time-zone-aware *ts* as the naive UTC timestamp of the same instant; a ``ts`` of
    any other type is returned as it is."""
    if getattr(ts.type(), "timezone", None) is None:
        return ts
    return _NaiveUtc(cast("ops.Value[ibis_dt.Timestamp]", ts.op())).to_expr()


def _naive_utc_ts(table: ir.Table) -> ir.Table:
    """*table* with a time-zone-aware ``ts`` rewritten as naive UTC (see :func:`_naive_utc`)."""
    if getattr(table.ts.type(), "timezone", None) is None:
        return table
    return table.mutate(ts=_naive_utc(table.ts))
