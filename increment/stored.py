"""Tables of a warehouse, as every part that reads one treats them: which are taken, by what name and
connection, rows of several as one table, and times as UTC.

Ibis is imported where it is used: a switchback in memory loads this file and needs no Ibis.
"""

import contextlib
from collections.abc import Iterable, Iterator, Mapping
from datetime import datetime

from narwhals.dependencies import is_ibis_table

from increment.errors import refuse

# How each warehouse says "this instant as UTC without a time zone": a function of the zone and
# the instant. Any other gets an interval from the epoch, which keeps whole microseconds. In
# BigQuery only a time with a zone can be moved by an interval, so there each is one in UTC.
IN_UTC = {
    "duckdb": "timezone",
    "postgres": "timezone",
    "snowflake": "convert_timezone",
    "bigquery": None,
}
EPOCH = datetime(1970, 1, 1)
# Columns of a table of units that an `Exposures` made: the day of exposure and, for an encouragement,
# the day of taking it up, null for a unit that did not in time.
EXPOSED_DAY, TAKEN_DAY = "exposed_day", "taken_day"


def check_table(field: str, table: object) -> None:
    """Refuse anything but a table that is stored in a warehouse."""
    if not is_ibis_table(table):
        route = f"{field}=con.table('<name>'), a table of an Ibis connection"
        reason = "it is read where it is stored"
        refuse("invalid_option", field=field, value=table, route=route, reason=reason)
    from ibis.expr.operations import InMemoryTable

    if table.op().find(InMemoryTable):
        route = f"{field}=con.table('<name>') after con.create_table, or the rows as a dataframe"
        reason = "a table held in memory is not in the warehouse"
        refuse("unsupported", field=field, value="ibis.memtable", route=route, reason=reason)


def connection(tables: Iterable[object]) -> object:
    """The one connection that holds all the tables."""
    from ibis.common.exceptions import IbisError

    found = {}
    for table in tables:
        with contextlib.suppress(IbisError):
            con = table.get_backend()
            found[id(con)] = con
    if len(found) != 1:
        reason = "one statement reads all the tables, so one connection must hold them"
        route = "every table from the same connection, such as con.table('<name>')"
        refuse("unsupported", field="data", value=len(found), route=route, reason=reason)
    return next(iter(found.values()))


@contextlib.contextmanager
def fitting(con: object) -> Iterator[None]:
    """Refuse, in place of the driver's error, a DuckDB too new for the Ibis installed: Ibis 12 calls
    what DuckDB 2 no longer has, and leaves the connection in use. Any other error stays as it is.
    """
    try:
        yield
    except Exception as fault:  # the second class is DuckDB's, which nobody needs here
        spent = type(fault).__name__ == "ResourceInUseException"
        if getattr(con, "name", None) != "duckdb" or not (
            spent or "fetch_arrow_table" in str(fault)
        ):
            raise
        import ibis

        reason = f"Ibis {ibis.__version__} does not work with it: {said_by(fault)}"
        route = 'pip install "duckdb<2", then a new session'
        value = f"DuckDB {con.version}"
        refuse("unsupported", field="con", value=value, route=route, reason=reason)


def said_by(fault: Exception) -> str:
    """What a warehouse's driver said, without the query it repeats."""
    lines = []
    for line in map(str.strip, str(fault).splitlines()):
        if line.startswith("LINE "):
            break
        lines.append(line)
    return " ".join(filter(None, lines))[:400] or type(fault).__name__


def name_of(table: object) -> str:
    """The name of a table; a query has none."""
    try:
        return table.get_name()
    except Exception:  # Ibis has no one class for "this expression has no name"
        return "<a query>"


def spelled(name: str, columns: Iterable[str]) -> str | None:
    """How a table spells a column: as written, or else the one name that differs in capitals alone."""
    if name in columns:
        return name
    alike = [one for one in columns if one.casefold() == name.casefold()]
    return alike[0] if len(alike) == 1 else None


def table_named(con: object, name: str) -> object:
    """A table by the name that SQL has for it, which may have a schema before it."""
    from ibis.common.exceptions import TableNotFound

    *where, table = name.split(".")
    try:
        return con.table(table, database=tuple(where) or None)
    except TableNotFound:
        if con.name != "snowflake" or name == name.upper():
            raise
    return table_named(con, name.upper())  # what is written without quotes is in capitals there


def union(parts: Iterable[object], kinds: Mapping[str, object] | None = None) -> object:
    """The rows of tables with different columns together, a column a table lacks as null; `kinds`
    are the columns and their types, by default every one of the parts'.
    """
    import ibis

    parts = list(parts)
    if kinds is None:
        kinds = {name: kind for part in parts for name, kind in part.schema().items()}
    shaped = [
        part.select(
            **{
                name: part[name].cast(kind) if name in part.columns else ibis.null(kind)
                for name, kind in kinds.items()
            }
        )
        for part in parts
    ]
    return ibis.union(*shaped, distinct=False) if len(shaped) > 1 else shaped[0]


def as_utc(column: object, backend: str) -> object:
    """A column of times as UTC, without a time zone where the warehouse can count with that; one
    that names no zone is UTC already.
    """
    import ibis

    kind = column.type()
    if backend in IN_UTC and IN_UTC[backend] is None:
        return column if kind.is_timestamp() and kind.timezone else column.cast("timestamp('UTC')")
    if kind.is_date():
        return column.cast("timestamp")
    if kind.timezone is None:
        return column
    aware, plain = ibis.dtype("timestamp('UTC')"), ibis.dtype("timestamp")
    kept = backend == "snowflake"  # there the time in UTC still carries its zone
    if backend not in IN_UTC:
        since = column.delta(ibis.literal(EPOCH, type=aware), unit="microsecond")
        return ibis.literal(EPOCH) + since.as_interval("us")

    @ibis.udf.scalar.builtin(
        name=IN_UTC[backend], signature=((str, aware), aware if kept else plain)
    )
    def in_utc(zone, instant): ...

    @ibis.udf.scalar.builtin(name="to_timestamp_ntz", signature=((aware,), plain))
    def without_zone(instant): ...

    return without_zone(in_utc("UTC", column)) if kept else in_utc("UTC", column)


def like(moment: datetime, column: object) -> object:
    """A time in UTC as a literal of a column's own type, which without a zone is UTC too."""
    import ibis

    if column.type().timezone is None:
        moment = moment.replace(tzinfo=None)
    return ibis.literal(moment, type=column.type())
