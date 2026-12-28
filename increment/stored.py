"""Tables of a warehouse, as every part that reads one treats them: which are taken, by what name and
connection, rows of several as one table, and times as UTC.

Ibis is imported where it is used: a switchback in memory loads this file and needs no Ibis.
"""

import contextlib
from collections.abc import Iterable, Mapping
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


def name_of(table: object) -> str:
    """The name of a table; a query has none."""
    try:
        return table.get_name()
    except Exception:  # Ibis has no one class for "this expression has no name"
        return "<a query>"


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
    if backend not in IN_UTC:
        since = column.delta(ibis.literal(EPOCH, type=aware), unit="microsecond")
        return ibis.literal(EPOCH) + since.as_interval("us")

    @ibis.udf.scalar.builtin(name=IN_UTC[backend], signature=((str, aware), plain))
    def in_utc(zone, instant): ...

    return in_utc("UTC", column)


def like(moment: datetime, column: object) -> object:
    """A time in UTC as a literal of a column's own type, which without a zone is UTC too."""
    import ibis

    if column.type().timezone is None:
        moment = moment.replace(tzinfo=None)
    return ibis.literal(moment, type=column.type())
