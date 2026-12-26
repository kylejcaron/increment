"""One statement in named steps, sent through the user's connection; nothing is ever created.

Every step is compiled by itself and reads the steps before it by name, so that a person can follow
the SQL. What differs between warehouses is in this file and in `incr.stored`, and nowhere else.
"""

from datetime import timedelta

import ibis
import pyarrow as pa
from ibis.common.exceptions import IbisError

from incr.errors import refuse
from incr.stored import as_utc

PREFIX = "incr_"  # of every step's name, so that none hides a table the user's own SQL reads

# Warehouses with an own aggregate that adds floats without losing digits; elsewhere SUM is used,
# whose last digits depend on the order of the rows.
CAREFUL = {"duckdb": "fsum"}


class Statement:
    """The steps so far, for one connection."""

    def __init__(self, con: object) -> None:
        self.con = con
        self.steps: dict[str, str] = {}

    def step(self, name: str, table: object) -> object:
        """Add a step, and give it back as a table the next ones read."""
        name = f"{PREFIX}{name}"
        try:
            self.steps[name] = self.con.compile(table, pretty=True)
        except IbisError as fault:
            reason = f"{self.con.name} cannot express a step of the query"
            route = "data=<the rows in memory, one per unit>"
            value = type(fault).__name__
            refuse("unsupported", field="data", value=value, route=route, reason=reason)
        return ibis.table(table.schema(), name=name)

    def sql(self) -> str:
        """The whole statement: all steps, and the rows of the last."""
        steps = ",\n".join(f"{name} AS (\n{text}\n)" for name, text in self.steps.items())
        return f"WITH {steps}\nSELECT * FROM {list(self.steps)[-1]}"

    def table(self) -> object:
        """The rows of the last step as an Ibis table; nothing runs yet."""
        return self.con.sql(self.sql(), dialect=self.con.dialect)

    def run(self) -> pa.Table:
        return self.table().to_pyarrow()

    def total(self, values: object, where: object = None) -> object:
        """The sum of a column of floats."""
        name = CAREFUL.get(self.con.name)
        return _careful(name)(values, where=where) if name else values.sum(where=where)

    def instant(self, column: object) -> object:
        """A time as UTC without a time zone; one that names no zone is UTC already."""
        return as_utc(column, self.con.name)

    def look(self, table: object) -> dict[str, object]:
        """The one row of a table, read now; the statement does not change."""
        aside = Statement(self.con)
        aside.steps = dict(self.steps)
        aside.step("looked", table)
        return aside.run().to_pylist()[0]


def _careful(name: str) -> object:
    @ibis.udf.agg.builtin(name=name)
    def total(values: float) -> float: ...

    return total


def local_day(instant: object, offset: timedelta) -> object:
    """The calendar day of an instant in UTC, on a clock a fixed time ahead of it."""
    minutes = offset // timedelta(minutes=1)
    return (instant + ibis.interval(minutes=minutes)).date() if minutes else instant.date()


def check_column(field: str, name: object, table: object, holds: str | None = None) -> None:
    """Refuse a column the table lacks, or one that holds another `cells.Schema` word."""
    if not isinstance(name, str) or name not in table.columns:
        allowed, route = tuple(table.columns), f"{field}=<one of the table's columns>"
        refuse("unknown_column", field=field, value=name, allowed=allowed, route=route)
    kind = table[name].type()
    if holds is not None and word(kind) != holds:
        code = "not_numeric" if holds == "number" else "invalid_option"
        route = f"{field}=<a column cast to a {holds} in the table's expression>"
        refuse(code, field=field, value=name, route=route, details={"type": str(kind)})


def word(kind: object) -> str | None:
    """What a column of this type holds, as a word of `cells.Schema`."""
    if kind.is_boolean():
        return "boolean"
    if kind.is_numeric() or kind.is_null():
        return "number"
    if kind.is_string():
        return "category"
    return "time" if kind.is_timestamp() or kind.is_date() else None
