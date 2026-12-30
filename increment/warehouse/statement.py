"""One statement in named steps, sent through the user's connection; nothing is ever created.

Every step is compiled by itself and reads the steps before it by name, so that a person can follow
the SQL. What differs between warehouses is in this file and in `incr.stored`, and nowhere else.
"""

import math
from collections.abc import Iterable
from datetime import timedelta
from functools import reduce
from operator import add

import ibis
import pyarrow as pa
import sqlglot as sg
from ibis.common.exceptions import IbisError

from increment.errors import refuse
from increment.stored import as_utc, fitting

PREFIX = "incr_"  # of every step's name, so that none hides a table the user's own SQL reads

# Warehouses with an own aggregate that adds floats without losing digits. SUM loses some with every
# row, always in the same direction where few values repeat: `Statement.total` with an anchor.
CAREFUL = {"duckdb": "fsum"}
# Warehouses that take an order inside a sum: in the order of its values, a sum is the same float
# for any order of the rows (§3.5).
ORDERED = ("duckdb", "postgres")


class Statement:
    """The steps so far, for one connection."""

    def __init__(self, con: object, offset: timedelta = timedelta(0)) -> None:
        self.con, self.offset = con, offset
        self.steps: dict[str, str] = {}
        self.schema: ibis.Schema | None = None  # of the last step

    def step(self, name: str, table: object) -> object:
        """Add a step, and give it back as a table the next ones read."""
        name = f"{PREFIX}{name}"
        try:
            text = self.con.compile(table, pretty=True)
            self.steps[name] = self._ordered(table) if "INCR_ORDERED(" in text.upper() else text
        except IbisError as fault:
            reason = f"{self.con.name} cannot express a step of the query"
            route = "data=<the rows in memory, one per unit>"
            value = type(fault).__name__
            refuse("unsupported", field="data", value=value, route=route, reason=reason)
        self.schema = table.schema()
        return ibis.table(self.schema, name=name)

    def _ordered(self, table: object) -> str:
        """A step's SQL with each `incr_ordered(x)` read as the warehouse's sum of x in the order of
        its values: the tree Ibis builds, rewritten, and printed with Ibis's own options.
        """
        adds = CAREFUL.get(self.con.name, "sum")

        def ordered(node: object) -> object:
            if isinstance(node, sg.exp.Anonymous) and node.name.upper() == "INCR_ORDERED":
                (values,) = node.expressions
                order = sg.exp.Order(this=values, expressions=[sg.exp.Ordered(this=values.copy())])
                return sg.exp.Anonymous(this=adds, expressions=[order])
            return node

        query = self.con.compiler.to_sqlglot(table).transform(ordered)
        return query.sql(
            dialect=self.con.dialect,
            pretty=True,
            copy=False,
            unsupported_level=sg.ErrorLevel.RAISE,
        )

    def unit_total(self, values: object, where: object = None) -> object:
        """A unit's sum, the same bits whatever order its rows are read in (§3.5)."""
        if self.con.name not in ORDERED:
            return self.total(values, where)
        return _careful("incr_ordered")(values, where=where)

    def quoted(self, name: str) -> str:
        """A step's name as the steps that read it spell it."""
        return sg.to_identifier(name, quoted=True).sql(self.con.dialect)

    def sql(self) -> str:
        """The whole statement: all steps, and the rows of the last."""
        steps = [f"{self.quoted(name)} AS (\n{text}\n)" for name, text in self.steps.items()]
        return f"WITH {',\n'.join(steps)}\nSELECT * FROM {self.quoted(list(self.steps)[-1])}"

    def table(self) -> object:
        """The rows of the last step as an Ibis table; nothing runs yet."""
        # Without its schema some warehouses would make a temporary view to find it out.
        return self.con.sql(self.sql(), schema=self.schema, dialect=self.con.dialect)

    def run(self) -> pa.Table:
        with fitting(self.con):
            return self.table().to_pyarrow()

    @property
    def careful(self) -> bool:
        """Whether the warehouse itself adds floats without losing digits."""
        return self.con.name in CAREFUL

    def key(self, values: object) -> object:
        """A column by which a window's rows are parted, for which BigQuery takes no floats."""
        if self.con.name == "bigquery" and values.type().is_floating():
            return (values + 0.0).cast("string")  # which leaves one zero and not two
        return values

    def total(self, values: object, where: object = None, anchor: object = None) -> object:
        """The sum of a column of floats; with an `anchor` of theirs, to its last digits."""
        if self.careful:
            return _careful(CAREFUL[self.con.name])(values, where=where)
        if anchor is None:
            return values.sum(where=where)
        # The leading digits of each value are whole numbers of one step, whose sum is exact; the
        # rest is so small that what SUM loses of it does not show.
        lead = (values + anchor) - anchor
        return lead.sum(where=where) + (values - lead).sum(where=where)

    def instant(self, column: object) -> object:
        """A time in UTC; one that names no zone is UTC already. A date is the start of that day on
        the clock that days are counted on, so that no offset moves it to another.
        """
        found = as_utc(column, self.con.name)
        if column.type().is_date() and self.offset:
            found -= ibis.interval(minutes=self.offset // timedelta(minutes=1))
        return found

    def look(self, table: object) -> dict[str, object]:
        """The one row of a table, read now; the statement does not change."""
        aside = Statement(self.con, self.offset)
        aside.steps = dict(self.steps)
        aside.step("looked", table)
        return aside.run().to_pylist()[0]


def anchor(count: object, *largest: object) -> object:
    """What to add to and take from products of factors no larger than these, so that the digits
    kept add up exactly over `count` rows; 0 where they are all 0 or near the ends of the floats.
    """
    sizes = [ibis.least(size.cast("float64"), 1e300) for size in (count, *largest)]  # not infinite
    logs = [size.nullif(0.0).ln() for size in sizes]
    power = (reduce(add, logs) / math.log(2.0)).ceil() + 1
    return ibis.ifelse(power.between(-900, 1000), ibis.literal(2.0).pow(power) * 1.5, 0.0)


def _careful(name: str) -> object:
    @ibis.udf.agg.builtin(name=name)
    def total(values: float) -> float: ...

    return total


def local_day(instant: object, offset: timedelta) -> object:
    """The calendar day of an instant in UTC, on a clock a fixed time ahead of it."""
    minutes = offset // timedelta(minutes=1)
    return (instant + ibis.interval(minutes=minutes)).date() if minutes else instant.date()


def check_column(
    field: str, name: object, table: object, holds: str | None = None, *, indexed: bool = False
) -> None:
    """Refuse a column the table lacks, or one that holds another `cells.Schema` word. An index names
    its columns, so for one of them (`indexed`) it is the table that can change.
    """
    if not isinstance(name, str) or name not in table.columns:
        allowed, route = tuple(table.columns), f"{field}=<one of the table's columns>"
        if indexed:
            route = f"data=<the table with a column {name!r}>"
        refuse("unknown_column", field=field, value=name, allowed=allowed, route=route)
    kind = table[name].type()
    if holds is not None and word(kind) != holds:
        code = "not_numeric" if holds == "number" else "invalid_option"
        route = f"{field}=<a column cast to a {holds} in the table's expression>"
        refuse(code, field=field, value=name, route=route, details={"type": str(kind)})


def check_spelling(field: str, names: Iterable[str]) -> None:
    """Refuse names that differ only in capitals, which to most warehouses are one column."""
    seen: dict[str, str] = {}
    for name in names:
        other = seen.setdefault(name.casefold(), name)
        if other != name:
            route = f"another name for {name!r} or {other!r}"
            reason = (
                f"it differs from {other!r} only in capitals, and a warehouse reads them as one"
            )
            refuse("conflicting_option", field=field, value=name, route=route, reason=reason)


def word(kind: object) -> str | None:
    """What a column of this type holds, as a word of `cells.Schema`."""
    if kind.is_boolean():
        return "boolean"
    if kind.is_numeric() or kind.is_null():
        return "number"
    if kind.is_string():
        return "category"
    return "time" if kind.is_timestamp() or kind.is_date() else None
