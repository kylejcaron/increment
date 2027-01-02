"""What is measured on each unit: a value made of its rows in an events table.

A measure reads a unit's rows after its exposure, `days` calendar days with the exposure day as the
first, or with `pre_days` the rows before it, back to the start of that many days earlier. A row at
the very instant of exposure is in neither. Where events or exposures have a date and no time, the
day of exposure counts whole, as after it. Rows are matched by the unit's column, which has the same
name in the events table as in the exposures.
"""

from dataclasses import KW_ONLY, dataclass, replace

from increment.errors import check_choice, check_count, refuse
from increment.stored import check_table, name_of
from increment.warehouse.statement import check_column

__all__ = [
    "Events",
    "Measure",
    "average",
    "count",
    "daily_average",
    "distinct",
    "latest",
    "max",
    "min",
    "occurred",
    "total",
]


def __dir__() -> list[str]:
    """What a notebook completes: no import of this file."""
    return sorted(__all__)


MISSING = ("refuse", "zero", "skip")
NO_ROWS = ("zero", "missing")
UNDEFINED = ("average", "latest")  # without a row these have no value, whatever is wished


@dataclass(frozen=True, slots=True, eq=False)
class Events:
    """An events table and the column of when each row happened."""

    table: object
    _: KW_ONLY
    time: str

    def __post_init__(self) -> None:
        check_table("table", self.table)
        check_column("time", self.time, self.table, "time")

    def __repr__(self) -> str:
        return f"Events({name_of(self.table)}, time={self.time!r})"


@dataclass(frozen=True, slots=True, eq=False)
class Measure:
    """A value per unit, as the functions below make it."""

    kind: str  # the function's name
    events: Events
    column: str | None = None
    first: int = 0  # the days after exposure whose rows count: from this one,
    after: int | None = None  # up to and without this one; None: no end
    pre_days: int | None = None  # rows before exposure count instead
    where: object = None  # a condition on rows; how far the table is loaded is judged on all rows
    missing: str = "refuse"  # what a null in `column` means: one of MISSING
    no_rows: str = "zero"  # what a unit without a row gets: one of NO_ROWS
    promises: tuple = ()  # what a file of shared metrics says of the tables, to check on their rows
    follows: str | None = None  # the measure this one is a step after, by name: see `after=`

    @property
    def last(self) -> int:
        """The last day after exposure that the value depends on."""
        return self.first if self.after is None else self.after - 1

    def __repr__(self) -> str:
        """The call that makes it, with the table's name in place of its columns."""
        table, given = name_of(self.events.table), {}
        if self.kind == "latest":
            given["ever"] = True if self.pre_days is None else None
        elif self.first:
            given["band"] = self.first if self.after is None else (self.first, self.after)
        else:
            given |= {"days": self.after, "pre_days": self.pre_days}
        if self.follows is not None:
            given["after"] = self.follows
        given["missing"] = None if self.missing == "refuse" else self.missing
        given["no_rows"] = "missing" if self.no_rows != "zero" else None
        if self.kind in UNDEFINED:
            del given["no_rows"]
        said = [f"{name}={value!r}" for name, value in given.items() if value is not None]
        said += [] if self.where is None else ["where=..."]
        what = table if self.column is None else f"{table}.{self.column}"
        return f"{self.kind}({', '.join([what, *said])})"


def total(
    events: Events,
    column: str,
    *,
    days: int | None = None,
    pre_days: int | None = None,
    where: object = None,
    missing: str = "refuse",
    no_rows: str = "zero",
) -> Measure:
    """The sum of a column."""
    return _measure("total", events, column, days, pre_days, where, missing, no_rows)


def count(
    events: Events,
    column: str | None = None,
    *,
    days: int | None = None,
    pre_days: int | None = None,
    where: object = None,
    missing: str = "refuse",
    no_rows: str = "zero",
) -> Measure:
    """The number of rows; with a column, `missing` says whether a row with a null there counts."""
    return _measure("count", events, column, days, pre_days, where, missing, no_rows)


def occurred(
    events: Events,
    column: str | None = None,
    *,
    days: int | None = None,
    band: int | tuple[int, int] | None = None,
    pre_days: int | None = None,
    where: object = None,
    missing: str = "refuse",
    after: str | None = None,
) -> Measure:
    """1 for a unit with a row, else 0.

    `band=(7, 14)` asks for a row on days 7 to 13 after exposure, for retention; `band=7` for one on
    day 7 or any later day. `after='<name>'` makes it a step of `incr.funnel`: it counts from the
    first row of the measure named `<name>` in `measures=`, and only after that.
    """
    if after is not None and (band is not None or pre_days is not None):
        route = "without band= and pre_days=, or without after="
        refuse("conflicting_option", field="after", value=after, route=route)
    if band is None:
        made = _measure("occurred", events, column, days, pre_days, where, missing, "zero")
        return made if after is None else _follows(made, after)
    if days is not None or pre_days is not None:
        route = "without days= and pre_days= or without band="
        refuse("conflicting_option", field="band", value=band, route=route)
    first, end = band if isinstance(band, tuple | list) and len(band) == 2 else (band, None)
    first = check_count("band", first, least=0)
    end = None if end is None else check_count("band", end, least=0)
    if end is not None and end <= first:
        route, reason = f"band=({first}, {first + 1})", "the second day is the first left out"
        refuse("invalid_option", field="band", value=end, route=route, reason=reason)
    made = _measure("occurred", events, column, None, None, where, missing, "zero")
    return Measure("occurred", events, column, first, end, None, made.where, made.missing)


def _follows(made: Measure, name: object) -> Measure:
    """The measure, as a step after the measure named `name`."""
    if not isinstance(name, str):
        route = "after='<the name of a measure in measures=>'"
        refuse("invalid_option", field="after", value=name, route=route)
    return replace(made, follows=name)


def distinct(
    events: Events,
    column: str,
    *,
    days: int | None = None,
    pre_days: int | None = None,
    where: object = None,
    missing: str = "refuse",
    no_rows: str = "zero",
) -> Measure:
    """The number of different values of a column."""
    return _measure("distinct", events, column, days, pre_days, where, missing, no_rows)


def average(
    events: Events,
    column: str,
    *,
    days: int | None = None,
    pre_days: int | None = None,
    where: object = None,
    missing: str = "refuse",
) -> Measure:
    """The average over rows; a unit without a row has none and is left out of the metric."""
    return _measure("average", events, column, days, pre_days, where, missing, "missing")


def daily_average(
    events: Events,
    column: str,
    *,
    days: int | None = None,
    pre_days: int | None = None,
    where: object = None,
    missing: str = "refuse",
    no_rows: str = "zero",
) -> Measure:
    """The sum over the number of calendar days read, with or without rows."""
    return _measure("daily_average", events, column, days, pre_days, where, missing, no_rows)


def min(
    events: Events,
    column: str,
    *,
    days: int | None = None,
    pre_days: int | None = None,
    where: object = None,
    missing: str = "refuse",
    no_rows: str = "zero",
) -> Measure:
    """The smallest value, and 0 for a unit without a row."""
    return _measure("min", events, column, days, pre_days, where, missing, no_rows)


def max(
    events: Events,
    column: str,
    *,
    days: int | None = None,
    pre_days: int | None = None,
    where: object = None,
    missing: str = "refuse",
    no_rows: str = "zero",
) -> Measure:
    """The largest value, and 0 for a unit without a row."""
    return _measure("max", events, column, days, pre_days, where, missing, no_rows)


def latest(events: Events, column: str, *, ever: bool = False) -> Measure:
    """A trait of the unit, for `covariate=` or `by=`: its latest value before exposure.

    `ever=True` takes the latest value of the whole table, for a trait that never changes. The
    latest row counts also when its value is null; of several at one instant, the largest value.
    """
    if not isinstance(ever, bool):
        refuse("invalid_option", field="ever", value=ever, route="ever=True or ever=False")
    _check_events(events)
    check_column("column", column, events.table)
    return Measure("latest", events, column, pre_days=None if ever else 0, no_rows="missing")


def _measure(
    kind: str,
    events: Events,
    column: str | None,
    days: int | None,
    pre_days: int | None,
    where: object,
    missing: str,
    no_rows: str,
) -> Measure:
    """The checked measure of one of the functions above."""
    _check_events(events)
    if column is not None:
        check_column("column", column, events.table)
        if kind not in ("count", "occurred", "distinct") and not _adds_up(
            events.table[column].type()
        ):
            check_column("column", column, events.table, "number")
        if kind == "distinct" and missing == "zero" and not counts_from_zero(events, column):
            route = "missing='skip' or missing='refuse'"
            reason = f"0 is no value of {column!r}, whose empty cells it would stand for"
            refuse("invalid_option", field="missing", value=missing, route=route, reason=reason)
    if days is not None and pre_days is not None:
        route = "without pre_days= or without days="
        reason = "a measure reads one window, after exposure or before it"
        refuse("conflicting_option", field="pre_days", value=pre_days, route=route, reason=reason)
    days = None if days is None else check_count("days", days)
    pre_days = None if pre_days is None else check_count("pre_days", pre_days)
    if where is not None:
        _check_condition(events.table, where)
    check_choice("missing", missing, MISSING)
    if kind not in UNDEFINED:
        check_choice("no_rows", no_rows, NO_ROWS)
    return Measure(kind, events, column, 0, days, pre_days, where, missing, no_rows)


def counts_from_zero(events: Events, column: str) -> bool:
    """Whether a column holds numbers or truth values."""
    return _adds_up(events.table[column].type())


def _adds_up(kind: object) -> bool:
    return kind.is_numeric() or kind.is_boolean() or kind.is_null()


def _check_events(events: object) -> None:
    if not isinstance(events, Events):
        route = "events=incr.measure.Events(<a table>, time='<column>')"
        refuse("invalid_option", field="events", value=events, route=route)


def _check_condition(table: object, where: object) -> None:
    """Refuse a condition that is none, or is about another table."""
    try:
        flag = table.bind(where)[0].type()
    except Exception as fault:  # Ibis raises classes of several modules, depending on the mistake
        flag = type(fault)
    if not (hasattr(flag, "is_boolean") and flag.is_boolean()):
        route = "where=<a condition on the events table, such as ibis._.status == 'paid'>"
        refuse("invalid_option", field="where", value=str(flag), route=route)
