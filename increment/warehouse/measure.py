"""What is measured on each unit: a value made of its rows in an events table.

A measure reads a unit's rows after its exposure, `days` calendar days with the exposure day as the
first, or with `band=(a, b)` the days from `a` up to `b`, the exposure day being 0, or with
`pre_days` the rows before it, back to the start of that many days earlier. A row at the very
instant of exposure is in neither. Where events or exposures have a date and no time, the
day of exposure counts whole, as after it. Rows are matched by the unit's column, which has the same
name in the events table as in the exposures.
"""

from collections.abc import Mapping
from dataclasses import KW_ONLY, dataclass, replace
from inspect import signature
from typing import Never

from increment.days import waited
from increment.errors import check_choice, check_count, refuse
from increment.metrics import check_band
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
    after: int | None = None  # the window's end, up to and without this one; None: no end
    pre_days: int | None = None  # rows before exposure count instead
    where: object = None  # a condition on rows; how far the table is loaded is judged on all rows
    missing: str = "refuse"  # what a null in `column` means: one of MISSING
    no_rows: str = "zero"  # what a unit without a row gets: one of NO_ROWS
    promises: tuple = ()  # what a file of shared metrics says of the tables, to check on their rows
    follows: "Measure | None" = None  # a step: its rows count from where this one was reached

    @property
    def last(self) -> int:
        """The last day after exposure that the value depends on."""
        return waited(self.first, self.after)

    def __repr__(self) -> str:
        """The call that makes it, with the table's name in place of its columns."""
        table, given = name_of(self.events.table), {}
        if self.kind == "latest":
            given["ever"] = True if self.pre_days is None else None
        elif self.first:
            given["band"] = self.first if self.after is None else (self.first, self.after)
        else:
            given |= {"days": self.after, "pre_days": self.pre_days}
        given["missing"] = None if self.missing == "refuse" else self.missing
        given["no_rows"] = "missing" if self.no_rows != "zero" else None
        if self.kind in UNDEFINED:
            del given["no_rows"]
        said = [f"{name}={value!r}" for name, value in given.items() if value is not None]
        said += [] if self.where is None else ["where=..."]
        said += [] if self.follows is None else [f"after={self.follows!r}"]
        what = table if self.column is None else f"{table}.{self.column}"
        return f"{self.kind}({', '.join([what, *said])})"


def total(
    events: Events,
    column: str,
    *,
    days: int | None = None,
    band: int | tuple[int, int] | None = None,
    pre_days: int | None = None,
    where: object = None,
    missing: str = "refuse",
    no_rows: str = "zero",
    **others: Never,
) -> Measure:
    """The sum of a column."""
    return _measure(
        "total", events, column, (days, band, pre_days), where, missing, no_rows, others
    )


def count(
    events: Events,
    column: str | None = None,
    *,
    days: int | None = None,
    band: int | tuple[int, int] | None = None,
    pre_days: int | None = None,
    where: object = None,
    missing: str = "refuse",
    no_rows: str = "zero",
    **others: Never,
) -> Measure:
    """The number of rows; with a column, `missing` says whether a row with a null there counts."""
    return _measure(
        "count", events, column, (days, band, pre_days), where, missing, no_rows, others
    )


def occurred(
    events: Events,
    column: str | None = None,
    *,
    days: int | None = None,
    band: int | tuple[int, int] | None = None,
    pre_days: int | None = None,
    where: object = None,
    missing: str = "refuse",
    after: Measure | None = None,
    **others: Never,
) -> Measure:
    """1 for a unit with a row, else 0.

    `band=(7, 14)` asks for a row on days 7 to 13 after exposure; `band=7` for one on day 7 or any
    later day. `after=` is a step before it: the rows count from the moment the unit reached that
    step, which must itself be an `occurred` after exposure. One event can be two steps (say "cart
    or buy", then "buy"): each step filters its own rows.
    """
    made = _measure(
        "occurred", events, column, (days, band, pre_days), where, missing, "zero", others
    )
    if after is None:
        return made
    if pre_days is not None:
        route = "without pre_days= or without after="
        reason = "a step happens after exposure"
        refuse("conflicting_option", field="pre_days", value=pre_days, route=route, reason=reason)
    if not isinstance(after, Measure) or after.kind != "occurred" or after.pre_days is not None:
        route = "after=incr.measure.occurred(<events>, days=<days>, where=...) without pre_days="
        reason = "a step follows a step taken after exposure"
        refuse("invalid_option", field="after", value=after, route=route, reason=reason)
    return replace(made, follows=after)


def plain_occurred(one: Measure) -> bool:
    """An `occurred` that reads every row after exposure: no window, no step before it."""
    return (
        one.kind == "occurred"
        and one.first == 0
        and one.after is None
        and one.pre_days is None
        and one.follows is None
    )


def earlier(one: Measure) -> tuple[Measure, ...]:
    """The steps `one` follows, nearest first."""
    steps: list[Measure] = []
    while one.follows is not None:
        one = one.follows
        steps.append(one)
    return tuple(steps)


def same(one: Measure, other: Measure) -> bool:
    """Whether two measures read the same rows the same way, however they were written."""
    return _key(one) == _key(other)


def same_event(one: Measure, other: Measure) -> bool:
    """Whether two measures read the same rows, whatever window and steps each one counts."""
    return _event(one) == _event(other)


def _event(one: Measure) -> tuple:
    return (
        one.kind,
        one.events.table.op(),
        one.events.time,
        one.column,
        None if one.where is None else one.events.table.bind(one.where)[0].op(),
        one.missing,
        one.no_rows,
        repr(one.promises),
    )


def _key(one: Measure) -> tuple:
    follows = None if one.follows is None else _key(one.follows)
    return (*_event(one), one.first, one.after, one.pre_days, follows)


def followed(named: Mapping[str, Measure], known: Mapping[str, Measure]) -> dict[str, Measure]:
    """`named`, with each step they follow added under the name `known` gives it."""
    found = dict(named)
    for one in named.values():
        for step in earlier(one):
            if any(same(step, other) for other in found.values()):
                continue
            name = next(name for name, other in known.items() if same(other, step))
            found.setdefault(name, step)
    return found


def distinct(
    events: Events,
    column: str,
    *,
    days: int | None = None,
    band: int | tuple[int, int] | None = None,
    pre_days: int | None = None,
    where: object = None,
    missing: str = "refuse",
    no_rows: str = "zero",
    **others: Never,
) -> Measure:
    """The number of different values of a column."""
    return _measure(
        "distinct", events, column, (days, band, pre_days), where, missing, no_rows, others
    )


def average(
    events: Events,
    column: str,
    *,
    days: int | None = None,
    band: int | tuple[int, int] | None = None,
    pre_days: int | None = None,
    where: object = None,
    missing: str = "refuse",
    **others: Never,
) -> Measure:
    """The average over rows; a unit without a row has none and is left out of the metric."""
    return _measure(
        "average", events, column, (days, band, pre_days), where, missing, "missing", others
    )


def daily_average(
    events: Events,
    column: str,
    *,
    days: int | None = None,
    band: int | tuple[int, int] | None = None,
    pre_days: int | None = None,
    where: object = None,
    missing: str = "refuse",
    no_rows: str = "zero",
    **others: Never,
) -> Measure:
    """The sum over the number of calendar days read, with or without rows."""
    return _measure(
        "daily_average", events, column, (days, band, pre_days), where, missing, no_rows, others
    )


def min(
    events: Events,
    column: str,
    *,
    days: int | None = None,
    band: int | tuple[int, int] | None = None,
    pre_days: int | None = None,
    where: object = None,
    missing: str = "refuse",
    no_rows: str = "zero",
    **others: Never,
) -> Measure:
    """The smallest value, and 0 for a unit without a row."""
    return _measure("min", events, column, (days, band, pre_days), where, missing, no_rows, others)


def max(
    events: Events,
    column: str,
    *,
    days: int | None = None,
    band: int | tuple[int, int] | None = None,
    pre_days: int | None = None,
    where: object = None,
    missing: str = "refuse",
    no_rows: str = "zero",
    **others: Never,
) -> Measure:
    """The largest value, and 0 for a unit without a row."""
    return _measure("max", events, column, (days, band, pre_days), where, missing, no_rows, others)


def latest(events: Events, column: str, *, ever: bool = False, **others: Never) -> Measure:
    """A trait of the unit, for `covariate=` or `by=`: its latest value before exposure.

    `ever=True` takes the latest value of the whole table, for a trait that never changes. The
    latest row counts also when its value is null; of several at one instant, the largest value.
    """
    _refuse_others("latest", others)
    if not isinstance(ever, bool):
        refuse("invalid_option", field="ever", value=ever, route="ever=True or ever=False")
    _check_events(events)
    check_column("column", column, events.table)
    return Measure("latest", events, column, pre_days=None if ever else 0, no_rows="missing")


def _measure(
    kind: str,
    events: Events,
    column: str | None,
    window: tuple[int | None, object, int | None],
    where: object,
    missing: str,
    no_rows: str,
    others: dict[str, object],
) -> Measure:
    """The checked measure of one of the functions above; `window` is `(days, band, pre_days)` and
    `others` are options it does not take.
    """
    _refuse_others(kind, others)
    days, band, pre_days = window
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
    if band is not None and (days is not None or pre_days is not None):
        route = "without days= and pre_days= or without band="
        refuse("conflicting_option", field="band", value=band, route=route)
    days = None if days is None else check_count("days", days)
    pre_days = None if pre_days is None else check_count("pre_days", pre_days)
    first, after = (0, days) if band is None else check_band(band)
    if where is not None:
        _check_condition(events.table, where)
    check_choice("missing", missing, MISSING)
    if kind not in UNDEFINED:
        check_choice("no_rows", no_rows, NO_ROWS)
    return Measure(kind, events, column, first, after, pre_days, where, missing, no_rows)


def _refuse_others(kind: str, others: dict[str, object]) -> None:
    """Refuse an option a function does not take: one of another measure, or no option at all."""
    for word, value in others.items():
        allowed = _takes(kind)
        if any(word in _takes(name) for name in __all__ if name not in ("Events", "Measure")):
            code, reason = "unsupported", f"incr.measure.{kind} does not take it"
        else:
            code, reason = "invalid_option", f"incr.measure.{kind} has no such option"
        route = f"without {word}="
        refuse(code, field=word, value=value, allowed=allowed, route=route, reason=reason)


def _takes(kind: str) -> tuple[str, ...]:
    """What a measure's function takes after `events`."""
    return tuple(signature(globals()[kind]).parameters)[1:-1]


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
