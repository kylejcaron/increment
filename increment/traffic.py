"""The units that would enter an experiment, day by day: typed as a number a week, or read from a
table of entry events. A plan's days are worked out here (docs/development/methods/planning.md §14).
"""

import math
from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date as Date
from numbers import Integral, Real
from typing import NoReturn

import narwhals as nw
import numpy as np

from increment import _units
from increment.columns import absent, numbered, open_table
from increment.days import MOST_DAYS, entry_line
from increment.errors import check_number, keep, refuse, to_float
from increment.reading import source_of
from increment.summary import Summary
from increment.tables import as_call

WEEK = 7  # days of the week that a typed number is of


@dataclass(frozen=True, slots=True, repr=False)
class Traffic:
    """The units new to an experiment over time, read from a table or typed as a number a week."""

    new: tuple[float, ...] = ()  # of each day read, the first day first, divided by `holds`
    per_week: float | None = None  # units new to the experiment in a week, when typed
    # From each day on, the share of the traffic in the experiment.
    enrolled: Mapping[int, float] = field(default_factory=lambda: {1: 1.0}, hash=False)
    holds: float = 1.0  # the share of the traffic that the table read held
    # the first day of the rows read, when they are dates; None when typed
    _first: Date | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        keep(self, enrolled=_shares(self.enrolled), holds=_share("holds", self.holds))
        _check_made(self.new, self.per_week)
        if self.per_week is not None:
            keep(self, per_week=_rate(self.per_week, max(self.enrolled.values())))

    @property
    def days(self) -> int | None:
        """The days read from a table; None when typed."""
        return len(self.new) if self.per_week is None else None

    def _line(self) -> np.ndarray:
        """`_entered` of every day read, at once."""
        days = len(self.new)
        total, line, below = np.cumsum(self.new), np.zeros(days), 0.0
        for start, share in self.enrolled.items():
            line[start - 1 :] += (share - below) * total[: max(days - start + 1, 0)]
            below = share
        return line

    def _entered(self, day: int) -> float:
        """The units in by the end of `day`, the first being 1: every raise of `enrolled` counts as
        if the share it adds had started on its own day.
        """
        if self.per_week is None:
            return float(self._line()[day - 1])
        entered = below = 0.0
        for start, share in self.enrolled.items():
            entered += (share - below) * max(day - start + 1, 0) * self.per_week / WEEK
            below = share
        return entered

    def units_by(self, day: int) -> int:
        """The units in by the end of `day`, the first being 1."""
        return math.floor(round(self._entered(day), 6))

    def _day_of(self, units: float) -> int | None:
        """The first day by whose end `units` are in; None past the days read."""
        if self.per_week is None:
            reached = np.flatnonzero(np.round(self._line(), 6) >= units)
            return int(reached[0]) + 1 if len(reached) else None
        # The largest share alone brings them this long after its first day.
        start, share = max(self.enrolled.items())
        last = start + math.ceil(WEEK * units / (self.per_week * share))
        # Shares never fall, so the units in never do.
        days = range(1, last)
        return 1 + bisect_left(days, units, key=lambda day: round(self._entered(day), 6))

    @classmethod
    def weekly(cls, units: float, *, enrolled: float | Mapping[int, float] = 1.0) -> "Traffic":
        """`units` is of units new to the experiment in a week, not of its visitors."""
        return cls(per_week=check_number("units", units, above=0.0), enrolled=_shares(enrolled))

    @classmethod
    def from_data(
        cls,
        data: object,
        *,
        unit: str,
        date: str,
        enrolled: float | Mapping[int, float] = 1.0,
        holds: float = 1.0,
    ) -> "Traffic":
        """`data` has a row each time a unit came to where the experiment will enter it, in memory
        or in a warehouse; a unit counts on the first day it has a row, and a table that holds a
        share of the traffic says so with `holds`. A last day that is not over counts as a whole one,
        so end the table with yesterday.
        """
        if isinstance(data, Summary):
            route = "incr.Traffic.weekly(<units new to the experiment a week>)"
            reason = "a summary holds no days"
            refuse("unsupported", field="data", value=data, route=route, reason=reason)
        # Both before any row is read, or any query sent.
        holds, shares = _share("holds", holds), _shares(enrolled)
        read = _stored if source_of(data) else _in_memory
        days, new, first = read(data, unit, date)
        every = np.bincount(days - days.min(), new) / holds
        return cls(new=tuple(every.tolist()), enrolled=shares, holds=holds, _first=first)

    def __repr__(self) -> str:
        if self.per_week is None:
            texts = [f"days={self.days}", f"units={round(sum(self.new))}"]
            texts += [f"holds={self.holds:.15g}"] if self.holds != 1.0 else []
            name = "Traffic"
        else:
            texts, name = [f"{self.per_week:.15g}"], "Traffic.weekly"
        if self.enrolled != {1: 1.0}:
            shares = self.enrolled[1] if len(self.enrolled) == 1 else self.enrolled
            texts.append(f"enrolled={shares}")
        return as_call(name, texts)


def days_for(
    traffic: Traffic, units: int, wait: int, stops: Sequence[tuple[float, float]] | None
) -> dict[str, int | None]:
    """A plan's days, by the names of `Plan`'s fields. `stops` holds, for looks, the share of the
    units come and the chance to stop there at each; None for a test read once.
    """
    entered = traffic._day_of(units)
    if entered is None:
        _beyond(traffic, f"the plan needs {units:,}")
    expected = None
    if stops is None:  # read once, at the end of a week
        days = WEEK * math.ceil((entered + wait) / WEEK)
        to_enter = days - wait
    else:
        days, to_enter = entered + wait, entered
        on_average = (
            chance * (traffic._day_of(round(share * units, 6)) + wait) for share, chance in stops
        )
        expected = round(sum(on_average))
    return {"days": days, "entry_days": to_enter, "days_expected": expected}


def units_in(traffic: Traffic, weeks: int, wait: int, least: int) -> int:
    """The units in by the last day of entry of an experiment `weeks` long, which is `wait` days
    before its end; refused when that is too few days for `least` units.
    """
    reached = traffic._day_of(least)
    if reached is None:
        _beyond(traffic, f"the arms need {least}")
    fewest = math.ceil((reached + wait) / WEEK)
    if weeks < fewest:
        shortest = WEEK * fewest - wait
        if traffic.days is not None and shortest > traffic.days:  # nor would they answer
            _beyond(traffic, f"the {_days(shortest)} to enter of {fewest} weeks go past them")
        reason = f"{WEEK * weeks} days, less {wait} for the last window, are too few for {least} "
        reason += "units to enter"
        route = f"weeks={fewest}"
        refuse("out_of_range", field="weeks", value=weeks, route=route, reason=reason)
    entry = WEEK * weeks - wait
    if traffic.days is not None and entry > traffic.days:
        _beyond(traffic, f"the {_days(entry)} to enter go past them")
    return traffic.units_by(entry)


def _beyond(traffic: Traffic, needed: str) -> NoReturn:
    """Refuse a plan that the days read do not reach: nothing is projected."""
    brought = traffic.units_by(traffic.days)
    read, verb = _days(traffic.days), "brings" if traffic.days == 1 else "bring"
    reason = f"the {read} read {verb} {brought:,} units, and {needed}"
    route = f"incr.Traffic.from_data(<the entry events of more than {read}>, ...) or "
    route += "incr.Traffic.weekly(<new users a week>)"
    refuse("out_of_range", field="traffic", value=traffic, route=route, reason=reason)


def _share(field: str, value: object) -> float:
    """The value as a float; anything but a number above 0 and at most 1 is refused."""
    allowed, route = "a number above 0 and at most 1", f"{field}=<a share above 0 and at most 1>"
    if isinstance(value, bool) or not isinstance(value, Real):
        refuse("invalid_option", field=field, value=value, allowed=allowed, route=route)
    share = to_float(value)
    if not 0 < share <= 1:
        refuse("out_of_range", field=field, value=value, allowed=allowed, route=route)
    return share


def _check_made(new: object, per_week: object) -> None:
    """Refuse what neither `weekly` nor `from_data` makes."""
    route = "incr.Traffic.weekly(<units new to the experiment a week>) or "
    route += "incr.Traffic.from_data(<the entry events>, unit=<a column>, date=<a column>)"
    counts = isinstance(new, tuple)
    counts = counts and all(isinstance(n, Real) and not isinstance(n, bool) for n in new)
    if not counts:
        refuse("invalid_option", field="new", value=new, route=route)
    if not all(0 <= n < math.inf for n in new):
        refuse("out_of_range", field="new", value=new, route=route)
    if new and per_week is not None:
        reason = "traffic is read from a table or typed, not both"
        refuse("conflicting_option", field="new", value=new, route=route, reason=reason)
    if not new and per_week is None:
        refuse("missing_option", field="per_week", value=None, route=route)


def _days(count: int) -> str:
    return f"{count} day" if count == 1 else f"{count} days"


def _rate(per_week: object, share: float) -> float:
    """Units a week as a float; refused when `share` of them is not one unit in `MOST_DAYS` days."""
    rate = check_number("units", per_week, above=0.0)
    if rate * share * MOST_DAYS < WEEK:
        route = "units=<more units a week> or enrolled=<a larger share>"
        reason = f"at this rate not one unit enters in {MOST_DAYS:,} days"
        refuse("out_of_range", field="units", value=rate, route=route, reason=reason)
    return rate


def _shares(value: object) -> dict[int, float]:
    """`enrolled` as the share from each day on, sorted by day."""
    if not isinstance(value, Mapping):
        return {1: _share("enrolled", value)}
    for day in value:
        if isinstance(day, bool) or not isinstance(day, Integral) or day < 1:
            route = "enrolled={1: 0.05, 8: 0.5}"
            refuse("invalid_option", field="enrolled", value=day, route=route)
    shares = {int(day): _share("enrolled", value[day]) for day in sorted(value)}
    if 1 not in shares:
        route = "enrolled={1: <the share from the first day>, ...}"
        reason = "the experiment would take no unit on its first day"
        refuse("out_of_range", field="enrolled", value=value, route=route, reason=reason)
    held = list(shares.values())
    if held != sorted(held):
        route = "enrolled=<shares that never fall, such as {1: 0.05, 8: 0.5}>"
        reason = "units that were in would leave"
        refuse("out_of_range", field="enrolled", value=value, route=route, reason=reason)
    return shares


def _in_memory(data: object, unit: str, date: str) -> tuple[np.ndarray, np.ndarray, Date | None]:
    """Each unit's first day, then the last day of any row; each first day comes with 1 new unit and
    the last day with 0. Then the first of those days, when they are dates.
    """
    frame = open_table(data)
    for role, name in (("unit", unit), ("date", date)):
        if not isinstance(name, str) or name not in frame.columns:
            allowed, route = tuple(frame.columns), f"{role}=<one of the table's columns>"
            refuse("unknown_column", field=role, value=name, allowed=allowed, route=route)
    frame = frame.filter(~absent(frame[unit]) & ~absent(frame[date]))
    if not len(frame):
        _refuse_empty()
    line = entry_line(frame[date], "date")
    day = line.number.astype(np.int64)
    unit_of = numbered(frame[unit])
    first = np.full(unit_of.max() + 1, np.iinfo(np.int64).max)
    np.minimum.at(first, unit_of, day)
    days, new = np.append(first, day.max()), np.append(np.ones(len(first)), 0.0)
    return days, new, _first_date(line.kind, day)


def _stored(data: object, unit: str, date: str) -> tuple[np.ndarray, np.ndarray, Date | None]:
    """The same from a warehouse, whose unit counts the new units of each day."""
    found = _units.require(source_of(data), "traffic")(data, unit, date)
    if not len(found):
        _refuse_empty()
    line = entry_line(nw.from_native(found["day"], series_only=True), "date")
    day = line.number.astype(np.int64)
    return day, found["new"].to_numpy(), _first_date(line.kind, day)


def _first_date(kind: str, day: np.ndarray) -> Date | None:
    """The first of days counted from 1970, when they are dates."""
    return np.datetime64(int(day.min()), "D").item() if kind == "dates" else None


def _refuse_empty() -> None:
    route = "data=<a table with a row each time a unit came>"
    reason = "no row has both a unit and a day"
    refuse("out_of_range", field="data", value=0, route=route, reason=reason)
