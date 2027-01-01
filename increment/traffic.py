"""Units new to an experiment each day, typed as a weekly rate or counted from a table of entries."""

import math
from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import NoReturn

import narwhals.stable.v1 as nw
import numpy as np

from increment import _units
from increment.columns import absent, numbered, open_table
from increment.days import MOST_DAYS, entry_line
from increment.errors import check_number, refuse
from increment.reading import source_of
from increment.summary import Summary

WEEK = 7  # the days a typed rate is a week of


@dataclass(frozen=True, slots=True)
class Traffic:
    """The units new to an experiment: a number a week, or the units new on each day of a table."""

    new: tuple[float, ...] = ()  # new units on each day of the table, the first day first
    per_week: float | None = None  # new units in a week, when typed
    # From each day on, the share of the new units that the experiment enrolls.
    enrolled: Mapping[int, float] = field(default_factory=lambda: {1: 1.0}, hash=False)
    holds: float = 1.0  # the share of the traffic that the table holds

    def __post_init__(self) -> None:
        if (self.per_week is None) == (not self.new):
            route = "incr.Traffic.weekly(<new units a week>) or incr.Traffic.from_data(<the table>)"
            if self.new:
                refuse("conflicting_option", field="traffic", value=self, route=route)
            refuse("missing_option", field="traffic", value=self, route=route)

    @classmethod
    def weekly(cls, units: float, *, enrolled: float | Mapping[int, float] = 1.0) -> "Traffic":
        """`units` new to the experiment in a week, before the share it enrolls."""
        shares = _shares(enrolled)
        rate = check_number("units", units, above=0.0)
        if rate * max(shares.values()) * MOST_DAYS < WEEK:
            allowed = "a rate that brings one unit in 100,000 days or fewer"
            route = "units=<a rate of more new units a week>"
            refuse("out_of_range", field="units", value=units, allowed=allowed, route=route)
        return cls(per_week=rate, enrolled=shares)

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
        """The units new to the experiment each day, from a table with a row per entry.

        A unit counts on the first day it has a row. The table's last day counts in full. A table
        that holds a share of the traffic says so with `holds`; `enrolled` is the share that the
        experiment enrolls from each day on.
        """
        if isinstance(data, Summary):
            route = "incr.Traffic.weekly(<new units a week>)"
            reason = "a summary holds no days"
            refuse("unsupported", field="data", value=data, route=route, reason=reason)
        # Both before any row is read, or any query sent.
        holds, shares = _share("holds", holds), _shares(enrolled)
        read = _stored if source_of(data) is not None else _in_memory
        days, weights = read(data, unit, date)
        every = np.bincount(days - days.min(), weights) / holds
        return cls(new=tuple(every.tolist()), enrolled=shares, holds=holds)

    @property
    def days(self) -> int | None:
        """The days a table has; None for a typed rate, which has no end."""
        return None if self.per_week is not None else len(self.new)

    def _line(self) -> np.ndarray:
        """`entered` of every day of the table, at once."""
        days = len(self.new)
        total, line, below = np.cumsum(self.new), np.zeros(days), 0.0
        for start, share in self.enrolled.items():
            line[start - 1 :] += (share - below) * total[: max(days - start + 1, 0)]
            below = share
        return line

    def entered(self, day: int) -> float:
        """The units new to the experiment by the end of `day`, the first day being 1."""
        if self.per_week is None:
            return float(self._line()[day - 1])
        entered, below = 0.0, 0.0
        for start, share in self.enrolled.items():
            entered += (share - below) * max(day - start + 1, 0) * self.per_week / WEEK
            below = share
        return entered

    def day_of(self, units: float) -> int | None:
        """The first day by whose end `units` are new; None past the days a table has."""
        if self.per_week is None:
            reached = np.flatnonzero(np.round(self._line(), 6) >= units)
            return int(reached[0]) + 1 if reached.size else None
        # The largest share alone brings them this long after its first day; shares never fall, so
        # the units in never do.
        start, share = max(self.enrolled.items())
        last = start + math.ceil(WEEK * units / (self.per_week * share))
        return 1 + bisect_left(range(1, last), units, key=lambda day: round(self.entered(day), 6))


def days_for(
    traffic: Traffic,
    units: int,
    *,
    wait: int,
    stops: Sequence[tuple[float, float]] | None = None,
) -> dict[str, int | None]:
    """The days to bring `units` in and then wait `wait` days, in whole weeks. `stops` holds, for
    looks, the share of the units come and the chance to stop there at each: the days are then
    those on average, read at the look where the experiment stops.
    """
    entered = traffic.day_of(units)
    if entered is None:
        _beyond(traffic, units)
    if stops is None:
        days = WEEK * math.ceil((entered + wait) / WEEK)
        return {"days": days, "entry_days": days - wait, "days_expected": None}
    on_average = (
        chance * (traffic.day_of(round(share * units, 6)) + wait) for share, chance in stops
    )
    expected = round(sum(on_average))
    return {"days": entered + wait, "entry_days": entered, "days_expected": expected}


def units_in(traffic: Traffic, *, weeks: int, wait: int, least: int) -> int:
    """The units new to the experiment in `weeks` weeks, leaving `wait` days for the last window."""
    reached = traffic.day_of(least)
    if reached is None:
        _beyond(traffic, least)
    fewest = math.ceil((reached + wait) / WEEK)
    if traffic.days is not None and (traffic.days + wait) // WEEK < fewest:
        # Every week count from `fewest` on runs past the table, so no routed `weeks=` can work.
        allowed = f"a table of at least {WEEK * fewest - wait} days"
        reason = f"{least} units with a {wait}-day wait need {fewest} weeks, "
        reason += f"the table has {traffic.days} days"
        route = "a smaller plan, or a table with more days"
        refuse(
            "out_of_range",
            field="traffic",
            value=traffic.days,
            allowed=allowed,
            route=route,
            reason=reason,
        )
    if weeks < fewest:
        reason = f"{least} units need {fewest} weeks with a {wait}-day wait"
        refuse(
            "out_of_range",
            field="weeks",
            value=weeks,
            allowed=f"at least {fewest}",
            route=f"weeks={fewest}",
            reason=reason,
        )
    entry = WEEK * weeks - wait
    if traffic.days is not None and entry > traffic.days:
        most = (traffic.days + wait) // WEEK
        brought = math.floor(round(traffic.entered(traffic.days), 6))
        reason = f"the table has {traffic.days} days, which bring {brought} units"
        refuse(
            "out_of_range",
            field="weeks",
            value=weeks,
            allowed=f"at most {most}",
            route=f"weeks={most}",
            reason=reason,
        )
    return math.floor(round(traffic.entered(entry), 6))


def _beyond(traffic: Traffic, units: int) -> NoReturn:
    """A plan past the days a table has: the units of those days are the most it can have."""
    brought = math.floor(round(traffic.entered(traffic.days or 0), 6))
    allowed = f"at most {brought} units in the {traffic.days} days read"
    route = "a smaller plan, or a table with more days"
    refuse("out_of_range", field="traffic", value=units, allowed=allowed, route=route)


def _share(field: str, value: object) -> float:
    """The value as a float; anything but a number above 0 and at most 1 is refused."""
    route = f"{field}=<a share above 0 and at most 1>"
    share = check_number(field, value, above=0.0, route=route)
    if share > 1.0:
        refuse("out_of_range", field=field, value=value, route=route)
    return share


def _shares(value: object) -> dict[int, float]:
    """`enrolled` as the share from each day on, sorted by day; a number is the share from day 1."""
    if not isinstance(value, Mapping):
        return {1: _share("enrolled", value)}
    route = "enrolled=<shares by day, such as {1: 0.05, 8: 0.5}>"
    if not value or not all(isinstance(day, int) and day >= 1 for day in value):
        refuse("invalid_option", field="enrolled", value=value, route=route)
    shares = dict(sorted((day, _share("enrolled", share)) for day, share in value.items()))
    if min(shares) != 1:
        route = "enrolled=<a share from day 1, such as {1: 0.05, 8: 0.5}>"
        refuse("out_of_range", field="enrolled", value=value, route=route)
    held = list(shares.values())
    if held != sorted(held):
        route = "enrolled=<shares that never fall, such as {1: 0.05, 8: 0.5}>"
        reason = "units that were in would leave"
        refuse("out_of_range", field="enrolled", value=value, route=route, reason=reason)
    return shares


def _refuse_empty() -> NoReturn:
    route = "data=<a table with a row each time a unit came>"
    reason = "no row has both a unit and a day"
    refuse("out_of_range", field="data", value=0, route=route, reason=reason)


def _in_memory(data: object, unit: str, date: str) -> tuple[np.ndarray, np.ndarray]:
    """Each unit's first day, then the table's last day with no new units: the days and the
    weight of each, 1 for a unit that came.
    """
    frame = open_table(data)
    for role, name in (("unit", unit), ("date", date)):
        if not isinstance(name, str) or name not in frame.columns:
            allowed, route = tuple(frame.columns), f"{role}=<one of the table's columns>"
            refuse("unknown_column", field=role, value=name, allowed=allowed, route=route)
    frame = frame.filter(~absent(frame[unit]) & ~absent(frame[date]))
    if not len(frame):
        _refuse_empty()
    column = frame[date]
    if getattr(column.dtype, "time_zone", None):  # on its day in UTC, as a warehouse counts it
        column = column.dt.convert_time_zone("UTC").dt.replace_time_zone(None)
    day = entry_line(column).number.astype(np.int64)
    unit_of = numbered(frame[unit])
    first = np.full(unit_of.max() + 1, np.iinfo(np.int64).max)
    np.minimum.at(first, unit_of, day)
    return np.append(first, day.max()), np.append(np.ones(len(first)), 0.0)


def _stored(data: object, unit: str, date: str) -> tuple[np.ndarray, np.ndarray]:
    """The same from a warehouse, which counts the new units of each day."""
    found = _units.require(source_of(data), "traffic")(data, unit, date)
    if not len(found):
        _refuse_empty()
    column = nw.from_native(found["day"], series_only=True)
    return entry_line(column).number.astype(np.int64), found["new"].to_numpy()
