"""Units new to an experiment each day, typed as a weekly rate or counted from a table of entries."""

import math
from dataclasses import dataclass
from typing import NoReturn

import numpy as np

from increment.columns import absent, numbered, open_table
from increment.days import MOST_DAYS, entry_line
from increment.errors import check_number, refuse
from increment.reading import source_of

WEEK = 7  # the days a typed rate is a week of


@dataclass(frozen=True, slots=True)
class Traffic:
    """The units new to an experiment: a number a week, or the units new on each day of a table."""

    new: tuple[float, ...] = ()  # new units on each day of the table, the first day first
    per_week: float | None = None  # new units in a week, when typed

    def __post_init__(self) -> None:
        if (self.per_week is None) == (not self.new):
            route = "incr.Traffic.weekly(<new units a week>) or incr.Traffic.from_data(<the table>)"
            if self.new:
                refuse("conflicting_option", field="traffic", value=self, route=route)
            refuse("missing_option", field="traffic", value=self, route=route)

    @classmethod
    def weekly(cls, units: float) -> "Traffic":
        """`units` new to the experiment in a week."""
        rate = check_number("units", units, above=0.0)
        if rate * MOST_DAYS < WEEK:
            route = "incr.Traffic.weekly(<more new units a week>)"
            allowed = "a rate that brings one unit in 100,000 days or fewer"
            refuse("out_of_range", field="units", value=units, allowed=allowed, route=route)
        return cls(per_week=rate)

    @classmethod
    def from_data(cls, data: object, *, unit: str, date: str) -> "Traffic":
        """The units new to the experiment each day, from a table with a row per entry.

        A unit counts on the first day it has a row. The table's last day counts in full.
        """
        if source_of(data) is not None:
            route = "incr.Traffic.from_data(<a table in memory>, unit=..., date=...)"
            reason = "a table in a warehouse or a summary cannot give its days yet"
            refuse("unsupported", field="data", value=data, route=route, reason=reason)
        frame = open_table(data)
        for field, name in (("unit", unit), ("date", date)):
            if name not in frame.columns:
                route = f"{field}=<a column of the table>"
                refuse("unknown_column", field=field, value=name, route=route)
        frame = frame.filter(~absent(frame[unit]) & ~absent(frame[date]))
        if not len(frame):
            route = "incr.Traffic.from_data(<a table with a unit and a day in a row>)"
            refuse("out_of_range", field="data", value=data, route=route)
        day = entry_line(frame[date]).number.astype(np.int64)
        unit_of = numbered(frame[unit])
        first = np.full(int(unit_of.max()) + 1, day.max(), dtype=np.int64)
        np.minimum.at(first, unit_of, day)
        base = int(day.min())
        span = int(day.max()) - base + 1
        new = np.bincount(first - base, minlength=span)
        return cls(new=tuple(new.astype(float).tolist()))

    @property
    def days(self) -> int | None:
        """The days a table has; None for a typed rate, which has no end."""
        return None if self.per_week is not None else len(self.new)

    def entered(self, day: int) -> float:
        """The units new to the experiment by the end of `day`, the first day being 1."""
        if self.per_week is not None:
            return self.per_week * day / WEEK
        return float(sum(self.new[:day]))

    def day_of(self, units: int) -> int | None:
        """The first day by whose end `units` are new; None past the days a table has."""
        if self.per_week is not None:
            return math.ceil(round(WEEK * units / self.per_week, 6))
        reached = np.flatnonzero(np.cumsum(self.new) >= units)
        return int(reached[0]) + 1 if reached.size else None


def days_for(traffic: Traffic, units: int, *, wait: int) -> dict[str, int]:
    """The days to bring `units` in and then wait `wait` days, in whole weeks."""
    entered = traffic.day_of(units)
    if entered is None:
        _beyond(traffic, units)
    days = WEEK * math.ceil((entered + wait) / WEEK)
    return {"days": days, "entry_days": days - wait}


def units_in(traffic: Traffic, *, weeks: int, wait: int, least: int) -> int:
    """The units new to the experiment in `weeks` weeks, leaving `wait` days for the last window."""
    reached = traffic.day_of(least)
    if reached is None:
        _beyond(traffic, least)
    fewest = math.ceil((reached + wait) / WEEK)
    if traffic.days is not None and (traffic.days + wait) // WEEK < fewest:
        # Every week count from `fewest` on runs past the table, so no routed `weeks=` can work.
        allowed = f"a table of at least {WEEK * fewest - wait} days"
        reason = f"{least} units with a {wait}-day wait need {fewest} weeks, the table has {traffic.days} days"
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
