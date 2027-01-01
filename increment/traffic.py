"""The units that would enter an experiment, day by day, and the days a plan takes (§14 of
docs/development/methods/planning.md)."""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

import narwhals.stable.v1 as nw
import numpy as np

from increment import _units
from increment.columns import absent, numbered, open_table
from increment.days import entry_line
from increment.errors import check_number, refuse
from increment.reading import source_of

WEEK = 7
TYPED = 3650  # days that a typed rate is followed


@dataclass(frozen=True, slots=True, repr=False)
class Traffic:
    """The units new on each day, and the share of them that the experiment enrolls."""

    new: tuple[float, ...]  # by day, the first day first, were all enrolled
    enrolled: Mapping[int, float] = field(hash=False)  # from each day on
    made: str  # the call that made it

    @classmethod
    def weekly(cls, units: float, *, enrolled: float | Mapping[int, float] = 1.0) -> "Traffic":
        """`units` is of users new to the experiment in a week, not of its visitors."""
        each, shares = check_number("units", units, above=0.0), _shares(enrolled)
        return cls((each / WEEK,) * TYPED, shares, f"Traffic.weekly({each:.15g}{_said(shares)})")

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
        """`data` has a row each time a unit came, in memory or in a warehouse; a unit counts on the
        first day it has a row. A table that holds a share of the traffic says so with `holds`. Its
        last day counts as a whole one, so end it with yesterday."""
        shares, held = _shares(enrolled), check_number("holds", holds, above=0.0)
        if held > 1.0:
            refuse("out_of_range", field="holds", value=holds, route="holds=<a share up to 1>")
        read = _stored if source_of(data) else _in_memory
        days, units = read(data, unit, date)
        if not len(days):
            route = "data=<a table with a row each time a unit came>"
            reason = "no row has both a unit and a day"
            refuse("out_of_range", field="data", value=0, route=route, reason=reason)
        new = np.bincount(days - days.min(), units) / held
        said = f"Traffic(days={len(new)}, units={round(new.sum())}{_said(shares)})"
        return cls(tuple(new.tolist()), shares, said)

    def __repr__(self) -> str:
        return self.made

    def entered(self) -> np.ndarray:
        """The units in the experiment by the end of each day. A raise of `enrolled` counts as if
        the share it adds had started on its own day: it enrolls no one who came before."""
        total, found, below = np.cumsum(self.new), np.zeros(len(self.new)), 0.0
        for day, share in self.enrolled.items():
            found[day - 1 :] += (share - below) * total[: max(len(total) - day + 1, 0)]
            below = share
        return np.round(found, 6)

    def day_of(self, units: float) -> int:
        """The first day by whose end so many are in."""
        entered = self.entered()
        day = int(np.searchsorted(entered, units)) + 1
        if day > len(entered):
            reason = f"{len(entered)} days bring {math.floor(entered[-1]):,} units, and the plan "
            route = "a larger effect, more users a week, or a table of more days"
            reason += f"needs {math.ceil(units):,}"
            refuse("out_of_range", field="traffic", value=self, route=route, reason=reason)
        return day


def days_for(traffic: Traffic, units: int, expected: float | None, wait: int) -> dict[str, int]:
    """A plan's days by its fields' names: until `units` are in and, `wait` days later, their last
    window is over, in whole weeks; with looks the most days, and those for the units `expected`."""
    days = traffic.day_of(units) + wait
    if expected is None:
        return {"days": WEEK * math.ceil(days / WEEK)}
    return {"days": days, "days_expected": traffic.day_of(expected) + wait}


def units_in(traffic: Traffic, weeks: int, least: int, wait: int) -> int:
    """The units that are in, and their last window over, by the end of so many weeks."""
    shortest = math.ceil((traffic.day_of(least) + wait) / WEEK)
    longest = (len(traffic.new) + wait) // WEEK
    if not shortest <= weeks <= longest:
        reason = f"the units of {shortest} to {longest} weeks are known, with {wait} days to wait"
        route = f"weeks={min(max(weeks, shortest), longest)}"
        if longest < shortest:
            route = "a table of more days"
        refuse("out_of_range", field="weeks", value=weeks, route=route, reason=reason)
    return math.floor(traffic.entered()[WEEK * weeks - wait - 1])


def _shares(enrolled: object) -> dict[int, float]:
    """One share, or a share from each day on: from day 1, above 0, at most 1 and never falling."""
    given = enrolled if isinstance(enrolled, Mapping) else {1: enrolled}
    try:
        shares = {int(day): float(given[day]) for day in sorted(given)}
    except (TypeError, ValueError):
        shares = {}
    held = list(shares.values())
    if min(shares, default=0) != 1 or held != sorted(held) or not 0.0 < held[0] <= held[-1] <= 1.0:
        allowed = "a share above 0 and at most 1, or shares from day 1 on that never fall"
        route = "enrolled=0.2 or enrolled={1: 0.05, 8: 0.5}"
        refuse("invalid_option", field="enrolled", value=enrolled, allowed=allowed, route=route)
    return shares


def _said(shares: Mapping[int, float]) -> str:
    return "" if shares == {1: 1.0} else f", enrolled={shares[1] if len(shares) == 1 else shares}"


def _in_memory(data: object, unit: str, date: str) -> tuple[np.ndarray, np.ndarray]:
    """Each unit's first day with 1, and the table's last day with 0."""
    frame = open_table(data)
    for role, name in (("unit", unit), ("date", date)):
        if name not in frame.columns:
            allowed, route = tuple(frame.columns), f"{role}=<one of the table's columns>"
            refuse("unknown_column", field=role, value=name, allowed=allowed, route=route)
    frame = frame.filter(~absent(frame[unit]) & ~absent(frame[date]))
    if not len(frame):
        return np.empty(0, int), np.empty(0)
    column = frame[date]
    if getattr(column.dtype, "time_zone", None):  # on its day in UTC, as a warehouse counts it
        column = column.dt.convert_time_zone("UTC").dt.replace_time_zone(None)
    day, unit_of = entry_line(column, "date").number.astype(np.int64), numbered(frame[unit])
    first = np.full(unit_of.max() + 1, day.max())
    np.minimum.at(first, unit_of, day)
    return np.append(first, day.max()), np.append(np.ones(len(first)), 0.0)


def _stored(data: object, unit: str, date: str) -> tuple[np.ndarray, np.ndarray]:
    """The same from a warehouse, whose unit counts the new units of each day."""
    found = _units.require(source_of(data), "traffic")(data, unit, date)
    if not len(found):
        return np.empty(0, int), np.empty(0)
    column = nw.from_native(found["day"], series_only=True)
    return entry_line(column, "date").number.astype(np.int64), found["new"].to_numpy()
