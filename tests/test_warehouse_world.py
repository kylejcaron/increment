"""Small random worlds of exposures and events, read by the warehouse and by plain Python.

Each has every trap at once: ties and midnights, times with a zone or without, dates without a time,
a clock of its own, users seen before the first day or in two arms, tables that stop early or hold a
day that is not here yet, a trigger, and values that are missing.
"""

import math
from collections import defaultdict
from datetime import date, datetime, timedelta

import numpy as np
import polars as pl
import pytest
from ibis import _

import increment as incr
from increment import measure

from .warehouse_support import ZONE, connect

DAY = timedelta(days=1)
START, END = date(2025, 3, 3), date(2025, 3, 8)
FUTURE = datetime(2099, 5, 5, 12)


class World:
    """The options and the rows of one world; a time is in UTC, and a date is just that."""

    def __init__(self, seed: int) -> None:
        rng = self.rng = np.random.default_rng(seed)
        self.offset = timedelta(hours=float(rng.choice([0, 0, -14, -5.5, 14])))
        self.dated = {name: rng.random() < 0.3 for name in ("log", "buys", "views")}
        self.zoned = {name: rng.random() < 0.3 for name in self.dated}
        self.latest = rng.random() < 0.4
        self.through = date(2025, 3, int(rng.integers(9, 15)))
        self.ends = self.through if self.latest and rng.random() < 0.5 else None
        self.triggered = rng.random() < 0.4
        self.log = []
        for unit in range(40):
            first = self.moment(1, 11)
            arm = "ab"[unit % 2]
            self.log.append((unit, arm, first))
            if rng.random() < 0.3:
                self.log.append((unit, arm, first + timedelta(hours=float(rng.integers(0, 90)))))
            if rng.random() < 0.05:
                self.log.append((unit, None if rng.random() < 0.5 else "b", first + DAY))
        self.log += [(None, "a", self.moment(3, 8)), (3, "a", None)]
        self.events = {name: self.happened(name) for name in ("buys", "views")}

    def moment(self, first: int, last: int) -> datetime:
        """A second from the first day of March 2025 to the last, often midnight on some clock."""
        at = datetime(2025, 3, 1) + DAY * int(self.rng.integers(first - 1, last))
        if self.rng.random() < 0.2:
            return at - self.offset * int(self.rng.integers(0, 2))
        return at + timedelta(seconds=int(self.rng.integers(0, 86400)))

    def happened(self, name: str) -> list[tuple]:
        """Rows of unit, time, value and kind, up to a day on which the table stops."""
        rng, rows = self.rng, []
        stops = int(rng.integers(6, 17))
        exposed = [row for row in self.log if row[2] is not None]
        for _row in range(400):
            unit, _arm, at = exposed[rng.integers(0, len(exposed))]
            if rng.random() < 0.9:
                at = self.moment(1, stops) - DAY * int(rng.integers(0, 8) * (rng.random() < 0.3))
            value = None if rng.random() < 0.1 else float(rng.integers(0, 6))
            rows.append((unit, at, value, "xy"[rng.integers(0, 2)]))
        rows = [row for row in rows if row[1] < datetime(2025, 3, 1) + DAY * stops]
        rows += [(5, FUTURE, 7.0, "x")] if name == "buys" and rng.random() < 0.5 else []
        return [*rows, (None, self.moment(3, 6), 1.0, "x"), (7, None, 1.0, "x")]

    # As tables

    def column(self, name: str, times: list) -> pl.Series:
        if self.dated[name]:
            return pl.Series(
                [None if at is None else self.day(name, at) for at in times], dtype=pl.Date
            )
        found = pl.Series(times, dtype=pl.Datetime("us"))
        return (
            found.dt.replace_time_zone("UTC").dt.convert_time_zone(ZONE)
            if self.zoned[name]
            else found
        )

    def exposures(self, con: object, measures: object, **given: object) -> incr.Exposures:
        """The declaration; `measures` makes them of the two tables of events."""
        units, arms, times = zip(*self.log, strict=True)
        log = pl.DataFrame({"unit": units, "arm": arms, "at": self.column("log", times)})
        con.create_table("log", log.to_arrow(), overwrite=True)
        for name, rows in self.events.items():
            units, times, values, kinds = zip(*rows, strict=True)
            held = {"unit": units, "ts": self.column(name, times), "value": values, "kind": kinds}
            con.create_table(name, pl.DataFrame(held).to_arrow(), overwrite=True)
        buys, views = (measure.Events(con.table(name), time="ts") for name in self.events)
        how = {"observed_through": "latest_event" if self.latest else self.through}
        how |= {"observation_end": self.ends, "conflicting": "skip"}
        how |= {"trigger": measure.occurred(views, where=_.value > 1.0)} if self.triggered else {}
        how |= {"utc_offset": self.offset / timedelta(hours=1)} | given
        return incr.Exposures(
            con.table("log"),
            unit="unit",
            arm="arm",
            exposed="at",
            start=START,
            end=END,
            measures=measures(buys, views),
            **how,
        )

    # As the rules read them

    def day(self, name: str, at: datetime) -> date:
        """The day of a row. As a date the table has the one on the clock of days."""
        return (at + self.offset).date()

    def edge(self, name: str) -> date | None:
        """The last day on which a table is complete."""
        days = [
            self.day(name, at)
            for _unit, at, *_rest in self.events[name]
            if at not in (None, FUTURE)
        ]
        if self.latest:
            return min(filter(None, [max(days) - DAY, self.ends]))
        return self.through if max(days) >= self.through else max(days) - DAY

    def before(self, name: str, at: datetime, since: datetime) -> bool:
        """Whether an event came before an exposure; where one has no time, on an earlier day."""
        if self.dated[name] or self.dated["log"]:
            return self.day(name, at) < self.day("log", since)
        return at < since

    def enrolled(self) -> dict[int, tuple[datetime, datetime, bool]]:
        """By unit when it was exposed, when its outcomes start and whether that day counts whole."""
        rows = defaultdict(list)
        for unit, arm, at in self.log:
            if unit is not None and at is not None and self.day("log", at) <= END:
                rows[unit].append((at, arm))
        found = {}
        for unit, seen in rows.items():
            first, arms = min(at for at, _arm in seen), {arm for _at, arm in seen}
            if self.day("log", first) < START or len(arms) > 1 or None in arms:
                continue
            if not self.triggered:
                found[unit] = first, first, self.dated["log"]
                continue
            fired = [
                at
                for who, at, value, _kind in self.events["views"]
                if who == unit and at is not None and value is not None and value > 1.0
                if not self.before("views", at, first)
                and self.day("views", at) <= self.edge("views")
            ]
            if fired:
                found[unit] = first, min(fired), self.dated["log"] or self.dated["views"]
        return found

    def rows(
        self, name: str, unit: int, times: tuple, first: int, after: int | None
    ) -> list | None:
        """A unit's rows on days `first` to before `after` since its start; None while these are not
        over. With a negative `first` those before exposure, back to that day.
        """
        exposed, start, whole = times
        mine = [row for row in self.events[name] if row[0] == unit and row[1] is not None]
        if first < 0:
            since = self.day("log", exposed) + first * DAY
            return [
                row
                for row in mine
                if self.before(name, row[1], exposed) and self.day(name, row[1]) >= since
            ]
        edge, begun = self.edge(name), self.day(name, start)
        if begun + DAY * (first if after is None else after - 1) > edge:
            return None
        found = []
        for row in mine:
            day = self.day(name, row[1])
            later = day >= begun if whole or self.dated[name] else row[1] >= start
            later = later and not self.before(name, row[1], exposed)
            last = edge if after is None else begun + DAY * (after - 1)
            if later and begun + first * DAY <= day <= last:
                found.append(row)
        return found


def held(rows: list) -> list[float]:
    return [row[2] for row in rows if row[2] is not None]


SKIP = {"column": "value", "missing": "skip"}
SPANS = {"all": (0, None), "three": (0, 3), "band": (2, 5), "past": (-4, None)}
KINDS = {  # what each makes of a unit's rows, and of how many days they are of
    "total": lambda rows, days: math.fsum(held(rows)),
    "count": lambda rows, days: float(len(held(rows))),
    "distinct": lambda rows, days: float(len({*held(rows)})),
    "average": lambda rows, days: math.fsum(held(rows)) / len(held(rows)) if held(rows) else None,
    "daily_average": lambda rows, days: math.fsum(held(rows)) / days,
    "min": lambda rows, days: min(held(rows), default=0.0),
    "max": lambda rows, days: max(held(rows), default=0.0),
    "occurred": lambda rows, days: float(bool(held(rows))),
}


def measures(buys: measure.Events, views: measure.Events) -> dict[str, measure.Measure]:
    found = {}
    for kind in KINDS:
        make = getattr(measure, kind)
        found |= {f"{kind}_all": make(buys, **SKIP), f"{kind}_three": make(buys, days=3, **SKIP)}
        found[f"{kind}_past"] = make(buys, pre_days=4, **SKIP)
    found["occurred_band"] = measure.occurred(buys, band=(2, 5), **SKIP)
    found["some"] = measure.total(views, "value", days=2, missing="zero", where=_.kind == "x")
    found["trait"] = measure.latest(views, "value")
    return found


def expected(world: World) -> dict[int, dict]:
    """The table of units, worked out row by row."""
    found = {}
    for unit, times in world.enrolled().items():
        mine = found[unit] = {}
        for kind, rule in KINDS.items():
            for span, (first, after) in SPANS.items():
                if span == "band" and kind != "occurred":
                    continue
                rows = world.rows("buys", unit, times, first, after)
                gone = (world.edge("buys") - world.day("log", times[1])).days + 1
                days = 4 if span == "past" else gone if after is None else after
                mine[f"{kind}_{span}"] = None if rows is None else rule(rows, days)
        some = world.rows("views", unit, times, 0, 2)
        mine["some"] = None if some is None else math.fsum(held([r for r in some if r[3] == "x"]))
        past = world.rows("views", unit, times, -9999, None)
        last = max(
            (world.day("views", r[1]) if world.dated["views"] else r[1] for r in past), default=None
        )
        tied = [
            r[2]
            for r in past
            if (world.day("views", r[1]) if world.dated["views"] else r[1]) == last
        ]
        mine["trait"] = max(held([(0, 0, one) for one in tied]), default=None)
    return found


def seeds(*every: int, cloud: tuple[int, ...]) -> list:
    """The worlds of a test, of which some are read in a cloud too."""
    return [pytest.param(one, marks=[pytest.mark.cloud] * (one in cloud)) for one in every]


@pytest.fixture(scope="module")
def con():
    return connect()


# Both have a clock of their own and zones; one is read by instants, the other by date and trigger.
@pytest.mark.parametrize("seed", seeds(*range(6), cloud=(3, 5)))
def test_every_value_of_every_unit_is_what_plain_python_reads(seed, con):
    world = World(seed)
    want = expected(world)
    data = world.exposures(con, measures)
    rows = {row.pop("unit"): row for row in data.units().to_polars().to_dicts()}
    assert rows.keys() == want.keys()
    for unit, values in want.items():
        for name, value in values.items():
            assert rows[unit][name] == (value if value is None else pytest.approx(value)), (
                unit,
                name,
            )


@pytest.mark.parametrize("seed", range(3))
def test_a_day_of_a_series_is_an_analysis_that_ends_there(seed, con):
    world = World(100 + seed)
    world.latest, world.ends = False, None
    whole = min(world.edge(name) for name in world.events)
    # "completed" counts a unit from the day after its window's last day on.
    for trend, span, late in (("cumulative", "all", 0), ("completed", "three", 1)):
        metrics = [incr.mean(f"{kind}_{span}") for kind in KINDS]
        data = world.exposures(con, measures)
        series = incr.analyze(data, control="a", metrics=metrics, trend=trend).rows
        for day in (whole - late * DAY, whole - 2 * DAY):
            ends = world.exposures(con, measures, observed_through=day)
            for row in incr.analyze(ends, control="a", metrics=metrics).rows:
                if row.control is None:
                    continue
                key = row.metric, day + late * DAY
                (shown,) = (one for one in series if (one.metric, one.date) == key)
                for name in ("n_control", "n_treatment", "control", "treatment", "diff"):
                    assert getattr(shown, name) == pytest.approx(getattr(row, name)), key


@pytest.mark.parametrize("seed", seeds(*range(4), cloud=(1,)))
def test_who_took_up_in_time_is_what_plain_python_reads(seed, con):
    """From the instant of exposure, in days of 24 hours; only units whose time to do so is over."""
    world, days = World(200 + seed), [None, 2][seed % 2]
    data = world.exposures(
        con, lambda buys, views: {"took": measure.occurred(views), "n": measure.count(buys)}
    )
    design = incr.Encouragement(uptake="took", uptake_days=days)
    rows = data.units(incr.Spec(control="a", design=design)).to_polars()
    edge, want = world.edge("views"), {}
    for unit, (at, _start, _whole) in world.enrolled().items():
        exposed = world.day("log", at)
        dated = world.dated["views"] or world.dated["log"]
        if exposed + DAY * ((days or dated) - dated) > edge:  # a date's last day is one
            continue
        times = [ts for who, ts, *_rest in world.events["views"] if who == unit and ts is not None]
        times = [ts for ts in times if not world.before("views", ts, at)]
        shown = [world.day("views", ts) for ts in times]
        if days is None:
            within = [day <= edge for day in shown]
        elif dated:
            within = [(day - exposed).days < days for day in shown]
        else:
            within = [ts < at + DAY * days for ts in times]
        want[unit] = float(any(within))
    assert dict(rows.select("unit", "took").iter_rows()) == want
    assert (rows["taken_day"].is_not_null() == (rows["took"] == 1.0)).all()
    summary = incr.summarize(data, control="a", metrics=[incr.mean("n")], design=design)
    used = sum(held.n for at, held in summary.moments.items() if at.metric == "n")
    assert used == len(want)  # and whose time is not over counts for no outcome either
