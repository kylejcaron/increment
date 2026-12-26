"""A switchback whose events, and perhaps log and roster, lie in a warehouse, as a Panel.

One statement reads them all, so all are from one moment, and returns a row per unit, per logged
period and per period with events: never the events themselves. What is checked, and in which
words, is what a table in memory is checked for. Section numbers are those of
pilot/features/sb_warehouse/method.md; that note calls the kept steps "retained".
"""

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from datetime import timedelta
from fractions import Fraction
from typing import NoReturn

import ibis
import numpy as np
import pyarrow as pa
from narwhals.dependencies import is_ibis_table

from incr.metrics import Metric
from incr.stored import check_table, connection, like, name_of, union
from incr.switchback.numeric import Exact, binary
from incr.switchback.panel import CLOCKS, late_clocks, need, unobserved_as
from incr.switchback.schedule import Schedule
from incr.switchback.types import Measure, Panel, refuse

MICROSECOND = timedelta(microseconds=1)
# The parts of the one result: what a row of it is about.
ROSTER, LOG, PERIODS, EVENTS, FORECASTS = range(5)
KEYS = {"unit": "string", "cycle": "int64", "period": "int64", "arm": "string"}


def query_panel(data: object, schedule: Schedule, metrics: Iterable[Metric]) -> Panel:
    """The panel of a warehouse's table under a schedule, forecasts included."""
    metrics = tuple(metrics)
    _check_tables(data, schedule)
    found = _Statement(data, schedule, metrics).run()
    schedule = found.schedule(schedule)
    place = found.places(schedule)
    measures = tuple(found.measure(metric, schedule, place) for metric in metrics)
    law, shape = schedule.named, schedule.arms.shape
    outside = found.outside if schedule.time is not None else None
    panel = Panel(law, schedule.units, shape[1], schedule.arms, measures, outside, found.source)
    return replace(panel, measures=tuple(found.forecast(m, schedule, place) for m in measures))


def _check_tables(data: object, schedule: Schedule) -> None:
    """Refuse a mix of tables that one statement cannot read."""
    if not is_ibis_table(data):
        reason = "the log or the units lie in a warehouse, and the data does not"
        route = "data=<the warehouse's table>, or a log and units in memory"
        refuse("unsupported", field="data", value=data, route=route, reason=reason)
    for name in ("log", "units"):
        value = getattr(schedule, name)
        if isinstance(value, str):  # a schedule read back from a file knows its tables by name
            reason = "a saved schedule holds the name of the table, not a connection to it"
            route = f"design=<the same Schedule with {name}=con.table({value!r})>"
            refuse("missing_option", field=name, value=value, route=route, reason=reason)
    if schedule.log is None and schedule.arms is None:
        reason = "events in a warehouse do not say which periods were run"
        route = "a Schedule with log=, units= and cycles="
        refuse("missing_option", field="log", value=None, route=route, reason=reason)
    given = {"data": data, "log": schedule.log, "units": schedule.units}
    stored = {name: table for name, table in given.items() if is_ibis_table(table)}
    for name, table in stored.items():
        check_table(name, table)
    connection(stored.values())


# The statement


# What a column may hold: its kinds, as Ibis names them, the words for them and the refusal's code.
LABELS = ("string",), "text", "invalid_labels"
PLACES = ("integer",), "whole numbers", "invalid_steps"
TIMES = ("timestamp",), "dates and times", "invalid_times"
VALUES = ("integer", "decimal", "boolean"), "whole numbers or decimals", "not_numeric"
FORECAST = ("integer", "decimal", "floating"), "numbers", "not_numeric"


def _holds(table: object, name: str, wanted: tuple[Sequence[str], str, str]) -> None:
    """Refuse a column whose type is not one that is wanted."""
    kind, (kinds, what, code) = table.schema()[name], wanted
    if any(getattr(kind, f"is_{one}")() for one in kinds):
        return
    route, reason = f"{name!r} cast to {what} in the table", f"it must hold {what}"
    if kind.is_floating():
        reason += ": a sum of floating-point numbers depends on the order of the rows"
    details = {"type": str(kind)}
    refuse(code, field="data", value=name, route=route, reason=reason, details=details)


class _Statement:
    """The query, built from the schemas alone: every fault they show is refused before it runs."""

    def __init__(self, data: object, schedule: Schedule, metrics: Sequence[Metric]) -> None:
        self.schedule, self.metrics, self.law = schedule, metrics, schedule.law
        self.log = schedule.log if is_ibis_table(schedule.log) else None
        self.units = schedule.units if is_ibis_table(schedule.units) else None
        self.values = list(
            dict.fromkeys(c for m in metrics for c in (m.outcome, m.denominator) if c)
        )
        covariates = list(dict.fromkeys(m.covariates[0] for m in metrics if m.covariates))
        logged = self.log.columns if self.log is not None else ()
        self.from_log = [name for name in covariates if name not in data.columns and name in logged]
        self.from_data = [name for name in covariates if name not in self.from_log]
        self.tables = {"data": data, "log": self.log, "units": self.units}
        self._check_schemas(data)
        self.data = data

    def _check_schemas(self, data: object) -> None:
        names = self.schedule
        if self.units is not None:
            need(self.units, [names.unit], "units")
            _holds(self.units, names.unit, LABELS)
        if self.log is not None:
            columns = [names.unit, names.arm, names.cycle, names.period]
            if self.law.periods == 1 and names.period not in self.log.columns:
                columns.pop()
            need(self.log, columns, "log")
            for name, wanted in zip(columns, (LABELS, LABELS, PLACES, PLACES), strict=False):
                _holds(self.log, name, wanted)
        need(data, [*names.required(), *self.values, *self.from_data], "data")
        wanted = {names.unit: LABELS, names.arm: LABELS}
        if names.time is not None:
            wanted[names.time] = TIMES
        else:
            wanted |= dict.fromkeys(names.places().values(), PLACES)
        for name in wanted.keys() & set(data.columns):
            _holds(data, name, wanted[name])
        for name in self.values:
            _holds(data, name, VALUES)
        for table, columns in ((self.log, self.from_log), (data, self.from_data)):
            for name in columns:
                _holds(table, name, FORECAST)
            if columns:
                need(table, CLOCKS, "data")
                self._check_clock_types(table)

    @staticmethod
    def _check_clock_types(table: object) -> None:
        kinds = [table.schema()[name] for name in CLOCKS]
        dated = all(kind.is_date() for kind in kinds)
        timed = all(kind.is_timestamp() for kind in kinds)
        if not dated and not (timed and kinds[0].timezone == kinds[1].timezone):
            late_clocks(" and ".join(map(str, kinds)))

    # The branches

    def _rows(self) -> object:
        """The rows that count, under names of our own: a column of the user's is never replaced."""
        data, schedule = self.data, self.schedule
        named = {f"v{i}": data[name] for i, name in enumerate(self.values)}
        named |= {f"f{i}": data[name] for i, name in enumerate(self.from_data)}
        named |= {"unit": data[schedule.unit]}
        if schedule.arm in data.columns:
            named["arm"] = data[schedule.arm]
        zero = ibis.literal(0, type="int64")
        if schedule.time is None:
            for role, name in schedule.places().items():
                named[role] = data[name].cast("int64") if name in data.columns else zero
            return data.select(**named)
        at, law = data[schedule.time], self.law
        early, late = self._edges(at)
        # Whole microseconds since the start, rounded down: no zone and no clock change enters.
        since = at.delta(like(law.first_step, at), unit="microsecond")
        rows = data.filter(~early & ~late).mutate(since=since).select(**named, since=since)
        index = rows.since // (law.step_length // MICROSECOND)
        period = index // law.steps
        return rows.mutate(
            step=(index % law.steps).cast("int64"),
            period=(period % law.periods).cast("int64"),
            cycle=(period // law.periods).cast("int64"),
        ).drop("since")

    def _edges(self, at: object) -> tuple:
        """Which events lie before the first step, and which after the last."""
        start, end = self.law.first_step, self.law.ends(self.schedule.cycles)
        return at < like(start, at), at >= like(end, at)

    def _periods(self) -> object:
        """By period with rows: for each metric its totals and which steps it has (§3.1)."""
        rows, keys = self._rows(), ["unit", "cycle", "period"]
        own = {"rows": rows.count()}
        for i in range(len(self.values)):
            value = rows[f"v{i}"]
            flag = value.type().is_boolean()
            number = value.cast("int64") if flag else value
            own |= {f"v{i}": number.sum(), f"gone{i}": value.isnull().any()}
            own[f"any{i}"] = ibis.ifelse(value if flag else value != 0, 1, 0).max()
        for i in range(len(self.from_data)):
            value = rows[f"f{i}"]
            own |= {f"low{i}": value.min(), f"high{i}": value.max()}
            own[f"lost{i}"] = value.isnull().sum()
        if "arm" in rows.columns:
            own |= {"first": rows.arm.min(), "last": rows.arm.max()}
            own["armless"] = rows.arm.isnull().sum()
        steps = rows.group_by([*keys, "step"]).aggregate(**own)
        counted = steps.step.between(self.law.counted.start, self.law.counted.stop - 1)
        found = {"n0": steps.step.min(), "n1": steps.step.max()}
        if "arm" in rows.columns:
            found |= {"arm": steps["first"].min(), "last": steps["last"].max()}
            found["n2"] = steps.armless.sum()
        for i in range(len(self.values)):
            found[f"total{i}"] = _text(steps[f"v{i}"].sum(where=counted))
            found[f"event{i}"] = _text(steps[f"any{i}"].max(where=counted))
        for i, metric in enumerate(self.metrics):
            names = [name for name in (metric.outcome, metric.denominator) if name]
            gone = ibis.or_(*(steps[f"gone{self.values.index(name)}"] for name in names))
            wanted = counted & (gone if metric.missing == "zero" else ~gone)
            listed = steps.step.cast("string").group_concat(",", where=wanted)
            whole = 0 if metric.missing == "zero" else len(self.law.counted)
            usual = wanted.sum() == whole
            found[f"steps{i}"] = ibis.ifelse(usual, ibis.null("string"), listed.coalesce(""))
        for i in range(len(self.from_data)):
            found[f"low{i}"] = _text(steps[f"low{i}"].min())
            found[f"high{i}"] = _text(steps[f"high{i}"].max())
            found[f"lost{i}"] = _text(steps[f"lost{i}"].sum())
            found[f"seen{i}"] = _text(steps.rows.sum())
        return steps.group_by(keys).aggregate(**found)

    @staticmethod
    def _clocks(table: object) -> object:
        """Of a table with forecasts, whether they were all made before the first assignment."""
        made, assigned = (table[name] for name in CLOCKS)
        return table.aggregate(
            n0=table.count(),
            n1=(made.isnull() | assigned.isnull()).sum(),
            n2=(made.max() >= assigned.min()).cast("int64"),
        ).mutate(part=FORECASTS)

    def run(self) -> "_Found":
        """Send the statement, and sort its rows by what they are about."""
        parts = [self._periods().mutate(part=PERIODS), self._events()]
        if self.units is not None:
            unit = self.units[self.schedule.unit]
            parts.append(self.units.select(unit=unit).mutate(part=ROSTER))
        if self.log is not None:
            names, log = self.schedule, self.log
            picked = {"unit": log[names.unit], "arm": log[names.arm]}
            picked["cycle"] = log[names.cycle].cast("int64")
            if names.period in log.columns:
                picked["period"] = log[names.period].cast("int64")
            picked |= {f"low{i}": _text(log[name]) for i, name in enumerate(self.from_log)}
            parts.append(log.select(**picked).mutate(part=LOG))
        for table, names in ((self.log, self.from_log), (self.data, self.from_data)):
            if names:
                parts.append(self._clocks(table))
        texts = {name for part in parts for name in part.columns} - {*KEYS, "part"}
        kinds = {"part": "int8", **KEYS}
        kinds |= {name: "int64" if name[0] == "n" else "string" for name in sorted(texts)}
        return _Found(union(parts, kinds).to_pyarrow(), self)

    def _events(self) -> object:
        """How many rows there are, and how many no schedule can place."""
        data, schedule = self.data, self.schedule
        found = {"n0": data.count()}
        if schedule.time is not None:
            at = data[schedule.time]
            early, late = self._edges(at)
            found |= {"n1": at.isnull().sum(), "n2": early.sum(), "n3": late.sum()}
        else:
            names = [name for name in schedule.places().values() if name in data.columns]
            found["n1"] = ibis.or_(*(data[name].isnull() for name in names)).sum()
        return data.aggregate(**found).mutate(part=EVENTS)


def _text(value: object) -> object:
    """A number as text, which holds every digit whatever its type."""
    return value.cast("string")


# What came back


@dataclass(frozen=True, slots=True, eq=False)
class _Found:
    """The statement's rows, sorted into parts, each read as the frame route reads its rows."""

    table: pa.Table
    asked: _Statement

    def part(self, which: int) -> pa.Table:
        return self.table.filter(pa.compute.equal(self.table["part"], which))

    @property
    def source(self) -> str:
        """The tables read and how many rows each had."""
        asked, sizes = self.asked, {"data": self.part(EVENTS)["n0"][0].as_py()}
        sizes |= {"log": len(self.part(LOG)), "units": len(self.part(ROSTER))}
        named = {name: table for name, table in asked.tables.items() if table is not None}
        return ", ".join(f"{name_of(table)} ({sizes[name]} rows)" for name, table in named.items())

    @property
    def outside(self) -> tuple[int, int]:
        """Events before the first step and after the last."""
        events = self.part(EVENTS)
        return events["n2"][0].as_py() or 0, events["n3"][0].as_py() or 0

    def schedule(self, given: Schedule) -> Schedule:
        """The schedule with its log and roster in memory, checked as any is."""
        changes = {}
        if self.asked.units is not None:
            units = self.part(ROSTER)["unit"].to_pylist()
            if None in units or "" in units:
                _refuse_unit("units")
            changes["units"] = units
        if self.asked.log is not None:
            log = self.part(LOG)
            roles = [role for role in KEYS if getattr(given, role) in self.asked.log.columns]
            changes["log"] = pa.table({getattr(given, role): log[role] for role in roles})
        elif changes:
            changes["log"] = given.arms
        return replace(given, **changes) if changes else given

    def places(self, schedule: Schedule) -> np.ndarray:
        """The place of each period with rows, every row being on the schedule (§7.4)."""
        events, periods = self.part(EVENTS), self.part(PERIODS)
        rows, astray = events["n0"][0].as_py(), events["n1"][0].as_py()
        if astray:
            field, code = ("time", "invalid_times") if schedule.time else ("cycle", "invalid_steps")
            route = "data without a null in the columns that place its rows"
            refuse(code, field=field, value=astray, route=route)
        if schedule.time and rows and sum(self.outside) == rows:
            reason = "no event falls inside the schedule"
            route = "a schedule that covers the events"
            told = dict(zip(("before", "after"), self.outside, strict=True))
            refuse("invalid_times", field="time", value=0, route=route, reason=reason, details=told)
        if periods["unit"].null_count:
            _refuse_unit("data")
        cycle, period = (periods[name].to_numpy() for name in ("cycle", "period"))
        known = {name: at for at, name in enumerate(schedule.units)}
        unit = np.array([known.get(name, -1) for name in periods["unit"].to_pylist()], np.int64)
        off = (unit < 0) | (cycle < 0) | (cycle >= schedule.cycles) | (period < 0)
        off |= period >= schedule.law.periods
        off |= (periods["n0"].to_numpy() < 0) | (periods["n1"].to_numpy() >= schedule.law.steps)
        if off.any():
            at = int(np.flatnonzero(off)[0])
            reason = "rows lie off the schedule: a unit, cycle, period or step it does not have"
            details = {"cycle": int(cycle[at]), "period": int(period[at])}
            route, code = "data with rows of scheduled units and periods only", "unmatched_rows"
            value = int(off.sum())
            refuse(code, field="data", value=value, route=route, reason=reason, details=details)
        place = (unit * schedule.cycles + cycle) * schedule.law.periods + period
        self._check_arms(schedule, periods, place)
        return place

    def _check_arms(self, schedule: Schedule, periods: pa.Table, place: np.ndarray) -> None:
        """Refuse rows that name another arm than the log, where they name one."""
        if "last" not in periods.column_names:
            return
        names = np.array([schedule.named.control, *schedule.named.treatments], object)
        logged = names[schedule.arms.reshape(-1)[place]]
        first, last = (np.array(periods[name].to_pylist(), object) for name in ("arm", "last"))
        wrong = (first != logged) | (last != logged) | (periods["n2"].to_numpy() > 0)
        if wrong.any():
            reason = "rows name another arm than the schedule gave their period"
            route = f"data without the column {schedule.arm!r}, or with the schedule's arms"
            value = int(wrong.sum())
            refuse("unmatched_rows", field="arm", value=value, route=route, reason=reason)

    def measure(self, metric: Metric, schedule: Schedule, place: np.ndarray) -> Measure:
        """One metric's exact period totals and what it lacks."""
        periods, at, arms = self.part(PERIODS), self.asked.metrics.index(metric), schedule.arms
        covariate = next(iter(metric.covariates), None)
        known = Measure(metric.name, metric.kind, None, covariate=covariate)
        counted, zero = schedule.law.counted, metric.missing == "zero"
        lacking = np.zeros(arms.size, np.int64) if zero else np.full(arms.size, len(counted))
        first = np.full(arms.size, counted.start)
        for where, text in zip(place.tolist(), periods[f"steps{at}"].to_pylist(), strict=True):
            held = {int(step) for step in text.split(",") if step} if text is not None else set()
            gone = held if zero else set() if text is None else set(counted) - held
            lacking[where], first[where] = len(gone), min(gone, default=counted.start)
        unobserved = unobserved_as(lacking, first, schedule.named, arms)
        if unobserved and len(schedule.named.treatments) == 1:
            return replace(known, unobserved=unobserved)
        names = [name for name in (metric.outcome, metric.denominator) if name]
        what = "event" if metric.kind == "conversion" else "total"
        columns = [periods[f"{what}{self.asked.values.index(name)}"] for name in names]
        totals = [_placed(_decimals(column.to_pylist()), place, arms.shape) for column in columns]
        below = totals[1] if totals[1:] else None
        return replace(known, outcome=totals[0], denominator=below, unobserved=unobserved)

    def forecast(self, measure: Measure, schedule: Schedule, place: np.ndarray) -> Measure:
        """The metric with its forecast, from the log or the data (§1.6)."""
        name = measure.covariate
        if name is None:
            return measure
        for clocks in self.part(FORECASTS).to_pylist():
            if not clocks["n0"] or clocks["n1"] or clocks["n2"]:
                late_clocks("not earlier")
        if name in self.asked.from_log:
            rows, at = self.part(LOG), self.asked.from_log.index(name)
            place = self._log_places(rows, schedule)
            low = rows[f"low{at}"].to_pylist()
        else:
            rows, at = self.part(PERIODS), self.asked.from_data.index(name)
            low, high = (rows[f"{end}{at}"].to_pylist() for end in ("low", "high"))
            lost, seen = (rows[f"{end}{at}"].to_pylist() for end in ("lost", "seen"))
            if low != high or any(l not in ("0", s) for l, s in zip(lost, seen, strict=True)):
                reason = "a period has one forecast, the same on all its rows"
                route, code = "one per period", "invalid_forecast"
                refuse(code, field="covariate", value=name, route=route, reason=reason)
        values = [None if text is None or text.lower() == "nan" else text for text in low]
        if any(text is not None and not math.isfinite(float(text)) for text in values):
            route = f"data with finite numbers in {name!r}"
            refuse("missing_values", field="covariate", value=name, route=route)
        table = self.asked.log if name in self.asked.from_log else self.asked.data
        if table.schema()[name].is_floating():  # its binary value, not the shortest text of it
            exact = binary(np.array([float(text or 0) for text in values]))
        else:
            exact = _decimals(values)
        absent = np.ones(schedule.arms.size, bool)
        absent[place] = [value is None for value in values]
        held = _placed(exact, place, schedule.arms.shape)
        return replace(measure, forecast=held, unforecast=absent.reshape(schedule.arms.shape))

    @staticmethod
    def _log_places(log: pa.Table, schedule: Schedule) -> np.ndarray:
        known = {name: at for at, name in enumerate(schedule.units)}
        unit = np.array([known[name] for name in log["unit"].to_pylist()], np.int64)
        period = log["period"].fill_null(0).to_numpy()
        return (unit * schedule.cycles + log["cycle"].to_numpy()) * schedule.law.periods + period


def _decimals(texts: Sequence[str | None]) -> Exact:
    """Whole and decimal numbers written out, 0 for a null."""
    parts = [(text or "0").partition(".")[::2] for text in texts]
    places = max((len(part) for _, part in parts), default=0)
    digits = [int(whole + part.ljust(places, "0")) for whole, part in parts]
    return Exact(np.array(digits, object), Fraction(1, 10**places))


def _placed(numbers: Exact, place: np.ndarray, shape: tuple) -> Exact:
    """Numbers at their periods, and 0 at every other."""
    grid = np.zeros(math.prod(shape), object)
    grid[place] = numbers.values
    return Exact(grid.reshape(shape), numbers.unit)


def _refuse_unit(field: str) -> NoReturn:
    reason, route = "every row needs a unit's label", f"{field} without a null or empty unit"
    refuse("invalid_labels", field=field, value=None, route=route, reason=reason)
