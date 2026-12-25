"""A switchback dataframe reduced to a Panel: roles, schedule, calendar, values and forecasts.

Section numbers are those of pilot/switchback-method.md (§1, §6, §7). Rows are read through
narwhals as Python values, so polars, pandas and pyarrow frames take one path. Three stages, in
the order today's refusals come: `declared` (no row read), `panel` (the data), `forecasts`.
"""

import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from fractions import Fraction
from itertools import product, repeat

import narwhals as nw
import numpy as np

from incr.switchback import declare
from incr.switchback.declare import Spec, SwitchbackAssignment, SwitchbackObservationSchedule, no
from incr.switchback.numeric import exact
from incr.switchback.types import Grid, Law, Measure, Panel

EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
TICK = timedelta(microseconds=1)
NANOSECONDS = {"s": 10**9, "ms": 10**6, "us": 10**3, "ns": 1}  # in one tick of a datetime column
INT64 = 2**63
# The value types each reading of a column takes as numbers (§1.1): the outcome of a plain mean,
# the outcome of a conversion, and a ratio's column or the outcome of a forecast-adjusted mean.
TAKES = {
    "mean": (bool, int, float, Decimal, Fraction),
    "flag": (bool, int, float, Fraction),
    "joint": (int, float, Decimal, Fraction),
}
EVENTS = (bool, int, float, Decimal)  # what a calendar's event column may hold, one kind at a time
CLOCKS = ("forecast_at", "assigned_at")
Arms = dict[tuple[str, int, int], str]  # the arm of each unit, cycle and period
Steps = dict[tuple[str, int, int, int], object]  # one column's value at each recorded step


def eager(frame: object, name: str) -> nw.DataFrame:
    """The frame through narwhals; refused unless an eager dataframe with distinct columns."""
    try:
        return nw.from_native(frame, eager_only=True)
    except (TypeError, nw.exceptions.DuplicateError):
        reason = "it is not an eager dataframe with distinct column names"
        route = "pass a polars, pandas or pyarrow dataframe; collect a lazy frame first"
        no("frame", name, type(frame).__name__, reason, route)


def _column(data: nw.DataFrame, name: str, *, raw: bool = False) -> list:
    """A column as Python values, with None for null and NaN.

    A numpy number in an object column is given as the Python number it holds, unless `raw`.
    """
    series = data[name]
    values = series.to_list()
    if not raw and isinstance(data.schema[name], nw.Object):
        values = [value.item() if isinstance(value, np.number) else value for value in values]
    cells = zip(values, series.is_null().to_list(), strict=True)
    return [None if gone or (isinstance(v, float) and math.isnan(v)) else v for v, gone in cells]


def _whole(data: nw.DataFrame, name: str, role: str) -> list[int]:
    """A cycle, period or step column, which holds exact integers: no boolean, float or null."""
    values = _column(data, name)
    bad = [value for value in values if type(value) is not int]
    if bad:
        reason = f"the {role} column {name!r} must hold whole numbers"
        no("domain", role, bad[:5], reason, "number cycles, periods and steps from 0 as integers")
    return values


def _labels(values: Sequence, role: str) -> None:
    """Refuse a unit or arm label that is null, empty or not text."""
    for value in values:
        if not isinstance(value, str) or not value:
            reason = f"a {role} label is null, empty or not text"
            no("labels", role, value, reason, f"give every row a non-empty text {role} label")


def _infinite(value: object) -> bool:
    if isinstance(value, Decimal):
        return not value.is_finite()
    return isinstance(value, float) and math.isinf(value)


def _roles(assignment: SwitchbackAssignment, schedule: object, roles: Mapping) -> None:
    """Refuse period, step and timestamp roles that do not fit the law or its calendar (§6)."""
    for role, name in roles.items():
        if name is not None and not isinstance(name, str):
            reason = f"{role} is given as the name of its column"
            no("columns", role, name, reason, f"pass {role} as text, such as {role}='{role}'")
    period, step, stamp = roles["period"], roles["step"], roles["timestamp"]
    dated, coin = assignment.calendar is not None, assignment.sequence.scheme == "bernoulli_window"
    stepped = dated or (coin and assignment.window.steps_per_period == 1)
    faults = (
        ("timestamp", dated and stamp is None, "a calendar places events by a timestamp column"),
        ("timestamp", not dated and stamp is not None, "a timestamp needs a declared calendar"),
        ("step", dated and step is not None, "a calendar sets each event's step: drop step"),
        ("period", period is None and not coin, "only a coin per window may omit period"),
        ("step", step is None and not stepped, "only a one-step window may omit step"),
    )
    for role, fault, reason in faults:
        if fault:
            route = "pass step and period columns, or a calendar with a timestamp column"
            no("columns", role, roles[role], reason, route)
    if dated and schedule is None:
        reason = "a calendar places events against the assignment log"
        no("observation_schedule", "schedule", None, reason, "pass schedule=, drawn or logged")


def _columns(
    data: nw.DataFrame,
    log: nw.DataFrame | None,
    roles: Mapping[str, str | None],
    measured: Sequence[str],
    *,
    dated: bool,
) -> None:
    """Refuse a role or metric column that is absent, shared by two roles or read by a metric."""
    named = {role: name for role, name in roles.items() if name is not None}
    overlap = sorted(set(measured) & set(named.values()))
    if overlap or len(set(named.values())) != len(named):
        reason = "every role needs its own column, and no metric may read a role column"
        no("columns", "roles", overlap or named, reason, "name a separate column for each")
    keys = ("unit", "timestamp") if dated else ("unit", "cycle", "period", "step")
    keys += () if log is not None else ("group",)
    needed = {"frame": [named[role] for role in keys if role in named] + list(measured)}
    if log is not None:
        needed["schedule"] = [named[r] for r in ("unit", "cycle", "period", "group") if r in named]
    for name, frame in (("frame", data), ("schedule", log)):
        absent = [column for column in needed.get(name, ()) if column not in frame.columns]
        if absent:
            route = f"the columns present are {frame.columns}"
            no("columns", name, absent, "these declared columns are absent", route)


def _place(
    data: nw.DataFrame, name: str, assignment: SwitchbackAssignment, cycles: int
) -> tuple[list[tuple[int, int, int] | None], tuple[int, int]]:
    """Each event's cycle, period and step on the calendar, None outside the horizon (§1.3).

    The grid is fixed-length in UTC; a time without a zone is UTC. Also the events before the
    start and after the end.
    """
    times, kind = _column(data, name), data.schema[name]
    stamped = all(isinstance(time, datetime) for time in times if time is not None)
    if not isinstance(kind, nw.Datetime | nw.Unknown) or not stamped or None in times:
        reason = "the timestamp column must hold a date and time on every event"
        no("event_times", name, str(kind), reason, "pass a datetime column without nulls")
    steps, periods = assignment.window.steps_per_period, assignment.periods_per_cycle
    start, width = (assignment.calendar.start - EPOCH) // TICK, assignment.calendar.step // TICK
    end = (declare.horizon(assignment, cycles) - EPOCH) // TICK
    ticks = [
        ((time if time.tzinfo else time.replace(tzinfo=UTC)) - EPOCH) // TICK for time in times
    ]
    placed = []
    for tick in ticks:
        index = (tick - start) // width
        place = (index // (steps * periods), index // steps % periods, index % steps)
        placed.append(place if start <= tick < end else None)
    outside = sum(tick < start for tick in ticks), sum(tick >= end for tick in ticks)
    if times and sum(outside) == len(times):
        reason = "no event falls inside the calendar's horizon"
        no("event_times", name, outside, reason, "check the calendar start, step and cycles")
    return placed, outside


def _dense(
    keys: Sequence[tuple],
    reported: Sequence,
    periods: int,
    steps: int,
    distinct: int,
    on_cycles: Callable[[int], None],
) -> tuple:
    """The dense route (§1.4): every step of every unit, cycle and period once; arms from the rows.

    Gives the units in text order, the cycle count and the arm of each period. `distinct` is
    the number of different keys. `on_cycles` is called with the cycle count once the cycles,
    periods and steps are known to be whole.
    """
    if not keys:
        no("domain", "frame", 0, "the panel has no rows", "pass a row for every scheduled step")
    _labels([key[0] for key in keys], "unit")
    _labels(reported, "group")
    cycles = max(key[1] for key in keys) + 1
    for at, (role, size) in enumerate((("cycle", cycles), ("period", periods), ("step", steps)), 1):
        seen = {key[at] for key in keys}
        if seen != set(range(size)):
            route = "number them from 0 without gaps; only a schedule log allows absent rows"
            no("domain", role, sorted(seen), f"{role}s must be exactly 0..{size - 1}", route)
    on_cycles(cycles)
    units = tuple(sorted({key[0] for key in keys}))
    if distinct != len(keys):
        reason = "a unit, cycle, period and step appears on more than one row"
        no("schedule", "frame", len(keys), reason, "keep one row per step")
    if len(keys) != len(units) * cycles * periods * steps:
        reason = "a unit lacks a row for some cycle, period and step"
        no("schedule", "frame", len(keys), reason, "supply every step, or pass a schedule log")
    arms: Arms = {}
    for key, arm in zip(keys, reported, strict=True):
        if arms.setdefault(key[:3], arm) != arm:
            reason = "the steps of one period carry different arms"
            no("schedule", "group", key[:3], reason, "give every step of a period its arm")
    return units, cycles, arms


def _logged(
    log: nw.DataFrame,
    schedule: SwitchbackObservationSchedule,
    roles: Mapping[str, str | None],
    periods: int,
) -> Arms:
    """The arm of every declared unit, cycle and period, from the log (§1.4 rule 1)."""
    position = _whole(log, roles["period"], "period") if roles["period"] else repeat(0)
    cycle, logged = _whole(log, roles["cycle"], "cycle"), _column(log, roles["group"])
    roster, arms = set(schedule.units), {}
    for *key, arm in zip(_column(log, roles["unit"]), cycle, position, logged, strict=False):
        if not isinstance(key[0], str):
            reason = "unit labels in the log must be text"
            no("labels", "unit", key[0], reason, "convert unit ids to text in the log and the data")
        inside = key[0] in roster and 0 <= key[1] < schedule.cycles and 0 <= key[2] < periods
        if not inside or tuple(key) in arms:
            reason = "the log repeats a period or leaves the declared roster, cycles or periods"
            no("schedule", "schedule", key, reason, "log one arm per declared unit, cycle, period")
        arms[tuple(key)] = arm
    for key in product(schedule.units, range(schedule.cycles), range(periods)):
        if arms.get(key) is None:
            reason = "the log has no arm for a declared period"
            no("assignment_unrecorded", "schedule", key, reason, "log an arm for every period")
    _labels(list(arms.values()), "group")
    return arms


def _reconcile(keys: Sequence[tuple], reported: Sequence | None, arms: Arms, steps: int) -> None:
    """Refuse a response off the log, or one naming another arm than the log (§1.4 rules 2-3)."""
    for row, key in enumerate(keys):
        logged = arms.get(key[:3]) if 0 <= key[3] < steps else None
        if logged is None:
            reason = "a response lies off the logged schedule or the step range"
            no("observation", "frame", key, reason, "keep responses of logged units and periods")
        if reported is not None and reported[row] != logged:
            reason = f"a response names another arm than the log's {logged!r}"
            no("observation", "group", (key, reported[row]), reason, "drop or correct the label")


def _quotas(law: Law, units: Sequence[str], labels: Sequence) -> None:
    """Refuse a label outside the law's arms, or a cycle without the law's count of each arm."""
    arms = {law.control, *law.treatments}
    coin = law.scheme == "bernoulli_window"
    quota = law.treated_periods or ({} if coin else {law.treatments[0]: 1})
    for unit, by_cycle in zip(units, labels, strict=True):
        for cycle, row in enumerate(by_cycle):
            if not arms.issuperset(row) or any(row.count(arm) != m for arm, m in quota.items()):
                reason = f"a cycle must hold the arms {sorted(arms)} with treated periods {quota}"
                route = "correct the labels, or declare the law and arms that were run"
                no("schedule", "group", (unit, cycle, tuple(row)), reason, route)


def _recorded(data: nw.DataFrame, name: str, cells: Mapping[tuple, list[int]]) -> Steps:
    """Off a calendar: a column's one value at each recorded step, as given."""
    values = _column(data, name)
    return {key: values[rows[0]] for key, rows in cells.items()}


def _combined(
    data: nw.DataFrame, name: str, cells: Mapping[tuple, list[int]], *, flag: bool
) -> Steps:
    """On a calendar: the events of each step as one value, None where an event is null (§1.3).

    The column holds one kind of value: integers, floats, decimals, or booleans for a
    conversion. Integers and decimals add exactly and floats are added and rounded once; with
    `flag` the value is whether any event is non-zero. Every event inside the horizon is judged.
    """
    values, dtype = _column(data, name, raw=True), data.schema[name]
    events = {key: [values[row] for row in rows] for key, rows in cells.items()}
    present = [value for step in events.values() for value in step if value is not None]
    kinds = {next((kind for kind in EVENTS if isinstance(v, kind)), None) for v in present}
    typed = dtype.is_numeric() or isinstance(dtype, nw.Boolean | nw.Object | nw.Unknown)
    one_kind = len(kinds) == 1 and None not in kinds and (flag or kinds != {bool})
    if not (one_kind if kinds else typed):
        reason = "an event column holds numbers of one kind, or booleans for a conversion"
        no("value", name, str(dtype), reason, "convert the column to one numeric type")
    if any(map(_infinite, present)):
        no("value", name, "infinite", "an event value is infinite", "remove infinite values")
    out: Steps = {}
    for key, step in events.items():
        try:
            if None in step:
                out[key] = None
            elif flag or kinds == {float}:
                out[key] = any(step) if flag else math.fsum(step)
            else:
                out[key] = sum(map(Fraction, step))
                if kinds == {int} and not -INT64 <= out[key] < INT64:
                    raise OverflowError
        except OverflowError:
            reason = "the events of one step total past what the column's type holds"
            no("overflow", name, key, reason, "rescale the column or split the step's events")
    return out


def _plain(value: object) -> object:
    """Text that reads as a finite number as that number, and a numpy boolean as a boolean."""
    if isinstance(value, np.bool_):
        return bool(value)
    try:
        return Fraction(value) if isinstance(value, str) and math.isfinite(float(value)) else value
    except ValueError:
        return value


def _numbers(recorded: Steps, reading: str, name: str) -> dict[tuple, Fraction | None]:
    """A column's recorded values as exact numbers under one reading (§1.1); a null stays None.

    A plain mean takes numbers, booleans and text that reads as a finite number, which today's
    package takes too. A conversion takes booleans and the numbers 0 and 1, never a decimal. A
    ratio's column and a forecast-adjusted outcome take numbers only. Any other value refuses,
    and so does an infinite one.
    """
    values = list(recorded.values())
    if reading == "mean" and not {*map(type, values)} <= {*TAKES[reading], type(None)}:
        values = list(map(_plain, values))
    for value in values:
        fits = type(value) in TAKES[reading] and not _infinite(value)
        if value is not None and not (fits and (reading != "flag" or value in (0, 1))):
            reason = {
                "mean": "a mean's outcome must be a finite number",
                "flag": "a conversion's outcome must be boolean or the number 0 or 1",
                "joint": "a ratio's columns and an adjusted outcome must be finite numbers",
            }[reading]
            no("value", name, value, reason, "convert the column to finite numbers of that kind")
    return dict(zip(recorded, map(exact, values), strict=True))


def _periods(units: Sequence[str], labels: Sequence) -> Iterator[tuple[int, str, int, int, str]]:
    """Every period as its unit's index and label, its cycle, its position and its arm."""
    for u, unit in enumerate(units):
        for cycle, row in enumerate(labels[u]):
            for position, arm in enumerate(row):
                yield u, unit, cycle, position, arm


def _measure(
    spec: Spec,
    recorded: Mapping[tuple[str, bool], Steps],
    numbers: Callable[[str, str], Mapping[tuple, Fraction | None]],
    panel: Panel,
    labels: Sequence,
    retained: range,
    *,
    dense: bool,
) -> Measure:
    """One metric's exact period values (§1.2) and its arms with an unmeasured retained step (§7).

    The one reduction of recorded steps to period values. Under a log a retained step is
    unmeasured when it is null, or absent unless the metric counts an absent step as zero; on
    the dense route a null refuses. A two-arm metric with an unmeasured step is unavailable as
    a whole, so its values are neither judged nor kept.
    """
    counted, joint = spec.kind == "conversion", spec.kind == "ratio" or spec.forecast is not None
    reading = "flag" if counted else "joint" if joint else "mean"
    names = [spec.outcome, *([spec.denominator] if spec.denominator else [])]
    raw = [recorded[name, counted] for name in names]
    zero = Fraction(0) if spec.missing == "zero" and not spec.denominator else None
    unobserved: dict[str, tuple[int, tuple]] = {}
    if dense and any(None in column.values() for column in raw):
        reason = "an outcome is null where every step must be measured"
        no("missing_value", spec.name, None, reason, "complete the data, or pass a schedule log")
    if not dense:
        for _, unit, cycle, position, arm in _periods(panel.units, labels):
            for key in ((unit, cycle, position, step) for step in retained):
                if any(column.get(key, zero) is None for column in raw):
                    count, first = unobserved.get(arm, (0, key))
                    unobserved[arm] = (count + 1, first)
    grids = [[[[None] * len(row) for row in by_cycle] for by_cycle in labels] for _ in names]
    if not unobserved or len(panel.law.treatments) > 1:
        columns = [numbers(name, reading) for name in names]
        for u, unit, cycle, position, _ in _periods(panel.units, labels):
            keys = [(unit, cycle, position, step) for step in retained]
            steps = [[column.get(key, zero) for key in keys] for column in columns]
            if not any(None in values for values in steps):
                for grid, values in zip(grids, steps, strict=True):
                    total = sum(values, Fraction(0))
                    grid[u][cycle][position] = min(total, Fraction(1)) if counted else total
    return Measure(
        name=spec.name,
        kind=spec.kind,
        direction=spec.direction,
        outcome=grids[0],
        denominator=grids[1] if spec.denominator else None,
        forecast=() if spec.forecast else None,
        forecast_column=spec.forecast,
        unobserved=unobserved,
    )


def _forecasts(
    table: nw.DataFrame,
    columns: Sequence[str],
    roles: Mapping[str, str | None],
    units: Sequence[str],
    cycles: int,
    periods: int,
) -> dict[str, Grid]:
    """Each forecast column as a grid over unit, cycle and period; None where it is missing.

    The table holds one row per scheduled period, made before the first assignment (§3.2).
    """

    def bad(value: object, reason: str) -> None:
        route = (
            "pass one row per unit, cycle and period with forecast_at, assigned_at and the "
            "finite forecast columns, every forecast made before the first assignment"
        )
        no("forecast", "pre_assignment_forecasts", value, reason, route)

    keys = [roles[role] for role in ("unit", "cycle", "period") if roles[role]]
    needed = [*keys, *CLOCKS, *columns]
    if len(set(needed)) != len(needed) or not set(needed) <= set(table.columns):
        bad(table.columns, "the table lacks its key, clock or forecast columns")
    kinds = [table.schema[name] for name in CLOCKS]
    dated = all(isinstance(kind, nw.Date) for kind in kinds)
    timed = all(isinstance(kind, nw.Datetime) for kind in kinds)
    one_clock = dated or (timed and kinds[0].time_zone == kinds[1].time_zone)
    if not len(table) or any(table[name].null_count() for name in CLOCKS) or not one_clock:
        bad(list(map(str, kinds)), "forecast_at and assigned_at are both dates or both datetimes")
    if dated:
        made, assigned = (_column(table, name) for name in CLOCKS)
    else:  # in the columns' own ticks, as whole nanoseconds: a datetime object would round them
        made, assigned = (
            [tick * NANOSECONDS[kind.time_unit] for tick in table[name].cast(nw.Int64).to_list()]
            for name, kind in zip(CLOCKS, kinds, strict=True)
        )
    if max(made) >= min(assigned):
        bad(list(map(str, kinds)), "every forecast_at must precede the first assigned_at")
    position = _column(table, keys[2]) if len(keys) == 3 else repeat(0)
    rows = list(zip(_column(table, keys[0]), _column(table, keys[1]), position, strict=False))
    expected = set(product(units, range(cycles), range(periods)))
    whole = all(type(value) is int for row in rows for value in row[1:])
    if len(rows) != len(expected) or not whole or set(rows) != expected:
        bad(len(rows), "the table must hold one forecast per scheduled unit, cycle and period")
    grids = {}
    for name in columns:
        values = _column(table, name)
        numeric = all(type(value) in TAKES["joint"] for value in values if value is not None)
        if not numeric or any(map(_infinite, values)):
            bad(name, "a forecast column must hold finite numbers")
        cell = dict(zip(rows, map(exact, values), strict=True))
        grids[name] = [
            [[cell[unit, cycle, at] for at in range(periods)] for cycle in range(cycles)]
            for unit in units
        ]
    return grids


def _panel(
    law: Law,
    units: Sequence[str],
    cycles: int,
    assignment: SwitchbackAssignment,
    outside: tuple[int, int] | None = None,
) -> Panel:
    """A panel of the law, the roster and the window, without labels or measures yet."""
    window = assignment.window
    return Panel(
        law=law,
        units=tuple(units),
        cycles=cycles,
        labels=(),
        measures=(),
        washout_steps=window.washout_steps,
        observation_steps=window.observation_steps,
        carryover_order=window.carryover_order,
        burnout_steps=window.burnout_steps,
        events_outside=outside,
        assignment=assignment,
    )


def declared(
    *,
    unit: str,
    cycle: str,
    group: str,
    period: str | None,
    step: str | None,
    timestamp: str | None,
    assignment: SwitchbackAssignment,
    identification: object,
    metrics: object,
    schedule: SwitchbackObservationSchedule | None,
    forecasts: bool,
) -> tuple[Panel, tuple[Spec, ...]]:
    """The panel of the declarations alone, with no unit and no value, and the metric specs.

    Everything judged before a row is read (§6): the law and its arms, the roles, the metrics.
    The plan and the contrast references are checked against this panel, so a fault in them is
    reported before a fault in the data. A coin per window whose allocation is omitted has an
    empty treatment label here, until the data names it. `forecasts` says whether a forecast
    table was passed.
    """
    law = declare.law(assignment, identification, [""])
    roles = {"unit": unit, "cycle": cycle, "period": period, "step": step, "group": group}
    _roles(assignment, schedule, roles | {"timestamp": timestamp})
    specs = declare.specs(metrics, schedule, forecasts=forecasts)
    measures = (
        Measure(spec.name, spec.kind, spec.direction, (), forecast_column=spec.forecast)
        for spec in specs
    )
    return replace(_panel(law, (), 0, assignment), measures=tuple(measures)), specs


def panel(
    frame: object,
    specs: Sequence[Spec],
    *,
    unit: str,
    cycle: str,
    group: str,
    period: str | None,
    step: str | None,
    timestamp: str | None,
    assignment: SwitchbackAssignment,
    identification: object,
    schedule: SwitchbackObservationSchedule | None,
    on_cycles: Callable[[int], None],
) -> Panel:
    """The data of an analysis as a Panel, after every data refusal of §6.

    `specs` and the keywords are those `declared` has judged. A forecast-adjusted metric holds
    an empty forecast until `forecasts` reads the table. Admission of the realized schedule
    (§2.2) is not judged here. `on_cycles` is called with the cycle count as soon as the keys
    fix it, where today's package judges a reference declared for a number of cycles: before
    duplicate or missing rows, arms and values without a log, and before values under one.
    """
    data = eager(frame, "frame")
    window, periods = assignment.window, assignment.periods_per_cycle
    dated, steps = assignment.calendar is not None, window.steps_per_period
    roles = {"unit": unit, "cycle": cycle, "period": period, "step": step, "group": group}
    log = None if schedule is None else eager(schedule.assignments, "schedule")
    measured = list(dict.fromkeys(c for s in specs for c in (s.outcome, s.denominator) if c))
    _columns(data, log, roles | {"timestamp": timestamp}, measured, dated=dated)

    rows, outside = range(len(data)), None
    keys = [_column(data, unit)]
    reported = _column(data, group) if group in data.columns else None
    if dated:
        placed, outside = _place(data, timestamp, assignment, schedule.cycles)
        rows = [row for row in rows if placed[row] is not None]
        keys = [(keys[0][row], *placed[row]) for row in rows]
        reported = reported and [reported[row] for row in rows]
    else:
        keys += [
            _whole(data, roles[r], r) if roles[r] else repeat(0)
            for r in ("cycle", "period", "step")
        ]
        keys = list(zip(*keys, strict=False))
    cells: dict[tuple, list[int]] = {}
    for row, key in zip(rows, keys, strict=True):
        cells.setdefault(key, []).append(row)
    if log is None:
        units, cycles, arms = _dense(keys, reported, periods, steps, len(cells), on_cycles)
    else:
        units, cycles = schedule.units, schedule.cycles
        arms = _logged(log, schedule, roles, periods)
        _reconcile(keys, reported, arms, steps)
        if not dated and len(cells) != len(keys):
            reason = "a logged unit, cycle, period and step appears on more than one row"
            no("observation", "frame", len(keys), reason, "keep one row per step")
        on_cycles(cycles)
        if not dated:  # only retained steps are read under a log
            cells = {key: at for key, at in cells.items() if key[3] in window.retained}
    labels = [[[arms[u, c, at] for at in range(periods)] for c in range(cycles)] for u in units]
    law = declare.law(assignment, identification, set(arms.values()))
    _quotas(law, units, labels)

    uses = {(c, s.kind == "conversion") for s in specs for c in (s.outcome, s.denominator) if c}
    recorded = {
        (name, flag): (
            _combined(data, name, cells, flag=flag) if dated else _recorded(data, name, cells)
        )
        for name, flag in sorted(uses)
    }
    judged: dict[tuple[str, str], Mapping] = {}

    def numbers(name: str, reading: str) -> Mapping[tuple, Fraction | None]:
        """A column under one reading, judged once and only when an available metric reads it."""
        if (name, reading) not in judged:
            judged[name, reading] = _numbers(recorded[name, reading == "flag"], reading, name)
        return judged[name, reading]

    made = _panel(law, units, cycles, assignment, outside)
    measures = (
        _measure(spec, recorded, numbers, made, labels, window.retained, dense=log is None)
        for spec in specs
    )
    return replace(made, labels=labels, measures=tuple(measures))


def forecasts(data: Panel, table: object, *, unit: str, cycle: str, period: str | None) -> Panel:
    """The panel with every period's forecast on its forecast-adjusted metrics (§3.2).

    The table is read last, as today: a fault in it is reported after the roster and the
    realized schedule are admitted.
    """
    wanted = list(dict.fromkeys(m.forecast_column for m in data.measures if m.forecast_column))
    if not wanted:
        return data
    roles = {"unit": unit, "cycle": cycle, "period": period}
    read = eager(table, "pre_assignment_forecasts")
    grids = _forecasts(read, wanted, roles, data.units, data.cycles, data.law.periods)
    measures = (
        replace(m, forecast=grids[m.forecast_column]) if m.forecast_column else m
        for m in data.measures
    )
    return replace(data, measures=tuple(measures))
