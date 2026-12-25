"""A switchback dataframe reduced to a Panel: roles, schedule, calendar, values and forecasts.

Section numbers are those of pilot/switchback-method.md (§1, §6, §7). Rows are read through
narwhals as Python values, so polars, pandas and pyarrow frames take one path.
"""

import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from fractions import Fraction
from itertools import product, repeat

import narwhals as nw

from incr.switchback import declare
from incr.switchback.declare import Spec, SwitchbackAssignment, SwitchbackObservationSchedule, no
from incr.switchback.numeric import exact
from incr.switchback.types import Grid, Law, Measure, Panel

EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
TICK = timedelta(microseconds=1)
INT64 = 2**63
NUMBERS = {bool: "bool", int: "int", float: "float", Decimal: "decimal", Fraction: "decimal"}
CLOCKS = ("forecast_at", "assigned_at")
Arms = dict[tuple[str, int, int], str]  # the arm of each unit, cycle and period
Steps = dict[tuple[str, int, int, int], Fraction | None]  # one column's value at each step


def eager(frame: object, name: str) -> nw.DataFrame:
    """The frame through narwhals; refused unless an eager dataframe with distinct columns."""
    try:
        return nw.from_native(frame, eager_only=True)
    except (TypeError, nw.exceptions.DuplicateError):
        reason = "it is not an eager dataframe with distinct column names"
        route = "pass a polars, pandas or pyarrow dataframe; collect a lazy frame first"
        no("frame", name, type(frame).__name__, reason, route)


def _column(data: nw.DataFrame, name: str) -> list:
    """A column as Python values, with None for null and NaN."""
    series = data[name]
    cells = zip(series.to_list(), series.is_null().to_list(), strict=True)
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


def _dense(keys: Sequence[tuple], reported: Sequence, periods: int, steps: int) -> tuple:
    """The dense route (§1.4): every step of every unit, cycle and period; arms from the rows.

    Gives the units in text order, the cycle count and the arm of each period.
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
    units = tuple(sorted({key[0] for key in keys}))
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


def _parsed(value: object) -> object:
    """Text that reads as a finite number, as its exact decimal value; anything else unchanged."""
    try:
        return Fraction(value) if isinstance(value, str) and math.isfinite(float(value)) else value
    except ValueError:
        return value


def _steps(
    data: nw.DataFrame,
    name: str,
    cells: Mapping[tuple, list[int]],
    *,
    flag: bool,
    route: str,
    text: bool,
) -> Steps:
    """The one reduction of raw rows: a column as one exact value per recorded step (§1.2, §1.3).

    The value is the total of the step's events, or with `flag` whether any is non-zero; None
    where an event is null (§7). `route` is "dense", "log" or "calendar"; only a calendar has
    several events in a step, and it rounds a step's float events once. With `text`, text that
    reads as numbers counts as numbers, as today's package takes it for a plain mean.
    """
    values, dtype = _column(data, name), data.schema[name]
    values = list(map(_parsed, values)) if text else values
    judged = [values[row] for rows in cells.values() for row in rows]
    kinds = {NUMBERS.get(type(value), "other") for value in judged if value is not None}
    typed = dtype.is_numeric() or isinstance(dtype, nw.Boolean | nw.Object | nw.Unknown)
    one_kind = len(kinds) == 1 and (flag or kinds != {"bool"}) if kinds else typed
    if "other" in kinds or (route == "calendar" and not one_kind):
        reason = "the column must hold numbers, or booleans for a conversion"
        no("value", name, str(dtype), reason, "convert the column to one numeric type")
    for value in judged:
        if value is None and route == "dense":
            reason = "an outcome is null where every step must be measured"
            no("missing_value", name, None, reason, "complete the data, or pass a schedule log")
        if _infinite(value) or (flag and route != "calendar" and value not in (None, 0, 1)):
            reason = "an outcome is infinite, or a conversion is not boolean or 0/1"
            no("value", name, value, reason, "remove infinite values; recode a conversion as 0/1")
    out: Steps = {}
    for key, rows in cells.items():
        events = [values[row] for row in rows]
        try:
            if None in events:
                out[key] = None
            elif flag:
                out[key] = Fraction(any(events))
            elif isinstance(events[0], float):
                out[key] = Fraction(math.fsum(events))
            else:
                out[key] = Fraction(sum(map(exact, events)))
                if route == "calendar" and kinds == {"int"} and not -INT64 <= out[key] < INT64:
                    raise OverflowError
        except OverflowError:
            reason = "the events of one step total past what the column's type holds"
            no("overflow", name, key, reason, "rescale the column or split the step's events")
    return out


def _measure(
    spec: Spec,
    read: Mapping[tuple[str, bool], Steps],
    units: Sequence[str],
    labels: Sequence,
    retained: range,
    forecast: Grid | None,
) -> Measure:
    """One metric's exact period values, and the arms with an unmeasured retained step (§7)."""
    counted = spec.kind == "conversion"
    columns = [read[spec.outcome, counted]]
    columns += [read[spec.denominator, False]] if spec.denominator else []
    fill = spec.missing == "zero" and spec.denominator is None
    grids = [[[[None] * len(row) for row in by_cycle] for by_cycle in labels] for _ in columns]
    unobserved: dict[str, tuple[int, tuple]] = {}
    for (u, unit), cycle in product(enumerate(units), range(len(labels[0]))):
        for position, arm in enumerate(labels[u][cycle]):
            totals, lost = [Fraction(0)] * len(columns), False
            for step in retained:
                key = (unit, cycle, position, step)
                absent = fill and key not in columns[0]
                values = [Fraction(0)] if absent else [column.get(key) for column in columns]
                if None in values:
                    count, first = unobserved.get(arm, (0, key))
                    unobserved[arm], lost = (count + 1, first), True
                else:
                    totals = [total + value for total, value in zip(totals, values, strict=True)]
            for grid, total in zip(grids, totals, strict=True):
                if not lost:
                    grid[u][cycle][position] = min(total, Fraction(1)) if counted else total
    return Measure(
        name=spec.name,
        kind=spec.kind,
        direction=spec.direction,
        outcome=grids[0],
        denominator=grids[1] if spec.denominator else None,
        forecast=forecast,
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
    made, assigned = (_column(table, name) for name in CLOCKS)
    kinds = [table.schema[name] for name in CLOCKS]
    dated = all(isinstance(kind, nw.Date) for kind in kinds)
    timed = all(isinstance(kind, nw.Datetime) for kind in kinds)
    one_clock = dated or (timed and kinds[0].time_zone == kinds[1].time_zone)
    if not made or None in made or None in assigned or not one_clock or max(made) >= min(assigned):
        reason = (
            "every forecast_at must precede the first assigned_at, both dates or both datetimes"
        )
        bad([str(kind) for kind in kinds], reason)
    position = _column(table, keys[2]) if len(keys) == 3 else repeat(0)
    rows = list(zip(_column(table, keys[0]), _column(table, keys[1]), position, strict=False))
    expected = set(product(units, range(cycles), range(periods)))
    whole = all(type(value) is int for row in rows for value in row[1:])
    if len(rows) != len(expected) or not whole or set(rows) != expected:
        bad(len(rows), "the table must hold one forecast per scheduled unit, cycle and period")
    grids = {}
    for name in columns:
        values = _column(table, name)
        kinds = {NUMBERS.get(type(value), "other") for value in values if value is not None}
        if kinds - {"int", "float", "decimal"} or any(map(_infinite, values)):
            bad(name, "a forecast column must hold finite numbers")
        cell = dict(zip(rows, map(exact, values), strict=True))
        grids[name] = [
            [[cell[unit, cycle, at] for at in range(periods)] for cycle in range(cycles)]
            for unit in units
        ]
    return grids


def panel(
    frame: object,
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
    forecasts: object,
) -> Panel:
    """The inputs of an analysis as a Panel, after every declaration and data refusal of §6.

    Refusals come in this order: frame kinds, declarations, roles, metrics, columns, then the
    data. Admission of the realized schedule (§2.2) is not judged here.
    """
    data = eager(frame, "frame")
    late = declare.labels_decide(assignment, identification)
    law = None if late else declare.law(assignment, identification)
    window, periods = assignment.window, assignment.periods_per_cycle
    dated, steps = assignment.calendar is not None, window.steps_per_period
    roles = {"unit": unit, "cycle": cycle, "period": period, "step": step, "group": group}
    roles["timestamp"] = timestamp
    _roles(assignment, schedule, roles)
    specs = declare.specs(metrics, schedule, forecasts=forecasts is not None)
    log = None if schedule is None else eager(schedule.assignments, "schedule")
    table = None if forecasts is None else eager(forecasts, "pre_assignment_forecasts")
    measured = list(dict.fromkeys(c for s in specs for c in (s.outcome, s.denominator) if c))
    _columns(data, log, roles, measured, dated=dated)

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
    if not dated and len(cells) != len(keys):
        code = "schedule" if log is None else "observation"
        reason = "a unit, cycle, period and step appears on more than one row"
        no(code, "frame", len(keys), reason, "keep one row per step")
    if log is None:
        units, cycles, arms = _dense(keys, reported, periods, steps)
    else:
        units, cycles = schedule.units, schedule.cycles
        arms = _logged(log, schedule, roles, periods)
        _reconcile(keys, reported, arms, steps)
        if not dated:  # only retained steps are read under a log
            cells = {key: at for key, at in cells.items() if key[3] in window.retained}
    labels = [[[arms[u, c, at] for at in range(periods)] for c in range(cycles)] for u in units]
    law = law or declare.law(assignment, identification, set(arms.values()))
    _quotas(law, units, labels)

    route = "calendar" if dated else "dense" if log is None else "log"
    joint = [spec for spec in specs if spec.kind != "mean" or spec.forecast]
    strict = {name for spec in joint for name in (spec.outcome, spec.denominator)}
    read: dict[tuple[str, bool], Steps] = {}
    for spec in specs:
        for name, flag in ((spec.outcome, spec.kind == "conversion"), (spec.denominator, False)):
            if name and (name, flag) not in read:
                text = not dated and name not in strict
                read[name, flag] = _steps(data, name, cells, flag=flag, route=route, text=text)
    wanted = list(dict.fromkeys(spec.forecast for spec in specs if spec.forecast))
    grids = _forecasts(table, wanted, roles, units, cycles, periods) if wanted else {}
    measures = (
        _measure(spec, read, units, labels, window.retained, grids.get(spec.forecast))
        for spec in specs
    )
    return Panel(
        law=law,
        units=tuple(units),
        cycles=cycles,
        labels=labels,
        measures=tuple(measures),
        washout_steps=window.washout_steps,
        observation_steps=window.observation_steps,
        carryover_order=window.carryover_order,
        burnout_steps=window.burnout_steps,
        events_outside=outside,
        assignment=assignment,
    )
