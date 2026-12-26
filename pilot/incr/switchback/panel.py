"""A table of switchback rows, or of timed events, reduced to exact period values (§1, §6, §7).

One pass over arrays: every row gets the number of its unit, cycle, period and step, and a value
is placed or added there. A fault names the unit: in a switchback units are places, not people.
"""

import math
from collections.abc import Iterable, Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from difflib import get_close_matches
from fractions import Fraction
from numbers import Integral, Real
from typing import TYPE_CHECKING, NamedTuple

import narwhals as nw
import numpy as np

from incr.columns import missing, open_table
from incr.design import label
from incr.errors import hidden, refuse
from incr.metrics import Metric
from incr.numerics import exact
from incr.switchback.numeric import Exact, whole
from incr.switchback.types import Gap, Law, Panel, PeriodValues

if TYPE_CHECKING:
    from incr.switchback.schedule import Schedule

EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
TICK = timedelta(microseconds=1)
NANOSECONDS = {"s": 10**9, "ms": 10**6, "us": 10**3, "ns": 1}  # in one tick of a time column
CLOCKS = ("forecast_at", "assigned_at")


# Columns


def labels(column: nw.Series, role: str) -> tuple[list[str], np.ndarray]:
    """The distinct labels of a column as text, in order, and the place among them of each row."""
    if not len(column):
        return [], np.empty(0, np.int64)
    gone = missing(column)
    column = column.cast(nw.String) if column.dtype in (nw.Categorical, nw.Enum) else column
    values = [] if gone.any() else column.unique().to_list()
    texts = [label(value) for value in values]
    if gone.any() or not all(texts) or len(set(texts)) < len(texts):
        value = next((hidden(v) for v, text in zip(values, texts, strict=True) if not text), None)
        route = f"data with a label in every row of {column.name!r}"
        reason = f"every {role} needs a label of its own: a text or a whole number"
        refuse("invalid_labels", field=role, value=value, route=route, reason=reason)
    found = sorted(texts)
    codes = {text: code for code, text in enumerate(found)}
    places = [codes[text] for text in texts]
    return found, column.replace_strict(values, places, return_dtype=nw.Int64).to_numpy()


def numbered(column: nw.Series, role: str) -> np.ndarray:
    """A column of cycles, periods or steps: whole numbers without a gap in the column."""
    kind = column.dtype
    held = column.to_list() if kind == nw.Object else []
    whole_numbers = kind.is_integer() or (held and all(_counts(value) for value in held))
    if not whole_numbers or missing(column).any():
        route = f"data with a whole number in every row of {column.name!r}"
        reason = f"a {role} is a whole number, counted from 0"
        refuse("invalid_steps", field=role, value=str(kind), route=route, reason=reason)
    if kind == nw.UInt64 or held:
        # As Python's own, so that one past 64 bits is refused, not turned.
        return np.array(held or column.to_list())
    return column.to_numpy().astype(np.int64)


def _counts(value: object) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool)


def need(frame: nw.DataFrame, names: Iterable[str], field: str) -> None:
    """Refuse a table without one of the columns."""
    for name in names:
        if name not in frame.columns:
            route = f"{field} with a column {name!r}, or its own name for that column"
            details = {"columns": frame.columns}
            refuse("unknown_column", field=field, value=name, route=route, details=details)


# Which period and step a row belongs to


class Rows(NamedTuple):
    """The table's rows on the schedule: where each one lies, and the schedule itself."""

    law: Law
    units: tuple[str, ...]
    cycles: int
    arms: np.ndarray
    keep: np.ndarray | None  # the rows that count, by number; None: every one
    period: np.ndarray  # of each such row, its place among all periods
    step: np.ndarray  # and its step in it
    outside: tuple[int, int] | None  # events before the first step and after the last


def _ticks(times: nw.Series) -> tuple[np.ndarray, int] | None:
    """Instants since 1970 in UTC, and how many nanoseconds each count stands for; None when the
    column holds no times. One without a zone is in UTC.
    """
    kind = times.dtype
    if isinstance(kind, nw.Datetime):
        return times.cast(nw.Int64).to_numpy(), NANOSECONDS[kind.time_unit]
    held = times.to_list() if kind == nw.Unknown else []  # pandas with a zone narwhals cannot read
    if not held or not all(isinstance(time, datetime) for time in held):
        return None
    zoned = [time if time.tzinfo else time.replace(tzinfo=UTC) for time in held]
    return np.array([(t - EPOCH) // TICK * 1000 + getattr(t, "nanosecond", 0) for t in zoned]), 1


def _placed(times: nw.Series, schedule: "Schedule") -> tuple[np.ndarray, np.ndarray, tuple]:
    """The rows inside the calendar, the steps they fall in counted from its start, and how many
    rows lie before and after it (§1.3). Steps have one length in UTC, over a clock change too.
    """
    found = None if missing(times).any() else _ticks(times)
    if found is None:
        reason = "an event is placed by when it happened"
        value, route = str(times.dtype), f"data with a date and time in every row of {times.name!r}"
        refuse("invalid_times", field="time", value=value, route=route, reason=reason)
    (at, tick), law = found, schedule.law
    start = (law.first_step - EPOCH) // TICK * 1000
    length = law.step_length // TICK * 1000
    end = (law.ends(schedule.cycles) - EPOCH) // TICK * 1000
    early, late = at < -(-start // tick), at >= -(-end // tick)
    rows = np.flatnonzero(~(early | late))
    outside = int(early.sum()), int(late.sum())
    if len(at) and not len(rows):
        none_inside(outside)
    if tick > 1 and not (length % tick or start % tick):
        index = (at[rows] - start // tick) // (length // tick)
    else:
        index = np.array([(t * tick - start) // length for t in at[rows].tolist()], np.int64)
    return rows, index, outside


def none_inside(outside: tuple[int, int]) -> None:
    """Refuse events that all lie before the first step or after the last."""
    reason = "no event falls inside the schedule"
    route = "first_step=, step_length= and cycles= that cover the events"
    details = {"before": outside[0], "after": outside[1]}
    refuse("invalid_times", field="time", value=0, route=route, reason=reason, details=details)


def _rows(data: nw.DataFrame, schedule: "Schedule", folded: np.ndarray | None = None) -> Rows:
    """Every row placed on the schedule, the schedule itself read from the rows if there is no log."""
    law, keep, outside = schedule.law, None, None
    if law.first_step is not None:
        keep, index, outside = _placed(data[schedule.time], schedule)
        period, step = np.divmod(index, law.steps)
        cycle, period = np.divmod(period, law.periods)
        data = data[keep.tolist()]
    else:
        cycle, period, step = (
            numbered(data[name], role) if name in data.columns else np.zeros(len(data), np.int64)
            for role, name in schedule.places().items()
        )
    if schedule.arms is None:
        return _dense(data, schedule, cycle, period, step)
    return _logged(data, schedule, cycle, period, step, folded)._replace(keep=keep, outside=outside)


def _dense(
    data: nw.DataFrame, schedule: "Schedule", cycle: Sequence, period: Sequence, step: Sequence
) -> Rows:
    """Without a log: every step of every unit once, and the arms from the rows (§1.4)."""
    if not len(data):
        refuse("invalid_steps", field="data", value=0, route="data with a row for every step")
    units, unit = labels(data[schedule.unit], "unit")
    law, cycles = schedule.law, int(cycle.max()) + 1
    sizes = {"cycle": (cycle, cycles), "period": (period, law.periods), "step": (step, law.steps)}
    for role, (column, size) in sizes.items():
        found = np.unique(column)
        if len(found) != size or found[0] or found[-1] != size - 1:
            route = f"data with every {role} from 0 to {size - 1}, or a schedule with its log"
            reason = "numbers without a gap; only a log tells an absent row from an absent period"
            value = int(found[-1])
            refuse("invalid_steps", field=role, value=value, route=route, reason=reason)
    place = (unit * cycles + cycle) * law.periods + period
    each = np.bincount(
        place * law.steps + step, minlength=len(units) * cycles * law.periods * law.steps
    )
    if (each != 1).any():
        reason = "without a log, every unit needs one row for every step of every period"
        route = "data with one row per step, or a schedule with its log"
        details = {"repeated": int((each > 1).sum()), "absent": int((each == 0).sum())}
        value = len(data)
        refuse(
            "invalid_schedule",
            field="data",
            value=value,
            route=route,
            reason=reason,
            details=details,
        )
    names, arm = labels(data[schedule.arm], "arm")
    resolved = schedule.resolved(names)
    arms = np.empty(len(units) * cycles * law.periods, np.int8)
    codes = coded(names, resolved)[arm]
    arms[place] = codes
    if (arms[place] != codes).any():
        reason = "the steps of one period carry different arms"
        route = f"data with one arm in {schedule.arm!r} for all steps of a period"
        refuse("invalid_schedule", field="arm", value=schedule.arm, route=route, reason=reason)
    arms = arms.reshape(len(units), cycles, law.periods)
    check_quotas(resolved, arms)
    return Rows(resolved, tuple(units), cycles, arms, None, place, step, None)


def one_row_each(held: np.ndarray, keys: Sequence[str]) -> None:
    """Refuse numbered steps of several rows: a table of orders and a copied row look the same."""
    if repeated := int((held > 1).sum()):
        verb = "step has" if repeated == 1 else "steps have"
        reason = f"{repeated} {verb} more than one row, and rows are added up only by their time"
        route = (
            f"data grouped by {', '.join(keys)}: the sum of a value, the maximum of a conversion"
            "\n            or a Schedule with time=<the column of each row's own time>, "
            "and a law with first_step= and step_length="
        )
        value, details = int(held.sum()), {"repeated": repeated}
        refuse(
            "unmatched_rows", field="data", value=value, route=route, reason=reason, details=details
        )


def _logged(
    data: nw.DataFrame,
    schedule: "Schedule",
    cycle: Sequence,
    period: Sequence,
    step: Sequence,
    folded: np.ndarray | None,
) -> Rows:
    """With a log: rows may be absent, and each must fit the period it names (§1.4 rules 2, 3)."""
    law, units, cycles = schedule.law, schedule.units, schedule.cycles
    unit = on_roster(data[schedule.unit], units, "unmatched_rows", schedule.unit)
    sizes = {"cycle": (cycle, cycles), "period": (period, law.periods), "step": (step, law.steps)}
    for role, (column, size) in sizes.items():
        off = (column < 0) | (column >= size)
        if off.any():
            at = _first(off, unit, cycle, period, step)
            reason = f"{units[unit[at]]!r} has a row there, and the schedule numbers its {role}s 0 to {size - 1}"
            route = f"data with a {role} from 0 to {size - 1} in every row"
            value, details = int(column[at]), {"rows": int(off.sum())}
            refuse(
                "unmatched_rows",
                field=role,
                value=value,
                route=route,
                reason=reason,
                details=details,
            )
    place = (unit * cycles + cycle) * law.periods + period
    if schedule.arm in data.columns:
        shown, held = labels(data[schedule.arm], "arm")
        logged = [schedule.named.control, *schedule.named.treatments]
        codes = {name: code for code, name in enumerate(logged)}
        arm = np.array([codes.get(name, -1) for name in shown], np.int64)[held] if shown else held
        if (wrong := arm != schedule.arms.reshape(-1)[place]).any():
            at = _first(wrong, unit, cycle, period, step, held)
            has = logged[schedule.arms.reshape(-1)[place[at]]]
            where = f"cycle {cycle[at]}, period {period[at]}"
            stores = some([units[i] for i in np.unique(unit[wrong]).tolist()])
            reason = f"in rows of {stores}; {units[unit[at]]!r} was scheduled {has!r} in {where}"
            route = f"data without the column {schedule.arm!r}, or with the schedule's arms"
            value, details = shown[held[at]], {"rows": int(wrong.sum())}
            refuse(
                "unmatched_rows",
                field="arm",
                value=value,
                route=route,
                reason=reason,
                details=details,
            )
    if law.first_step is None:
        places = [*schedule.places().values(), schedule.arm]
        keys = [schedule.unit, *(name for name in places if name in data.columns)]
        one_row_each(np.bincount(place * law.steps + step, weights=folded), keys)
    return Rows(schedule.named, units, cycles, schedule.arms, None, place, step, None)


def _first(marked: np.ndarray, *keys: np.ndarray) -> int:
    """The marked row that comes first by the keys: a warehouse returns rows in any order."""
    rows = np.flatnonzero(marked)
    return int(rows[np.lexsort([key[rows] for key in reversed(keys)])[0]])


def on_roster(column: nw.Series, units: Sequence[object], code: str, field: str) -> np.ndarray:
    """The place of each row's unit among those of a schedule; one it lacks is refused by name,
    beside the names it has.
    """
    names, unit = labels(column, "unit")
    known = {label(name): place for place, name in enumerate(units)}
    if unknown := [name for name in names if name not in known]:
        near = get_close_matches(unknown[0], known, 1)
        has = some([*near, *(name for name in known if name not in near)])
        reason = "not in the schedule" + (f"; it has {near[0]!r}" if near else "")
        route = f"the labels of the schedule, which has {has}"
        details = {"unknown_units": len(unknown)}
        value = some(unknown) if unknown[1:] else unknown[0]
        refuse(code, field=field, value=value, route=route, reason=reason, details=details)
    return np.array([known[name] for name in names], np.int64)[unit] if names else unit


def some(names: Sequence[object]) -> str:
    """The first three names, and how many more there are."""
    more = f" and {len(names) - 3:,} more" if len(names) > 3 else ""
    return ", ".join(map(repr, names[:3])) + more


def coded(names: Sequence[str], law: Law) -> np.ndarray:
    """The code of each arm label: 0 for control, then the treatments in order (`Panel.arms`)."""
    codes = {arm: code for code, arm in enumerate((law.control, *law.treatments))}
    if unknown := [name for name in names if name not in codes]:
        reason = "the schedule holds an arm the law does not have"
        route = f"a law with the arms {names}, or the labels corrected"
        value = unknown[0]
        refuse("invalid_schedule", field="arm", value=value, route=route, reason=reason)
    return np.array([codes[name] for name in names], np.int8)


def check_quotas(law: Law, arms: np.ndarray) -> None:
    """Refuse a cycle without the law's number of periods of each treatment (§6)."""
    quota = law.treated_periods or ({law.treatments[0]: 1} if law.paired else {})
    for code, arm in enumerate(law.treatments, 1):
        wrong = (arms == code).sum(axis=2) != quota.get(arm, 0) if quota else np.zeros(1, bool)
        if wrong.any():
            unit, cycle = map(int, np.argwhere(wrong)[0])
            reason = f"every cycle has {quota[arm]} periods of {arm!r} under this law"
            details = {"cycles": int(wrong.sum()), "unit": unit, "cycle": cycle}
            route = "the arms that were run, or the law they were drawn from"
            refuse(
                "invalid_schedule",
                field="arm",
                value=arm,
                route=route,
                reason=reason,
                details=details,
            )


# From rows to period values


def _parsed(cell: object) -> Fraction:
    """A cell of a column of objects as an exact number, text that spells one included."""
    return Fraction(cell.strip()) if isinstance(cell, str) else exact(cell)


def _judged(column: nw.Series, gone: np.ndarray, use: str) -> None:
    """Refuse a column that holds something its use cannot take (§6, the table of kinds).

    `use` is "mean", "conversion", "event" for a conversion of timed events, or "joint" for a
    ratio's columns, an adjusted outcome and a forecast. A plain mean alone takes flags and text
    that spells a number, as today.
    """
    kind, name = column.dtype, column.name
    flags = kind == nw.Boolean
    if kind.is_float():
        values = column.to_numpy()
        fits, code = bool(np.isfinite(values[~gone]).all()), "missing_values"
    elif kind.is_integer() or flags or gone.all():
        fits, code = use != "joint" or not flags or bool(gone.all()), "not_numeric"
    elif kind == nw.Decimal:
        fits, code = use != "conversion", "not_numeric"
    else:
        cells = [cell for cell, absent in zip(column.to_list(), gone, strict=True) if not absent]
        fits, code = all(_fits(cell, use) for cell in cells), "not_numeric"
    if not fits:
        route = f"data with finite numbers in {name!r}"
        refuse(code, field="metrics", value=name, route=route, details={"type": str(kind)})


def _fits(cell: object, use: str) -> bool:
    if isinstance(cell, str) and use == "mean":
        try:
            return math.isfinite(float(cell))
        except ValueError:
            return False
    if isinstance(cell, bool | np.bool_):
        return use != "joint"
    if isinstance(cell, Decimal):
        return use != "conversion" and cell.is_finite()
    return isinstance(cell, Real) and math.isfinite(cell)


class Cells:
    """The table's values by period and step, each column read once (§1.2, §7)."""

    def __init__(self, data: nw.DataFrame, rows: Rows, schedule: "Schedule") -> None:
        law = schedule.law
        self.dated, self.logged = law.first_step is not None, schedule.arms is not None
        self.data, self.rows = data, rows
        self.shape = rows.arms.size, len(law.counted)
        counts = (rows.step >= law.counted.start) & (rows.step < law.counted.stop)
        self.counted = np.flatnonzero(counts)  # of the rows kept, those of a step that counts
        self.at = rows.period[self.counted], rows.step[self.counted] - law.counted.start
        self.present = np.zeros(self.shape, bool)
        self.present[self.at] = True
        self.columns: dict[str, tuple[nw.Series, np.ndarray]] = {}
        self.judged: set[tuple[str, str]] = set()

    def column(self, name: str) -> tuple[nw.Series, np.ndarray]:
        """A column's rows that are read, and which of them hold nothing."""
        if name not in self.columns:
            column = self.data[name]
            column = column if self.rows.keep is None else column[self.rows.keep.tolist()]
            if self.logged and not self.dated:  # under a log other steps are not even judged
                column = column[self.counted.tolist()]
            self.columns[name] = column, missing(column)
        return self.columns[name]

    def _counted(self, values: np.ndarray) -> np.ndarray:
        return values if self.logged and not self.dated else values[self.counted]

    def measured(self, name: str, *, zero: bool) -> np.ndarray:
        """Which steps have a value; with `zero`, one without a row has the value 0."""
        gone = self._counted(self.column(name)[1])
        found = self.present | ~self.present if zero else self.present.copy()
        period, step = self.at
        found[period[gone], step[gone]] = False
        return found

    def total(self, name: str, use: str) -> Exact:
        """The exact total of each period; for a conversion, 1 where any step has an event."""
        column, gone = self.column(name)
        if (name, use) not in self.judged:
            _judged(column, gone, "event" if self.dated and use == "conversion" else use)
            self.judged.add((name, use))
        found, shape = whole(column, gone, _parsed), self.rows.arms.shape
        if use == "conversion":
            events = found.values != 0
            ones = found.values[events] * found.unit.numerator == found.unit.denominator
            if not self.dated and not ones.all():
                route = f"data with True and False, or 1 and 0, in {name!r}"
                refuse("not_binary", field="metrics", value=name, route=route)
            (period, step), events = self.at, self._counted(events)
            held = np.zeros(self.shape, np.int8)
            held[period[events], step[events]] = 1
            return Exact(held.max(axis=1).reshape(shape).astype(object))
        values, grid = self._counted(found.values), np.zeros(self.shape, object)
        if self.dated:
            np.add.at(grid, self.at, values)
        else:
            grid[self.at] = values
        return Exact(grid.sum(axis=1).reshape(shape), found.unit)


def _measure(metric: Metric, cells: Cells, schedule: "Schedule") -> PeriodValues:
    """One metric's period values, and what each arm lacks of them (§1.2, §7)."""
    names = [metric.outcome, *filter(None, [metric.denominator])]
    use = "joint" if metric.kind == "ratio" or metric.adjusted else metric.kind
    known = PeriodValues(
        metric.name, metric.kind, None, covariate=next(iter(metric.covariates), None)
    )
    if schedule.arms is None:
        for name in names:
            if gone := int(cells.column(name)[1].sum()):
                reason = "without a log every step must have a value"
                route = "data with a value in every row, or a schedule with its log"
                details = {"rows": gone}
                refuse(
                    "missing_values",
                    field="metrics",
                    value=name,
                    route=route,
                    reason=reason,
                    details=details,
                )
    measured = [cells.measured(name, zero=metric.missing == "zero") for name in names]
    lacking = ~np.logical_and.reduce(measured)
    first = lacking.argmax(axis=1) + schedule.law.counted.start
    unobserved = unobserved_as(lacking.sum(axis=1), first, cells.rows.law, cells.rows.arms)
    if unobserved and len(cells.rows.law.treatments) == 1:
        return replace(known, unobserved=unobserved)  # unavailable as a whole: not even judged
    totals = [cells.total(name, use) for name in names]
    return replace(
        known,
        outcome=totals[0],
        denominator=totals[1] if totals[1:] else None,
        unobserved=unobserved,
    )


def unobserved_as(
    lacking: np.ndarray, first: np.ndarray, law: Law, arms: np.ndarray
) -> dict[str, Gap]:
    """By arm, how many steps that count lack a value, and the first of them; `lacking` and `first`
    have each period's own number of them and first."""
    found = {}
    for code, arm in enumerate((law.control, *law.treatments)) if lacking.any() else ():
        at = np.flatnonzero((lacking > 0) & (arms.reshape(-1) == code))
        if len(at):
            unit, cycle, period = map(int, np.unravel_index(at[0], arms.shape))
            found[arm] = Gap(int(lacking[at].sum()), unit, cycle, period, int(first[at[0]]))
    return found


def read_panel(
    frame: object,
    schedule: "Schedule",
    metrics: Iterable[Metric],
    folded: np.ndarray | None = None,
) -> Panel:
    """A table in memory as a Panel, forecasts not read yet; every fault of the data is refused.
    `folded`: how many rows of a warehouse each row stands for.
    """
    data, metrics = open_table(frame), tuple(metrics)
    if schedule.arms is None:
        need(data, [schedule.arm], "data")
    need(data, schedule.required(), "data")
    measured = {name: None for m in metrics for name in filter(None, (m.outcome, m.denominator))}
    need(data, measured, "data")
    rows = _rows(data, schedule, folded)
    cells = Cells(data, rows, schedule)
    measures = tuple(_measure(metric, cells, schedule) for metric in metrics)
    return Panel(rows.law, rows.units, rows.cycles, rows.arms, measures, rows.outside)


# Forecasts


def with_forecasts(panel: Panel, frame: object, schedule: "Schedule") -> Panel:
    """The panel with the forecast of every period, from the table or, where that lacks the
    column, from the log. They are read last, as today (§3.2).
    """
    wanted = dict.fromkeys(m.covariate for m in panel.measures if m.covariate)
    if not wanted:
        return panel
    data = open_table(frame)
    log = None if schedule.log is None else open_table(schedule.log, "log")
    found = {name: _forecast(name, data, log, schedule, panel) for name in wanted}
    measures = (
        replace(m, forecast=found[m.covariate][0], unforecast=found[m.covariate][1])
        if m.covariate
        else m
        for m in panel.measures
    )
    return replace(panel, measures=tuple(measures))


def _forecast(
    name: str, data: nw.DataFrame, log: nw.DataFrame | None, schedule: "Schedule", panel: Panel
) -> tuple[Exact, np.ndarray]:
    """One forecast by period, and which periods lack it."""
    if name not in data.columns and log is not None and name in log.columns:
        table, place = log, schedule.log_places(log)
    else:
        need(data, [name], "data")
        rows = _rows(data, schedule)
        table = data if rows.keep is None else data[rows.keep.tolist()]
        place = rows.period
    need(table, CLOCKS, "data")
    check_clocks(*(table[clock] for clock in CLOCKS))
    column, gone = table[name], missing(table[name])
    _judged(column, gone, "joint")
    held = whole(column, gone)
    values, absent = np.zeros(panel.arms.size, object), np.ones(panel.arms.size, bool)
    values[place], absent[place] = held.values, gone
    if (values[place] != held.values).any() or (absent[place] != gone).any():
        reason = "a period has one forecast, the same on all its rows"
        route = f"data with one value of {name!r} per unit, cycle and period"
        refuse("invalid_forecast", field="covariate", value=name, route=route, reason=reason)
    shape = panel.arms.shape
    return Exact(values.reshape(shape), held.unit), absent.reshape(shape)


def check_clocks(made: nw.Series, assigned: nw.Series) -> None:
    """Refuse unless every forecast was made before the first assignment (§3.2)."""
    kinds = made.dtype, assigned.dtype
    timed = all(isinstance(kind, nw.Datetime) for kind in kinds)
    one_clock = all(kind == nw.Date for kind in kinds) or (
        timed and kinds[0].time_zone == kinds[1].time_zone
    )
    if not one_clock or missing(made).any() or missing(assigned).any():
        late_clocks(" and ".join(map(str, kinds)))
    if timed:  # in nanoseconds: a datetime would round them
        last, first = (
            tick * NANOSECONDS[kind.time_unit]
            for kind, tick in zip(
                kinds, (made.cast(nw.Int64).max(), assigned.cast(nw.Int64).min()), strict=True
            )
        )
    else:
        last, first = made.max(), assigned.min()
    if last >= first:
        late_clocks("not earlier")


def late_clocks(value: str) -> None:
    """Refuse forecasts whose two clocks do not show that they came first."""
    reason = f"every {CLOCKS[0]} must be earlier than the first {CLOCKS[1]}, and none missing"
    route = f"data with {CLOCKS[0]!r} and {CLOCKS[1]!r}, both dates or both times in one zone"
    refuse("invalid_forecast", field="covariate", value=value, route=route, reason=reason)
