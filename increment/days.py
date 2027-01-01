"""A table with a row per unit and day: which days count for a unit, and its value over them or as of
each day.

Days are counted from a unit's exposure, whose day is day 0. A day's rows are the plain comparison of
the units that count on it, so no estimator knows of days. Section numbers are those of
docs/development/methods/days.md.
"""

import math
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date as Date
from datetime import datetime, time
from itertools import pairwise, product
from typing import NamedTuple, NoReturn

import narwhals as nw
import numpy as np

from increment.cells import NUMBERED, Day, Note, Reading, Row, Slice
from increment.columns import mending, missing
from increment.compare import mean_of, ratio_of
from increment.errors import SHOWN, IncrementError, OutOfRange, refuse
from increment.metrics import Metric, written
from increment.moments import Moments, exact_sum, mean
from increment.numerics import LOG_LARGEST, critical
from increment.spec import Spec

ISO = re.compile(r"\d{4}-\d{2}-\d{2}")
EPOCH = Date(1970, 1, 1).toordinal()
MOST_DAYS = 100_000  # 270 years: a number beyond is a date or a time written as one
LONGEST = 2**62  # days beyond which a window has no end, so that no sum passes the integers
EXACT = 2.0**53  # below it every whole number is a float, and so is a sum of them
ONE_IN = 10  # above one unit in so many left out for a window not over, a note says so (§10)
DAY_COLUMN = "'<a column of dates, whole numbers or labels such as d1, d2>'"
ZONED = "it has a time zone, and which day a moment belongs to depends on it"
# How people write a day, and a time after it. The month first where the day could be: a line that
# parses such text names every form that fits.
NUMBERS = ("%Y %m %d", "%m %d %Y", "%d %m %Y", "%m %d %y", "%d %m %y", "%y %m %d")
WRITTEN = [form.replace(" ", mark) for form, mark in product(NUMBERS, "/-.")]
WRITTEN += ["%b %d, %Y", "%B %d, %Y", "%b %d %Y", "%d %b %Y", "%d %B %Y", "%d-%b-%Y", "%d-%b-%y"]
CLOCKS = ("", " %H:%M", " %H:%M:%S", "T%H:%M", "T%H:%M:%S", " %I:%M %p", " %I:%M:%S %p")
# Why a window that starts after the day of entry has no row of a single calendar day.
LATER = "a window that starts after the day of entry has no value on a single day"
TRIED = 1000  # texts of a column that a form is tried on: enough to have a day past the twelfth


# The days of a table


class DayLine(NamedTuple):
    """A column of days as numbers on a line where a day is 1."""

    kind: str  # "dates", "numbers", or the text before the number of a label such as "d9"
    number: np.ndarray  # of each row
    text: Mapping[int, str]  # the label at each number, when days are labels


def read_line(column: nw.Series, role: str) -> DayLine:
    """A column without nulls as days; a time of day is dropped, so its whole day counts (§1.2). With
    a zone every time has to be midnight there, as only then nobody can take it for another day.
    """
    kind = column.dtype
    if kind == nw.Date or kind == nw.Datetime:
        if getattr(kind, "time_zone", None):
            if not _at_midnight(column):
                _refuse_zone(role, column.name)
            column = column.dt.replace_time_zone(None)
        dates = column.to_numpy().astype("datetime64[us]").astype("datetime64[D]")
        return DayLine("dates", dates.astype(np.int64), {})
    if kind.is_integer():
        number = column.to_numpy()
        if len(number) and number.max() > np.iinfo(np.int64).max:
            _refuse_days(role, column, "a day lies beyond the whole numbers")
        return DayLine("numbers", number.astype(np.int64), {})
    if kind.is_numeric():
        number = column.cast(nw.Float64).to_numpy()
        if not np.isfinite(number).all():
            route = f"data=<the table with a finite day in every row of {column.name!r}>"
            refuse("missing_values", field=role, value=column.name, route=route)
        return DayLine("numbers", number, {})
    values = column.unique().to_list()
    if values and all(isinstance(value, Date) for value in values):  # a timestamp is one too
        zoned = any(getattr(value, "tzinfo", None) for value in values)
        if zoned and any(value.time() != time() for value in values if isinstance(value, datetime)):
            _refuse_zone(role, column.name)
        name, places = "dates", [value.toordinal() - EPOCH for value in values]
    elif all(isinstance(value, str) for value in values):
        name, places = _read_text(values, role, column)
    else:
        _refuse_days(role, column, "it holds neither dates, numbers nor labels")
    text = {} if name == "dates" else dict(zip(places, values, strict=True))
    number = column.replace_strict(values, places, return_dtype=nw.Int64) if values else column
    return DayLine(name, number.to_numpy().astype(np.int64), text)


def _at_midnight(column: nw.Series) -> bool:
    """Whether every time of a column with a zone begins a day on the clock of that zone."""
    times = column.dt.replace_time_zone(None).to_numpy()
    return bool((times == times.astype("datetime64[D]")).all())


def entry_line(column: nw.Series, role: str = "exposed") -> DayLine:
    """The day each unit entered, for counting arms by day, of a column without nulls. A time with a
    zone counts on its day in UTC, as in a warehouse, unless all are midnight in their zone; a text on
    the day it begins with, and a part of a day as that day.
    """
    if getattr(column.dtype, "time_zone", None) and not _at_midnight(column):
        column = column.dt.convert_time_zone("UTC").dt.replace_time_zone(None)
    elif column.dtype == nw.String and len(column) and ISO.match(column[0]):
        column = column.str.slice(0, 10)
    line = read_line(column, role)
    # Within a time in seconds, say, an arm may be written at once.
    _check_counted(line, role, column)
    return line._replace(number=np.floor(line.number)) if line.number.dtype.kind == "f" else line


def entry_days(column: nw.Series) -> np.ndarray | None:
    """`entry_line` as numbers; None where the column does not tell a day of every unit: the arm sizes
    are then checked in all.
    """
    try:
        return None if missing(column).any() else entry_line(column).number
    except IncrementError:
        return None


def _read_text(values: list[str], role: str, column: nw.Series) -> tuple[str, list[int]]:
    """The place of every label, by the first rule that fits them all (§1.2)."""
    for rule in (_iso_day, _midnight):
        places = [rule(value) for value in values]
        if None not in places:
            return "dates", places
    parts = [NUMBERED.fullmatch(value) for value in values]
    if None in parts or len({part[1] for part in parts}) > 1:
        _refuse_text(role, column, values)
    places = [int(part[2]) for part in parts]
    if len({*places}) < len(places):
        _refuse_days(role, column, "two of its labels are the same day")
    return f"label {parts[0][1]}", places


def _iso_day(text: str) -> int | None:
    try:
        return Date.fromisoformat(text).toordinal() - EPOCH if ISO.fullmatch(text) else None
    except ValueError:
        return None


def _midnight(text: str) -> int | None:
    """The day of an ISO time at its first instant, on the clock that it is written in."""
    try:
        stamp = datetime.fromisoformat(text)
    except ValueError:
        return None
    whole = stamp.time() == time() and ("T" in text or " " in text)
    return stamp.toordinal() - EPOCH if whole else None


def _refuse_days(role: str, column: nw.Series, reason: str) -> NoReturn:
    route = f"{role}={DAY_COLUMN}"
    refuse("invalid_option", field=role, value=column.name, route=route, reason=reason)


def _refuse_text(role: str, column: nw.Series, values: Sequence[str]) -> NoReturn:
    """Refuse text that is no day as it stands, with one value and the line that parses them all."""
    name, change = column.name, _parsing(column.name, values)
    wrong = [text for text in values if _iso_day(text) is None and _midnight(text) is None]
    found = min(wrong or values)
    reason = "its text is neither ISO dates, such as 2025-03-01, nor one word with a number each"
    zoned = _zoned(values)
    if zoned:
        reason = ZONED if zoned == len(values) else "only some of its text names a time zone"
    elif all(map(_is_iso, values)):
        reason = "some of its text has a time of day, and what is asked for is a day"
    details = {"value": found if found.strip() else repr(found)} if len(found) <= SHOWN else {}
    route = f"{role}={DAY_COLUMN}"
    if change is not None:
        details |= {"value": found, "mend": change}
        route = f"data=<the table with {name!r} parsed into dates>"
    route = _in_a_zone(name) if zoned else route
    refuse("invalid_option", field=role, value=name, route=route, reason=reason, details=details)


def _parsing(name: str, values: Sequence[str]) -> str | None:
    """The code that makes days of a column of text; None where no one form fits it."""
    if zoned := _zoned(values):
        if zoned < len(values):  # the others would be read in the zone of the machine
            return None
        day = "str(datetime.fromisoformat(day).astimezone(ZoneInfo('UTC')).date())"
        line = (
            "import narwhals as nw; from datetime import datetime; from zoneinfo import ZoneInfo; "
        )
        line += f"data = nw.from_native(data); days = [{day} for day in data[{name!r}].to_list()]; "
        line += f"days = nw.new_series({name!r}, days, backend=data.implementation); "
        line += "data = data.with_columns(days).to_native()"
        return f"{line}  # or the zone your days are in, such as 'Europe/Berlin'"
    if all(map(_is_iso, values)):
        return mending(f"nw.col({name!r}).str.slice(0, 10)")
    some = sorted(values)[:: -(-len(values) // TRIED)]
    forms = ["%Y%m%d"] if {*map(len, some)} == {8} else []
    forms += [form + clock for form, clock in product(WRITTEN, CLOCKS)]
    fits: dict[tuple[datetime, ...], str] = {}  # the first form of those that say the same
    for form in forms:
        try:
            fits.setdefault(tuple(datetime.strptime(text, form) for text in some), form)
        except ValueError:
            continue
    if not fits:
        return None
    first, *others = map(repr, fits.values())
    line = mending(f"nw.col({name!r}).str.to_datetime(format={first})")
    return f"{line}  # or {', '.join(others)}: only you know which" if others else line


def _is_iso(text: str) -> bool:
    try:
        return ISO.match(text) is not None and bool(datetime.fromisoformat(text))
    except ValueError:
        return False


def _zoned(values: Sequence[str]) -> int:
    """How many name a time zone where all text is ISO; 0 where it is not."""
    if not all(map(_is_iso, values)):
        return 0
    return sum(datetime.fromisoformat(one).tzinfo is not None for one in values)


def _in_a_zone(column: str) -> str:
    return f"data=<the table with {column!r} as dates, in the time zone your days are in>"


def _refuse_zone(role: str, column: str) -> NoReturn:
    route = _in_a_zone(column)
    refuse("invalid_option", field=role, value=column, route=route, reason=ZONED)


def _check_counted(line: DayLine, role: str, column: nw.Series) -> None:
    """Refuse numbers that count no days, such as 20250301 or seconds since 1970: between two of
    them lie more days than between the dates, and a window would silently lose some.
    """
    number = line.number
    if line.kind == "dates" or not len(number):
        return
    if -MOST_DAYS <= number.min() and number.max() <= MOST_DAYS:
        return
    name, texts = column.name, [*line.text.values()]
    route = f"data=<the table with {name!r} parsed into dates, or as days counted from a first one>"
    reason = f"a number is read as a count of days, and one is beyond {MOST_DAYS:,}"
    change = _parsing(name, texts) if texts else None
    details = {"value": min(texts), "mend": change} if change else None
    refuse("invalid_option", field=role, value=name, route=route, reason=reason, details=details)


def day_labels(line: DayLine, number: np.ndarray) -> tuple[Day, ...]:
    """The days as rows show them: a date whatever spelled it, else the table's own label (§4.6)."""
    if line.kind == "dates":
        return tuple(number.astype("datetime64[D]").tolist())
    return tuple(line.text.get(day, day) for day in number.tolist())


# What a unit's days add up to


@dataclass(frozen=True, slots=True, eq=False)
class DayPanel:
    """The rows of a table by unit and day."""

    labels: tuple[Day, ...]  # the days some unit has a row on, in order
    line: np.ndarray  # each of these days as a number
    day: np.ndarray  # of each row, the place of its day in `labels`
    unit: np.ndarray  # of each row, the number of its unit
    exposed: np.ndarray | None  # of each unit, its exposure as a number; None: every day counts
    units: int

    @property
    def shown(self) -> tuple[Day, ...]:
        """The days with rows of their own: from the first exposure on, and always the last."""
        first = np.searchsorted(self.line, self.exposed.min())
        return self.labels[min(first, len(self.labels) - 1) :]

    def span(self, metric: Metric) -> tuple[np.ndarray, np.ndarray]:
        """Where in `labels` each unit's days begin to count for a metric, and where they end."""
        ends = np.full(self.units, len(self.line))
        if self.exposed is None:
            return np.zeros(self.units, dtype=np.int64), ends
        first, after = metric.band or (0, metric.days)
        starts = np.searchsorted(self.line, _later(self.exposed, first))
        return starts, ends if after is None else np.searchsorted(
            self.line, _later(self.exposed, after)
        )

    def first(self, metric: Metric, column: np.ndarray) -> np.ndarray:
        """Of each unit, the place of the first day that counts for a metric and on which `column`
        is 1; past the last place when there is none.
        """
        starts, ends = self.span(metric)
        inside = (starts[self.unit] <= self.day) & (self.day < ends[self.unit])
        rows = np.flatnonzero(inside & (column == 1.0))
        found = np.full(self.units, len(self.line))
        np.minimum.at(found, self.unit[rows], self.day[rows])
        return found

    def over(self, metric: Metric, numbers: Mapping[str, np.ndarray]) -> np.ndarray:
        """The units whose days could all be seen by the last day the metric has a value (§1.5)."""
        if self.exposed is None or not self.units:
            return np.ones(self.units, dtype=bool)
        return _later(self.exposed, wait_of(metric)) <= self.recorded(metric, numbers)

    def recorded(self, metric: Metric, numbers: Mapping[str, np.ndarray]) -> float:
        """The last day the table tells of a metric: with a window, the last on which every column
        has a value.
        """
        last = self.line[-1]
        if windowed(metric):
            for name in numbers:
                seen = self.day[~np.isnan(numbers[name])]
                last = min(last, self.line[seen.max()]) if len(seen) else last
        return last

    def cut(self, metric: Metric) -> np.ndarray:
        """The units with days that count for a metric before the first day of the table."""
        if self.exposed is None or not self.units:
            return np.zeros(self.units, dtype=bool)
        return _later(self.exposed, metric.band[0] if metric.band else 0) < self.line[0]

    def _rows(
        self, metric: Metric, numbers: Mapping[str, np.ndarray]
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """The rows that count, and the metric's values on all: 0 where null, 1 where converted."""
        starts, ends = self.span(metric)
        inside = (starts[self.unit] <= self.day) & (self.day < ends[self.unit])
        if metric.kind == "conversion":  # NaN is a null here, and counts as not converted
            return inside, {
                name: ((column != 0.0) & ~np.isnan(column)).astype(float)
                for name, column in numbers.items()
            }
        return inside, {
            name: np.where(np.isnan(column), 0.0, column) for name, column in numbers.items()
        }

    def whole(self, metric: Metric, numbers: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Each unit's total over its days, or whether it ever converted; NaN for one whose window
        is not over (§2.3).
        """
        inside, values = self._rows(metric, numbers)
        over, unit = self.over(metric, numbers), self.unit[inside]
        found = {}
        for name, column in values.items():
            if metric.kind == "conversion":
                total = np.zeros(self.units)
                total[unit[column[inside] != 0.0]] = 1.0
            else:
                total = unit_sums(column[inside], unit, self.units)
            found[name] = np.where(over, total, math.nan)
        return found

    def by_day(
        self, metric: Metric, numbers: Mapping[str, np.ndarray], trend: str
    ) -> Iterator[tuple[int, np.ndarray, dict[str, np.ndarray]]]:
        """Each day's place in `labels`, which units count on it, and every unit's value: that
        day's, or the total or "ever" of its days so far (§2.1, §2.2). The arrays change with the
        next day.
        """
        (starts, ends), (inside, values) = self.span(metric), self._rows(metric, numbers)
        enters = ends if trend == "completed" and windowed(metric) else starts
        eligible = self.over(metric, numbers) if trend == "completed" else True
        order = np.argsort(self.day.astype(np.min_scalar_type(len(self.line))), kind="stable")
        order = order[inside[order]]
        stops = np.cumsum(np.bincount(self.day[order], minlength=len(self.line)))
        held = {name: np.zeros(self.units) for name in values}
        for place, (start, stop) in enumerate(pairwise([0, *stops.tolist()])):
            rows = order[start:stop]
            units = self.unit[rows]
            for name, column in values.items():
                if trend == "daily":
                    held[name][:] = 0.0
                    held[name][units] = column[rows]
                elif metric.kind == "conversion":
                    held[name][units] = np.maximum(held[name][units], column[rows])
                else:  # a unit has one row a day, so days are added in their order (§11)
                    held[name][units] += column[rows]
            counted = (enters <= place) & eligible
            if trend == "daily":
                counted &= place < ends
            yield place, counted, held


def windowed(metric: Metric) -> bool:
    return metric.days is not None or metric.band is not None


def waited(first: int, after: int | None) -> int:
    """The last day after entry that a window from `first` up to `after`, without it, rests on."""
    return first if after is None else after - 1


def wait_of(metric: Metric) -> int:
    return waited(*(metric.band or (0, metric.days))) if windowed(metric) else 0


def read_panel(
    date: nw.Series,
    exposed: nw.Series | None,
    unit: np.ndarray,
    first: np.ndarray,
    trend: str | None,
) -> tuple[DayPanel, np.ndarray | None]:
    """The panel of a table's columns, and each row's exposure as a number.

    `unit` numbers the units and `first` has a row of each.
    """
    line, enters = read_line(date, "date"), None
    _check_counted(line, "date", date)
    number = line.number
    if trend == "daily" and line.kind != "dates":
        route = "date='<a column of dates>' or trend='cumulative'"
        reason = "rows of single days need a calendar"
        refuse("invalid_option", field="date", value=date.name, route=route, reason=reason)
    if exposed is not None:
        start = read_line(exposed, "exposed")
        _check_counted(start, "exposed", exposed)
        if start.kind != line.kind:
            reason = "it and the date column must both hold dates, numbers or the same labels"
            _refuse_days("exposed", exposed, reason)
        enters = start.number
    if (number == np.floor(number)).all():
        # An exposure within a day counts from the start of that day, as one with a time of day.
        number = number.astype(np.int64)
        enters = None if enters is None else np.floor(enters).astype(np.int64)
    if enters is not None and enters.dtype != number.dtype:
        enters, number = enters.astype(float), number.astype(float)
    days = np.unique(number)
    day = np.searchsorted(days, number)
    labels = day_labels(line, days)
    held = None if enters is None else enters[first]
    return DayPanel(labels, days, day, unit, held, len(first)), enters


def _later(line: np.ndarray, days: int) -> np.ndarray:
    return line + min(days, LONGEST)


def unit_sums(values: np.ndarray, unit: np.ndarray, units: int) -> np.ndarray:
    """Each unit's correctly rounded sum, so that the order of rows never shows (§11)."""
    if (values == np.floor(values)).all() and np.abs(values).sum() < EXACT:
        return np.bincount(unit, weights=values, minlength=units)
    cells = values[np.argsort(unit)].tolist()
    stops = np.cumsum(np.bincount(unit, minlength=units)).tolist()
    return np.array([exact_sum(cells[start:stop]) for start, stop in pairwise([0, *stops])])


# Refusals and notes


def check(spec: Spec) -> None:
    """Refuse what a table of days cannot answer (§7.1, §7.3)."""
    for metric in spec.metrics:
        if metric.band is not None and spec.trend == "daily":
            route = "trend='cumulative' or without trend="
            refuse("unsupported", field="trend", value=spec.trend, route=route, reason=LATER)
        if metric.adjusted and spec.trend is not None:
            route = f"{written(metric)} without covariate= or without trend="
            reason = "rows by day are given without a covariate"
            value = ", ".join(metric.covariates)
            refuse("unsupported", field="covariate", value=value, route=route, reason=reason)


def not_over(metric: Metric, left: Mapping[str, int], units: Mapping[str, int]) -> Note | None:
    """A note when many units entered too late for their window to be over (§10)."""
    if ONE_IN * sum(left.values()) <= sum(units.values()):
        return None
    message = f"{sum(left.values())} of {sum(units.values())} units entered too late for their "
    message += "window to be over, and are left out"
    details = {"left_out": dict(left), "units": dict(units)}
    return Note("window_not_over", message, metric.name, details=details)


def cut_off(metric: Metric, cut: Mapping[str, int], units: Mapping[str, int]) -> Note | None:
    """A note when units entered before the table begins: their first days are counted as 0."""
    if not any(cut.values()):
        return None
    message = (
        f"{sum(cut.values())} of {sum(units.values())} units entered before the table's first day, "
        "and the days it lacks count as 0"
    )
    details = {"entered_before": dict(cut), "units": dict(units)}
    return Note("table_starts_late", message, metric.name, details=details)


# The rows of days


def with_arms(rows: Sequence[Row], reading: Reading, spec: Spec) -> list[Row]:
    """Rows of days with both arms' counts, values and intervals, also where the arms have no
    comparison (§4.1).
    """
    kinds = {metric.name: metric.kind for metric in reading.metrics}
    return [
        _with_arms(row, reading, kinds[row.key.metric], spec.alpha)
        if row.key.metric and row.scale != "own" and row.key.estimand != "late"
        else row
        for row in rows
    ]


def _with_arms(row: Row, reading: Reading, kind: str, alpha: float) -> Row:
    key, found, added = row.key, {}, {}
    for name, arm in (("control", reading.control), ("treatment", key.arm)):
        held = reading.moments.get(Slice(key.metric, arm, key.segment, key.date))
        value, lower, upper = _arm_value(held, kind, alpha)
        shown = getattr(row, name)
        found[name] = value if shown is None else shown
        found[f"n_{name}"] = held.n if held else 0
        added |= {f"{name}_lower": lower, f"{name}_upper": upper}
    return replace(row, **found, extra={**row.extra, **added})


def _arm_value(
    held: Moments | None, kind: str, alpha: float
) -> tuple[float | None, float | None, float | None]:
    """An arm's value and its Normal interval on the log scale; none for one that is not positive."""
    columns = range(2 if kind == "ratio" else 1)
    if held is None or held.n < 2 or min(mean(held, column) for column in columns) <= 0.0:
        return None, None, None
    try:
        arm = ratio_of(held) if kind == "ratio" else mean_of(held)
    except OutOfRange:  # as in the row itself: one segment does not take the others with it
        return None, None, None
    value, log = float(arm.value), math.log(arm.value.numerator) - math.log(arm.value.denominator)
    half = critical(alpha / 2.0, None) * arm.log_se
    if abs(log) + half > LOG_LARGEST:
        return value, None, None
    return value, math.exp(log - half), math.exp(log + half)
