"""Rows or timed events in a warehouse, summed there to one row per unit and step.

What comes back is read as a table in memory is (`panel.read_panel`), so both are checked by the
same rules and in the same words. Section numbers are those of
docs/development/methods/sb_warehouse.md.
"""

from collections.abc import Sequence
from dataclasses import replace
from datetime import timedelta
from typing import NamedTuple

import ibis
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from increment.columns import open_table
from increment.errors import refuse
from increment.metrics import Metric
from increment.spec import Spec
from increment.stored import as_utc, check_table, like, name_of
from increment.switchback.panel import CLOCKS, need, none_inside
from increment.switchback.schedule import Schedule

MICROSECOND = timedelta(microseconds=1)


class Gathered(NamedTuple):
    """The table's rows, one per unit and step, and what they were before."""

    data: pa.Table
    metrics: tuple[Metric, ...]  # the call's, naming the columns of `data`
    source: str  # the table and how many rows it had
    outside: tuple[int, int] | None  # events before the first step and after the last
    folded: np.ndarray  # how many rows each row of `data` was


def gathered(data: object, schedule: Schedule, metrics: Sequence[Metric]) -> Gathered:
    """Sum a warehouse's table to steps with one statement, whole numbers and decimals exactly."""
    asked = metrics
    table, names, metrics = _by_step(data, schedule, metrics)
    table = table.to_pyarrow().rename_columns(names)
    sizes, outside = table["(rows)"].to_numpy(), None
    if schedule.time is not None:
        place = table["(place)"].fill_null(0).to_numpy()
        outside = int(sizes[place < 0].sum()), int(sizes[place >= _steps(schedule)].sum())
        if sum(outside) == sizes.sum() > 0:
            none_inside(outside)
        inside = table.filter(pa.array((place >= 0) & (place < _steps(schedule))))
        for metric, summed in zip(asked, metrics, strict=True):
            for name, column in zip(metric.measured, summed.measured, strict=True):
                _finite(inside[column], name)
    for name in {name for metric in metrics for name in metric.measured}:
        if pa.types.is_string(table[name].type):
            table = table.set_column(names.index(name), name, _number(table[name]))
    return Gathered(table, metrics, f"{name_of(data)} ({sizes.sum()} rows)", outside, sizes)


def statement(data: object, spec: Spec) -> str:
    """The SQL that `gathered` sends."""
    spec.names()
    return str(ibis.to_sql(_by_step(data, spec.design, spec.metrics)[0]))


def _by_step(
    data: object, schedule: Schedule, metrics: Sequence[Metric]
) -> tuple[object, list[str], tuple[Metric, ...]]:
    """A row per unit and step, not read yet, what its columns are, and the metrics on those."""
    check_table("data", data)
    if schedule.arms is None:
        reason = "rows summed in a warehouse do not say which periods were run"
        route = "a Schedule with log=, units= and cycles="
        refuse("missing_option", field="log", value=None, route=route, reason=reason)
    logged = () if schedule.log is None else open_table(schedule.log, "log").columns
    wanted = dict.fromkeys(name for metric in metrics for name in metric.covariates)
    forecasts = [name for name in wanted if name in data.columns or name not in logged]
    measured = dict.fromkeys(name for metric in metrics for name in metric.measured)
    clocks = CLOCKS if forecasts else ()
    need(data, [*schedule.required(), *measured, *forecasts, *clocks], "data")
    keys, found = _keys(data, schedule, forecasts), {"(rows)": data.count()}
    take = _held if schedule.time is None else _summed
    metrics = tuple(take(metric, data, found, forecasts) for metric in metrics)
    if clocks:
        made, assigned = (data[name] for name in CLOCKS)
        found |= {CLOCKS[0]: _whole(made, made.max()), CLOCKS[1]: _whole(assigned, assigned.min())}
    if schedule.time is not None:
        found[schedule.time] = data[
            schedule.time
        ].min()  # one of the step's own events, so it lies in that step
    names = [*keys, *found]
    # Under names of our own: some warehouses do not tell "Sales" from "sales".
    grouped = data.group_by(**{f"k{i}": key for i, key in enumerate(keys.values())})
    table = grouped.aggregate(**{f"a{i}": value for i, value in enumerate(found.values())})
    return table, names, metrics


def _steps(schedule: Schedule) -> int:
    return schedule.cycles * schedule.law.periods * schedule.law.steps


def _keys(data: object, schedule: Schedule, forecasts: Sequence[str]) -> dict[str, object]:
    """What rows that are summed together share. The forecast is one of them, so that two in a
    period reach the check that refuses them."""
    keys = {name: data[name] for name in (schedule.unit, schedule.arm) if name in data.columns}
    keys |= {name: data[name] for name in forecasts}
    if schedule.time is None:
        places = schedule.places().values()
        return keys | {name: data[name] for name in places if name in data.columns}
    at, law = data[schedule.time], schedule.law
    if not at.type().is_timestamp():
        route = f"data with a date and time in every row of {schedule.time!r}"
        reason = "an event is placed by when it happened"
        refuse("invalid_times", field="time", value=str(at.type()), route=route, reason=reason)
    start, end = like(law.first_step, at), like(law.ends(schedule.cycles), at)
    # Whole microseconds since the start, rounded down; in UTC, as PostgreSQL would subtract times
    # with a zone on the session's clock, which changes in spring.
    clock = as_utc(at, data.get_backend().name)
    since = clock.delta(like(law.first_step, clock), unit="microsecond")
    # Only a multiple is divided: Snowflake rounds a quotient of whole numbers to six digits.
    step = law.step_length // MICROSECOND
    place = (since - since % step) // step
    early, late = (at < start, ibis.literal(-1)), (at >= end, ibis.literal(_steps(schedule)))
    return keys | {"(place)": ibis.cases(early, late, else_=place)}


def _held(
    metric: Metric, data: object, found: dict[str, object], forecasts: Sequence[str]
) -> Metric:
    """The metric as it is: `read_panel` refuses a step of several rows, and judges the rest."""
    for name in metric.measured:
        value = data[name]
        _numeric(value, name)
        if name not in forecasts:  # the value of the one row, by what every warehouse has
            found[name] = value.any() if value.type().is_boolean() else value.max()
    return metric


def _summed(
    metric: Metric, data: object, found: dict[str, object], forecasts: Sequence[str]
) -> Metric:
    """The metric on the summed columns, which are added to `found`: of a conversion, whether any
    row has an event."""
    names = []
    for name in metric.measured:
        value, kind = data[name], data[name].type()
        _numeric(value, name, flags=metric.kind != "ratio" and not metric.covariates)
        if metric.kind == "conversion":
            names.append(f"{name} (event)")
            event = ibis.ifelse(value if kind.is_boolean() else value != 0, 1, 0)
            if kind.is_floating():  # NaN is no value, and an infinite one is left to be refused
                value = ibis.ifelse(value.isnan(), ibis.null(kind), value)
                event = ibis.ifelse(value.isinf(), value.abs(), event.cast(kind))
            found[names[-1]] = _whole(value, event.max())
        else:
            names.append(f"{name} (total)" if name in forecasts else name)
            total = (ibis.ifelse(value, 1, 0) if kind.is_boolean() else value).sum()
            # As text: the sum of a type may need more digits than the type Ibis reads it as.
            exact = total if kind.is_floating() else total.cast("string")
            found[names[-1]] = _whole(value, exact)
    return replace(metric, columns=(*names, *metric.covariates))


def _finite(sums: pa.ChunkedArray, name: str) -> None:
    """Refused here, where the column still has the caller's name."""
    if pa.types.is_floating(sums.type) and pc.any(pc.is_inf(sums)).as_py():
        route, details = f"data with finite numbers in {name!r}", {"type": str(sums.type)}
        refuse("missing_values", field="metrics", value=name, route=route, details=details)


def _numeric(value: object, name: str, *, flags: bool = True) -> None:
    kind = value.type()
    if not (kind.is_numeric() or (flags and kind.is_boolean())):
        route, details = f"data with finite numbers in {name!r}", {"type": str(kind)}
        refuse("not_numeric", field="metrics", value=name, route=route, details=details)


def _whole(column: object, value: object) -> object:
    """A value of the grouped rows, null where one of them has none."""
    return ibis.ifelse(column.count() == column.isnull().count(), value, ibis.null(value.type()))


def _number(texts: pa.ChunkedArray) -> pa.ChunkedArray:
    """Numbers written out, with every digit."""
    places = pc.utf8_length(pc.replace_substring_regex(texts, r"^[^.]*\.?", ""))
    scale = pc.max(places).as_py() or 0
    exact = pc.cast(texts, pa.decimal256(76, scale))
    try:  # a narrower type is read faster, where every sum fits it
        return pc.cast(exact, pa.decimal128(38, scale) if scale else pa.int64())
    except pa.ArrowInvalid:
        return exact
