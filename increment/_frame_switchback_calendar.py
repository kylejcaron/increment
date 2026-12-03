"""Place dataframe event times on a switchback's declared calendar."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal, Inexact, localcontext
from typing import TYPE_CHECKING, Any

import narwhals as nw

from increment._frame_validation import _missing_count
from increment._switchback_refusals import (
    SWITCHBACK_COLUMNS,
    SWITCHBACK_METRIC,
    SWITCHBACK_MISSINGNESS,
    SWITCHBACK_NUMERIC,
    SWITCHBACK_SCHEDULE,
    refuse_switchback_calendar,
)
from increment.errors import refuse
from increment.semantics.assignment import switchback_calendar_bounds

if TYPE_CHECKING:
    from collections.abc import Sequence

    from increment._metric_specs import MetricSpec
    from increment.semantics.assignment import SwitchbackAssignment

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_MICROSECOND = timedelta(microseconds=1)


@dataclass(frozen=True, slots=True)
class EventHorizon:
    """Event counts by position relative to the calendar horizon."""

    before_start: int
    inside: int
    after_end: int


def _epoch_us(instant: datetime) -> int:
    return (instant - _EPOCH) // _MICROSECOND


def _time_column(frame: nw.DataFrame[Any], timestamp: str) -> nw.DataFrame[Any]:
    """Return a frame whose ``timestamp`` column narwhals reads as a datetime.

    Pandas reports some zone names (``America/Los_Angeles``) as an unknown dtype
    although the column is zone-aware; converting those to UTC restores the
    datetime view without changing any instant.
    """
    if timestamp not in frame.columns:
        present = sorted(frame.columns)
        refuse(
            SWITCHBACK_COLUMNS,
            message=(
                f"columns not found in frame: {timestamp!r} (timestamp). "
                f"Available columns: {present}"
            ),
            missing=[f"{timestamp!r} (timestamp)"],
            available=present,
            reason="missing_column",
        )
    dtype = frame.schema[timestamp]
    if isinstance(dtype, nw.Datetime):
        return frame
    if frame.implementation is nw.Implementation.PANDAS and isinstance(dtype, nw.Unknown):
        native = frame.to_native()
        if getattr(native[timestamp].dtype, "tz", None) is not None:
            converted = native.assign(**{timestamp: native[timestamp].dt.tz_convert("UTC")})
            return nw.from_native(converted, eager_only=True)
    refuse_switchback_calendar("not_a_timestamp", column=timestamp, dtype=str(dtype))


def place_events(
    frame: nw.DataFrame[Any],
    *,
    timestamp: str,
    assignment: SwitchbackAssignment,
    cycles: int,
    cycle: str,
    period: str,
    step: str,
) -> tuple[nw.DataFrame[Any], EventHorizon]:
    """Keep events inside the calendar horizon and add their cycle, period and step.

    An event at ``t`` has index ``floor((t - start) / step)``; its step is the index
    modulo the steps per period, its period the index divided by the steps per period
    modulo the periods per cycle, and its cycle the index divided by steps per cycle.
    Naive event times are UTC. ``cycle``, ``period`` and ``step`` must be absent from
    ``frame``; the timestamp column is dropped from the result.
    """
    calendar = assignment.calendar
    if calendar is None:
        raise AssertionError("place_events needs a declared calendar")
    start, end = switchback_calendar_bounds(assignment, cycles)
    frame = _time_column(frame, timestamp)
    column = frame[timestamp]
    null_count = column.null_count()
    if null_count:
        refuse_switchback_calendar("null_timestamp", column=timestamp, null_count=null_count)

    us = column.dt.timestamp("us")
    start_us, end_us = _epoch_us(start), _epoch_us(end)
    before = us < start_us
    after = us >= end_us
    keep = ~before & ~after
    horizon = EventHorizon(
        before_start=int(before.sum()), inside=int(keep.sum()), after_end=int(after.sum())
    )
    if len(frame) and not horizon.inside:
        refuse_switchback_calendar(
            "no_events_in_horizon",
            events_before_start=horizon.before_start,
            events_after_end=horizon.after_end,
            horizon_start=start,
            horizon_end=end,
        )

    steps_per_period = assignment.window.steps_per_period
    periods = assignment.periods_per_cycle
    step_us = calendar.step // _MICROSECOND
    index = (us.filter(keep) - start_us) // step_us
    periods_index = index // steps_per_period
    placed = (
        frame.filter(keep)
        .drop(timestamp)
        .with_columns(
            (index - periods_index * steps_per_period).cast(nw.Int64()).alias(step),
            (periods_index - (periods_index // periods) * periods).cast(nw.Int64()).alias(period),
            (index // (steps_per_period * periods)).cast(nw.Int64()).alias(cycle),
        )
    )
    return placed, horizon


_ROWS = "__rows"
_GROUPS = "__groups"
_LABEL = "__label"
_SUM_KINDS = frozenset({"int", "float", "decimal"})
_ANY_KINDS = frozenset({"bool", "int", "float", "decimal"})
_INT64 = 2**63


@dataclass(frozen=True, slots=True)
class CombinedSteps:
    """One row per step, with the specs that read the combined columns."""

    frame: nw.DataFrame[Any]
    reducer_specs: tuple[MetricSpec, ...]


def _free_name(base: str, taken: list[str]) -> str:
    name = base
    while name in taken:
        name += "_"
    return name


def _temp_prefix(columns: list[str]) -> str:
    """Return a prefix that no name in ``columns`` starts with."""
    prefix = "__"
    while any(column.startswith(prefix) for column in columns):
        prefix += "_"
    return prefix


def _scalar_kind(value: object) -> str:
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, Decimal):
        return "decimal"
    return "other"


def _kind(frame: nw.DataFrame[Any], column: str) -> str:
    dtype = frame.schema[column]
    if isinstance(dtype, nw.Boolean):
        return "bool"
    if dtype.is_integer():
        return "int"
    if dtype.is_float():
        return "float"
    if isinstance(dtype, nw.Decimal):
        return "decimal"
    if isinstance(dtype, (nw.Object, nw.Unknown)):
        kinds = {_scalar_kind(value) for value in frame[column].to_list() if value is not None}
        if not kinds:
            return "int"
        return kinds.pop() if len(kinds) == 1 else "other"
    return "other"


def _is_backend(dtype: Any) -> bool:
    """Whether the backend aggregates this dtype exactly, without Python iteration."""
    return isinstance(dtype, nw.Boolean) or bool(dtype.is_integer())


_NARROW_INTEGERS = (nw.Int8, nw.Int16, nw.Int32, nw.UInt8, nw.UInt16, nw.UInt32)


def _widened(column: nw.Expr, dtype: Any) -> nw.Expr:
    """Widen sub-64-bit integers, which the backend would otherwise sum at their own width."""
    if isinstance(dtype, _NARROW_INTEGERS):
        return column.cast(nw.Int64)
    return column


def _is_finite(value: object) -> bool:
    if isinstance(value, Decimal):
        return value.is_finite()
    if isinstance(value, float):
        return math.isfinite(value)
    return True


def _grouped_values(
    frame: nw.DataFrame[Any],
    keys: tuple[str, str, str, str],
    column: str,
    *,
    metric: str,
) -> dict[tuple[Any, ...], list[Any]]:
    """Return each step's values of ``column``; NaN counts as missing, other non-finite refuse."""
    groups: dict[tuple[Any, ...], list[Any]] = {}
    for *step, value in frame.select(*keys, column).iter_rows():
        if isinstance(value, float) and math.isnan(value):
            value = None
        if value is not None and not _is_finite(value):
            refuse(
                SWITCHBACK_NUMERIC,
                message=f"metric {metric!r} needs finite values in {column!r}",
                metric=metric,
                column=column,
                reason="nonfinite_numeric",
            )
        groups.setdefault(tuple(step), []).append(value)
    return groups


def _decimal_sum(values: list[Decimal]) -> Decimal:
    """Sum finite decimals exactly, at a precision that cannot round them."""
    parts = [value.as_tuple() for value in values]
    least = min(int(part.exponent) for part in parts)
    most = max(int(part.exponent) + len(part.digits) - 1 for part in parts)
    with localcontext() as context:
        context.prec = most - least + len(str(len(values))) + 2
        context.traps[Inexact] = True
        return sum(values, Decimal(0))


def _exact_int_sum(values: list[int], *, metric: str, step: tuple[Any, ...]) -> int:
    total = sum(values)
    if not -_INT64 <= total < _INT64:
        unit, cycle, period, _ = step
        refuse(
            SWITCHBACK_NUMERIC,
            message=f"metric {metric!r}: aggregated switchback outcome overflowed",
            metric=metric,
            unit=unit,
            cycle=cycle,
            period=period,
            reason="aggregated_outcome_overflow",
        )
    return total


def _step_sum(values: list[Any], *, kind: str, metric: str, step: tuple[Any, ...]) -> Any:
    if any(value is None for value in values):
        return None
    if kind == "float":
        return math.fsum(values)
    if kind == "decimal":
        return _decimal_sum(values)
    return _exact_int_sum(values, metric=metric, step=step)


def _step_any(values: list[Any]) -> bool | None:
    if any(value is None for value in values):
        return None
    return any(value != 0 for value in values)


def _backend_int_sums(
    frame: nw.DataFrame[Any],
    keys: tuple[str, str, str, str],
    column: str,
    base: nw.DataFrame[Any],
    index: int,
    steps: list[tuple[Any, ...]],
    *,
    metric: str,
) -> list[int | None]:
    """Step totals of an integer column: the backend sum where it cannot overflow."""
    missing = base[f"__nulls_{index}"].to_list()
    rows = base[_ROWS].to_list()
    lows = base[f"__min_{index}"].to_list()
    highs = base[f"__max_{index}"].to_list()
    totals = base[f"__sum_{index}"].to_list()
    values: list[int | None] = []
    overflow: dict[tuple[Any, ...], int] = {}
    for position, (n_missing, n_rows, low, high, total) in enumerate(
        zip(missing, rows, lows, highs, totals, strict=True)
    ):
        if n_missing:
            values.append(None)
        elif n_rows * max(abs(low), abs(high)) < _INT64:
            values.append(total)
        else:
            overflow[steps[position]] = position
            values.append(None)
    if overflow:
        # Sum only the overflowing steps' events exactly; other steps keep the backend total.
        overflow_steps = nw.from_dict(
            {key: [step[i] for step in overflow] for i, key in enumerate(keys)},
            schema={key: frame.schema[key] for key in keys},
            backend=frame.implementation,
        )
        events = frame.join(overflow_steps, on=list(keys), how="semi")
        for step, step_events in _grouped_values(events, keys, column, metric=metric).items():
            values[overflow[step]] = _exact_int_sum(step_events, metric=metric, step=step)
    return values


def _backend_anys(base: nw.DataFrame[Any], index: int) -> list[bool | None]:
    missing = base[f"__nulls_{index}"].to_list()
    hits = base[f"__any_{index}"].to_list()
    return [None if n_missing else hit for n_missing, hit in zip(missing, hits, strict=True)]


def _series(name: str, values: list[Any], dtype: Any, frame: nw.DataFrame[Any]) -> nw.Series[Any]:
    if isinstance(dtype, (nw.Object, nw.Unknown)):
        dtype = None
    if frame.implementation.is_pandas() and dtype in (nw.Boolean, nw.Int64):
        # numpy bool and int64 cannot hold a missing value; pandas' nullable dtypes can.
        # Values are built as objects first, so large integers are not rounded through float.
        pandas_dtype = "boolean" if dtype == nw.Boolean else "Int64"
        native = nw.new_series(name, values, nw.Object, backend=frame.implementation)
        return nw.from_native(native.to_native().astype(pandas_dtype), series_only=True)
    return nw.new_series(name, values, dtype, backend=frame.implementation)


def _backend_aggregates(
    frame: nw.DataFrame[Any],
    keys: tuple[str, str, str, str],
    *,
    group: str | None,
    read: list[str],
    sum_metric: dict[str, str],
    any_output: dict[str, str],
    kinds: dict[str, str],
) -> nw.DataFrame[Any]:
    """Aggregate the backend-resident columns of ``read`` per step in one group-by."""
    # Derived columns are computed before the group-by, which pandas and pyarrow accept
    # only for plain aggregations. Their names start with a prefix that no input column
    # starts with, so they never overwrite an input column.
    prefix = _temp_prefix(frame.columns)
    derived: list[nw.Expr] = []
    aggs: list[nw.Expr] = [nw.len().alias(_ROWS)]
    if group is not None:
        label = f"{prefix}group"
        label_value = nw.col(group)
        # Categorical labels have no min() on pandas or pyarrow, so their text is compared.
        if isinstance(frame.schema[group], nw.Categorical):
            label_value = label_value.cast(nw.String)
        derived.append(label_value.alias(label))
        aggs += [
            nw.col(group).n_unique().alias(_GROUPS),
            nw.col(label).min().alias(_LABEL),
        ]
    for column in read:
        if not _is_backend(frame.schema[column]):
            continue
        index = read.index(column)
        missing = f"{prefix}missing_{index}"
        derived.append(nw.col(column).is_null().cast(nw.Int64).alias(missing))
        aggs.append(nw.col(missing).sum().alias(f"__nulls_{index}"))
        if column in sum_metric:
            widened = f"{prefix}widened_{index}"
            derived.append(_widened(nw.col(column), frame.schema[column]).alias(widened))
            aggs += [
                nw.col(widened).sum().alias(f"__sum_{index}"),
                nw.col(column).min().alias(f"__min_{index}"),
                nw.col(column).max().alias(f"__max_{index}"),
            ]
        if column in any_output:
            hit = f"{prefix}hit_{index}"
            is_hit = nw.col(column) if kinds[column] == "bool" else nw.col(column) != 0
            derived.append(is_hit.alias(hit))
            aggs.append(nw.col(hit).any().alias(f"__any_{index}"))
    return frame.with_columns(*derived).group_by(*keys).agg(*aggs).sort(*keys)


def _refuse_mixed_labels(
    base: nw.DataFrame[Any], keys: tuple[str, str, str, str], group: str
) -> None:
    """Refuse a step whose events carry more than one label in ``group``."""
    for row, labels in zip(base.select(*keys).iter_rows(), base[_GROUPS].to_list(), strict=True):
        if labels > 1:
            unit, cycle, period, step = row
            refuse(
                SWITCHBACK_SCHEDULE,
                message=f"events of one step carry different {group!r} labels",
                unit=unit,
                cycle=cycle,
                period=period,
                step=step,
                reason="observation_arm_mismatch",
            )


def combine_step_events(
    frame: nw.DataFrame[Any],
    *,
    specs: Sequence[MetricSpec],
    keys: tuple[str, str, str, str],
    group: str | None,
) -> CombinedSteps:
    """Combine the events of each step into one row, as the warehouse does.

    A column read by a mean or ratio is summed over the step's events. A column
    read only by conversions records whether any event occurred. A column read by
    both keeps its sum, and its Boolean copy is named ``__any_<column>``.
    A null or NaN label in ``group`` refuses before any step is combined.
    """
    if group is not None and _missing_count(frame, group):
        refuse(
            SWITCHBACK_MISSINGNESS,
            message=f"switchback group column {group!r} contains null/NaN values",
            column=group,
            reason="null_group",
        )
    sum_metric: dict[str, str] = {}
    conversion_metric: dict[str, str] = {}
    for spec in specs:
        if spec.type == "conversion":
            conversion_metric.setdefault(spec.y_column, spec.name)
        elif spec.type in ("mean", "ratio"):
            for column in (spec.y_column, spec.denominator):
                if column is not None:
                    sum_metric.setdefault(column, spec.name)
        else:
            refuse(
                SWITCHBACK_METRIC,
                message=(
                    f"metric {spec.name!r} has type {spec.type!r}; switchback frames "
                    "combine mean, ratio and conversion metrics"
                ),
                metric=spec.name,
                reason="unsupported_type",
            )
    any_output: dict[str, str] = {}
    taken = list(frame.columns)
    for column in conversion_metric:
        if column in sum_metric:
            any_output[column] = _free_name(f"__any_{column}", taken)
            taken.append(any_output[column])
        else:
            any_output[column] = column
    reducer_specs = tuple(
        spec.model_copy(update={"value_column": any_output[spec.y_column]})
        if spec.type == "conversion" and any_output[spec.y_column] != spec.y_column
        else spec
        for spec in specs
    )
    read = list(dict.fromkeys([*sum_metric, *any_output]))
    reading = {**conversion_metric, **sum_metric}
    kinds = {column: _kind(frame, column) for column in read}
    for column, metric in sum_metric.items():
        if kinds[column] not in _SUM_KINDS:
            refuse(
                SWITCHBACK_NUMERIC,
                message=f"metric {metric!r} needs numeric values in {column!r}",
                metric=metric,
                column=column,
                reason="nonnumeric_metric",
            )
    for column, metric in conversion_metric.items():
        if kinds[column] not in _ANY_KINDS:
            refuse(
                SWITCHBACK_NUMERIC,
                message=f"conversion {metric!r} needs Boolean or numeric values in {column!r}",
                metric=metric,
                column=column,
                reason="nonnumeric_metric",
            )

    base = _backend_aggregates(
        frame,
        keys,
        group=group,
        read=read,
        sum_metric=sum_metric,
        any_output=any_output,
        kinds=kinds,
    )
    steps = [tuple(row) for row in base.select(*keys).iter_rows()]

    if group is not None:
        _refuse_mixed_labels(base, keys, group)

    outputs: list[nw.Series[Any]] = []
    for column in read:
        index = read.index(column)
        if _is_backend(frame.schema[column]):
            if column in sum_metric:
                totals = _backend_int_sums(
                    frame, keys, column, base, index, steps, metric=sum_metric[column]
                )
                outputs.append(_series(column, totals, nw.Int64, frame))
            if column in any_output:
                outputs.append(
                    _series(any_output[column], _backend_anys(base, index), nw.Boolean, frame)
                )
            continue
        groups = _grouped_values(frame, keys, column, metric=reading[column])
        if column in sum_metric:
            totals = [
                _step_sum(groups[step], kind=kinds[column], metric=sum_metric[column], step=step)
                for step in steps
            ]
            outputs.append(_series(column, totals, frame.schema[column], frame))
        if column in any_output:
            hits = [_step_any(groups[step]) for step in steps]
            outputs.append(_series(any_output[column], hits, nw.Boolean, frame))
    if group is not None:
        outputs.append(_series(group, base[_LABEL].to_list(), frame.schema[group], frame))
    combined = base.select(*keys).with_columns(*outputs)
    return CombinedSteps(frame=combined, reducer_specs=reducer_specs)
