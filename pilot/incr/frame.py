"""Tables with one row per unit: summarize them into moments, then compare each arm with control."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from itertools import accumulate
from numbers import Number

import narwhals as nw
import numpy as np

from incr.errors import InvalidArgument, InvalidData, Unsupported, check_alpha, check_alternative
from incr.estimate import estimate_pair
from incr.metrics import Metric
from incr.moments import Moments
from incr.result import BACKENDS, Result


@dataclass(frozen=True, slots=True)
class Summary:
    """Each metric's moments in every segment and arm: all that an estimate needs of the data."""

    metrics: tuple[Metric, ...]
    by: str | None
    arms: tuple
    segments: tuple
    moments: Mapping[tuple, Moments]
    backend: str | None = None


def _read(data: object) -> tuple[nw.DataFrame, str]:
    """The table behind narwhals, and the name of its library."""
    try:
        frame = nw.from_native(data, eager_only=True)
        backend = str(frame.implementation)
    except TypeError:
        backend = None
    except nw.exceptions.DuplicateError as repeated:
        raise InvalidArgument(
            "invalid_option",
            field="data",
            value=type(data).__name__,
            allowed="a table in which every column has a different name",
            route="incr.summarize(<the table with its duplicate columns renamed or dropped>, ...)",
            reason=str(repeated),
        ) from None
    if backend not in BACKENDS:
        raise Unsupported(
            "unsupported",
            field="data",
            value=type(data).__name__,
            allowed=BACKENDS,
            route="incr.summarize(<a pandas, Polars or PyArrow table with one row per unit>, ...)",
            reason="the data is not a table in memory from one of the allowed libraries",
        )
    return frame, backend


def _check_arguments(
    present: list[str], arm: str, metrics: object, by: str | None, unit: str | None
) -> None:
    """Refuse metrics that are not Metrics of different names, by equal to arm, or an absent column."""
    listed = isinstance(metrics, tuple) and all(isinstance(metric, Metric) for metric in metrics)
    if not (listed and metrics):
        raise InvalidArgument(
            "invalid_option",
            field="metrics",
            value=metrics,
            allowed="a non-empty sequence of Metric",
            route="incr.summarize(..., metrics=[incr.mean('<column>')])",
            reason="each metric is built by incr.mean, incr.ratio or incr.conversion",
        )
    names = [metric.name for metric in metrics]
    for name in names:
        if names.count(name) > 1:
            raise InvalidArgument(
                "duplicate_metric_name",
                field="metrics",
                value=name,
                allowed="a different name for each metric",
                route=f"incr.mean(..., name='<another name>') for all but one metric named {name!r}",
                reason="a result row is identified by its metric's name",
            )
    if by is not None and by == arm:
        raise InvalidArgument(
            "invalid_option",
            field="by",
            value=by,
            allowed="a column other than the arm column, or None",
            route=f"incr.summarize(..., arm={arm!r}) without by, or with by naming another column",
            reason="a segment holding one arm has nothing to compare",
        )
    named = [("arm", arm), *[pair for pair in (("by", by), ("unit", unit)) if pair[1] is not None]]
    named += [("metrics", column) for metric in metrics for column in metric.columns]
    for field, column in named:
        if column not in present:
            raise InvalidArgument(
                "unknown_column",
                field=field,
                value=column,
                allowed=tuple(present),
                route=f"incr.summarize(...) with {field} naming one of the columns present",
                reason="the table has no column of this name",
            )


def _check_missing(column: str, count: int) -> None:
    """Refuse a column in which some rows hold no usable value."""
    if count:
        raise InvalidData(
            "missing_values",
            field=column,
            value=count,
            allowed="no null, NaN or infinite value",
            route=f"incr.summarize(...) after dropping or filling the {count} such rows",
            reason=f"{count} rows of {column!r} hold a null, NaN or infinite value",
        )


def _rank(label: object) -> tuple:
    """A sort key: labels of one type in their own order; of several types, numbers then each type."""
    return "" if isinstance(label, Number) else type(label).__name__, label


def summarize(
    data: object,
    *,
    arm: str,
    metrics: Iterable[Metric],
    by: str | None = None,
    unit: str | None = None,
) -> Summary:
    """Reduce a table with one row per unit to each metric's moments in every segment and arm."""
    frame, backend = _read(data)
    metrics = tuple(metrics) if isinstance(metrics, Iterable) else metrics
    _check_arguments(frame.columns, arm, metrics, by, unit)
    schema = frame.schema
    columns = list(dict.fromkeys(column for metric in metrics for column in metric.columns))
    for column in columns:
        if not (schema[column].is_numeric() or schema[column] == nw.Boolean):
            raise InvalidData(
                "not_numeric",
                field=column,
                value=str(schema[column]),
                allowed="a numeric or boolean column",
                route=f"incr.summarize(...) after casting {column!r} to a number",
                reason="a metric is computed from numbers",
            )
    keys = [arm] if by is None else [by, arm]
    absent = [
        nw.col(key).is_null() | nw.col(key).is_nan()
        if schema[key].is_float()
        else nw.col(key).is_null()
        for key in keys
    ]
    for key, count in zip(keys, frame.select(rows.sum() for rows in absent).row(0), strict=True):
        _check_missing(key, count)
    labels = [sorted(frame[key].unique().to_list(), key=_rank) for key in keys]
    arms, segments = tuple(labels[-1]), (None,) if by is None else tuple(labels[0])
    if len(arms) < 2:
        raise InvalidData(
            "too_few_arms",
            field=arm,
            value=arms,
            allowed="two or more arms",
            route="incr.summarize(...) on a table holding the control arm and another arm",
            reason="an estimate compares an arm with control",
        )
    # Each row's cell is numbered by segment, then arm; sorted by it, a cell is one run of rows.
    codes = [
        nw.col(key).replace_strict(found, list(range(len(found))), return_dtype=nw.Int64)
        for key, found in zip(keys, labels, strict=True)
    ]
    code = codes[0] if by is None else codes[0] * len(arms) + codes[1]
    cell = "cell of " + " ".join(map(str, columns))  # longer than a metric column's name
    table = frame.select(code.alias(cell), nw.col(columns)).sort(cell)
    values = table.select(nw.col(columns).cast(nw.Float64)).to_numpy()
    for column, count in zip(columns, (~np.isfinite(values)).sum(axis=0).tolist(), strict=True):
        _check_missing(column, count)
    for metric in metrics:
        outcome = values[:, columns.index(metric.columns[0])]
        if metric.kind == "conversion" and not np.isin(outcome, (0, 1)).all():
            raise InvalidData(
                "not_binary",
                field=metric.columns[0],
                value=float(outcome[~np.isin(outcome, (0, 1))][0]),
                allowed="a boolean column, or one of 0 and 1 only",
                route=f"incr.mean({metric.columns[0]!r}) for a column of other numbers",
                reason="a conversion is the share of units for which the column is true",
            )
    repeats = 0 if unit is None else len(frame) - frame[unit].n_unique()
    if repeats:
        raise InvalidData(
            "duplicate_units",
            field=unit,
            value=repeats,
            allowed="one row per unit",
            route="incr.summarize(...) after aggregating the table to one row per unit",
            reason=f"{repeats} rows repeat a unit that an earlier row holds",
        )
    cells = [(segment, label) for segment in segments for label in arms]
    counts = np.bincount(table[cell].to_numpy(), minlength=len(cells)).tolist()
    stops = list(accumulate(counts))
    moments = {}
    for metric in metrics:
        block = values[:, [columns.index(column) for column in metric.columns]]
        for (segment, label), count, stop in zip(cells, counts, stops, strict=True):
            if count:
                units = block[stop - count : stop]
                moments[metric.name, segment, label] = Moments.from_values(units)
    return Summary(metrics, by, arms, segments, moments, backend)


def estimate(
    summary: Summary, *, control: object, alpha: float = 0.05, alternative: str = "two-sided"
) -> Result:
    """Compare every other arm with control, on each metric in each segment."""
    check_alpha(alpha)
    check_alternative(alternative)
    bare = type(summary).__name__
    if isinstance(summary, Summary):
        held = {key[0] for key in summary.moments}
        bare = [metric.name for metric in summary.metrics if metric.name not in held]
    if bare:
        raise InvalidArgument(
            "invalid_option",
            field="summary",
            value=bare,
            allowed="a Summary holding moments for each of its metrics",
            route="incr.estimate(incr.summarize(data, arm=..., metrics=...), control=...)",
            reason="moments are keyed by (metric name, segment, arm)",
        )
    if control not in summary.arms:
        raise InvalidArgument(
            "unknown_control",
            field="control",
            value=control,
            allowed=summary.arms,
            route=f"incr.analyze(..., control=<one of {list(summary.arms)}>)",
            reason="control names the arm that the others are compared with",
        )
    rows = []
    for metric in summary.metrics:
        empty = Moments.from_values(np.empty((0, len(metric.columns))))
        for segment in summary.segments:
            arms = {
                arm: summary.moments.get((metric.name, segment, arm), empty) for arm in summary.arms
            }
            for arm in summary.arms:
                if arm != control:
                    row = estimate_pair(
                        arms[control],
                        arms[arm],
                        kind=metric.kind,
                        adjusted=metric.adjusted,
                        alpha=alpha,
                        alternative=alternative,
                    )
                    rows.append(
                        replace(row, metric=metric.name, segment=segment, arm=arm, control=control)
                    )
    return Result(tuple(rows), summary.backend)


def analyze(
    data: object,
    *,
    arm: str,
    control: object,
    metrics: Iterable[Metric],
    by: str | None = None,
    unit: str | None = None,
    alpha: float = 0.05,
    alternative: str = "two-sided",
) -> Result:
    """Summarize a table with one row per unit, then compare every other arm with control."""
    summary = summarize(data, arm=arm, metrics=metrics, by=by, unit=unit)
    return estimate(summary, control=control, alpha=alpha, alternative=alternative)
