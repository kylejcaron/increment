"""Tables with one row per unit: summarize them into moments, then compare each arm with control."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from itertools import accumulate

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
    present: list[str], arm: str, metrics: tuple[Metric, ...], by: str | None, unit: str | None
) -> None:
    """Refuse no metrics, two metrics of one name, or a column the table does not have."""
    if not metrics:
        raise InvalidArgument(
            "invalid_option",
            field="metrics",
            value=metrics,
            allowed="one or more metrics",
            route="incr.summarize(..., metrics=[incr.mean('<column>')])",
            reason="there is nothing to summarize without a metric",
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
    named = [("arm", arm), ("by", by), ("unit", unit)]
    named = [(field, column) for field, column in named if column is not None]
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


def _values(table: nw.DataFrame, keys: list[str], columns: list[str]) -> np.ndarray:
    """The metric columns as one float64 array, a column each; refuse missing values."""
    values = table.select(nw.col(columns).cast(nw.Float64)).to_numpy()
    missing = table.select(nw.col(keys).null_count()).row(0) + tuple(
        (~np.isfinite(values)).sum(axis=0).tolist()
    )
    for column, count in zip(keys + columns, missing, strict=True):
        if count:
            raise InvalidData(
                "missing_values",
                field=column,
                value=count,
                allowed="no null, NaN or infinite value",
                route=f"incr.summarize(...) after dropping or filling the {count} such rows",
                reason=f"{count} rows of {column!r} hold a null, NaN or infinite value",
            )
    return values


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
    metrics = tuple(metrics)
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
    # Sorted by segment and arm, each cell is a run of rows whose length is the cell's unit count.
    keys = [arm] if by is None else [by, arm]
    table = frame.select(list(dict.fromkeys(keys + columns))).sort(keys)
    values = _values(table, keys, columns)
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
    count = "units in " + " ".join(keys)  # longer than a key, so not the name of one
    cells = table.group_by(keys).agg(nw.len().alias(count)).sort(keys).rows()
    arms = tuple(sorted({cell[-2] for cell in cells}))
    if len(arms) < 2:
        raise InvalidData(
            "too_few_arms",
            field=arm,
            value=arms,
            allowed="two or more arms",
            route="incr.summarize(...) on a table holding the control arm and another arm",
            reason="an estimate compares an arm with control",
        )
    stops = list(accumulate(cell[-1] for cell in cells))
    moments = {}
    for metric in metrics:
        block = values[:, [columns.index(column) for column in metric.columns]]
        for cell, stop in zip(cells, stops, strict=True):
            segment = None if by is None else cell[0]
            cell_values = block[stop - cell[-1] : stop]
            moments[metric.name, segment, cell[-2]] = Moments.from_values(cell_values)
    segments = (None,) if by is None else tuple(sorted({cell[0] for cell in cells}))
    return Summary(metrics, by, arms, segments, moments, backend)


def estimate(
    summary: Summary, *, control: object, alpha: float = 0.05, alternative: str = "two-sided"
) -> Result:
    """Compare every other arm with control, on each metric in each segment."""
    check_alpha(alpha)
    check_alternative(alternative)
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
