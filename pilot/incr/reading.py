"""From a table of units, or a summary of one, to a `Reading`: arms, labels and sums per arm.

`read` serves one analysis; `summary_of` keeps the same sums without the rows, and two summaries
add up. A table is checked whole before anything is summed, in the order today's refusals come.
Section numbers are those of pilot/features/plain/method.md.
"""

import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from decimal import Decimal
from functools import partial
from itertools import pairwise, product
from numbers import Integral, Number, Real
from typing import NamedTuple, NoReturn

import narwhals as nw
import numpy as np
from scipy import special

from incr.cells import SIZE, Arms, Day, Needs, Note, Reading, Slice, Units
from incr.days import Panel, not_over, read_panel, windowed
from incr.days import check as check_days
from incr.design import in_order, label
from incr.errors import InternalError, hidden, refuse
from incr.metrics import Metric, as_call, written
from incr.moments import Moments, bernoulli, centred, exact_sum
from incr.segments import SHOWN, Split, split, split_by
from incr.spec import Spec

BACKENDS = ("polars", "pandas", "pyarrow")
RESERVED = ("(unassigned)", "(mixed assignment)")  # what counts of units beside the arms go by
DIFFERS = 0.001  # p-value below which values missing by arm are noted (§10.3)
STATS = ("metric", "arm", "n", "mean", "sd", "successes")  # the columns `from_stats` reads
JUDGED = ("name", "role", "better", "margin_lift", "margin_diff", "method", "prior")
# the options of a metric that change how it is judged and none of its sums
PER_UNIT = {
    "reason": "it needs a value of every unit, and a summary holds sums per arm",
    "route": "incr.analyze(<the table>, ...)",
}
FILLED = {  # what became of a covariate's missing values, by `covariate_missing`
    "zero": "were given 0",
    "mean": "were given the mean of the others",
    "indicator": "are kept, and the gap is a covariate of its own",
}


# One column


def open_table(data: object, field: str = "data") -> nw.DataFrame:
    """The table behind narwhals, refused unless one of BACKENDS with a name for each column."""
    try:
        frame = nw.from_native(data, eager_only=True)
    except nw.exceptions.DuplicateError:
        route = f"{field}=<the table with a different name for every column>"
        refuse("invalid_option", field=field, value=data, route=route)
    except TypeError:
        frame = None
    if frame is None or str(frame.implementation) not in BACKENDS:
        route = f"{field}=<a polars, pandas or pyarrow table in memory; .collect() a lazy one>"
        refuse("invalid_option", field=field, value=data, allowed=BACKENDS, route=route)
    return frame


def missing(column: nw.Series) -> np.ndarray:
    """Which cells of a column hold no value: null, or NaN, whichever its library keeps."""
    return _absent(column).to_numpy()


def _absent(column: nw.Series) -> nw.Series:
    null = column.is_null()
    return null | column.is_nan() if column.dtype.is_float() else null


def holds(column: nw.Series) -> str | None:
    """What a column holds, as a word of `cells.Schema`; None for lists and the like."""
    kind = column.dtype
    if kind.is_numeric() or missing(column).all():
        return "number"
    if kind == nw.Boolean:
        return "boolean"
    if kind.is_temporal():
        return "time"
    if kind == nw.Object:
        cells = zip(column.to_list(), missing(column), strict=True)
        values = [value for value, gone in cells if not gone]
        if all(isinstance(x, Number) and not isinstance(x, bool) for x in values):
            return "number"
        return "category" if all(label(x) is not None for x in values) else None
    return "category" if kind in (nw.String, nw.Categorical, nw.Enum) else None


def schema(frame: nw.DataFrame) -> dict[str, str]:
    """What each column of a table holds, for a unit's `needs`; one of no use is left out."""
    found = {column: holds(frame[column]) for column in frame.columns}
    return {column: word for column, word in found.items() if word}


def _numbers(column: nw.Series) -> np.ndarray:
    """A metric's column as floats, NaN where missing; text that spells a number is one (§1.3)."""
    kind, gone = column.dtype, missing(column)
    if kind.is_integer():  # past 2**53 pyarrow's own cast fails where the others round
        return column.to_numpy().astype(np.float64)
    if kind.is_numeric() or kind == nw.Boolean:
        return column.cast(nw.Float64).to_numpy()
    values = np.full(len(gone), math.nan)
    if kind in (nw.String, nw.Object):
        cells = zip(column.to_list(), gone, strict=True)
        values = np.array([math.nan if absent else _spelled(cell) for cell, absent in cells])
    if faults := int((np.isnan(values) & ~gone).sum()):
        route = f"data=<the table with {column.name!r} cast to numbers>"
        details = {"type": str(kind), "rows": faults}
        refuse("not_numeric", field="metrics", value=column.name, route=route, details=details)
    return values


def _spelled(cell: object) -> float:
    """The finite number a cell reads as, else NaN."""
    try:
        found = float(str(cell).strip())
    except ValueError:
        return math.nan
    return found if math.isfinite(found) else math.nan


def _labels(column: nw.Series, role: str) -> dict[str, object]:
    """Each label of a column, as text and in order -> the value of the column that reads so."""
    found: dict[str, object] = {}
    values = column.filter(~_absent(column)).unique().to_list()
    for value in values:
        text = label(value)
        if text is None or text in found or text in RESERVED:
            reason = "it is reserved" if text in RESERVED else "two values of the column read so"
            route = f"data=<the table with other labels in {column.name!r}>"
            text = text if len(values) <= SHOWN else hidden(text)
            refuse("ambiguous_labels", field=role, value=text, route=route, reason=reason)
        found[text] = value
    return {text: found[text] for text in in_order(found)}


def _places(column: nw.Series, values: Sequence) -> np.ndarray:
    """Where each cell of a column without nulls stands among its distinct values."""
    if not len(column):
        return np.empty(0, dtype=np.int64)
    places = range(len(values))
    return column.replace_strict(values, places, return_dtype=nw.Int64).to_numpy()


# Sums by group


class Groups(NamedTuple):
    """The rows of a table sorted into groups: by arm here, by segment or day and arm elsewhere."""

    order: np.ndarray  # row numbers, group after group and, within one, cluster after cluster
    stops: list[int]  # where each group ends in `order`, also one without a row
    cluster: np.ndarray | None  # cluster number of each row of the table


def group_rows(group: np.ndarray, count: int, cluster: np.ndarray | None = None) -> Groups:
    """Rows sorted by the number of their group, below `count`, in one pass for all metrics."""
    small = group.astype(np.min_scalar_type(count))  # sorted by digits, not by comparison
    order = np.argsort(small, kind="stable") if cluster is None else np.lexsort((cluster, small))
    return Groups(order, np.cumsum(np.bincount(group, minlength=count)).tolist(), cluster)


def group_moments(
    metric: Metric, columns: Mapping[str, np.ndarray], groups: Groups
) -> list[Moments | None]:
    """A metric's moments in each group; None for one without a row.

    `columns` come from `Table.columns`: a unit the metric leaves out has an outcome of NaN.
    """
    found, start = [], 0
    for stop in groups.stops:
        rows, start = groups.order[start:stop], stop
        found.append(_moments(metric, columns, rows, groups.cluster) if len(rows) else None)
    return found


def _moments(
    metric: Metric,
    columns: Mapping[str, np.ndarray],
    rows: np.ndarray,
    cluster: np.ndarray | None,
) -> Moments:
    """The moments of one group's rows (§1.4)."""
    gone = np.isnan(columns[metric.outcome][rows])
    if gone.any():
        rows = rows[~gone]
    held = {name: column[rows] for name, column in columns.items()}
    held[metric.outcome], clipped = _limited(metric, held[metric.outcome])
    ones = units = None
    if cluster is not None:
        held, units = _totals(held, cluster[rows], sized=metric.kind != "ratio"), len(rows)
    elif metric.kind == "conversion":
        ones = int(np.count_nonzero(held[metric.outcome]))
    if ones is not None and len(held) == 1 and len(rows):
        return bernoulli(metric.outcome, len(rows), ones)  # what the sums would give, at once
    third = metric.kind == "ratio" or cluster is not None
    found = centred(held, third=third, successes=ones, units=units, clipped=clipped)
    # Whatever passes the floats makes a column's own squares infinite; NaN is a covariate's gap.
    if any(map(math.isinf, (*found.ref, *(row[at] for at, row in enumerate(found.c2))))):
        reason = "its values are so large that no float holds the sum of their squares"
        route = "data=<the table with the metric's columns divided by a power of ten>"
        refuse("not_representable", field="metrics", value=metric.name, route=route, reason=reason)
    return found


def _limited(metric: Metric, outcome: np.ndarray) -> tuple[np.ndarray, tuple[int, int] | None]:
    """The outcome within `floor` and `cap`, and how many values each of them moved."""
    if metric.floor is None and metric.cap is None:
        return outcome, None
    floor = -math.inf if metric.floor is None else metric.floor
    cap = math.inf if metric.cap is None else metric.cap
    moved = int(np.count_nonzero(outcome < floor)), int(np.count_nonzero(outcome > cap))
    return np.clip(outcome, floor, cap), moved


def _totals(
    columns: Mapping[str, np.ndarray], cluster: np.ndarray, *, sized: bool
) -> dict[str, list[float]]:
    """Each column's exact sum by cluster, of rows sorted by it; `sized` adds how many each has."""
    starts = np.flatnonzero(np.diff(cluster, prepend=-1)).tolist()
    parts = [slice(*ends) for ends in pairwise([*starts, len(cluster)])]
    found = {}
    for name, column in columns.items():
        cells = column.tolist()
        found[name] = [exact_sum(cells[part]) for part in parts]
    if sized:
        found[SIZE] = [float(part.stop - part.start) for part in parts]
    return found


# A table


@dataclass(frozen=True, slots=True, eq=False)
class Table:
    """A table that passed every check, with one row per unit; nothing in it changes."""

    frame: nw.DataFrame
    metrics: tuple[Metric, ...]
    names: Mapping[str, str | None]  # the columns of "arm", "unit", "exposed", "date", "cluster"
    numbers: Mapping[str, np.ndarray]  # by column: floats, NaN where missing
    arms: tuple[str, ...]  # their labels, in order
    arm: np.ndarray  # of each row, as its place in `arms`
    cluster: np.ndarray | None  # of each row, as a number; None without clusters
    splits: Mapping[str, Split]  # by segment column: the segment of each row
    panel: Panel | None = (
        None  # the rows the table had by unit and day, before one was kept of each
    )
    daily: Mapping[str, np.ndarray] = field(default_factory=dict)
    # by column of a metric's own, on the rows of `panel`: floats, NaN where missing

    def columns(self, metric: Metric) -> dict[str, np.ndarray]:
        """A metric's columns with its rules for missing values applied (§1.3 step 6).

        A category is text, None where missing. `cap` and `floor` are not applied yet.
        """
        if self.panel is not None:
            found = self.panel.whole(metric, self._by_row(metric))
        else:
            found = {name: self.numbers[name] for name in _own(metric)}
        if metric.missing == "zero" and self.panel is None:
            found = {name: _filled(col, np.isnan(col), 0.0) for name, col in found.items()}
        elif metric.missing == "skip":
            outcome = found[metric.outcome]
            found[metric.outcome] = _filled(outcome, self.left_out(metric), math.nan)
        for name in metric.covariates:
            if name not in self.numbers:
                found[name] = _text(self.frame[name])
            elif name not in found:
                found[name] = self._covariate(metric, name)
        return found

    def _by_row(self, metric: Metric) -> dict[str, np.ndarray]:
        """A metric's own columns by unit and day."""
        return {name: self.daily[name] for name in _own(metric)}

    def left_out(self, metric: Metric) -> np.ndarray:
        """The units without a value of a metric, a ratio's when either column lacks one."""
        return np.logical_or.reduce([np.isnan(self.numbers[name]) for name in _own(metric)])

    def _covariate(self, metric: Metric, name: str) -> np.ndarray:
        """A covariate, a missing value filled from every unit, whatever its arm or outcome.

        It stays NaN where no rule fills it, or no unit has a value to take the mean of.
        """
        column = self.numbers[name]
        gone = np.isnan(column)
        if metric.covariate_missing == "zero":
            return _filled(column, gone, 0.0)
        if metric.covariate_missing != "mean" or not gone.any() or gone.all():
            return column
        seen = column[~gone]
        return _filled(column, gone, exact_sum(seen.tolist()) / len(seen))

    def values(
        self, order: np.ndarray | None, metric: Metric, date: Day | None = None
    ) -> dict[str, np.ndarray]:
        """`Reading.values`, once the order of its units is known."""
        if date is not None:
            raise InternalError("a table gives every unit's value over its whole window only")
        found = self.columns(metric)
        found[metric.outcome], _ = _limited(metric, found[metric.outcome])
        return found if order is None else {name: column[order] for name, column in found.items()}

    def units(self, order: np.ndarray | None, by: Split | None) -> Units:
        """One entry per unit, in that order."""
        named = {"arm": np.array(self.arms, dtype=object)[self.arm]}
        if by is not None:
            named["segment"] = np.array(by.labels, dtype=object)[by.place]
        for entry, role in (("id", "unit"), ("cluster", "cluster"), ("exposed", "exposed")):
            if self.names[role] is not None:
                named[entry] = self.frame[self.names[role]].to_numpy()
        if order is not None:
            named = {name: column[order] for name, column in named.items()}
        return Units(**named)

    def arrival(self) -> np.ndarray | None:
        """Row numbers by first exposure, then unit; None when the table's own order stands."""
        if self.names["exposed"] is None:
            return None
        row = "(row)"
        keys = dict.fromkeys(filter(None, (self.names["exposed"], self.names["unit"])))
        return self.frame.select(*keys).with_row_index(row).sort(*keys, row)[row].to_numpy()

    def assigned(self) -> Arms:
        """How many units, and clusters, each arm has; a repeated unit was refused before."""
        clusters = None
        if self.cluster is not None:
            _, first = np.unique(self.cluster, return_index=True)
            clusters = self.count(first)
        mixed = None if self.names["unit"] is None else 0
        return Arms(self.count(), clusters, unassigned=0, mixed=mixed)

    def count(self, rows: np.ndarray | None = None) -> dict[str, int]:
        """Units per arm, of all rows or of those picked."""
        arm = self.arm if rows is None else self.arm[rows]
        return dict(
            zip(self.arms, np.bincount(arm, minlength=len(self.arms)).tolist(), strict=True)
        )

    def moments(
        self, metrics: Iterable[Metric], by: Split | None, trend: str | None = None
    ) -> dict[Slice, Moments]:
        """Each metric's moments by arm, in every segment when there is a split and on every day
        when there is a trend.
        """
        segments, group = (None,), self.arm
        if by is not None:
            segments, group = by.labels, by.place * len(self.arms) + self.arm
        slices = list(product(segments, self.arms))
        groups = group_rows(group, len(slices), self.cluster)
        if trend is not None:
            return self._by_day(metrics, slices, groups, trend)
        return {
            Slice(metric.name, arm, segment): sums
            for metric in metrics
            for (segment, arm), sums in zip(
                slices, group_moments(metric, self.columns(metric), groups), strict=True
            )
            if sums is not None
        }

    def _by_day(
        self, metrics: Iterable[Metric], slices: Sequence[tuple], groups: Groups, trend: str
    ) -> dict[Slice, Moments]:
        """The moments of the units that count on each day, sorted into their groups only once."""
        found = {}
        for metric in metrics:
            for day, counted, columns in self.panel.by_day(metric, self._by_row(metric), trend):
                here = counted[groups.order]
                before = np.concatenate([[0], np.cumsum(here)])
                now = Groups(groups.order[here], before[groups.stops].tolist(), None)
                sums = group_moments(metric, columns, now)
                for (segment, arm), one in zip(slices, sums, strict=True):
                    if one is not None:
                        found[Slice(metric.name, arm, segment, day)] = one
        return found

    def not_over(self) -> list[Note]:
        """A note on each metric that leaves many units out, their window not being over."""
        notes = []
        for metric in self.metrics if self.panel is not None else ():
            if windowed(metric):
                early = ~self.panel.over(metric, self._by_row(metric))
                notes.append(not_over(metric, self.count(early), self.count()))
        return list(filter(None, notes))

    def fills(self) -> dict[tuple[str, str, str], int]:
        """How many units of each arm had a gap in a covariate that the metric has a rule for, by
        metric, covariate and arm.
        """
        return {
            (metric.name, name, arm): units
            for metric in self.metrics
            if metric.covariate_missing != "refuse"
            for name in metric.covariates
            if name in self.numbers
            for arm, units in self.count(np.isnan(self.numbers[name])).items()
            if units
        }


def _own(metric: Metric) -> tuple[str, ...]:
    """The columns of a metric that are no covariate."""
    return metric.columns[: 2 if metric.kind == "ratio" else 1]


def _filled(column: np.ndarray, gone: np.ndarray, value: float) -> np.ndarray:
    return np.where(gone, value, column) if gone.any() else column


def _text(column: nw.Series) -> np.ndarray:
    """A category's labels as text, None where missing."""
    cells = _cells(column)
    read_as = {value: label(value) for value in set(cells)}  # a label each, not one per unit
    return np.array([read_as[cell] for cell in cells], dtype=object)


def _cells(column: nw.Series) -> list:
    """A column as Python values, None where missing."""
    return [None if gone else x for x, gone in zip(column.to_list(), missing(column), strict=True)]


# The checks of a table, in the order of §7.1


def check_table(
    data: object,
    spec: Spec,
    needs: Mapping[str, Needs],
    by: Sequence[str],
    *,
    control: str | None,
) -> Table:
    """The table, refused at its first fault; without `control` a part of an experiment will do."""
    frame = open_table(data)
    if spec.date is not None:
        check_days(spec)
    names = {role: getattr(spec, role) for role in ("unit", "arm", "exposed", "date")}
    names["cluster"] = getattr(spec.design, "cluster", None)
    metrics = spec.metrics
    _check_columns(frame, names, by, metrics)
    labels = _labels(frame[names["arm"]], "arm")
    numbers = {}
    for metric in metrics:
        for name in metric.columns:
            if name not in _own(metric) and holds(frame[name]) == "category":
                if not needs.get(metric.name, Needs()).values:
                    _refuse_summed(metric)
            elif name not in numbers:
                numbers[name] = _numbers(frame[name])
    _check_present(frame, names, "unit")
    for name, column in numbers.items():
        if np.isinf(column).any():
            route = f"data=<the table with a number or a null for each infinite {name!r}>"
            _refuse_missing("metrics", name, np.isinf(column), route, "it holds infinite values")
    _check_present(frame, names, "arm")
    _check_present(frame, names, "date")
    if spec.sequential is not None or spec.date is not None:  # nothing else here uses it
        _check_present(frame, names, "exposed")
    if names["unit"] is not None and spec.date is None:
        repeated = len(frame) - frame[names["unit"]].n_unique()
        if repeated:
            route = "data=<the table with one row per unit>"
            route += " or date='<the column of each row's day>'"
            value, details = names["unit"], {"repeated_rows": repeated}
            refuse("duplicate_units", field="unit", value=value, route=route, details=details)
    if control is not None:
        _known_control(control, labels, names["arm"])
    for metric in metrics:
        _check_missing(metric, numbers)
    for metric in metrics:
        if metric.kind == "conversion" and metric.band is None:
            _check_binary(metric, numbers[metric.outcome])
    arm = _places(frame[names["arm"]], list(labels.values()))
    cluster = None
    if names["cluster"] is not None:
        _check_present(frame, names, "cluster")
        cluster = _clusters(frame[names["cluster"]], arm)
    splits = {name: split(frame[name], _absent(frame[name])) for name in by}
    table = Table(frame, metrics, names, numbers, tuple(labels), arm, cluster, splits)
    return table if spec.date is None else _one_per_unit(table, spec)


def _one_per_unit(table: Table, spec: Spec) -> Table:
    """A table of unit-days as one of units, each with its days; refused when they do not fit."""
    frame, names, own = table.frame, table.names, {c for m in table.metrics for c in _own(m)}
    unit = _numbered(frame[names["unit"]])
    first = np.unique(unit, return_index=True)[1]
    exposed = None if names["exposed"] is None else frame[names["exposed"]]
    panel, enters = read_panel(frame[names["date"]], exposed, unit, first, spec.trend)
    repeated = len(unit) - len(np.unique(unit * len(panel.labels) + panel.day))
    if repeated:
        route = "data=<the table with one row per unit and day>"
        value, details = names["unit"], {"repeated_rows": repeated}
        refuse("duplicate_units", field="unit", value=value, route=route, details=details)
    held = [("arm", names["arm"], table.arm), ("exposed", names["exposed"], enters)]
    held += [("by", column, by.place) for column, by in table.splits.items()]
    for metric in table.metrics:
        for name in metric.covariates:
            if name in table.numbers:
                column = np.unique(table.numbers[name], return_inverse=True)[1]
            else:
                column = split(frame[name], _absent(frame[name])).place
            held.append(("covariate", name, column))
    for role, column, value in held:
        if value is not None and (value != value[first][unit]).any():
            route = f"data=<the table with the same {column!r} in every row of a unit>"
            refuse("varying_unit", field=role, value=column, route=route)
    return replace(
        table,
        frame=frame[first],
        numbers={name: column[first] for name, column in table.numbers.items()},
        arm=table.arm[first],
        splits={name: Split(by.labels, by.place[first]) for name, by in table.splits.items()},
        panel=panel,
        daily={name: column for name, column in table.numbers.items() if name in own},
    )


def _check_columns(
    frame: nw.DataFrame,
    names: Mapping[str, str | None],
    by: Sequence[str],
    metrics: Sequence[Metric],
) -> None:
    """Refuse a column that is absent, one that cannot tell units apart, or a ratio to itself."""
    named = [(role, column) for role, column in names.items() if column is not None]
    named += [("by", column) for column in by]
    for field_name, column in [*named, *(("metrics", c) for m in metrics for c in m.columns)]:
        if column not in frame.columns:
            present, route = tuple(frame.columns), f"{field_name}=<one of the table's columns>"
            refuse("unknown_column", field=field_name, value=column, allowed=present, route=route)
    for role, column in named:
        if holds(frame[column]) is None:
            route = f"{role}='<a column of text, numbers or dates>'"
            value = str(frame.schema[column])
            refuse("invalid_option", field=role, value=value, route=route)
    for metric in metrics:
        if metric.denominator == metric.outcome:
            route, value = written(metric, other=metric.outcome), metric.outcome
            reason = "a column over itself is always 1"
            refuse("conflicting_option", field="metrics", value=value, route=route, reason=reason)


def _check_present(frame: nw.DataFrame, names: Mapping[str, str | None], role: str) -> None:
    """Refuse a unit without an id, an arm, a first exposure or a cluster."""
    column = names[role]
    if column is not None and (gone := missing(frame[column])).any():
        route = f"data=<the table with a {role} in every row of {column!r}>"
        if role in ("arm", "exposed"):
            route = f"data=<the table without the rows whose {column!r} is null>"
        _refuse_missing(role, column, gone, route)


def _check_missing(metric: Metric, numbers: Mapping[str, np.ndarray]) -> None:
    """Refuse a missing outcome that the metric has no rule for; a covariate's costs one row."""
    for name in _own(metric) if metric.missing == "refuse" else ():
        gone = np.isnan(numbers[name])
        if gone.any():
            ways = [written(metric, f"missing={word!r}") for word in ("zero", "skip")]
            _refuse_missing("metrics", name, gone, " or ".join(ways))


def _check_binary(metric: Metric, column: np.ndarray) -> None:
    """Refuse a conversion of anything but zeros and ones."""
    wrong = int(np.count_nonzero((column != 0.0) & (column != 1.0) & ~np.isnan(column)))
    if wrong:
        route = f"metrics=[incr.mean({metric.outcome!r})]"
        route += f" or data=<the table with {metric.outcome!r} as 0 and 1>"
        value, details = metric.outcome, {"rows": wrong}
        refuse("not_binary", field="metrics", value=value, route=route, details=details)


def _numbered(column: nw.Series) -> np.ndarray:
    """A number from 0 for each distinct value of a column without nulls."""
    if column.dtype.is_numeric():
        return np.unique(column.to_numpy(), return_inverse=True)[1]
    return _places(column, column.unique().to_list())


def _clusters(column: nw.Series, arm: np.ndarray) -> np.ndarray:
    """The number of each row's cluster, refused when one has units in two arms."""
    cluster = _numbered(column)
    home = np.zeros(cluster.max(initial=-1) + 1, dtype=np.int64)
    home[cluster] = arm
    split = np.unique(cluster[home[cluster] != arm]).size
    if split:
        route = f"data=<the table with every cluster of {column.name!r} in one arm>"
        route += " or without cluster="
        details = {"clusters": split}
        refuse("split_cluster", field="cluster", value=column.name, route=route, details=details)
    return cluster


def _refuse_missing(
    field_name: str, column: str, rows: np.ndarray, route: str, reason: str | None = None
) -> NoReturn:
    details = {"rows": int(rows.sum())}
    refuse(
        "missing_values",
        field=field_name,
        value=column,
        route=route,
        reason=reason,
        details=details,
    )


# From sums to a reading


def read(data: object, spec: Spec, needs: Mapping[str, Needs] | None = None) -> Reading:
    """The data of one analysis: a table with a row per unit, or unit and day, or a `Summary`.

    `needs` holds, by metric name, what its unit asks for; the plain estimator needs moments only.
    """
    needs = needs or {}
    if any(need.columns or need.units != ("kept",) for need in needs.values()):
        raise InternalError("this reader sums the metric's own columns over the units it keeps")
    if isinstance(data, Summary):
        return data.reading(spec, needs)
    control = spec.names()["control"]
    table = check_table(data, spec, needs, split_by(None, spec), control=control)
    by = table.splits.get(spec.by)
    arms, control = _arms(table.assigned(), spec, control)
    left = {m.name: table.count(table.left_out(m)) for m in table.metrics if m.missing == "skip"}
    per_unit = any(need.values for need in needs.values())
    order = table.arrival() if per_unit else None
    return Reading(
        table.metrics,
        control,
        arms,
        table.moments(_summed(table.metrics, needs), by, spec.trend),
        segments=() if by is None else by.labels,
        dates=() if spec.trend is None else table.panel.shown,
        units=table.units(order, by) if per_unit else None,
        values=partial(table.values, order) if per_unit else None,
        notes=(
            *_notes(table.metrics, arms, left, table.fills()),
            *(() if spec.trend else table.not_over()),
        ),
        backend=str(table.frame.implementation),
    )


def _summed(metrics: Iterable[Metric], needs: Mapping[str, Needs]) -> list[Metric]:
    """The metrics to sum; one whose unit takes the values is summed without its covariates."""
    found = []
    for metric in metrics:
        need = needs.get(metric.name, Needs())
        if need.moments:
            found.append(replace(metric, columns=_own(metric)) if need.values else metric)
    return found


def _known_control(control: str, arms: Iterable[str], column: str | None) -> str:
    """The control as the arms spell it, refused when it is none of them."""
    control, arms = _as_spelled(control, arms), tuple(arms)
    if not arms:
        route, reason = "data=<a table with a row for every unit>", "it has no rows"
        refuse("too_few_arms", field="data", value="an empty table", route=route, reason=reason)
    if control not in arms and len(arms) > SHOWN:
        route = "arm='<the column of each unit's arm>' or control=<one of its labels>"
        reason, details = f"none of its labels is {control!r}", {"labels": len(arms)}
        refuse(
            "unknown_control",
            field="arm",
            value=column,
            route=route,
            reason=reason,
            details=details,
        )
    if control not in arms:
        route = f"control=<one of {', '.join(map(repr, arms))}>"
        refuse("unknown_control", field="control", value=control, allowed=arms, route=route)
    return control


def _as_spelled(name: str, arms: Iterable[str]) -> str:
    """Python's spelling of a truth value as the label of a boolean column (§1.3)."""
    boolean = {*arms} <= {"true", "false"}
    return name.lower() if boolean and name in ("True", "False") else name


def _arms(counted: Arms, spec: Spec, control: str) -> tuple[Arms, str]:
    """The counts beside what was planned, and the control; refused without two arms to compare."""
    control = _known_control(control, counted.units, spec.arm)
    if not any(units for arm, units in counted.units.items() if arm != control):
        route = f"data=<the table with the units of an arm beside {control!r}>"
        reason = "a lift compares another arm with control"
        refuse("too_few_arms", field="arm", value=control, route=route, reason=reason)
    shares = getattr(spec.design, "allocation", None)
    if shares is not None:
        shares = {_as_spelled(arm, counted.units): share for arm, share in shares.items()}
        for arm in counted.units:
            if arm not in shares:
                route = f"design=incr.{type(spec.design).__name__}(..., allocation="
                route += f"{{..., {arm!r}: <its share>}}) or data=<the table without that arm>"
                allowed = tuple(shares)
                refuse(
                    "undeclared_arm", field="allocation", value=arm, allowed=allowed, route=route
                )
    every = in_order({*counted.units, *(shares or ())})
    clusters = counted.clusters
    observed = "observational" if spec.design.kind == "observational" else None
    found = replace(
        counted,
        units={arm: counted.units.get(arm, 0) for arm in every},
        clusters=None if clusters is None else {arm: clusters.get(arm, 0) for arm in every},
        shares=shares,
        scheme=getattr(spec.design, "scheme", None),
        unchecked=counted.unchecked or observed,
    )
    return found, control


def _notes(
    metrics: Sequence[Metric],
    arms: Arms,
    left: Mapping[str, Mapping[str, int]],
    fills: Mapping[tuple[str, str, str], int],
) -> tuple[Note, ...]:
    """What the reader should know of missing values; `left` has the units a metric leaves out."""
    notes = []
    for metric in metrics:
        gone = {arm: n for arm, n in left.get(metric.name, {}).items() if arms.units[arm]}
        # Units of one cluster go missing together, which this test does not allow for.
        p = _differing(gone, arms.units) if gone and arms.clusters is None else None
        if p is not None and p < DIFFERS:
            message = "values are missing more often in one arm than another: the units left "
            message += "may no longer compare"
            details = {"missing": gone, "units": dict(arms.units), "p_value": p}
            notes.append(Note("missing_differs_by_arm", message, metric.name, details=details))
        for name in metric.covariates:
            filled = {arm: fills.get((metric.name, name, arm), 0) for arm in arms.units}
            if any(filled.values()) and filled != arms.units:  # without any value there is no row
                message = f"units without a value of {name!r} {FILLED[metric.covariate_missing]}"
                details = {"covariate": name, "filled": filled, "units": dict(arms.units)}
                notes.append(Note("covariate_filled", message, metric.name, details=details))
    return tuple(notes)


def _differing(gone: Mapping[str, int], units: Mapping[str, int]) -> float | None:
    """The chi-square p-value of missing against present by arm; None for counts too small."""
    table = np.array([(n, units[arm] - n) for arm, n in gone.items()], dtype=float)
    expected = np.outer(table.sum(axis=1), table.sum(axis=0)) / table.sum()
    if len(table) < 2 or expected.min() < 5:
        return None
    return float(special.chdtrc(len(table) - 1, ((table - expected) ** 2 / expected).sum()))


# Summaries


@dataclass(frozen=True, slots=True, eq=False)
class Summary:
    """The sums an analysis needs, by metric and arm, without the rows they came from.

    `a + b` is the summary of both tables; they must hold different units and whole clusters.
    """

    metrics: tuple[Metric, ...]
    arms: Arms  # counts only: the shares are the analysis's to declare
    moments: Mapping[Slice, Moments]
    splits: Mapping[str, Mapping[Slice, Moments]] = field(default_factory=dict)
    # segment column -> the same moments in each of its segments
    columns: Mapping[str, str] = field(default_factory=dict)  # role -> the column it was read from
    fills: Mapping[tuple[str, str, str], int] = field(default_factory=dict)
    # metric, covariate, arm -> units whose missing covariate was filled
    backend: str | None = None

    @classmethod
    def from_stats(cls, stats: object, *, metrics: Iterable[Metric]) -> "Summary":
        """A summary you computed: a table with a row per metric and arm.

        A mean's row has `metric`, `arm`, `n`, `mean` and `sd`, the sample's (divided by n - 1);
        a conversion's has `metric`, `arm`, `n` and `successes`.
        """
        metrics = Spec(metrics=() if metrics is None else metrics).metrics
        for metric in metrics:
            _check_stated(metric)
        frame = open_table(stats)
        for name in STATS[:3]:
            if name not in frame.columns:
                present, route = tuple(frame.columns), f"stats=<the table with a column {name!r}>"
                refuse("unknown_column", field="stats", value=name, allowed=present, route=route)
        for name in frame.columns:
            if name not in STATS:
                route = f"stats=<the table without the column {name!r}>"
                refuse("invalid_option", field="stats", value=name, allowed=STATS, route=route)
        named = {metric.name: metric for metric in metrics}
        found: dict[Slice, Moments] = {}
        columns = [_cells(frame[name]) for name in frame.columns]
        for cells in zip(*columns, strict=True):
            row = dict.fromkeys(STATS) | dict(zip(frame.columns, cells, strict=True))
            key = _stated_key(row, named)
            if key in found:
                route = "stats=<the table with one row per metric and arm>"
                reason = "another row has the same metric and arm"
                _wrong("duplicate_units", "arm", route, reason, key)
            found[key] = _stated(named[key.metric], key, row)
        for name in named:
            if not any(key.metric == name for key in found):
                route = f"stats=<the table with rows of {name!r}> or metrics=<without it>"
                refuse("unknown_metric", field="metrics", value=name, route=route)
        arms = Arms(_largest(found), unchecked="not_counted")
        return cls(metrics, arms, found, backend=str(frame.implementation))

    def __add__(self, other: "Summary") -> "Summary":
        """The summary of both tables together."""
        if not isinstance(other, Summary):
            return NotImplemented
        same = self.metrics == other.metrics and self.columns == other.columns
        same = same and self.splits.keys() == other.splits.keys()
        if not same or self.arms.unchecked != other.arms.unchecked:
            route = "summaries made by the same call, each on a part of the units"
            refuse("conflicting_option", field="summary", value=other, route=route)
        if "date" in self.columns:
            route = "incr.summarize(<the whole table>, ...)"
            reason = "each part has a last day of its own, and windows are over by the last day"
            refuse("unsupported", field="summary", value=other, route=route, reason=reason)
        for metric in self.metrics:
            filled = any(name == metric.name for name, _, _ in (*self.fills, *other.fills))
            if metric.covariate_missing == "mean" and filled:
                route = f"incr.summarize(<the whole table>, ...) or {written(metric)}"
                route += " with covariate_missing='zero'"
                reason = "each part filled missing values with a mean of its own"
                value = metric.name
                refuse("unsupported", field="summary", value=value, route=route, reason=reason)
        found = _merged(self.moments, other.moments)
        splits = {name: _merged(held, other.splits[name]) for name, held in self.splits.items()}
        arms = Arms(
            _largest(found) if self.arms.unchecked else _added(self.arms.units, other.arms.units),
            None if self.arms.clusters is None else _added(self.arms.clusters, other.arms.clusters),
            None if self.arms.unassigned is None else self.arms.unassigned + other.arms.unassigned,
            mixed=None,  # a unit may be in both, under two arms, and no sum shows it
            unchecked=self.arms.unchecked,
        )
        fills = _added(self.fills, other.fills)
        return replace(self, arms=arms, moments=found, splits=splits, fills=fills)

    def reading(self, spec: Spec, needs: Mapping[str, Needs] | None = None) -> Reading:
        """The reading of the metrics a spec names, or of all of them."""
        _check_summed(spec.metrics or self.metrics, spec, needs or {})
        if spec.control is None:
            route, reason = "control='<the control arm>'", "it is the arm others are compared with"
            refuse("missing_option", field="control", value=None, route=route, reason=reason)
        given = {role: getattr(spec, role) for role in ("arm", "unit", "exposed", "date")}
        given["cluster"] = getattr(spec.design, "cluster", None)
        for role, column in given.items():
            if column is not None and column != self.columns.get(role):
                route = f"incr.summarize(<the table>, ..., {role}={column!r}) or without {role}="
                reason = f"the summary was made with {role}={self.columns.get(role)!r}"
                refuse("conflicting_option", field=role, value=column, route=route, reason=reason)
        metrics = tuple(map(self._held, spec.metrics or self.metrics))
        arms, control = _arms(self.arms, spec, spec.control)
        for metric in metrics:
            # Rows always give an arm its sums; a table of your own may lack control's.
            if Slice(metric.name, control) not in self.moments:
                reason = f"it has no row of {metric.name!r} for control"
                route = "stats=<the table with a row for control under every metric>"
                refuse("too_few_arms", field="control", value=control, route=route, reason=reason)
        held, segments = self.moments, ()
        if spec.by is not None:
            held = self._split(spec.by)
            segments = tuple(in_order({key.segment for key in held}))
        left = {
            metric.name: {
                arm: self.arms.units[arm] - self.moments[Slice(metric.name, arm)].n
                for arm in self.arms.units
            }
            for metric in metrics
            if metric.missing == "skip" and arms.clusters is None
        }
        notes = _notes(metrics, arms, left, self.fills)
        return Reading(
            metrics, control, arms, held, segments=segments, notes=notes, backend=self.backend
        )

    def _split(self, by: str) -> Mapping[Slice, Moments]:
        """The moments in the segments of a column, refused when they were not kept."""
        if by not in self.splits:
            allowed = tuple(self.splits)
            route = f"incr.summarize(<the table>, ..., by={[*allowed, by]}) or without by="
            reason = "the summary was not split by it"
            refuse("unsupported", field="by", value=by, allowed=allowed, route=route, reason=reason)
        return self.splits[by]

    def _held(self, metric: Metric) -> Metric:
        """The metric as the analysis declares it, refused when its sums are not here."""
        own = {held.name: held for held in self.metrics}.get(metric.name)
        if own is None or _summed_as(own) != _summed_as(metric):
            names = tuple(held.name for held in self.metrics)
            reason = None if own is None else "the summary holds it with other columns or options"
            route = f"incr.summarize(<the table>, ..., metrics=[{written(metric)}])"
            refuse(
                "unknown_metric",
                field="metrics",
                value=metric.name,
                allowed=names,
                route=route,
                reason=reason,
            )
        return metric


def summary_of(data: object, spec: Spec, by: object = None) -> Summary:
    """The summary of a table with one row per unit, whole and split by each column of `by`."""
    spec.names()
    _check_summed(spec.metrics, spec, {})
    table = check_table(data, spec, {}, split_by(by, spec), control=None)
    return Summary(
        table.metrics,
        table.assigned(),
        table.moments(table.metrics, None),
        {name: table.moments(table.metrics, segments) for name, segments in table.splits.items()},
        {role: column for role, column in table.names.items() if column is not None},
        table.fills(),
        str(table.frame.implementation),
    )


def _check_summed(metrics: Iterable[Metric], spec: Spec, needs: Mapping[str, Needs]) -> None:
    """Refuse what no sums per arm can answer."""
    for metric in metrics:
        by_unit = metric.kind in ("quantile", "custom") or needs.get(metric.name, Needs()).values
        if by_unit or len(metric.covariates) > 1 or metric.covariate_missing == "indicator":
            _refuse_summed(metric)
    if spec.sequential is not None:
        refuse("unsupported", field="sequential", value=spec.sequential.method, **PER_UNIT)
    if spec.trend is not None:
        reason, route = "a summary holds whole windows and no days", PER_UNIT["route"]
        refuse("unsupported", field="trend", value=spec.trend, route=route, reason=reason)


def _refuse_summed(metric: Metric) -> NoReturn:
    refuse("unsupported", field="metrics", value=metric.name, **PER_UNIT)


def _summed_as(metric: Metric) -> dict[str, object]:
    """The options of a metric that its sums depend on."""
    return {name: value for name, value in as_call(metric).items() if name not in JUDGED}


def _merged(one: Mapping[Slice, Moments], other: Mapping[Slice, Moments]) -> dict[Slice, Moments]:
    """The moments of two tables of different units, a slice of only one of them kept as it is."""
    found = dict(one)
    for key, sums in other.items():
        found[key] = found[key] + sums if key in found else sums
    return found


def _added(one: Mapping, other: Mapping) -> dict:
    """Two tables of counts together, a name in only one of them kept as it is."""
    return {key: one.get(key, 0) + other.get(key, 0) for key in {**one, **other}}


def _largest(sums: Mapping[Slice, Moments]) -> dict[str, int]:
    """The most units any metric has, by arm: all that is known of an arm from its statistics."""
    found = Counter()
    for key, held in sums.items():
        found[key.arm] = max(found[key.arm], held.n)
    return dict(sorted(found.items()))


# A table of statistics


def _check_stated(metric: Metric) -> None:
    """Refuse a metric that a mean and a spread, or two counts, do not describe."""
    if metric.kind not in ("mean", "conversion"):
        route = "incr.analyze(<a table with one row per unit>, ...)"
        reason = f"a row of statistics cannot hold a {metric.kind}"
        value = metric.name
        refuse("unsupported", field="metrics", value=value, route=route, reason=reason)
    for name in _summed_as(metric):
        if name not in ("kind", "column"):
            route = f"{written(metric)} without {name}="
            reason = "it is applied to units, and these are statistics already"
            value = getattr(metric, name, metric.covariates)
            refuse("unsupported", field=name, value=value, route=route, reason=reason)


def _stated_key(row: Mapping[str, object], metrics: Mapping[str, Metric]) -> Slice:
    """Whose statistics a row holds."""
    name, arm = row["metric"], label(row["arm"])
    if name not in metrics:
        route = f"metrics=[..., <the metric {name!r}>] or stats=<the table without its rows>"
        refuse("unknown_metric", field="metric", value=name, allowed=tuple(metrics), route=route)
    key = Slice(name, arm)
    if not (arm and arm.strip()):
        route = "stats=<the table with an arm in every row>"
        _wrong("missing_values", "arm", route, "it is empty", key)
    if arm in RESERVED:
        route = "stats=<the table with another label>"
        _wrong("ambiguous_labels", "arm", route, "it is reserved", key)
    return key


def _stated(metric: Metric, key: Slice, row: Mapping[str, object]) -> Moments:
    """One arm's moments from its statistics (§5.3)."""
    counted = metric.kind == "conversion"
    used = ("n", "successes") if counted else ("n", "mean", "sd")
    for name in STATS[2:]:
        if name not in used and row[name] is not None:
            route = f"stats=<the table with {name!r} empty in the rows of a {metric.kind}>"
            _wrong("invalid_option", name, route, f"a {metric.kind} does not use it", key)
    number = {name: _stated_number(name, row[name], key) for name in used}
    n = _whole("n", number["n"], 1 if counted else 2, math.inf, key)
    if counted:
        ones = _whole("successes", number["successes"], 0, n, key)
        return bernoulli(metric.outcome, n, ones)
    if number["sd"] < 0:
        _wrong("impossible_moments", "sd", "sd=<a number of at least 0>", "it is below 0", key)
    square = (n - 1) * number["sd"] * number["sd"]
    if not math.isfinite(square):
        route = "stats=<the table with the metric divided by a power of ten>"
        _wrong("not_representable", "sd", route, "no float holds its square times n", key)
    return Moments((metric.outcome,), n, (float(number["mean"]),), (0.0,), ((float(square),),))


def _stated_number(name: str, value: object, key: Slice) -> float | int:
    route = f"{name}=<a finite number>"
    if value is None:
        _wrong("missing_values", name, route, "it is empty", key)
    if isinstance(value, bool) or not isinstance(value, Real | Decimal):
        _wrong("not_numeric", name, route, "it is not a number", key)
    try:
        found = float(value)
    except OverflowError:
        found = math.inf
    if not math.isfinite(found):
        _wrong("missing_values", name, route, "it is not finite", key)
    return value if isinstance(value, Integral) else found


def _whole(name: str, value: float | int, least: int, most: float, key: Slice) -> int:
    """A count; a whole float is one, because pandas makes counts floats beside an empty cell."""
    if value != int(value) or not least <= value <= most:
        route = f"{name}=<a whole number of at least {least}"
        route += ">" if most == math.inf else " and at most n>"
        reason = f"it is below {least}" if value < least else "it is above n"
        reason = "it is not whole" if value != int(value) else reason
        _wrong("impossible_moments", name, route, reason, key)
    return int(value)


def _wrong(code: str, name: str, route: str, reason: str, key: Slice) -> NoReturn:
    """Refuse a cell of a table of statistics by its column and row; the number stays unsaid."""
    details = {"metric": key.metric, "arm": key.arm}
    refuse(code, field=name, value=name, route=route, reason=reason, details=details)
