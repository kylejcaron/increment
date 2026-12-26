"""From a table of units, or a summary of one, to a `Reading`: arms, labels and sums per arm.

`read` serves one analysis; `summarize` keeps the same sums without the rows, and two summaries
add up. A table is checked whole before anything is summed, in the order today's refusals come.
Section numbers are those of pilot/features/plain/method.md.
"""

import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date as Date
from decimal import Decimal
from functools import partial
from itertools import pairwise
from numbers import Integral, Number, Real
from typing import NamedTuple, NoReturn

import narwhals as nw
import numpy as np
from scipy import special

from incr.cells import SIZE, Arms, Moments, Needs, Note, Reading, Slice, Units, exact_sum
from incr.design import label
from incr.errors import InternalError, refuse
from incr.metrics import Metric, as_call, written
from incr.numerics import bernoulli, centred
from incr.spec import Spec

BACKENDS = ("polars", "pandas", "pyarrow")
RESERVED = ("(unassigned)", "(mixed assignment)")  # what counts of units beside the arms go by
DIFFERS = 0.001  # p-value below which values missing by arm are noted (§10.3)
STATS = ("metric", "arm", "n", "mean", "sd", "successes")  # the columns `from_stats` reads
JUDGED = ("name", "role", "better", "margin_lift", "margin_diff", "method", "prior")
# the options of a metric that change how it is judged and none of its sums


# One column


def open_table(data: object) -> nw.DataFrame:
    """The table behind narwhals, refused unless one of BACKENDS with a name for each column."""
    try:
        frame = nw.from_native(data, eager_only=True)
    except nw.exceptions.DuplicateError:
        route = "data=<the table with a different name for every column>"
        refuse("invalid_option", field="data", value=data, route=route)
    except TypeError:
        frame = None
    if frame is None or str(frame.implementation) not in BACKENDS:
        route = "data=<a polars, pandas or pyarrow table in memory; .collect() a lazy one>"
        refuse("invalid_option", field="data", value=data, allowed=BACKENDS, route=route)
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
        numbers = (gone or isinstance(x, Number) and not isinstance(x, bool) for x, gone in cells)
        return "number" if all(numbers) else "category"
    return "category" if kind in (nw.String, nw.Categorical, nw.Enum) else None


def schema(frame: nw.DataFrame) -> dict[str, str]:
    """What each column of a table holds, for a unit's `needs`; one of no use is left out."""
    found = {column: holds(frame[column]) for column in frame.columns}
    return {column: word for column, word in found.items() if word}


def _numbers(column: nw.Series) -> np.ndarray:
    """A metric's column as floats, NaN where missing; text that spells a number is one (§1.3)."""
    kind, gone = column.dtype, missing(column)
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
    for value in column.filter(~_absent(column)).unique().to_list():
        text = label(value)
        if text is None or text in found or text in RESERVED:
            reason = "it is reserved" if text in RESERVED else "two values of the column read so"
            route = f"data=<the table with other labels in {column.name!r}>"
            refuse("ambiguous_labels", field=role, value=text, route=route, reason=reason)
        found[text] = value
    return dict(sorted(found.items()))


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
    if metric.missing == "skip":
        rows = rows[~np.isnan(columns[metric.outcome][rows])]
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
    if not all(map(math.isfinite, (*found.ref, *found.c1, *(x for row in found.c2 for x in row)))):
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
    """A table of one row per unit that passed every check; nothing in it changes."""

    frame: nw.DataFrame
    metrics: tuple[Metric, ...]
    names: Mapping[str, str | None]  # the columns of "arm", "unit", "exposed" and "cluster"
    numbers: Mapping[str, np.ndarray]  # by column: floats, NaN where missing
    arms: tuple[str, ...]  # their labels, in order
    arm: np.ndarray  # of each row, as its place in `arms`
    cluster: np.ndarray | None  # of each row, as a number; None without clusters

    def columns(self, metric: Metric) -> dict[str, np.ndarray]:
        """A metric's columns with its rules for missing values applied (§1.3 step 6).

        A category is text, None where missing. `cap` and `floor` are not applied yet.
        """
        found = {name: self.numbers[name] for name in _own(metric)}
        if metric.missing == "zero":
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

    def left_out(self, metric: Metric) -> np.ndarray:
        """The units without a value of a metric, a ratio's when either column lacks one."""
        return np.logical_or.reduce([np.isnan(self.numbers[name]) for name in _own(metric)])

    def _covariate(self, metric: Metric, name: str) -> np.ndarray:
        """A covariate, a missing value filled from every unit, whatever its arm or outcome."""
        column = self.numbers[name]
        gone = np.isnan(column)
        fill = 0.0
        if metric.covariate_missing == "mean" and gone.any():
            seen = column[~gone]
            fill = exact_sum(seen.tolist()) / len(seen)
        return _filled(column, gone, fill)

    def values(
        self, order: np.ndarray | None, metric: Metric, date: Date | None = None
    ) -> dict[str, np.ndarray]:
        """`Reading.values`, once the order of its units is known."""
        if date is not None:
            raise InternalError("a table with one row per unit has no days")
        found = self.columns(metric)
        found[metric.outcome], _ = _limited(metric, found[metric.outcome])
        return found if order is None else {name: column[order] for name, column in found.items()}

    def units(self, order: np.ndarray | None) -> Units:
        """One entry per unit, in that order."""
        named = {"arm": np.array(self.arms, dtype=object)[self.arm]}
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

    def moments(self, metrics: Iterable[Metric]) -> dict[Slice, Moments]:
        """Each metric's moments by arm."""
        groups = group_rows(self.arm, len(self.arms), self.cluster)
        return {
            Slice(metric.name, arm): sums
            for metric in metrics
            for arm, sums in zip(
                self.arms, group_moments(metric, self.columns(metric), groups), strict=True
            )
            if sums is not None
        }

    def fills(self) -> dict[tuple[str, str, str], int]:
        """How many units of each arm had a covariate filled, by metric, covariate and arm."""
        return {
            (metric.name, name, arm): units
            for metric in self.metrics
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
    return np.array([label(cell) for cell in _cells(column)], dtype=object)


def _cells(column: nw.Series) -> list:
    """A column as Python values, None where missing."""
    return [None if gone else x for x, gone in zip(column.to_list(), missing(column), strict=True)]


# The checks of a table, in the order of §7.1


def _checked(data: object, spec: Spec, needs: Mapping[str, Needs], *, control: str | None) -> Table:
    """The table, refused at its first fault; without `control` a part of an experiment will do."""
    frame = open_table(data)
    names = {role: getattr(spec, role) for role in ("unit", "arm", "exposed")}
    names["cluster"] = getattr(spec.design, "cluster", None)
    metrics = spec.metrics
    _check_columns(frame, names, metrics)
    labels = _labels(frame[names["arm"]], "arm")
    numbers = {}
    for metric in metrics:
        for name in metric.columns:
            asked = name in _own(metric) or needs.get(metric.name, Needs()).moments
            if name not in numbers and (asked or holds(frame[name]) in ("number", "boolean")):
                numbers[name] = _numbers(frame[name])
    _check_present(frame, names, "unit")
    for name, column in numbers.items():
        if np.isinf(column).any():
            route = f"data=<the table with a number or a null for each infinite {name!r}>"
            _refuse_missing("metrics", name, np.isinf(column), route, "it holds infinite values")
    _check_present(frame, names, "arm")
    _check_present(frame, names, "exposed")
    if names["unit"] is not None:
        repeated = len(frame) - frame[names["unit"]].n_unique()
        if repeated:
            route = "data=<the table with one row per unit>"
            route += " or date='<the column of each row's day>'"
            value, details = names["unit"], {"repeated_rows": repeated}
            refuse("duplicate_units", field="unit", value=value, route=route, details=details)
    if control is not None:
        _known_control(control, labels)
    for metric in metrics:
        _check_missing(frame, metric, numbers)
    for metric in metrics:
        if metric.kind == "conversion":
            _check_binary(metric, numbers[metric.outcome])
    arm = _places(frame[names["arm"]], list(labels.values()))
    cluster = None
    if names["cluster"] is not None:
        _check_present(frame, names, "cluster")
        cluster = _clusters(frame[names["cluster"]], arm)
    return Table(frame, metrics, names, numbers, tuple(labels), arm, cluster)


def _check_columns(
    frame: nw.DataFrame, names: Mapping[str, str | None], metrics: Sequence[Metric]
) -> None:
    """Refuse a column that is absent, one that cannot tell units apart, or a ratio to itself."""
    named = [(role, column) for role, column in names.items() if column is not None]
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


def _check_missing(frame: nw.DataFrame, metric: Metric, numbers: Mapping[str, np.ndarray]) -> None:
    """Refuse a missing outcome or covariate that the metric has no rule for."""
    for name in metric.columns:
        own = name in _own(metric)
        option = "missing" if own else "covariate_missing"
        rule, others = getattr(metric, option), ("zero", "skip" if own else "mean")
        if rule != "refuse" and (own or rule == "zero"):
            continue
        gone = np.isnan(numbers[name]) if name in numbers else missing(frame[name])
        if not gone.any() or (rule == "mean" and not gone.all()):
            continue
        ways = [written(metric, f"{option}={word!r}") for word in others if word != rule]
        reason = None if rule == "refuse" else "no unit has a value to take the mean of"
        _refuse_missing("metrics", name, gone, " or ".join(ways), reason)


def _check_binary(metric: Metric, column: np.ndarray) -> None:
    """Refuse a conversion of anything but zeros and ones."""
    wrong = int(np.count_nonzero((column != 0.0) & (column != 1.0) & ~np.isnan(column)))
    if wrong:
        route = f"metrics=[incr.mean({metric.outcome!r})]"
        route += f" or data=<the table with {metric.outcome!r} as 0 and 1>"
        value, details = metric.outcome, {"rows": wrong}
        refuse("not_binary", field="metrics", value=value, route=route, details=details)


def _clusters(column: nw.Series, arm: np.ndarray) -> np.ndarray:
    """The number of each row's cluster, refused when one has units in two arms."""
    values = column.unique().to_list()
    cluster = _places(column, values)
    home = np.zeros(len(values), dtype=np.int64)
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
    """The data of one analysis: a table with one row per unit, or a `Summary`.

    `needs` holds, by metric name, what its unit asks for; the plain estimator needs moments only.
    """
    needs = needs or {}
    _check_supported(spec, needs)
    if isinstance(data, Summary):
        return data.reading(spec, needs)
    control = spec.names()["control"]
    table = _checked(data, spec, needs, control=control)
    arms, control = _arms(table.assigned(), spec, control)
    left = {m.name: table.count(table.left_out(m)) for m in table.metrics if m.missing == "skip"}
    per_unit = any(need.values for need in needs.values())
    order = table.arrival() if per_unit else None
    return Reading(
        table.metrics,
        control,
        arms,
        table.moments(m for m in table.metrics if needs.get(m.name, Needs()).moments),
        units=table.units(order) if per_unit else None,
        values=partial(table.values, order) if per_unit else None,
        notes=_notes(table.metrics, arms, left, table.fills()),
        backend=str(table.frame.implementation),
    )


def _check_supported(spec: Spec, needs: Mapping[str, Needs] | None = None) -> None:
    """Refuse what `segments.py` and `days.py` will read, rather than leave it out unsaid."""
    for name in ("by", "date", "trend"):
        if getattr(spec, name) is not None:
            route, value = f"without {name}=", getattr(spec, name)
            reason = "this release does not do this yet"
            refuse("unsupported", field=name, value=value, route=route, reason=reason)
    if any(need.columns or need.units != ("kept",) for need in (needs or {}).values()):
        raise InternalError("this reader sums the metric's own columns over the units it keeps")


def _known_control(control: str, arms: Iterable[str]) -> str:
    """The control as the arms spell it, refused when it is none of them."""
    control = _as_spelled(control, arms)
    if control not in arms:
        arms = tuple(arms)
        route = f"control=<one of {', '.join(map(repr, arms))}>"
        refuse("unknown_control", field="control", value=control, allowed=arms, route=route)
    return control


def _as_spelled(name: str, arms: Iterable[str]) -> str:
    """Python's spelling of a truth value as the label of a boolean column (§1.3)."""
    boolean = {*arms} <= {"true", "false"}
    return name.lower() if boolean and name in ("True", "False") else name


def _arms(counted: Arms, spec: Spec, control: str) -> tuple[Arms, str]:
    """The counts beside what was planned, and the control; refused without two arms to compare."""
    control = _known_control(control, counted.units)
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
    every = sorted({*counted.units, *(shares or ())})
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
            if any(filled.values()):
                message = f"units without a value of {name!r} were given {metric.covariate_missing}"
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
        if not same or self.arms.unchecked != other.arms.unchecked:
            route = "summaries made by the same call, each on a part of the units"
            refuse("conflicting_option", field="summary", value=other, route=route)
        for metric in self.metrics:
            filled = any(name == metric.name for name, _, _ in (*self.fills, *other.fills))
            if metric.covariate_missing == "mean" and filled:
                route = f"incr.summarize(<the whole table>, ...) or {written(metric)}"
                route += " with covariate_missing='zero'"
                reason = "each part filled missing values with a mean of its own"
                value = metric.name
                refuse("unsupported", field="summary", value=value, route=route, reason=reason)
        found = dict(self.moments)
        for key, sums in other.moments.items():
            found[key] = found[key] + sums if key in found else sums
        arms = Arms(
            _largest(found) if self.arms.unchecked else _added(self.arms.units, other.arms.units),
            None if self.arms.clusters is None else _added(self.arms.clusters, other.arms.clusters),
            None if self.arms.unassigned is None else self.arms.unassigned + other.arms.unassigned,
            mixed=None,  # a unit may be in both, under two arms, and no sum shows it
            unchecked=self.arms.unchecked,
        )
        return replace(self, arms=arms, moments=found, fills=_added(self.fills, other.fills))

    def reading(self, spec: Spec, needs: Mapping[str, Needs] | None = None) -> Reading:
        """The reading of the metrics a spec names, or of all of them."""
        _check_supported(spec, needs)
        _check_summed(spec.metrics or self.metrics, spec, needs or {})
        if spec.control is None:
            route, reason = "control='<the control arm>'", "it is the arm others are compared with"
            refuse("missing_option", field="control", value=None, route=route, reason=reason)
        given = {role: getattr(spec, role) for role in ("arm", "unit", "exposed")}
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
        kept = {Slice(m.name, a) for m in metrics for a in arms.units} & {*self.moments}
        found = {key: self.moments[key] for key in self.moments if key in kept}
        left = {
            metric.name: {
                arm: self.arms.units[arm] - found[Slice(metric.name, arm)].n
                for arm in self.arms.units
            }
            for metric in metrics
            if metric.missing == "skip" and arms.clusters is None
        }
        notes = _notes(metrics, arms, left, self.fills)
        return Reading(metrics, control, arms, found, notes=notes, backend=self.backend)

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


def summarize(data: object, spec: Spec | None = None, **given: object) -> Summary:
    """The summary of a table with one row per unit: what `analyze` needs once the rows are gone.

    It takes `analyze`'s spec or keywords. The table may be a part of the experiment, even one
    without its control: summaries of different units add up.
    """
    spec = (spec or Spec()).adding(**given)
    _check_supported(spec)
    spec.names()
    _check_summed(spec.metrics, spec, {})
    table = _checked(data, spec, {}, control=None)
    columns = {role: column for role, column in table.names.items() if column is not None}
    sums, backend = table.moments(table.metrics), str(table.frame.implementation)
    return Summary(table.metrics, table.assigned(), sums, columns, table.fills(), backend)


def _check_summed(metrics: Iterable[Metric], spec: Spec, needs: Mapping[str, Needs]) -> None:
    """Refuse what no sums per arm can answer."""
    reason = "it needs a value of every unit, and a summary holds sums per arm"
    route = "incr.analyze(<the table>, ...)"
    for metric in metrics:
        if metric.kind in ("quantile", "custom") or needs.get(metric.name, Needs()).values:
            value = metric.name
            refuse("unsupported", field="metrics", value=value, route=route, reason=reason)
    if spec.sequential is not None:
        value = spec.sequential.method
        refuse("unsupported", field="sequential", value=value, route=route, reason=reason)


def _summed_as(metric: Metric) -> dict[str, object]:
    """The options of a metric that its sums depend on."""
    return {name: value for name, value in as_call(metric).items() if name not in JUDGED}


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
