"""A table that was read and found fit, one row per unit, and the sums of its groups of units.

Section numbers are those of docs/development/methods/plain.md.
"""

import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise, product
from typing import NamedTuple

import narwhals as nw
import numpy as np

from increment.cells import SIZE, TAKEN, UPTAKE, Arms, Day, Needs, Note, Slice, Units
from increment.columns import as_labels, missing
from increment.days import (
    DayPanel,
    _later,
    cut_off,
    entry_days,
    not_over,
    read_line,
    wait_of,
    windowed,
)
from increment.errors import InternalError, refuse
from increment.metrics import Metric
from increment.moments import Moments, bernoulli, centred, cluster_rows, exact_sum
from increment.segments import Split

NO_NEEDS: Mapping[str, Needs] = {}  # no metric asks for more than its own sums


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
    metric: Metric,
    columns: Mapping[str, np.ndarray],
    groups: Groups,
    filled: Mapping[str, np.ndarray] | None = None,
) -> list[Moments | None]:
    """A metric's moments in each group; None for one without a row.

    `columns` come from `UnitTable.columns`: a unit the metric leaves out has an outcome of NaN.
    With `filled`, from `UnitTable.filled`, those over clusters keep each cluster's row.
    """
    found, start = [], 0
    for stop in groups.stops:
        rows, start = groups.order[start:stop], stop
        found.append(_moments(metric, columns, rows, groups.cluster, filled) if len(rows) else None)
    return found


def _moments(
    metric: Metric,
    columns: Mapping[str, np.ndarray],
    rows: np.ndarray,
    cluster: np.ndarray | None,
    filled: Mapping[str, np.ndarray] | None,
) -> Moments:
    """The moments of one group's rows (§1.4)."""
    gone = np.isnan(columns[metric.outcome][rows])
    if gone.any():
        rows = rows[~gone]
    held = {name: column[rows] for name, column in columns.items()}
    held[metric.outcome], clipped = _limited(metric, held[metric.outcome])
    ones = units = by_cluster = None
    if cluster is not None:
        of_row = cluster[rows]
        held, units = _totals(held, of_row, sized=metric.kind != "ratio"), len(rows)
        if filled is not None:
            marks = {name: gone[rows].astype(float) for name, gone in filled.items()}
            gaps = _totals({SIZE: np.ones(units), **marks}, of_row, sized=False)
            by_cluster = cluster_rows(held, gaps.pop(SIZE), gaps)
    elif metric.kind == "conversion":
        ones = int(np.count_nonzero(held[metric.outcome]))
    if ones is not None and len(held) == 1 and len(rows):
        return bernoulli(metric.outcome, len(rows), ones)  # what the sums would give, at once
    third = metric.kind == "ratio" or cluster is not None
    found = centred(
        held,
        third=third,
        successes=ones,
        units=units,
        clipped=clipped,
        by_cluster=by_cluster,
    )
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
        if sized and SIZE not in found:  # it is what the outcome's total is divided by
            found[SIZE] = [float(part.stop - part.start) for part in parts]
    return found


# The table


@dataclass(frozen=True, slots=True, eq=False)
class UnitTable:
    """A table that passed every check, with one row per unit; nothing in it changes."""

    frame: nw.DataFrame
    metrics: tuple[Metric, ...]
    names: Mapping[str, str | None]  # the columns of "arm", "unit", "exposed", "date", "cluster"
    numbers: Mapping[str, np.ndarray]  # by column: floats, NaN where missing
    arms: tuple[str, ...]  # their labels, in order
    arm: np.ndarray  # of each row, as its place in `arms`
    cluster: np.ndarray | None  # of each row, as a number; None without clusters
    splits: Mapping[str, Split]  # by segment column: the segment of each row
    panel: DayPanel | None = None
    # the rows the table had by unit and day, before one was kept of each
    daily: Mapping[str, np.ndarray] = field(default_factory=dict)
    # by column of a metric's own, on the rows of `panel`: floats, NaN where missing
    uptake: Metric | None = None  # of an encouragement, as a conversion of the column UPTAKE
    took: np.ndarray | None = None  # of each unit of a `panel`, the place of the day it took up
    asked: Mapping[str, np.ndarray] = field(default_factory=dict)
    # columns of no metric that a unit asked for, by name: as in `numbers`, or a category as text

    def columns(
        self, metric: Metric, found: dict[str, np.ndarray] | None = None
    ) -> dict[str, np.ndarray]:
        """A metric's columns with its rules for missing values applied (§1.3 step 6).

        A category is text, None where missing. `cap` and `floor` are not applied yet.
        `found` gives the measured columns, by unit, in place of those of the whole table.
        """
        if found is None and self.panel is not None:
            found = self.panel.whole(metric, self._by_row(metric))
        elif found is None:
            found = {name: self.numbers[name] for name in metric.measured}
        if metric.missing == "zero" and self.panel is None:
            found = {name: _filled(col, np.isnan(col), 0.0) for name, col in found.items()}
        elif metric.missing == "skip":
            outcome = found[metric.outcome]
            found[metric.outcome] = _filled(outcome, self.left_out(metric), math.nan)
        for name in metric.covariates:
            if name not in self.numbers:
                found[name] = as_labels(self.frame[name])
            elif name not in found:
                found[name] = self._covariate(metric, name)
        return found

    def _by_row(self, metric: Metric) -> dict[str, np.ndarray]:
        """A metric's own columns by unit and day."""
        return {name: self.daily[name] for name in metric.measured}

    def waiting(self, metric: Metric) -> dict[str, int]:
        """Units per arm whose window of the metric is not over by the table's last day."""
        if self.panel is None:
            return {}
        return self.count(~self.panel.over(metric, self._by_row(metric)))

    def filled(self, metric: Metric) -> dict[str, np.ndarray]:
        """By covariate, the units whose gap a number filled."""
        return {name: self._gone(name) for name in metric.filled if name in self.numbers}

    def gap_shares(self) -> dict[tuple[str, str], list[np.ndarray]]:
        """Over clusters, for each metric and covariate with gaps that a rule fills: each arm's
        clusters' shares of the units the metric keeps that had one. Whole arms, whatever `by=` is.
        """
        found = {}
        for metric in self.metrics if self.cluster is not None else ():
            kept = metric.missing == "zero" or ~self.left_out(metric)
            for name, gone in self.filled(metric).items():
                for place in range(len(self.arms)) if gone.any() else ():
                    mine = kept & (self.arm == place)
                    sizes = np.bincount(self.cluster[mine])
                    gaps = np.bincount(self.cluster[mine], gone[mine])
                    shares = found.setdefault((metric.name, name), [])
                    shares.append(gaps[sizes > 0] / sizes[sizes > 0])
        return found

    def recorded(self, metric: Metric) -> float:
        """`DayPanel.recorded` of the metric's columns."""
        return self.panel.recorded(metric, self._by_row(metric))

    def through(self, metric: Metric, edges: Sequence[float]) -> list[dict[str, np.ndarray]]:
        """`columns` with each unit's values through each edge, a day of the panel in rising order;
        NaN where the wait of the metric is not over there.
        """
        walk = self.panel.by_day(metric, self._by_row(metric), "cumulative")
        ends = _later(self.panel.exposed, wait_of(metric))
        at, held, found = -1, {}, []
        for edge in edges:
            place = np.searchsorted(self.panel.line, edge + 1) - 1  # the last day starting by it
            while at < place:
                at, _, held = next(walk)
            values = {name: np.where(ends > edge, math.nan, held[name]) for name in held}
            found.append(self.columns(metric, values))
        return found

    def left_out(self, metric: Metric) -> np.ndarray:
        """The units without a value of a metric, a ratio's when either column lacks one."""
        return np.logical_or.reduce([np.isnan(self.numbers[name]) for name in metric.measured])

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
        # One value everywhere is that value: the sum over the count may miss its last digit.
        mean = seen[0] if seen.min() == seen.max() else exact_sum(seen.tolist()) / len(seen)
        return _filled(column, gone, float(mean))

    def takers(self, place: int | None = None) -> np.ndarray:
        """Which units took up an encouragement, 1 or 0: by a day's place, or so far.

        One whose days for it are not over counts as it stands (encouragement §1.2).
        """
        if self.panel is None:
            return self.numbers[UPTAKE]
        last = len(self.panel.labels) - 1 if place is None else place
        return (self.took <= last).astype(float)

    def _with_uptake(
        self,
        metric: Metric,
        columns: Mapping[str, np.ndarray],
        asked: Sequence[str],
        place: int | None = None,
    ) -> Mapping[str, np.ndarray]:
        """A metric's columns and, after them, what its unit asked for of uptake."""
        if not asked:
            return columns
        takers = self.takers(place)
        given = {UPTAKE: takers}
        if TAKEN in asked:
            given[TAKEN] = _limited(metric, columns[metric.outcome])[0] * takers
        return {**columns, **{name: given[name] for name in asked}}

    def values(
        self,
        order: np.ndarray | None,
        metric: Metric,
        date: Day | None = None,
        *,
        needs: Mapping[str, Needs] = NO_NEEDS,
    ) -> dict[str, np.ndarray]:
        """`Reading.values` without a trend, once the order of its units is known.

        The uptake of a unit whose days for it are not over is NaN here, as an outcome is.
        """
        found, asked = self.columns(metric), needs.get(metric.name, Needs()).columns
        found |= {name: self.asked[name] for name in asked if name in self.asked}
        if UPTAKE in asked:
            found[UPTAKE] = self.columns(self.uptake)[UPTAKE]
        found[metric.outcome], _ = _limited(metric, found[metric.outcome])
        return found if order is None else {name: column[order] for name, column in found.items()}

    def values_by_day(
        self, order: np.ndarray | None, trend: str
    ) -> Callable[[Metric, Day], dict[str, np.ndarray]]:
        """`Reading.values` with a trend. Each metric's days go forward only, in one pass over the
        table, whose running totals would else be added up again for every day.
        """
        begun = {}
        units = slice(None) if order is None else order

        def values(metric: Metric, date: Day) -> dict[str, np.ndarray]:
            if metric.name not in begun:
                begun[metric.name] = self.panel.by_day(metric, self._by_row(metric), trend)
            for place, counted, columns in begun[metric.name]:
                if self.panel.labels[place] == date:
                    return {
                        name: np.where(counted, column, math.nan)[units]
                        for name, column in columns.items()
                    }
            raise InternalError("the days of a metric are read once each, in order")

        return values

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
        row, exposed = "(row)", self.frame[self.names["exposed"]]
        keys = dict.fromkeys(filter(None, (self.names["exposed"], self.names["unit"])))
        order = self.frame.select(*keys).with_row_index(row).sort(*keys, row)[row].to_numpy()
        if exposed.dtype != nw.String:
            return order
        # Days written as text go by their day, "d9" before "d10"; within one, the units keep order.
        day = read_line(exposed, "exposed").number[order]
        return order[np.argsort(day, kind="stable")]

    def assigned(self) -> Arms:
        """How many units, and clusters, each arm has; a repeated unit was refused before."""
        clusters = None
        if self.cluster is not None:
            # Each once in every arm it has units in, which is one arm if clusters were assigned.
            _, first = np.unique(self.cluster * len(self.arms) + self.arm, return_index=True)
            clusters = self.count(first)
        mixed = None if self.names["unit"] is None else 0
        entered = None if clusters else self._entered()
        return Arms(self.count(), clusters, unassigned=0, mixed=mixed, entered=entered)

    def _entered(self) -> dict[tuple[float, str], int] | None:
        """`Arms.entered`: how many units of each arm entered on each day."""
        if self.names["exposed"] is None:
            return None
        if (number := entry_days(self.frame[self.names["exposed"]])) is None:
            return {}
        days, day = np.unique(number, return_inverse=True)
        counts = np.bincount(day * len(self.arms) + self.arm, minlength=len(days) * len(self.arms))
        return dict(zip(product(days.tolist(), self.arms), counts.tolist(), strict=True))

    def count(self, rows: np.ndarray | None = None) -> dict[str, int]:
        """Units per arm, of all rows or of those picked."""
        arm = self.arm if rows is None else self.arm[rows]
        return dict(
            zip(self.arms, np.bincount(arm, minlength=len(self.arms)).tolist(), strict=True)
        )

    def in_segments(self, by: Split) -> dict[str, dict[str, int]]:
        """The units, or where whole clusters were assigned those, of each segment by arm."""
        cells = by.place * len(self.arms) + self.arm
        if self.cluster is not None:
            pairs = self.cluster * len(by.labels) + by.place
            cells = cells[np.unique(pairs, return_index=True)[1]]
        counts = np.bincount(cells, minlength=len(by.labels) * len(self.arms))
        rows = counts.reshape(len(by.labels), len(self.arms)).tolist()
        named = (dict(zip(self.arms, row, strict=True)) for row in rows)
        return dict(zip(by.labels, named, strict=True))

    def moments(
        self,
        metrics: Iterable[Metric],
        by: Split | None,
        trend: str | None = None,
        needs: Mapping[str, Needs] = NO_NEEDS,
    ) -> dict[Slice, Moments]:
        """Each metric's moments by arm, in every segment when there is a split and on every day
        when there is a trend; those of `uptake` are of all enrolled units.
        """
        segments, group = (None,), self.arm
        if by is not None:
            segments, group = by.labels, by.place * len(self.arms) + self.arm
        slices = list(product(segments, self.arms))
        groups, found = group_rows(group, len(slices), self.cluster), {}
        for metric in metrics:
            need = needs.get(metric.name, Needs())
            asked = () if need.values else need.columns
            name = None if metric is self.uptake else metric.name
            filled = self.filled(metric) if need.clusters else None
            for day, now, columns in self._by_day(metric, asked, groups, trend):
                sums = group_moments(metric, columns, now, filled)
                for (segment, arm), one in zip(slices, sums, strict=True):
                    if one is not None:
                        found[Slice(name, arm, segment, day)] = one
        return found

    def _by_day(
        self, metric: Metric, asked: Sequence[str], groups: Groups, trend: str | None
    ) -> Iterator[tuple[Day | None, Groups, Mapping[str, np.ndarray]]]:
        """Each day with the units that count on it, sorted into their groups only once, and every
        unit's values; without a trend all of them once.
        """
        if trend is None:
            enrolled = metric is self.uptake
            columns = {UPTAKE: self.takers()} if enrolled else self.columns(metric)
            yield None, groups, self._with_uptake(metric, columns, asked)
            return
        if metric is self.uptake and trend == "daily":
            trend = "cumulative"  # who took up by that day, not on it
        both = trend == "completed" and self.uptake is not None
        ends = self.panel.span(self.uptake)[1] if both else 0  # uptake's own days must be over too
        for place, counted, columns in self.panel.by_day(metric, self._by_row(metric), trend):
            here = (counted & (ends <= place))[groups.order]
            before = np.concatenate([[0], np.cumsum(here)])
            now = Groups(groups.order[here], before[groups.stops].tolist(), None)
            yield self.panel.labels[place], now, self._with_uptake(metric, columns, asked, place)

    def single(self) -> set[str]:
        """The columns that hold floats of 32 bits."""
        return {name for name, kind in self.frame.schema.items() if kind == nw.Float32}

    def day_notes(self, trend: str | None = None, *, looks: bool = False) -> tuple[Note, ...]:
        """What to know of units whose days are not all in the table: units whose window is not
        over, or that count some without their first days. At a look, the units whose window of
        any metric, or of taking up, is not over are left out of every metric: one note counts
        them, on the metric whose window is the longest.
        """
        notes, units = [], self.count()
        if self.panel is None:
            return ()
        overs = {m.name: self.panel.over(m, self._by_row(m)) for m in self.metrics}
        if looks and self.metrics:
            uptake = [self.uptake] if self.uptake else []
            waits = [self.panel.over(m, self._by_row(m)) for m in uptake]
            everyone = np.logical_and.reduce([*overs.values(), *waits])
            longest = max(self.metrics, key=wait_of)
            notes.append(not_over(longest, self.count(~everyone), units))
        for metric in self.metrics:
            over = overs[metric.name]
            if trend is None and not looks and windowed(metric):
                notes.append(not_over(metric, self.count(~over), units))
            if trend != "daily":  # a row of one day needs no other
                counted = self.panel.cut(metric) & (over | (trend == "cumulative"))
                notes.append(cut_off(metric, self.count(counted), units))
        return tuple(filter(None, notes))

    def fills(self) -> dict[tuple[str, str, str], int]:
        """How many units of each arm had a gap in a covariate that the metric has a rule for, by
        metric, covariate and arm. A category has only one rule: that a gap counts by itself.
        """
        return {
            (metric.name, name, arm): units
            for metric in self.metrics
            if metric.covariate_missing != "refuse"
            for name in metric.covariates
            if name in self.numbers or metric.covariate_missing == "indicator"
            for arm, units in self.count(self._gone(name)).items()
            if units
        }

    def _gone(self, name: str) -> np.ndarray:
        """The units without a value of a column."""
        number = self.numbers.get(name)
        return missing(self.frame[name]) if number is None else np.isnan(number)


def _filled(column: np.ndarray, gone: np.ndarray, value: float) -> np.ndarray:
    return np.where(gone, value, column) if gone.any() else column
