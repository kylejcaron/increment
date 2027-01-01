"""From a row per unit, still in the warehouse, to the sums per arm that a `Summary` holds.

A sum of squares is taken about a value close to the group's own mean, so that a large offset costs
no digits: first the centres are formed, then the residuals are added up (§3).
"""

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import reduce
from itertools import combinations_with_replacement
from operator import and_

import ibis
import numpy as np
import pyarrow as pa

from increment.cells import SIZE, TAKEN, UPTAKE, Needs, Slice
from increment.design import label
from increment.errors import refuse
from increment.metrics import Metric
from increment.moments import Moments, bernoulli, centred, cluster_rows
from increment.segments import MISSING
from increment.warehouse.statement import Statement, anchor
from increment.warehouse.units import as_float, without_nan

NONE = ibis.null("float64")


@dataclass(frozen=True, slots=True)
class SumRequest:
    """The columns to sum over the units one metric uses; without a name, over all of them."""

    metric: Metric | None
    names: tuple[str, ...]  # as in `Moments.names`
    clusters: bool = False  # whether each cluster's row is kept: its moments are made of the rows

    @property
    def own(self) -> tuple[str, ...]:
        """The metric's columns that are no covariate: a unit lacking one is left out."""
        return self.metric.measured if self.metric else ()


def requests(
    metrics: Iterable[Metric],
    needs: Mapping[str, Needs],
    uptake: str | None,
    *,
    clustered: bool,
) -> list[SumRequest]:
    """What to sum for the metrics, and for the uptake of all units. Of clusters, each total is
    divided by their size, which stands second as any denominator does.
    """
    size = (SIZE,) if clustered else ()
    found = [SumRequest(None, (UPTAKE, *size))] if uptake else []
    for metric in metrics:
        need = needs.get(metric.name, Needs())
        first, *others = dict.fromkeys(metric.columns if need.moments else metric.measured)
        own = (first, *(() if metric.kind == "ratio" else size), *others)
        each = clustered and need.clusters
        found.append(SumRequest(metric, (*own, *need.columns), clusters=each))
    return found


class Sums:
    """The sums of `requests` over the units of a table with `value_<name>` and `in_<name>`."""

    def __init__(
        self,
        query: Statement,
        asked: Sequence[SumRequest],
        *,
        splits: Sequence[str],
        clustered: bool,
        uptake: str | None,
        units: object,
        cubed: bool = False,
        centred: Sequence[str] | None = None,
    ) -> None:
        self.query, self.asked, self.splits, self.cubed = query, asked, splits, cubed
        # The splits whose groups share a centre, all by default: such groups add up by their sums.
        self.centred = splits if centred is None else centred
        self.clustered, self.uptake = clustered, uptake
        self._steps: dict[tuple[str, ...], object] = {}
        self.means = self._means(units)

    def _means(self, units: object) -> object | None:
        """The mean over all units of each covariate whose gaps it fills."""
        wanted = {
            name
            for one in self.asked
            if one.metric is not None and one.metric.covariate_missing == "mean"
            for name in one.metric.covariates
        }
        if not wanted:
            return None
        found = {}
        for name in sorted(wanted):
            value = ibis.ifelse(units.counted, number(units, name), NONE)
            # One value everywhere is that value: a plain SUM of it may miss the last digits.
            mean = self.query.total(value) / value.count().nullif(0)
            found[f"mean_{name}"] = ibis.ifelse(value.min() == value.max(), value.max(), mean)
        return self.query.step("means", units.aggregate(**found))

    def of(self, units: object, part: str, names: Sequence[str] | None = None) -> object:
        """A row per group of arm, the segments of `names` (default: all splits) and day, with the
        sums of each request. Of clusters, each cluster is added up first, then the clusters.
        """
        splits = self.splits if names is None else names
        keys = ["arm", *(f"value_{name}" for name in splits)]
        keys += ["date"] if "date" in units.columns else []
        used = self._used_step(units, keys, f"{part}_used")
        if self.clustered:
            used = self.query.step(f"{part}_clusters", self._by_cluster(used, keys))
        centres = {}
        for m, one in self._added():
            size = []
            for j in range(len(one.names)):  # a constant is its own centre, whatever its average is
                held = used[f"x{m}_{j}"]
                low, high = held.min(), held.max()
                centre = ibis.ifelse(low == high, low, held.mean())
                centres[f"px{m}_{j}"] = centre
                size.append(ibis.greatest(high - centre, centre - low))  # as far as any value is
            if self.cubed:
                centres |= {f"qx{m}_{j}": most for j, most in enumerate(size)}
            # Variances and covariances are subtracted from each other: SUM would lose too much.
            if len(size) > 1 and not self.query.careful:
                count = used.count(where=used[f"has{m}"])
                for j, k in combinations_with_replacement(range(len(size)), 2):
                    centres[f"k{m}_{k}_{j}"] = anchor(count, size[j], size[k])
        centred = self.centred if names is None else names
        by = ["arm", *(f"value_{name}" for name in centred), *keys[len(splits) + 1 :]]
        centres = self.query.step(f"{part}_centres", used.group_by(by).aggregate(**centres))
        same = [used[key].identical_to(centres[key]) for key in by]
        found = used.join(centres, same, rname="{name}_right")
        found = found.group_by(keys).aggregate(**self._sums(found))
        return self.query.step(f"{part}_sums", found.mutate(part=ibis.literal(part)))

    def _added(self) -> list[tuple[int, SumRequest]]:
        """The requests whose sums are added up here, with their places."""
        return [(m, one) for m, one in enumerate(self.asked) if not one.clusters]

    def clusters(self, units: object) -> list[object]:
        """Steps with a row per arm and cluster, and per segment of each split, for the requests
        that keep cluster rows: a covariate's gaps need them. The others are summed over clusters
        by `of()`, so a cluster with units in two segments is one in each row.
        """
        if not any(one.clusters for one in self.asked):
            return []
        keys = [f"value_{name}" for name in self.splits]
        used = self._used_step(units, ["arm", *keys], "clusters_used")
        found = []
        for at, split in enumerate([[], *([key] for key in keys)]):
            part = f"clusters_{at}"
            rows = self._by_cluster(used, ["arm", *split], kept=True)
            found.append(self.query.step(part, rows.mutate(part=ibis.literal(part))))
        return found

    def _used_step(self, units: object, keys: Sequence[str], name: str) -> object:
        """The per-unit step for these keys, made once for every request that reads them."""
        if tuple(keys) not in self._steps:
            self._steps[tuple(keys)] = self.query.step(name, self._used(units, keys))
        return self._steps[tuple(keys)]

    def _used(self, units: object, keys: Sequence[str]) -> object:
        """Each request's columns, null for a unit it does not use: `x<m>_<j>` for the j-th column of
        the m-th request, `on<m>` for whether the unit counts and `has<m>` for whether it is used.
        """
        # NaN is no segment of its own: a cluster with units in it and in null would count twice.
        columns = {key: without_nan(units[key]) for key in keys}
        if self.clustered:
            columns["cluster"] = units.cluster
        if self.means is not None:
            units = units.cross_join(self.means)
        for m, one in enumerate(self.asked):
            read = one.own or (self.uptake,)  # the uptake of all units has no metric
            on = reduce(and_, [units[f"in_{name}"] for name in read], units.counted)
            has = reduce(and_, [self._known(one, name, units) for name in one.own], on)
            # A unit whose window is not over is there without a value; on a day not its own it is not.
            columns |= {f"on{m}": on if "date" in keys else units.counted, f"has{m}": has}
            for j, name in enumerate(one.names):
                value = self._column(one, name, units)
                columns[f"x{m}_{j}"] = ibis.ifelse(has, value, NONE)
                if one.clusters and name in one.metric.filled:
                    columns[f"gap{m}_{j}"] = has & number(units, name).isnull()
            if one.metric is not None and (one.metric.floor, one.metric.cap) != (None, None):
                outcome = number(units, one.own[0]).coalesce(0.0)
                floor, cap = one.metric.floor, one.metric.cap
                low = ibis.literal(False) if floor is None else outcome < floor
                high = ibis.literal(False) if cap is None else outcome > cap
                columns |= {f"low{m}": has & low, f"high{m}": has & high}
        return units.select(**columns)

    def _known(self, one: SumRequest, name: str, units: object) -> object:
        """Whether a unit has a value of a metric's own column."""
        if one.metric.missing == "zero":
            return ibis.literal(True)
        return units[f"value_{name}"].notnull()

    def _column(self, one: SumRequest, name: str, units: object) -> object:
        """A column of a request with the metric's limits and its rule for covariates applied."""
        metric = one.metric
        if name == SIZE:
            return ibis.literal(1.0)
        if name == UPTAKE:
            return number(units, self.uptake)
        if name == TAKEN:
            return self._column(one, one.own[0], units) * number(units, self.uptake)
        value = number(units, name)
        if name in one.own and metric.missing == "zero":
            value = value.coalesce(0.0)
        if name == one.own[0]:
            value = value if metric.floor is None else ibis.greatest(value, metric.floor)
            return value if metric.cap is None else ibis.least(value, metric.cap)
        if name in one.own or metric.covariate_missing == "refuse":
            return value
        return value.coalesce(0.0 if metric.covariate_missing == "zero" else units[f"mean_{name}"])

    def _by_cluster(self, used: object, keys: Sequence[str], *, kept: bool = False) -> object:
        """The same by whole cluster: a cluster's value is its units' sum (§3.4). With `kept`, of the
        requests that keep those rows, with the units whose gaps were filled.
        """
        columns = {}
        for m, one in enumerate(self.asked):
            if one.clusters != kept:
                continue
            has = used[f"has{m}"]
            columns |= {f"on{m}": used[f"on{m}"].any(), f"has{m}": has.any()}
            for j, name in enumerate(one.names):
                columns[f"x{m}_{j}"] = self.query.total(used[f"x{m}_{j}"], has)
                if kept and name in one.metric.covariates and not self.query.careful:
                    columns[f"x{m}_{j}"] = self._exact_if_one(
                        used[f"x{m}_{j}"], columns[f"x{m}_{j}"]
                    )
            columns[f"units{m}"] = used.count(where=has)
            columns |= {
                f"{word}{m}": used.count(where=used[f"{word}{m}"])
                for word in ("low", "high")
                if f"{word}{m}" in used.columns
            }
            columns |= {
                f"gap{m}_{j}": used.count(where=used[f"gap{m}_{j}"])
                for j in range(len(one.names))
                if f"gap{m}_{j}" in used.columns
            }
        return used.group_by(*keys, "cluster").aggregate(**columns)

    def _exact_if_one(self, values: object, total: object) -> object:
        """The total of a cluster whose units share one value as the product, which a plain SUM
        misses by more than the unit that reads it for constant allows.
        """
        high = values.max()
        return ibis.ifelse(values.min() == high, high * values.count(), total)

    def _sums(self, table: object) -> dict[str, object]:
        """Counts, and the sums of residuals and of their products (§3.1)."""
        found = {}
        for m, one in self._added():
            has = table[f"has{m}"]
            found |= {f"on{m}": table[f"on{m}"].any(), f"n{m}": table.count(where=has)}
            left = [table[f"x{m}_{j}"] - table[f"px{m}_{j}"] for j in range(len(one.names))]
            for j, residual in enumerate(left):
                found[f"p{m}_{j}"] = table[f"px{m}_{j}"].max()
                found[f"a{m}_{j}"] = self.query.total(residual, has)
                found[f"gone{m}_{j}"] = table.count(where=has & residual.isnull())
                for k in range(j + 1):
                    name = f"k{m}_{j}_{k}"
                    exact = table[name] if name in table.columns else None
                    found[f"b{m}_{j}_{k}"] = self.query.total(residual * left[k], has, exact)
            if self._third(one):
                found[f"c{m}"] = self.query.total(left[1] * left[1] * left[1], has)
            if self.cubed and one.metric is not None:
                found |= self._cubes(table, m, left)
            if self.clustered:
                found[f"units{m}"] = table[f"units{m}"].sum()
            elif self._counted(one):
                found[f"ones{m}"] = table.count(where=has & (table[f"x{m}_0"] == 1.0))
            for word in ("low", "high"):
                if f"{word}{m}" in table.columns:
                    held = table[f"{word}{m}"]
                    moved = held.sum() if self.clustered else table.count(where=held)
                    found[f"{word}{m}"] = moved
        return found

    def _cubes(self, table: object, m: int, left: Sequence[object]) -> dict[str, object]:
        """The sums of the products of three residuals, each as a share of its column's largest: a
        cube of what a float holds may be more than one holds, on which some warehouses fail.
        """
        has, size = table[f"has{m}"], [table[f"qx{m}_{j}"] for j in range(len(left))]
        part = [one / most.nullif(0) for one, most in zip(left, size, strict=True)]
        found = {f"most{m}_{j}": most.max() for j, most in enumerate(size)}
        for i, j, k in combinations_with_replacement(range(len(left)), 3):
            found[f"cube{m}_{i}_{j}_{k}"] = self.query.total(part[i] * part[j] * part[k], has)
        return found

    def cubes(self, rows: Iterable[Mapping]) -> dict[str, dict[tuple[int, int, int], float]]:
        """By arm, the sums of `_cubes` in the metric's own units; an infinity where none holds it."""
        ((m, one),) = ((m, one) for m, one in enumerate(self.asked) if one.metric is not None)
        found = {}
        for row in rows:
            most = [row[f"most{m}_{j}"] or 0.0 for j in range(len(one.names))]
            found[label(row["arm"])] = {
                (i, j, k): (row[f"cube{m}_{i}_{j}_{k}"] or 0.0) * most[i] * most[j] * most[k]
                for i, j, k in combinations_with_replacement(range(len(most)), 3)
            }
        return found

    def _third(self, one: SumRequest) -> bool:
        return self.clustered or (one.metric is not None and one.metric.kind == "ratio")

    def _counted(self, one: SumRequest) -> bool:
        """Whether the first column holds zeros and ones, which are counted."""
        return one.metric is None or one.metric.kind == "conversion"

    # What came back

    def moments(self, rows: Iterable[Mapping], by: str | None) -> dict[Slice, Moments]:
        """The moments by arm, and by the segments of one column, of the rows of one part."""
        found: dict[Slice, Moments] = {}
        for row in rows:
            segment = None
            if by is not None:
                segment = segment_of(row[f"value_{by}"])
            for m, one in self._added():
                if not row[f"on{m}"]:
                    continue
                name = None if one.metric is None else one.metric.name
                key = Slice(name, label(row["arm"]), segment, row.get("date"))
                sums = self._made(one, m, row)
                found[key] = found[key] + sums if key in found else sums
        return found

    def of_clusters(self, table: pa.Table, by: str | None) -> dict[Slice, Moments]:
        """The moments, with their rows, of the requests that keep a row per cluster: by arm, and by
        the segments of one column.
        """
        columns = {name: table[name].to_numpy(zero_copy_only=False) for name in table.column_names}
        segments = [None] * table.num_rows
        if by is not None:
            segments = [segment_of(value) for value in table[f"value_{by}"].to_pylist()]
        arms = [label(value) for value in table["arm"].to_pylist()]
        groups: dict[tuple, list[int]] = {}
        for place, key in enumerate(zip(arms, segments, strict=True)):
            groups.setdefault(key, []).append(place)
        found = {}
        for m, one in enumerate(self.asked):
            if not one.clusters:
                continue
            for (arm, segment), places in groups.items():
                rows = np.array(places)
                if not columns[f"on{m}"][rows].any():
                    continue
                rows = rows[columns[f"has{m}"][rows].astype(bool)]
                found[Slice(one.metric.name, arm, segment)] = self._of_rows(one, m, columns, rows)
        return found

    def _of_rows(
        self, one: SumRequest, m: int, columns: Mapping[str, np.ndarray], rows: np.ndarray
    ) -> Moments:
        """The moments of one request in one group, from the group's clusters."""

        def held(name: str) -> np.ndarray:
            return np.asarray(columns[name][rows], dtype=float)

        totals = {name: held(f"x{m}_{j}") for j, name in enumerate(one.names)}
        units = held(f"units{m}")
        gaps = {
            name: held(f"gap{m}_{j}")
            for j, name in enumerate(one.names)
            if f"gap{m}_{j}" in columns
        }
        clipped = None
        if f"low{m}" in columns:
            clipped = int(held(f"low{m}").sum()), int(held(f"high{m}").sum())
        found = centred(
            totals,
            third=True,
            units=int(units.sum()),
            clipped=clipped,
            by_cluster=cluster_rows(totals, units, gaps),
        )
        self._check_held(one, found.ref, found.c2)
        return found

    def _made(self, one: SumRequest, m: int, row: Mapping) -> Moments:
        """The moments of one request in one group."""
        names, n = one.names, row[f"n{m}"]
        ones = None if self.clustered or not self._counted(one) else row[f"ones{m}"]
        if ones is not None and len(names) == 1 and n:
            return bernoulli(names[0], n, ones)
        span = range(len(names))
        lacking = [row[f"gone{m}_{j}"] > 0 for j in span]  # a unit has no value of a covariate

        def held(name: str, *places: int) -> float:
            value = row[name] or 0.0
            return math.nan if any(lacking[j] for j in places) else value

        ref = tuple(held(f"p{m}_{j}", j) for j in span)
        products = tuple(
            tuple(held(f"b{m}_{max(j, k)}_{min(j, k)}", j, k) for k in span) for j in span
        )
        self._check_held(one, ref, products)
        limited = f"low{m}" in row
        return Moments(
            names,
            n,
            ref,
            tuple(held(f"a{m}_{j}", j) for j in span),
            products,
            held(f"c{m}") if self._third(one) else None,
            ones,
            int(row[f"units{m}"]) if self.clustered else None,  # a sum of counts is a decimal
            (int(row[f"low{m}"] or 0), int(row[f"high{m}"] or 0)) if limited else None,
        )

    def _check_held(self, one: SumRequest, ref: tuple, products: tuple) -> None:
        """Refuse values so large that no float holds the sum of their squares."""
        squares = [products[j][j] for j in range(len(ref))]
        # Compensated sums turn an overflow into NaN; a covariate's gap is the only other NaN.
        own = [*ref[: len(one.own)], *squares[: len(one.own)]]
        if any(map(math.isinf, (*ref, *squares))) or any(map(math.isnan, own)):
            reason = "its values are so large that no float holds the sum of their squares"
            route = "the metric's columns divided by a power of ten"
            value = one.metric and one.metric.name
            refuse("not_representable", field="metrics", value=value, route=route, reason=reason)


def segment_of(value: object) -> str:
    """The label of a segment, as a dataframe's is."""
    return MISSING if value is None or value != value else label(value)


def number(units: object, name: str) -> object:
    """A column's values as floats."""
    return as_float(units[f"value_{name}"])


def account(
    units: object,
    asked: Sequence[SumRequest],
    *,
    clustered: bool,
    by_day: bool,
    steps: Sequence[str] = (),
) -> dict[str, object]:
    """Of a group of units: how many were assigned and count, how many values of each column cannot
    be used, and how many units each request leaves out because their window is not over (§4).
    A step that no request names counts its gaps and events too.
    """
    counted = units.counted
    found = {"assigned": units.count(), "used": units.count(where=counted)}
    if clustered:
        found |= {
            "clusters": units.cluster.nunique(),
            "clusters_used": units.cluster.nunique(where=counted),
            "no_cluster": units.cluster.isnull().sum(),
        }
    columns = dict.fromkeys(name for one in asked if one.metric for name in one.metric.columns)
    numbers = [name for name in columns if not units[f"value_{name}"].type().is_string()]
    for name in numbers:
        value, here = number(units, name), counted & units[f"in_{name}"]
        found[f"past_{name}"] = units.count(where=here & (value.isinf() | value.isnan()))
        found[f"none_{name}"] = units.count(where=here & value.isnull())
        found[f"odd_{name}"] = units.count(where=here & value.notin([0.0, 1.0]))
    for name in [*numbers, *steps]:
        here = counted & units[f"in_{name}"]
        if f"gaps_{name}" in units.columns:
            found[f"gaps_{name}"] = units[f"gaps_{name}"].sum()
        if f"events_{name}" in units.columns:
            found[f"events_{name}"] = units[f"events_{name}"].sum(where=counted)
        if f"skipped_{name}" in units.columns:
            found[f"skipped_{name}"] = units[f"skipped_{name}"].sum(where=here)
    if "settled" in units.columns:  # of an Exposures: the units that a look reads
        found["open_all"] = units.count(where=counted & ~units.settled)
    for m, one in enumerate(asked):
        on = reduce(and_, [units[f"in_{name}"] for name in one.own], counted)
        found[f"open{m}"] = units.count(where=counted & ~on)
        if one.metric is None or one.metric.covariate_missing != "refuse":
            continue
        # A unit the metric leaves out needs no covariate; by day it counts before its window is over.
        used = counted if by_day else on
        if one.metric.missing != "zero" and not by_day:
            used = reduce(and_, [units[f"value_{name}"].notnull() for name in one.own], used)
        for name in one.metric.covariates:
            if name in one.names:
                gone = units.count(where=used & units[f"value_{name}"].isnull())
                found[f"without{m}_{name}"] = gone
    return found
