"""The sums per arm of a table whose rows are gone, or that you computed yourself.

Section numbers are those of docs/development/methods/plain.md.
"""

import math
from collections import Counter
from collections.abc import Container, Iterable, Mapping
from dataclasses import dataclass, field, fields, replace
from decimal import Decimal
from fractions import Fraction
from functools import reduce
from itertools import product
from numbers import Integral, Real
from os import PathLike
from typing import NoReturn

import numpy as np

from increment.cells import NOTES, SIZE, TAKEN, UPTAKE, Arms, Day, Note, Slice, Trigger
from increment.columns import RESERVED, as_values, open_table
from increment.design import in_order, label
from increment.errors import IncrementError, listed, refuse, to_float
from increment.metrics import Metric, as_call, written
from increment.moments import GAPS, Moments, bernoulli, covariance, exact_mean, spread
from increment.numerics import rounded
from increment.result import as_plain, from_plain
from increment.sample_ratio import REASONS
from increment.spec import TRENDS, Spec, unreadable, write_file

STATS = ("metric", "arm", "n", "mean", "sd", "successes")  # the columns `from_stats` reads
JUDGED = ("name", "role", "better", "margin_lift", "margin_diff", "method", "prior", "description")
# the options of a metric that change how it is judged or named, and none of its sums
SINGLE = 2**30  # how much coarser floats of 32 bits are, twice: a total of a few adds up more
PER_UNIT = {
    "reason": "it needs a value of every unit, and a summary holds sums per arm",
    "route": "incr.analyze(<the table>, ...)",
}


@dataclass(frozen=True, slots=True, eq=False, repr=False)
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
    uptake: tuple[str, int | None] | None = None
    # of an encouragement: the column of who took up, and its `uptake_days`
    trends: Mapping[tuple[str, str | None], Mapping[Slice, Moments]] = field(default_factory=dict)
    # (trend, segment column or None) -> the same moments on each day; from a warehouse only
    days: tuple[Day, ...] = ()  # every day of those, in order
    notes: tuple[Note, ...] = ()  # what the source has to say of the units it left out
    source: str | None = None  # as in `Reading`
    trigger: Trigger | None = None
    segment_arms: Mapping[tuple[str, str, str], int] = field(default_factory=dict)
    # segment column, segment, arm -> what `arms` tests of it: its units, or its whole clusters
    waiting: Mapping[Slice, int] = field(default_factory=dict)
    # metric and arm -> units without a value only because their window is not over
    control: str | None = None  # the control its call named, for an analysis that names none

    @classmethod
    def from_stats(
        cls,
        stats: object,
        *,
        metrics: Iterable[Metric],
        enrolled: Mapping[object, int] | None = None,
    ) -> "Summary":
        """A summary you computed: a table with a row per metric and arm.

        A mean's row has `metric`, `arm`, `n`, `mean` and `sd`, the sample's (divided by n - 1);
        a conversion's has `metric`, `arm`, `n` and `successes`. An arm of nobody, and for a mean
        one of a single unit or with an empty `sd`, gives a result row without numbers and with
        the reason. `enrolled` is
        how many units each arm was given, also those without a value: with it the arm sizes can be
        checked.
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
        columns = [as_values(frame[name]) for name in frame.columns]
        for cells in zip(*columns, strict=True):
            row = dict.fromkeys(STATS) | dict(zip(frame.columns, cells, strict=True))
            key = _stated_key(row, named)
            if key in found:
                route = "stats=<the table with one row per metric and arm>"
                reason = "another row has the same metric and arm"
                _wrong("duplicate_units", "arm", route, reason, key)
            found[key] = _stated(named[key.metric], key, row)
        told = {key.metric for key in found}
        for name in named:
            if name not in told:
                route = f"stats=<the table with rows of {name!r}> or metrics=<without it>"
                refuse("unknown_metric", field="metrics", value=name, route=route)
        if found and all(math.isnan(held.c2[0][0]) for held in found.values()):
            route = "stats=<the table with the standard deviation of each arm as 'sd'>"
            _wrong("missing_values", "sd", route, "it is empty in every row", next(iter(found)))
        arms = Arms(_largest(found), unchecked="not_counted")
        if enrolled is not None:
            arms = Arms(_enrolled(enrolled, found))
            for name, arm in product(named, [arm for arm, units in arms.units.items() if units]):
                # Units were enrolled and no row tells of them: none has a value.
                found.setdefault(Slice(name, arm), _of_mean(named[name].outcome, 0, 0.0, 0.0))
        return cls(metrics, arms, found, backend=str(frame.implementation))

    def __add__(self, other: "Summary") -> "Summary":
        """The summary of both tables together."""
        if not isinstance(other, Summary):
            return NotImplemented
        same = self.metrics == other.metrics and self.columns == other.columns
        same = same and self.splits.keys() == other.splits.keys() and self.uptake == other.uptake
        if not same or self.arms.unchecked != other.arms.unchecked:
            route = "summaries made by the same call, each on a part of the units"
            refuse("conflicting_option", field="summary", value=other, route=route)
        if "date" in self.columns or self.trends:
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
            entered=_entered(self.arms, other.arms),
        )
        fills = _added(self.fills, other.fills)
        control = self.control if self.control == other.control else None
        found = {"arms": arms, "moments": found, "splits": splits, "fills": fills}
        found["segment_arms"] = _added(self.segment_arms, other.segment_arms)
        # The only notes that parts without days have: judged again, on the columns that either names.
        said = [note for note in (*self.notes, *other.notes) if note.code == "single_precision"]
        single = {name for note in said for name in note.details["columns"]}
        held = {None: found["moments"], **splits}
        notes = [
            note
            for by, sums in held.items()
            for note in single_precision(self.metrics, sums, single, by)
        ]
        return replace(self, control=control, notes=tuple(notes), **found)

    def __eq__(self, other: object) -> bool:
        """By what it holds; a sum that is not a number, of a covariate with a gap, equals another."""
        if not isinstance(other, Summary):
            return NotImplemented
        return all(
            _comparable(getattr(self, one.name)) == _comparable(getattr(other, one.name))
            for one in fields(self)
        )

    __hash__ = None

    def save(self, path: str | PathLike) -> None:
        """Write the summary to a file that `incr.load` reads: sums and labels, and no unit's id.

        Over clusters with a covariate it also holds a row of totals for each cluster, without the
        cluster's name: a cluster of one user is that user's values. This file is what to share.
        """
        write_file(path, "summary", _nulled(as_plain(self)))

    def __repr__(self) -> str:
        """What it holds, in a line: its metrics, the size of each arm and how it is split."""
        clusters, sizes = self.arms.clusters or {}, []
        word = "units with a value" if self.arms.unchecked == "not_counted" else "units"
        for arm in in_order(self.arms.units):  # a warehouse gives them in any order
            sizes.append(f"{arm} {self.arms.units[arm]} {word}")
            sizes[-1] += f" in {clusters[arm]} clusters" if arm in clusters else ""
        parts = [listed([metric.name for metric in self.metrics], "metrics")]
        parts += [listed(sizes, "arms"), *(f"also by {by}" for by in self.splits)]
        parts += [f"also {trend} by day" for trend in dict.fromkeys(one for one, _ in self.trends)]
        return f"Summary({'; '.join(parts)})"


def single_precision(
    metrics: Iterable[Metric],
    sums: Mapping[Slice, Moments],
    single: Container[str],
    by: str | None = None,
    trend: str | None = None,
) -> list[Note]:
    """A note on each metric whose spread is no more than the rounding of `single`, its columns that
    hold floats of 32 bits: of a ratio, what is left beside its rate; with a covariate, beside that.
    `sums` are those of an analysis with this `by` and `trend`, and the note is on it alone.
    """
    found = []
    for metric in metrics:
        columns = [name for name in metric.columns if name in single]
        held = (one for key, one in sums.items() if key.metric == metric.name and one.n > 1)
        if columns and any(_is_rounding(metric, one) for one in held):
            message = (
                f"{', '.join(map(repr, columns))} hold floats of 32 bits, about seven digits, "
            )
            message += "and the spread that is tested is as small as their rounding"
            details = {"columns": columns, "by": by, "trend": trend}
            found.append(Note("single_precision", message, metric.name, details=details))
    return found


def _is_rounding(metric: Metric, sums: Moments) -> bool:
    """Whether an arm's spread is some that values of 32 bits have by their rounding alone."""
    weights = [(0, Fraction(1))]
    if metric.kind == "ratio" or SIZE in sums.names:
        below = exact_mean(sums, 1)
        weights += [(1, -exact_mean(sums) / below)] if below else []
    if len(metric.covariates) == 1 and metric.covariates[0] in sums.names:
        x = sums.names.index(metric.covariates[0])
        square = covariance(sums, x, x)
        if square and math.isfinite(square):
            moved = sum(by * Fraction(covariance(sums, j, x)) for j, by in weights)
            weights.append((x, -moved / Fraction(square)))
    left = spread(sums, weights)
    level = sum(abs(by * exact_mean(sums, j)) for j, by in weights)
    return 0 < left <= rounded(SINGLE * level)


def _merged(one: Mapping[Slice, Moments], other: Mapping[Slice, Moments]) -> dict[Slice, Moments]:
    """The moments of two tables of different units, a slice of only one of them kept as it is."""
    found = dict(one)
    for key, sums in other.items():
        found[key] = found[key] + sums if key in found else sums
    return found


def _entered(one: Arms, other: Arms) -> dict | None:
    """`Arms.entered` of both; no days are known where one that has units has none to tell."""
    if one.entered is None or other.entered is None:
        return None
    counted = [arms.entered for arms in (one, other) if any(arms.units.values())]
    return reduce(_added, counted, {}) if all(counted) else {}


def _added(one: Mapping, other: Mapping) -> dict:
    """Two tables of counts together, a name in only one of them kept as it is."""
    return {key: one.get(key, 0) + other.get(key, 0) for key in {**one, **other}}


def _largest(sums: Mapping[Slice, Moments]) -> dict[str, int]:
    """The most units any metric has, by arm: all that is known of an arm from its statistics."""
    found = Counter()
    for key, held in sums.items():
        found[key.arm] = max(found[key.arm], held.n)
    return dict(sorted(found.items()))


def units_of(sums: Moments) -> int:
    """The units that sums are of, also when they are kept by cluster."""
    return sums.n if sums.units is None else sums.units


def with_clusters(spec: Spec, summary: Summary) -> Spec:
    """The spec with the clusters a summary was made of, whatever the metrics: every rule reads them."""
    column, design = summary.columns.get("cluster"), spec.design
    if column and design.kind == "randomized" and design.cluster is None:
        return spec.replace(design=replace(design, cluster=column))
    return spec


def uptake_of(spec: Spec) -> tuple[str, int | None] | None:
    """The column of who took up an encouragement, and the days in which it counts."""
    column = getattr(spec.design, "uptake", None)
    return None if column is None else (column, spec.design.uptake_days)


def summed_as(metric: Metric) -> dict[str, object]:
    """The options of a metric that its sums depend on: of an index its columns, not its weights."""
    found = {name: value for name, value in as_call(metric).items() if name not in JUDGED}
    if metric.index is not None:
        found["index"] = metric.measured, metric.before  # before exposure: not added up by day
    return found


def summable(metric: Metric, *, clustered: bool = False) -> bool:
    """Whether sums per arm can answer for a metric: else it needs a value of every unit. Over
    clusters each keeps its row, which serves any number of covariates.
    """
    return (
        metric.kind not in ("quantile", "custom")
        and (len(metric.covariates) < 2 or clustered)
        and metric.covariate_missing != "indicator"
    )


def refuse_summed(metric: Metric) -> NoReturn:
    """Refuse a metric that no sums per arm can answer."""
    refuse("unsupported", field="metrics", value=metric.name, **PER_UNIT)


# Files


def summary_in(body: object, source: str) -> Summary:
    """The summary in a saved file, checked; `source` is where the file was."""
    try:
        summary = from_plain(body, Summary, "the summary", gaps=True)
        _check_whole(summary)
    except IncrementError as broken:  # a metric that no call can declare
        unreadable(source, str(broken).splitlines()[0])
    except ValueError as broken:
        unreadable(source, str(broken))
    return summary


def _comparable(value: object) -> object:
    """A field in a form that compares by value, whatever the order of a mapping."""
    if isinstance(value, Mapping):
        return {name: _comparable(item) for name, item in value.items()}
    return _nulled(as_plain(value))


def _nulled(plain: object) -> object:
    """Plain data with null for a number that is not finite: a covariate with a gap has such sums."""
    if isinstance(plain, dict):
        return {name: _nulled(item) for name, item in plain.items()}
    if isinstance(plain, list):
        return list(map(_nulled, plain))
    return None if isinstance(plain, float) and not math.isfinite(plain) else plain


def _check_whole(summary: Summary) -> None:
    """ValueError for sums that no table of these metrics and arms gives."""
    metrics = {metric.name: metric for metric in summary.metrics}
    for metric in summary.metrics:
        dated = summary.source is not None or "date" in summary.columns
        clustered = summary.columns.get("cluster") is not None
        if not summable(metric, clustered=clustered) or not (
            dated or (metric.days, metric.band) == (None, None)
        ):
            raise ValueError(f"no summary holds such a metric as {metric.name!r}")
    for name, covariate, _ in summary.fills:
        one = metrics.get(name)
        if not one or covariate not in one.covariates or one.covariate_missing == "refuse":
            raise ValueError(
                f"it counts filled gaps of {covariate!r}, which {name!r} does not fill"
            )
    unknown = [note.code for note in summary.notes if note.code not in NOTES]
    unknown += [trend for trend, _ in summary.trends if trend not in TRENDS]
    unknown += [word for word in (summary.arms.unchecked,) if word not in {None, *REASONS}]
    if unknown:
        raise ValueError(f"no summary has the word {unknown[0]!r}")
    held = [(summary.moments, None, None)]
    held += [(sums, by, None) for by, sums in summary.splits.items()]
    held += [(sums, by, trend) for (trend, by), sums in summary.trends.items()]
    for sums, by, trend in held:
        for key, one in sums.items():
            split = (key.segment is None, key.date is None) == (by is None, trend is None)
            fits = key.metric is None or (key.metric in metrics and _fits(metrics[key.metric], one))
            fits = fits and _rows_fit(metrics.get(key.metric), one)
            if not (split and fits and key.arm in summary.arms.units and _possible(one)):
                raise ValueError(f"no table gives such sums of the metric {key.metric!r}")
    # In statistics of your own an arm may lack a metric; a table has every metric of every unit.
    there = [arm for arm, units in summary.arms.units.items() if units and summary.columns]
    for name, arm in product(metrics, there):
        if Slice(name, arm) not in summary.moments:
            raise ValueError(f"it lacks the sums of the metric {name!r} in the arm {arm!r}")
    told = (summary.trigger or summary).arms.units
    every = summary.columns and summary.source is None and summary.arms.unchecked != "not_counted"
    for name, arm in product(metrics, there if every else ()):
        one, valued = metrics[name], units_of(summary.moments[Slice(name, arm)])
        # Nor has a unit a value yet whose window is not over.
        if one.missing != "skip" and one.days is None and one.band is None and valued < told[arm]:
            raise ValueError(f"units of {arm!r} lack a value, and {name!r} does not skip them")
    for key, units in summary.waiting.items():
        sums = summary.moments.get(key)
        whole = sums is not None and (key.segment, key.date) == (None, None)
        if not whole or not 0 <= units <= told.get(key.arm, 0) - units_of(sums):
            raise ValueError(f"no table has so many units waiting of the metric {key.metric!r}")


def _fits(metric: Metric, sums: Moments) -> bool:
    """Whether the sums are of a metric's columns, with the counts that its kind and limits need."""
    own = tuple(name for name in sums.names if name not in (SIZE, UPTAKE, TAKEN))
    counted = metric.kind == "conversion" and sums.units is None
    if not sums.n and sums.successes is None:  # of nobody your own statistics give no count
        counted = False
    limited = (metric.floor, metric.cap) != (None, None)
    return (own, sums.successes is not None, sums.clipped is not None) == (
        tuple(dict.fromkeys(metric.columns)),  # an index's input may be the covariate too
        counted,
        limited,
    )


def _rows_fit(metric: Metric | None, sums: Moments) -> bool:
    """Whether the rows of clusters, where there are any, are those of the sums."""
    rows = sums.by_cluster
    if rows is None:
        return True
    if metric is None:
        return False
    filled = metric.covariates if metric.covariate_missing in ("mean", "zero") else ()
    totals = (name for name in sums.names if name != SIZE)
    names = (SIZE, *totals, *(GAPS + name for name in filled))
    if not (len(rows) == sums.n and rows.names == names and rows.of(SIZE).sum() == sums.units):
        return False
    # A covariate no unit has leaves its totals NaN, as the library writes them; they are checked
    # below against the sums, and every other column must be finite.
    nullable = set(metric.covariates)
    if not all(np.isfinite(rows.of(name)).all() for name in rows.names if name not in nullable):
        return False
    # Each column's total over the clusters is n * ref + c1, correctly rounded.
    for name, ref, c1 in zip(sums.names, sums.ref, sums.c1, strict=True):
        if name == SIZE:
            continue
        column, expected = rows.of(name), sums.n * ref + c1
        if name in nullable and math.isnan(expected):
            if not np.isnan(column).all():
                return False
        elif not (
            np.isfinite(column).all()
            and abs(column.sum() - expected) <= 1e-9 * (1 + np.abs(column).sum())
        ):
            return False
    return True


def _possible(sums: Moments) -> bool:
    """Whether the parts of an arm's moments go together."""
    size, n = len(sums.names), sums.n
    shapes = {len(sums.ref), len(sums.c1), len(sums.c2), *map(len, sums.c2)}
    counted = 0 <= (sums.successes or 0) <= n <= (n if sums.units is None else sums.units)
    return shapes == {size} and counted and not any(sums.c2[at][at] < 0 for at in range(size))


# A table of statistics


def _check_stated(metric: Metric) -> None:
    """Refuse a metric that a mean and a spread, or two counts, do not describe."""
    if metric.kind not in ("mean", "conversion"):
        route = "incr.analyze(<a table with one row per unit>, ...)"
        reason = f"a row of statistics cannot hold a {metric.kind}"
        value = metric.name
        refuse("unsupported", field="metrics", value=value, route=route, reason=reason)
    for name in summed_as(metric):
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
    n = _whole("n", _stated_number("n", row["n"], key), 0, math.inf, key)
    # Nobody has no mean, and fewer than two have no spread: there an empty cell counts as 0.
    empty = {name for name in used if row[name] is None or row[name] != row[name]}
    empty &= {"sd"} if n else {"mean", "sd", "successes"}
    number = {name: 0 if name in empty else _stated_number(name, row[name], key) for name in used}
    if counted:
        ones = _whole("successes", number["successes"], 0, n, key)
        return bernoulli(metric.outcome, n, ones) if n else _of_nobody(metric.outcome)
    if number["sd"] < 0:
        _wrong("impossible_moments", "sd", "sd=<a number of at least 0>", "it is below 0", key)
    for name, least in (("mean", 1), ("sd", 2)):
        if n < least and number[name]:
            reason = f"fewer than {least} units have none"
            _wrong("impossible_moments", name, f"{name}=None or n=<their number>", reason, key)
    square = (n - 1) * number["sd"] * number["sd"] if n > 1 else 0.0
    if not math.isfinite(square):
        route = "stats=<the table with the metric divided by a power of ten>"
        _wrong("not_representable", "sd", route, "no float holds its square times n", key)
    unknown = n > 1 and "sd" in empty  # NaN, which `compare.fault` gives its reason
    return _of_mean(metric.outcome, n, number["mean"], math.nan if unknown else square)


def _of_mean(column: str, n: int, centre: float, square: float) -> Moments:
    return Moments((column,), n, (float(centre),), (0.0,), ((float(square),),))


def _of_nobody(column: str) -> Moments:
    """The counts of a conversion that no unit has a value of."""
    return replace(_of_mean(column, 0, 0.0, 0.0), successes=0)


def _stated_number(name: str, value: object, key: Slice) -> float | int:
    route = f"{name}=<a finite number>"
    if value is None:
        _wrong("missing_values", name, route, "it is empty", key)
    if isinstance(value, bool) or not isinstance(value, Real | Decimal):
        _wrong("not_numeric", name, route, "it is not a number", key)
    found = to_float(value)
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


def _enrolled(given: object, sums: Mapping[Slice, Moments]) -> dict[str, int]:
    """The units of each arm as the user counted them, refused unless the statistics fit in."""
    route = "enrolled={'<arm>': <how many units it was given>}"
    if not isinstance(given, Mapping):
        refuse("invalid_option", field="enrolled", value=given, route=route)
    found: dict[str, int] = {}
    for one, units in given.items():
        arm, reason = label(one), None
        if arm is None or arm in found or arm in RESERVED:
            reason = "every arm needs a label of its own"
        elif isinstance(units, bool) or not isinstance(units, Integral) or units < 0:
            reason = "its count is no whole number of at least 0"
        if reason:
            refuse("invalid_option", field="enrolled", value=arm, route=route, reason=reason)
        found[arm] = int(units)
    for key, held in sums.items():
        if key.arm not in found:
            reason = "the statistics have rows of this arm"
            refuse("invalid_option", field="enrolled", value=key.arm, route=route, reason=reason)
        if held.n > found[key.arm]:
            reason = f"more of its units have a value of {key.metric!r} than it was given"
            refuse(
                "impossible_moments", field="enrolled", value=key.arm, route=route, reason=reason
            )
    return found
