"""Traffic weights from results so far (§2.3, §2.4, §3).

Section numbers are those of docs/development/methods/assignment.md.
"""

import copy
import json
import math
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from decimal import Decimal
from hashlib import sha256
from itertools import repeat
from numbers import Number, Real
from typing import Any, NamedTuple, NoReturn, Unpack

import narwhals as nw
import numpy as np
from scipy import special

from increment.assignment import FULL, _is_text
from increment.assignment.conditions import key_of, kind_of, meets
from increment.assignment.groups import (
    find_groups,
    properties_of,
    rounding_tolerance,
    weighed_over,
    within_of,
)
from increment.assignment.spread import Weighed
from increment.cells import Arms, Needs, Note, Slice
from increment.columns import as_values, holds, open_table, spelling_route
from increment.design import Sequential
from increment.errors import IncrementError, InternalError, check_choice, one_of, refuse
from increment.metrics import Metric, written
from increment.moments import Moments, covariance
from increment.moments import mean as mean_of
from increment.reading import (
    check_summary,
    schema,
    source_of,
    spelled_allocation,
    summary_notes,
    summary_of,
    unit_table,
)
from increment.spec import Spec, Unsplit, check_names
from increment.summary import Summary
from increment.tables import library
from increment.unit_table import Groups, UnitTable, group_moments, group_rows

GRID = (np.arange(4000) + 0.5) / 4000  # part of the result: other points move the last digit
OWN = 10  # an arm with this many results is judged on its own; below, it borrows from the rest
ENOUGH_NUMBERS = 30  # a number's arm needs this many results on each side of a split (§2.5)
EVEN = 0.10  # the share of traffic split evenly, so that no arm is starved
MOST_ARMS = 50  # the time grows with the square of the number
MOST_UNITS = 10**12
ARMS = f"arms: a mapping of 2 to {MOST_ARMS} arms to their results"
NEITHER = (str, bytes, Number, list, tuple, set, type(None))  # no mapping of arms and no table
# What a spec may declare for a test between arms, which a bandit does not make.
OF_A_TEST = ("alpha", "alternative", "fdr", "segment_correction", "segment_fdr")
LACKING = "{units} units have no value of {property}: they count for everybody and for no group "
LACKING += "that asks about it"


@dataclass(frozen=True, slots=True)
class BanditWeights:
    """Traffic weights for the next period, and the chances they come from."""

    revision: str  # a name for these weights: the same weights have the same one
    arms: list[dict[str, object]]  # `key` and `weight_bps`, as an experiment's `arms` takes them
    chance_clears_bar: dict[str, float | None] | None
    # by arm; None without `require`, and for an arm with no results on that metric
    chance_right_pick: dict[str, float]  # by arm; rounded, so they need not add up to 1
    even_bps: int  # the even tenth of the traffic, shared out whatever the chances
    steered: list[dict[str, object]]  # `key` and `weight_bps` from the chances alone (§2.4)
    expected: dict[str, float | None]  # by arm: the centre of the goal; None without results
    notes: tuple[Note, ...]  # cautions about a table's values; none from a mapping
    units: int | None = None  # the units behind the sums; None from a mapping
    segment: str | None = None  # the name of a group, with `when`; None outside groups
    when: Mapping[str, object] | None = None  # the properties a unit of the group has
    segments: tuple["BanditWeights", ...] = ()  # the groups, in order: the first a unit meets
    vary_by: tuple[str, ...] = field(default=(), compare=False)  # what the groups vary by
    unit: str | None = field(default=None, compare=False)  # the column of unit ids

    def to_dict(self) -> dict[str, object]:
        """The published record, written out field by field in this order."""
        record = {
            "revision": self.revision,
            "arms": self.arms,
            "chance_clears_bar": self.chance_clears_bar,
            "chance_right_pick": self.chance_right_pick,
            "even_bps": self.even_bps,
            "steered": self.steered,
            "expected": self.expected,
            "notes": [
                {
                    "code": note.code,
                    "message": note.message,
                    "metric": note.metric,
                    "arm": note.arm,
                    "details": dict(note.details),
                }
                for note in self.notes
            ],
        }
        if self.units is not None:
            record["units"] = self.units
        if self.segments:
            record["segments"] = [
                {"segment": one.segment, "when": one.when, **one.to_dict()} for one in self.segments
            ]
        return copy.deepcopy(record)  # as `asdict` gave: a caller's change reaches no field

    def for_unit(self, properties: Mapping[str, object]) -> "BanditWeights":
        """The weights for a unit with these properties: those of the first group it meets."""
        if not isinstance(properties, Mapping):
            route = "properties=<a mapping from property names to values>"
            refuse("invalid_option", field="properties", value=properties, route=route)
        for group in self.segments:
            if group.when is not None and meets(group.when, properties):
                return group
        return self

    def to_frame(
        self,
        units: object = None,
        *,
        values: str = "weights",
        backend: str | None = None,
    ) -> Any:
        """Each arm's weight, or expected value, for everybody and each group, or for each unit."""
        check_choice("values", values, ("weights", "expected"))
        arms = [arm["key"] for arm in self.arms]
        groups = (self, *self.segments)
        cells = {id(one): _values_of(one, values) for one in groups}
        if units is None:
            _check_arms(arms, ("segment", "units"))
            sizes = [one.units for one in groups]
            columns = {
                "segment": [one.segment or "" for one in groups],
                "units": sizes,
                **{arm: [cells[id(one)][arm] for one in groups] for arm in arms},
            }
            dtypes = {
                "segment": nw.String,
                "units": nw.Float64 if None in sizes else nw.Int64,
                **dict.fromkeys(arms, nw.Float64),
            }
            return _as_table(columns, dtypes, library(backend))

        frame = open_table(units, "units")
        for name in self.vary_by:
            if name not in frame.columns:
                route = f"units=<a table with the column {name!r}>"
                route += spelling_route(name, frame.columns)
                refuse(
                    "unknown_column",
                    field="units",
                    value=name,
                    allowed=tuple(frame.columns),
                    route=route,
                )
        _check_arms(arms, ("segment", *self.vary_by))
        for name in frame.columns:
            if name == "segment" or name in arms:
                route = f"units=<a table whose column {name!r} is renamed>"
                refuse("conflicting_option", field="units", value=name, route=route)

        given = [as_values(frame[name]) for name in self.vary_by]
        found: dict[tuple, BanditWeights] = {}
        picked = []
        for key in zip(*given, strict=True) if given else repeat((), len(frame)):
            memo = tuple((type(value), value) for value in key)
            if memo not in found:
                found[memo] = self.for_unit(dict(zip(self.vary_by, key, strict=True)))
            picked.append(found[memo])
        source = frame.implementation
        new = [
            nw.new_series(
                "segment", [one.segment or "" for one in picked], nw.String, backend=source
            )
        ]
        new += [
            nw.new_series(arm, [cells[id(one)][arm] for one in picked], nw.Float64, backend=source)
            for arm in arms
        ]
        table = frame.with_columns(new).select([*frame.columns, "segment", *arms])
        lib = library(backend) if backend is not None else str(source)
        if lib == str(source):
            return table.to_native()
        columns = {name: as_values(table[name]) for name in table.columns}
        known = [nw.col("segment").cast(nw.String), *(nw.col(arm).cast(nw.Float64) for arm in arms)]
        return nw.from_dict(columns, backend=lib).with_columns(known).to_native()


def _values_of(group: BanditWeights, values: str) -> dict[str, float | None]:
    """Each arm's weight in a group, or its expected value."""
    if values == "expected":
        return dict(group.expected)
    return {arm["key"]: arm["weight_bps"] / FULL for arm in group.arms}


def _check_arms(arms: Sequence[str], taken: Sequence[str]) -> None:
    """Refuse an arm whose label is the name of another column of the table."""
    for arm in arms:
        if arm in taken:
            new = f"{arm}_arm"
            route = f"the arm's label renamed in the table, such as {new!r}"
            refuse("conflicting_option", field="arms", value=arm, route=route)


def _as_table(columns: dict, dtypes: dict, backend: str) -> object:
    """A table of `backend` with these columns of these types."""
    return nw.from_dict(columns, schema=dtypes, backend=backend).to_native()


WITHIN = (
    "arms were handed out by {properties}: the arms compared have their results weighed over the "
    "values of {properties} as the units compared are"
)
WITHIN_RAW = "; the results of {arms} are not weighed and stay as they come"


class _Rate(NamedTuple):
    n: float
    successes: float


class _Number(NamedTuple):
    n: float
    mean: float
    sd: float


class _Bandit(NamedTuple):
    """The groups of `vary_by` with their weights and notes, the properties arms were handed out
    by (none when none), and everybody's results weighed over those (None when none)."""

    segments: tuple[BanditWeights, ...]
    lacking: tuple[Note, ...]
    flagged: tuple[str, ...]
    on_goal: list[_Rate | _Number] | None
    on_bar: list[_Rate | _Number] | None
    raw: tuple[str, ...]  # the arms with results that everybody's weighing leaves raw


def _weighed(w: Weighed, position: int, *, rate: bool) -> _Rate | _Number:
    """An arm's weighed results as the weights read them: its effective count, then its mean."""
    count = float(w.count[position])
    mean = float(w.mean[position])
    if rate:
        return _Rate(count, mean * count)
    return _Number(count, mean, float(np.sqrt(float(w.variance[position]) * count)))


class _Averages(NamedTuple):
    """What is believed of every arm's true average on one metric; the arms are independent."""

    below: Callable[[object], np.ndarray]  # each arm's chance to be below x: a row per arm
    above: Callable[[object], np.ndarray]  # the other tail, never one minus the first
    lowest: Callable[[int, np.ndarray], np.ndarray]  # arm k's values with these chances below
    highest: Callable[[int, np.ndarray], np.ndarray]  # and with these chances above


def bandit_weights(
    arms: object,
    spec: Spec | None = None,
    *,
    minimize: str | None = None,
    maximize: str | None = None,
    require: Mapping[str, Mapping[str, float]] | None = None,
    vary_by: Sequence[str] | None = None,
    **given: Unpack[Unsplit],
) -> BanditWeights:
    """The next period's traffic: a tenth split evenly, the rest by each arm's chance to be best.

    `arms` is a table with a row for each unit, in memory or in a warehouse, or a `Summary`; `spec`
    and the other keywords say how to read it, as for `incr.summarize`, and no control is needed.
    The allocation of `design=` only names arms, so that one without a row yet gets weight.

    Or `arms` maps each arm to its results by metric: `{"n", "mean", "sd"}` for a number per unit,
    `{"n", "successes"}` for yes or no. The best arm has the lowest or highest average of the
    metric in `minimize` or `maximize`, among the arms that clear the bar in `require`, such as
    `{"clean": {"at_least": 0.9}}`; if none does, it is the one nearest the bar.
    With few or mostly-zero results the chances are too sure.
    """
    lower, goal, bar = _goal(minimize, maximize, require)
    named = [("minimize" if lower else "maximize", goal)]
    named += [("require", bar[0])] if bar else []
    units, notes, unit, segments = None, (), None, ()
    if isinstance(arms, NEITHER):
        route = f"{ARMS}, or a table with a row for each unit, in memory or in a warehouse"
        refuse("invalid_option", field="arms", value=arms, route=f"{route}, or a Summary")
    if vary_by is not None:
        _check_vary_by(vary_by)
    if vary_by is not None and isinstance(arms, (Mapping, Summary)):
        route = "arms=<a table with a row for each unit>"
        reason = "groups are read from the rows of a table"
        refuse("unsupported", field="vary_by", value=vary_by, route=route, reason=reason)
    if isinstance(arms, Mapping):
        _check_names(given)
        for name, value in {"spec": spec, **given}.items():
            if value is not None:
                route = f"without {name}=, or arms=<a table with a row for each unit>"
                reason = "results by arm are already read"
                refuse("conflicting_option", field=name, value=value, route=route, reason=reason)
        keys, on_goal, on_bar = _results(arms, named)
    else:
        table = _table(arms, spec, given, named, bar, vary_by)
        keys, on_goal, on_bar = table.keys, table.on_goal, table.on_bar
        units, notes, unit = table.units, table.notes, table.unit
        if vary_by is not None:
            groups = _groups_of(table, lower=lower, bar=bar, vary_by=vary_by)
            segments, notes = groups.segments, notes + groups.lacking
            if groups.flagged:
                on_goal, on_bar = groups.on_goal, groups.on_bar
                message = WITHIN.format(properties=", ".join(groups.flagged))
                if groups.raw:
                    message += WITHIN_RAW.format(arms=", ".join(groups.raw))
                details = {"properties": list(groups.flagged), "raw": list(groups.raw)}
                notes += (Note("compared_within_property", message, details=details),)
    if on_bar and isinstance(on_bar[0], _Rate):
        _check_share(bar)
    return _weights_of(
        keys,
        on_goal,
        on_bar,
        lower=lower,
        bar=bar,
        units=units,
        notes=notes,
        unit=unit,
        vary_by=vary_by,
        segments=segments,
    )


def _weights_of(
    keys: list[str],
    on_goal: list[_Rate | _Number],
    on_bar: list[_Rate | _Number] | None,
    *,
    lower: bool,
    bar: tuple[str, str, float] | None,
    units: int | None,
    notes: tuple[Note, ...],
    unit: str | None,
    vary_by: Sequence[str] | None,
    segments: tuple[BanditWeights, ...] = (),
) -> BanditWeights:
    """The weights of these arms, from each arm's chance to be the right pick."""
    side, at = bar[1:] if bar else (None, None)
    right, clears = _chances(on_goal, lower, on_bar, side == "at_least", at)
    weights = [
        {"key": key, "weight_bps": weight}
        for key, weight in zip(keys, _basis_points(right), strict=True)
    ]
    steered = [
        {"key": key, "weight_bps": weight}
        for key, weight in zip(keys, _steered(right), strict=True)
    ]
    text = json.dumps(weights, ensure_ascii=False, separators=(",", ":"))
    if segments:  # the groups are part of the weights' name
        rule = {
            "arms": weights,
            "even_bps": round(EVEN * FULL),
            "steered": steered,
            "segments": [
                {"key": one.segment, "when": one.when, "arms": one.arms, "steered": one.steered}
                for one in segments
            ],
        }
        text = json.dumps(rule, ensure_ascii=False, separators=(",", ":"))
    shown = None
    if on_bar:
        found = zip(keys, on_bar, clears, strict=True)
        shown = {key: round(chance, 4) if results.n else None for key, results, chance in found}
    return BanditWeights(
        revision=f"bandit-{sha256(text.encode()).hexdigest()[:16]}",
        arms=weights,
        chance_clears_bar=shown,
        chance_right_pick={key: round(share, 4) for key, share in zip(keys, right, strict=True)},
        even_bps=round(EVEN * FULL),
        steered=steered,
        expected=dict(zip(keys, _centres(on_goal), strict=True)),
        notes=notes,
        units=units,
        vary_by=() if vary_by is None else tuple(vary_by),
        unit=unit,
        segments=tuple(segments),
    )


def _groups_of(
    table: "_TableResults",
    *,
    lower: bool,
    bar: tuple[str, str, float] | None,
    vary_by: Sequence[str],
) -> _Bandit:
    """The groups `find_groups` splits off by `vary_by`, each with the weights of its results,
    a note for each property that some unit lacks, and everybody's results weighed over the
    properties that arms were handed out by (§2.5).
    """
    rows, needs = table.rows, table.needs
    if rows is None or needs is None:
        raise InternalError("groups are read from the rows of their table")
    goal, keys, bar_metric = table.goal, table.keys, table.bar_metric
    metrics = [goal] if bar_metric is None else [goal, bar_metric]
    found = {metric.name: rows.values(None, metric, needs=needs) for metric in metrics}
    arm = np.array([keys.index(label) for label in rows.arms], dtype=np.intp)[rows.arm]
    columns = {metric.name: rows.columns(metric) for metric in metrics}  # each metric's own
    enough = [OWN if metric.kind == "conversion" else ENOUGH_NUMBERS for metric in metrics]
    side, at = bar[1:] if bar else (None, None)

    def sums(units: np.ndarray) -> list[list[_Rate | _Number]]:
        """Each metric's results by arm, summed in groups as the core sums them (§1.4)."""
        groups = group_rows(arm[units], len(keys))
        order = Groups(units[groups.order], groups.stops, None)
        return [
            _results_of(
                keys,
                dict(zip(keys, group_moments(metric, columns[metric.name], order), strict=True)),
                rate=metric.kind == "conversion",
            )
            for metric in metrics
        ]

    def compared_of(raw: list[list[_Rate | _Number]]) -> list[int]:
        """The arms with enough raw results on every metric: the ones weighed (§2.5)."""
        return [
            k
            for k in range(len(keys))
            if all(one[k].n >= need for one, need in zip(raw, enough, strict=True))
        ]

    def weighed(
        units: np.ndarray, raw: list[list[_Rate | _Number]]
    ) -> tuple[list[list[_Rate | _Number]], list[int]]:
        """Each metric's results over these units: the compared arms weighed over the cells of the
        flagged properties, the others as raw (§2.5). Also returns the arms with results that are
        left raw. Without a flagged property, `raw` itself and no arm."""
        if within is None:
            return raw, []
        compared, got = weighed_over(
            units,
            arm,
            outcomes,
            rates,
            np.array(compared_of(raw), dtype=np.intp),
            within,
            len(keys),
        )
        kept = set(compared.tolist())
        left = [k for k in range(len(keys)) if k not in kept and any(one[k].n for one in raw)]
        if not got:
            return raw, left
        out = [list(one) for one in raw]
        for metric_results, w, rate in zip(out, got, rates, strict=True):
            for position, k in enumerate(compared):
                metric_results[k] = _weighed(w, position, rate=rate)
        return out, left

    def leading(units: np.ndarray) -> int:
        """The arm with the largest chance to be the right pick, of those with enough results."""
        raw = sums(units)
        have = compared_of(raw)
        if not have:  # -1 is no arm's place: a side that no arm leads never joins (§2.5)
            return -1
        each, _ = weighed(units, raw)
        on_bar = None if bar_metric is None else [each[1][k] for k in have]
        right, _ = _chances([each[0][k] for k in have], lower, on_bar, side == "at_least", at)
        return have[int(np.argmax(right))]

    properties = {name: found[goal.name][name] for name in vary_by}
    for name in table.truths.intersection(vary_by):
        properties[name] = _truth_labels(properties[name])
    props = properties_of(properties)
    within = within_of(arm, props)
    outcomes = [found[metric.name][metric.outcome] for metric in metrics]
    rates = [metric.kind == "conversion" for metric in metrics]
    everybody = None
    left: list[int] = []
    if within is not None:
        every = np.arange(arm.size)
        each, left = weighed(every, sums(every))
        everybody = (each[0], None if bar_metric is None else each[1])
    groups = find_groups(arm, outcomes, rates, enough, props, leading, within)
    weights = []
    for when, mask in groups:
        units = np.flatnonzero(mask)
        each, _ = weighed(units, sums(units))
        group = _weights_of(
            keys,
            each[0],
            None if bar_metric is None else each[1],
            lower=lower,
            bar=bar,
            units=units.size,
            notes=(),
            unit=None,
            vary_by=None,
        )
        # in `vary_by` order, a number's bounds as at_least, then below: one table, one record
        ordered = {
            name: when[name] if isinstance(when[name], list) else dict(sorted(when[name].items()))
            for name in vary_by
            if name in when
        }
        weights.append(replace(group, segment=key_of(ordered), when=ordered))
    on_goal, on_bar = (None, None) if everybody is None else everybody
    flagged = () if within is None else within.names
    raw = tuple(keys[k] for k in left)
    return _Bandit(tuple(weights), _lacking(properties), flagged, on_goal, on_bar, raw)


def _truth_labels(values: np.ndarray) -> np.ndarray:
    """A truth column's values as text, `true` or `false`, and None where missing."""
    labels = np.where(values != 0, "true", "false").astype(object)
    labels[np.isnan(values)] = None
    return labels


def _lacking(properties: Mapping[str, np.ndarray]) -> tuple[Note, ...]:
    """A note for each property some unit has no value of: none, NaN or infinite (§2.5)."""
    notes = []
    for name, column in properties.items():
        if column.dtype.kind == "f":
            units = int(np.count_nonzero(~np.isfinite(column)))
        else:  # text, None where missing
            units = sum(value is None for value in column)
        if units:
            message = LACKING.format(units=units, property=name)
            details = {"property": name, "units": units}
            notes.append(Note("missing_property", message, details=details))
    return tuple(notes)


def _chances(
    goal: list[_Rate | _Number],
    lower: bool,  # noqa: FBT001
    bar: list[_Rate | _Number] | None,
    at_least: bool,  # noqa: FBT001
    at: float | None,
) -> tuple[list[float], list[float] | None]:
    """Each arm's chance to be the right pick, and its chance to clear the bar (§2.3)."""
    averages, goal = _averages(goal, None)
    play, miss = np.ones(len(goal)), np.zeros(len(goal))
    results: list[object] = goal
    if bar is not None:
        on_bar, bar = _averages(bar, at)
        results = list(zip(goal, bar, strict=True))
        play, miss = on_bar.above(at).ravel(), on_bar.below(at).ravel()
        if not at_least:
            play, miss = miss, play

    def beaten(k: int, chances: np.ndarray) -> float:
        """The chance over arm k's grid that every other arm is worse."""
        chances[k] = 1.0
        return float(np.prod(chances, axis=0).mean())

    worse = averages.above if lower else averages.below
    right = np.array(
        [
            play[k] * beaten(k, miss[:, None] + play[:, None] * worse(averages.lowest(k, GRID)))
            for k in range(len(goal))
        ]
    )
    if bar is not None:  # nobody clears: the arm nearest the bar
        value, farther = (
            (on_bar.lowest, on_bar.below) if at_least else (on_bar.highest, on_bar.above)
        )
        nearest = np.array(
            [
                miss[k] * beaten(k, farther(value(k, np.maximum(GRID * miss[k], 1e-300))))
                for k in range(len(goal))
            ]
        )
        if nearest.sum() > 0.0:
            right += math.prod(miss.tolist()) * nearest / nearest.sum()
    first = [results.index(one) for one in results]  # equal results share one value, so they tie
    right = right[first]
    return (right / right.sum()).tolist(), None if bar is None else play.tolist()


def _centres(goal: list[_Rate | _Number]) -> list[float | None]:
    """The centre of each arm's goal as believed; None for an arm with no results."""
    if isinstance(goal[0], _Rate):
        return [None if arm.n == 0 else (0.5 + arm.successes) / (arm.n + 1) for arm in goal]
    start, variance, read = _pooled(goal, None)
    return [None if arm.n == 0 else _student(arm, start, variance)[1] for arm in read]


def _averages(
    arms: list[_Rate | _Number], at: float | None
) -> tuple[_Averages, list[_Rate | _Number]]:
    """The arms' true averages, and the results as read; `at` is the bar on the bar's metric."""
    if isinstance(arms[0], _Rate):  # one imaginary result, worth `start` of a success (§3.1)
        start = 0.5 if at is None else at
        a = np.array([[start + arm.successes] for arm in arms])
        b = np.array([[1.0 - start + arm.n - arm.successes] for arm in arms])
        return _Averages(
            below=lambda x: special.betainc(a, b, x),
            above=lambda x: special.betaincc(a, b, x),
            lowest=lambda k, u: special.betaincinv(a[k], b[k], u),
            highest=lambda k, u: special.betainccinv(a[k], b[k], u),
        ), arms
    start, variance, arms = _pooled(arms, at)
    terms = np.array([_student(arm, start, variance) for arm in arms])
    df, centre, scale = terms[:, :1], terms[:, 1:2], terms[:, 2:]
    return _Averages(
        below=lambda x: special.stdtr(df, (x - centre) / scale),
        above=lambda x: special.stdtr(df, -(x - centre) / scale),
        lowest=lambda k, u: centre[k] + scale[k] * special.stdtrit(df[k], u),
        highest=lambda k, u: centre[k] - scale[k] * special.stdtrit(df[k], u),
    ), arms


def _pooled(arms: list[_Number], at: float | None) -> tuple[float, float, list[_Number]]:
    """The average an arm starts from, the variance of all results, and the arms as read (§3.2)."""
    seen = [arm for arm in arms if arm.n]
    total = sum(arm.n for arm in seen)
    if not total:
        return 0.0 if at is None else at, 1.0, arms
    first = seen[0].mean  # centred on it, so that a large common offset costs no digits
    average = first + sum(arm.n * (arm.mean - first) for arm in seen) / total
    start = average if at is None else at
    squares = sum((arm.n - 1) * arm.sd**2 + arm.n * (arm.mean - average) ** 2 for arm in seen)
    rounding = rounding_tolerance(total, max(abs(arm.mean) for arm in seen))
    if total >= 2 and squares > (total - 1) * rounding**2:
        return start, squares / (total - 1), arms
    gap = average - start  # no spread beyond rounding: every arm is at one level
    level = start if abs(gap) <= rounding else average
    flat = [_Number(arm.n, level, 0.0) if arm.n else arm for arm in arms]
    return start, gap**2 if level != start else 1.0, flat


def _student(arm: _Number, start: float, variance: float) -> tuple[float, float, float]:
    """Degrees of freedom, centre and scale of an arm's true average, as a Student t (§3.2)."""
    n, mean, sd = arm
    if n >= OWN:
        scale = max(sd, 1e-6 * math.sqrt(variance)) / math.sqrt(n)
        return n - 1, mean, max(scale, rounding_tolerance(n, abs(mean)))
    offset = mean - start
    rate = variance + (n - 1) * sd**2 / 2.0 + n * offset**2 / (2.0 * (n + 1))
    centre = start + n * offset / (n + 1)
    return n + 2, centre, math.sqrt(rate / ((1.0 + n / 2.0) * (n + 1)))


def _whole(raw: list[float]) -> list[int]:
    """Whole weights that add up: rounded down, what is left to the largest remainders (§2.4)."""
    weights = [math.floor(value) for value in raw]
    by_remainder = sorted(range(len(raw)), key=lambda k: weights[k] - raw[k])
    for k in by_remainder[: FULL - sum(weights)]:
        weights[k] += 1
    return weights


def _basis_points(shares: list[float]) -> list[int]:
    """The published weights: the even tenth plus the chances, in whole basis points."""
    return _whole([FULL * (EVEN / len(shares) + (1.0 - EVEN) * share) for share in shares])


def _steered(shares: list[float]) -> list[int]:
    """The weights from the chances alone; an arm rounded to 0 is raised to 1 (§2.4)."""
    weights = _whole([FULL * share for share in shares])
    for k, weight in enumerate(weights):
        if weight == 0:
            weights[k] = 1
            weights[max(range(len(weights)), key=weights.__getitem__)] -= 1
    return weights


# Reading a table: a unit's rows become the sums of its arm (§1.5).


class _TableResults(NamedTuple):
    """A table's arms, results, units and notes, and the rows that `vary_by=` reads."""

    keys: list[str]
    on_goal: list[_Rate | _Number]
    on_bar: list[_Rate | _Number] | None
    units: int
    notes: tuple[Note, ...]
    unit: str | None
    rows: UnitTable | None  # None without `vary_by=`
    needs: dict[str, Needs] | None  # what `rows` were read for; None without `vary_by=`
    goal: Metric  # the metric of the goal: its values are what the groups are split on
    bar_metric: Metric | None  # the metric of the bar, which the groups are split on beside it
    truths: frozenset[str]  # the `vary_by=` columns of truth values, split as `true` and `false`


def _check_vary_by(names: object) -> None:
    """Refuse a `vary_by=` that is no list of different names; a bare text is not one."""
    if (
        isinstance(names, (str, bytes))
        or not isinstance(names, Sequence)
        or not names
        or not all(isinstance(name, str) for name in names)
        or len(set(names)) != len(names)
    ):
        route = "vary_by=<a list of different column names>"
        refuse("invalid_option", field="vary_by", value=names, route=route)


def _check_properties(data: object, names: Sequence[str], spec: Spec) -> frozenset[str]:
    """Refuse a `vary_by=` column that the call reads for something else or the table lacks, or
    that holds a date or nothing a group can split on. A warehouse is asked for its schema alone.
    Returns the truth columns among them.
    """
    source, frame, declared = source_of(data), None, {}
    if source:
        kinds = schema(data)
        if source == "ibis":  # the schema leaves out a column of no use, which the table still has
            columns = tuple(data.columns)
        else:  # an `Exposures` names its own arm and unit
            columns, declared = tuple(kinds), data.declares
    else:
        frame = open_table(data, "arms")
        columns = tuple(frame.columns)
    metric_columns = (column for metric in spec.metrics or () for column in metric.columns)
    taken = {spec.arm or declared.get("arm"), spec.unit or declared.get("unit"), *metric_columns}
    truths: set[str] = set()
    for name in names:
        if name in taken:
            route = "vary_by=<columns other than the arm's, the unit's, the goal's and the bar's>"
            reason = "the call already reads it as the arm, the unit or a metric"
            refuse("conflicting_option", field="vary_by", value=name, route=route, reason=reason)
        if name not in columns:
            route = one_of("vary_by", columns)
            refuse("unknown_column", field="vary_by", value=name, allowed=columns, route=route)
        kind = kinds.get(name) if frame is None else holds(frame[name])
        held = _kinds_held(frame[name]) if frame is not None and kind == "category" else set()
        if len(held) > 1:
            route = f"arms=<the table with {name!r} as text>"
            reason = "its cells hold more than one kind of value, and a group splits on one kind"
            refuse("unsupported", field="vary_by", value=name, route=route, reason=reason)
        if frame is not None and None in held:  # objects no unit's value could meet as text
            dates = any(isinstance(cell, date) for cell in as_values(frame[name]))
            kind = "time" if dates else None
        if kind == "boolean":
            truths.add(name)
        if kind in ("category", "number", "boolean"):
            continue
        if kind == "time":
            route = "the days since a fixed day, as a number, or without vary_by="
            reason = "groups are not split on dates"
        else:
            route = "a text, number or truth column, or without vary_by="
            reason = "groups are split on the values of text, numbers and truth values"
        refuse("unsupported", field="vary_by", value=name, route=route, reason=reason)
    return frozenset(truths)


def _kinds_held(column: nw.Series) -> set[str | None]:
    """The kinds of value in a column of objects, a missing cell aside: `None` is a kind no
    group splits on, such as a date. Empty for a column of another type.
    """
    if column.dtype != nw.Object:
        return set()
    return {kind_of(cell) for cell in as_values(column) if cell is not None}


def _table(
    data: object,
    spec: object,
    given: Mapping[str, object],
    named: list[tuple[str, str]],
    bar: tuple[str, str, float] | None,
    vary_by: Sequence[str] | None,
) -> _TableResults:
    """As `_results`, from a table or a `Summary`, with its units and the notes on its values."""
    if spec is not None and not isinstance(spec, Spec):
        route = "spec=incr.Spec(...) or each option by its keyword"
        refuse("invalid_option", field="spec", value=spec, route=route)
    _check_names(given)
    _check_refused({name: value for name, value in given.items() if value is not None}, data)
    spec = (spec or Spec()).adding(**given)
    _check_options(spec, data)
    allocation = spec.design.allocation
    used = None if spec.metrics is None else _metrics(spec.metrics, named)
    if bar and used and not isinstance(data, Summary) and used[1].kind == "conversion":
        _check_share(bar)  # nothing in the data could change it
    rows: UnitTable | None = None
    needs: dict[str, Needs] | None = None
    truths: frozenset[str] = frozenset()
    if isinstance(data, Summary):
        summary = data
        _check_by_unit(summary)
        check_summary(summary, spec if used is None else spec.replace(metrics=used))
    else:
        spec = _as_read(spec, used)
        if vary_by is not None:
            truths = _check_properties(data, vary_by, spec)
            needs = {name: Needs(columns=tuple(vary_by), values=True) for _, name in named}
        try:
            summary = summary_of(data, spec)
            if needs is not None:
                rows = unit_table(data, spec, needs)  # checked as a bandit's groups need
        except IncrementError as refused:
            _refuse_table(refused)
    used = used or _metrics(summary.metrics, named)
    # The allocation is read from the call's own spec: the reader's has none.
    keys = _arms(summary, allocation)
    counted = (summary.trigger or summary).arms  # whose units the sums are of
    _check_sums(summary, used, keys, counted)
    about = {None, *(metric.name for metric in used)}
    notes = summary_notes(summary, spec, used, summary.arms, summary.moments)
    notes = tuple(note for note in notes if note.metric in about)
    read = [
        _results_of(
            keys,
            {arm: summary.moments.get(Slice(metric.name, arm)) for arm in keys},
            rate=metric.kind == "conversion",
        )
        for metric in used
    ]
    units = sum(counted.units.values())
    return _TableResults(
        keys,
        read[0],
        read[1] if len(read) > 1 else None,
        units,
        notes,
        summary.columns.get("unit"),  # data may name its own
        rows,
        needs,
        used[0],
        used[1] if bar else None,
        truths,
    )


def _check_names(given: Mapping[str, object]) -> None:
    """Refuse a keyword no spec has, offering only those a bandit takes."""
    check_names(given, without=("by", "trend", "sequential", "date", *OF_A_TEST))


def _check_refused(set_: Mapping[str, object], data: object) -> None:
    """Refuse, before data is read, the keywords set that say to read more than one total per arm,
    or how to test a difference between arms.
    """
    for name in ("by", "trend", "sequential", "date"):
        if (value := set_.get(name)) is not None:
            value = value.method if isinstance(value, Sequential) else value
            reason = "a bandit reads one total per arm"
            route = _without_days(data) if name == "date" else f"without {name}="
            refuse("unsupported", field=name, value=value, route=route, reason=reason)
    for name in OF_A_TEST:
        if name in set_:
            reason = "a bandit tests no difference between arms"
            value, route = set_[name], f"without {name}="
            refuse("unsupported", field=name, value=value, route=route, reason=reason)


def _check_options(spec: Spec, data: object) -> None:
    """Refuse, before data is read, the keywords of a spec that a bandit does not take."""
    _check_refused({name: getattr(spec, name) for name in spec.declared}, data)
    if spec.design.kind != "randomized":
        _refuse_design(spec.design.kind, "without design=")
    if spec.design.cluster is not None:
        _refuse_clusters(spec.design.cluster, "without cluster=")


def _refuse_table(refused: IncrementError) -> NoReturn:
    """The reader's refusal of a table, which is `arms` in this call and `data` in the reader's."""
    route = (refused.route or "").split(" or date=")[0]  # a bandit reads no days
    refuse(
        refused.code,
        field="arms" if refused.field == "data" else refused.field,
        value=refused.value,
        route=route.replace("data=", "arms="),
        allowed=refused.allowed,
        reason=refused.reason,
        details=refused.details,
    )


def _without_days(data: object) -> str:
    """The way on from rows per unit and day, which `date=` alone would only be refused without."""
    source = source_of(data)
    if source == "ibis":  # no summary of days is made in a warehouse
        return "arms=<a table with one row for each unit>"
    if source or isinstance(data, Summary):  # it is read by unit without being told of days
        return "without date="
    return "arms=incr.summarize(<the table>, ..., date=...)"


def _refuse_design(kind: str, route: str) -> None:
    reason = "a bandit assigns units at random"
    refuse("unsupported", field="design", value=kind, route=route, reason=reason)


def _refuse_clusters(value: object, route: str) -> None:
    reason = "a bandit counts units, not whole clusters"
    refuse("unsupported", field="cluster", value=value, route=route, reason=reason)


def _metrics(metrics: Iterable[Metric], named: list[tuple[str, str]]) -> list[Metric]:
    """The goal's metric and the bar's among those declared, refused unless a bandit can read them."""
    known = {metric.name: metric for metric in metrics}
    for word, name in named:
        if name not in known:
            route = one_of(word, known)
            refuse("unknown_metric", field=word, value=name, allowed=tuple(known), route=route)
    for word, name in named:
        _check_metric(word, known[name])
    return [known[name] for _, name in named]


def _check_metric(word: str, metric: Metric) -> None:
    if metric.kind not in ("mean", "conversion") or metric.band is not None:
        route = f"{word}=<a metric of incr.mean or incr.conversion of one column>"
        reason = "a bandit reads a number or a yes or no of each unit"
        refuse("unsupported", field=word, value=metric.name, route=route, reason=reason)
    options = {
        "covariate": ", ".join(metric.covariates) or None,
        "prior": metric.prior,
        "days": metric.days,
        "method": metric.method,
        "margin_lift": metric.margin_lift,
        "margin_diff": metric.margin_diff,
    }
    for name, value in options.items():
        if value is not None:
            route = f"{written(metric)} without {name}="
            route += ", on a table of the units whose days are over" if name == "days" else ""
            reason = "a bandit reads each unit's own value by its own rule"
            refuse("unsupported", field=name, value=value, route=route, reason=reason)


def _check_by_unit(summary: Summary) -> None:
    """Refuse a summary of clusters or of an encouragement, as the table it was made from is."""
    if summary.arms.clusters is not None:
        route = "incr.summarize(<the table>, ...) without cluster="
        _refuse_clusters(summary.columns.get("cluster"), route)
    if summary.uptake is not None:
        route = "incr.summarize(<the table>, ...) without design="
        _refuse_design("encouragement", route)


def _as_read(spec: Spec, used: list[Metric] | None) -> Spec:
    """The spec for the core's reader: the metrics used and no shares."""
    if used is not None:
        spec = spec.replace(metrics=used)
    # The shares only name arms here, and a spec with them refuses a control outside them.
    return spec.replace(design=replace(spec.design, allocation=None))


def _arms(summary: Summary, allocation: Mapping[str, float] | None) -> list[str]:
    """The arms of the table and those that only the allocation names."""
    found = dict.fromkeys(summary.arms.units)
    shares = spelled_allocation(found, allocation, "Randomized", "arms")
    if shares is not None:
        found |= dict.fromkeys(shares)
    few = "arms=<a table with rows of a second arm> or design=incr.Randomized(allocation="
    few += "{<each arm, also one without a row yet>: <its share>})"
    many = f"arms=<a table with at most {MOST_ARMS} arms>"
    label = "arms=<the table with a label that is not empty for every arm>"
    return _keys(found, count=few if len(found) < 2 else many, label=label)


def _check_sums(
    summary: Summary, used: Sequence[Metric], arms: Sequence[str], counted: Arms
) -> None:
    """Refuse an arm with units and no sums of a metric, statistics of your own with no `sd`
    where one is needed, which `from_stats` holds as NaN, and a mean of a size a mapping may
    not give (§1.4).
    """
    for metric in used:
        for arm in arms:
            sums = summary.moments.get(Slice(metric.name, arm))
            if sums is None and counted.units.get(arm):
                route = f"stats=<the table with a row of {metric.name!r} for {arm!r}, "
                route += "with n=0 if it has none>"
                refuse("missing_values", field=f"arms.{arm}", value=metric.name, route=route)
            if metric.kind == "mean" and sums and sums.n > 1 and math.isnan(sums.c2[0][0]):
                route = f"stats=<the table with the standard deviation of {arm!r} as 'sd'>"
                field = f"arms.{arm}.{metric.name}.sd"
                refuse("missing_values", field=field, value=None, route=route)
            if metric.kind == "mean" and sums and sums.n:
                sd = math.sqrt(covariance(sums)) if sums.n > 1 else 0.0
                if not (_sized(mean_of(sums)) and _sized(sd)):
                    route = f"{metric.name!r} on a scale, such as thousands, that keeps each arm's "
                    route += "average and standard deviation at 0 or of size 1e-100 to 1e100"
                    given = {"field": "metrics", "value": metric.name, "details": {"arm": arm}}
                    refuse("out_of_range", **given, route=route)


def _results_of(
    arms: Sequence[str], by_arm: Mapping[str, Moments | None], *, rate: bool
) -> list[_Rate | _Number]:
    """Each arm's results on one metric from its sums; an arm without sums has no results."""
    found: list[_Rate | _Number] = []
    for arm in arms:
        sums = by_arm[arm]
        if sums is None or not sums.n:
            found.append(_Rate(0, 0) if rate else _Number(0, 0.0, 0.0))
        elif rate:
            found.append(_Rate(sums.n, sums.successes))
        else:
            sd = math.sqrt(covariance(sums)) if sums.n > 1 else 0.0
            found.append(_Number(sums.n, mean_of(sums), sd))
    return found


# Reading the goal and the results. Faults are found in reading order (§7.4).


def _goal(
    minimize: object, maximize: object, require: object
) -> tuple[bool, str, tuple[str, str, float] | None]:
    """Whether lower is better, the metric, and the bar as metric, side and value."""
    if (minimize is None) == (maximize is None):
        code = "missing_option" if minimize is None else "conflicting_option"
        route = "exactly one of minimize='<metric>' and maximize='<metric>'"
        refuse(code, field="minimize", value=minimize, route=route)
    lower = maximize is None
    word, metric = ("minimize", minimize) if lower else ("maximize", maximize)
    if not isinstance(metric, str) or not metric:
        refuse("invalid_option", field=word, value=metric, route=f"{word}='<metric>'")
    if require is None:
        return lower, metric, None
    route = "require={'<another metric>': {'at_least': <bar>}} or {'at_most': <bar>}"
    one = isinstance(require, Mapping) and len(require) == 1
    named, bar = next(iter(require.items())) if one else (None, None)
    if not isinstance(named, str) or not named or named == metric:
        refuse("invalid_option", field="require", value=named or require, route=route)
    where = f"require.{named}"
    side = next(iter(bar)) if isinstance(bar, Mapping) and len(bar) == 1 else None
    if side not in ("at_least", "at_most"):
        refuse("invalid_option", field=where, value=bar, route=route)
    return lower, metric, (named, side, _number(bar[side], f"{where}.{side}"))


def _check_share(bar: tuple[str, str, float]) -> None:
    """Refuse a bar on a yes or no metric that is no share between none and all."""
    metric, side, at = bar
    if not 0 < at < 1:
        route = "a bar above 0 and below 1, the share that says yes"
        refuse("out_of_range", field=f"require.{metric}.{side}", value=at, route=route)


def _keys(
    arms: Collection[object],
    *,
    count: str = ARMS,
    label: str = "arms: every key as text that is not empty",
) -> list[str]:
    """The arms in the order of their keys, refused unless there are enough and each is text."""
    if not 2 <= len(arms) <= MOST_ARMS:
        refuse("out_of_range", field="arms", value=len(arms), route=count)
    for key in arms:
        if not _is_text(key):
            refuse("invalid_option", field="arms", value=key, route=label)
    return sorted(arms)


def _results(
    arms: Mapping[object, object], named: list[tuple[str, str]]
) -> tuple[list[str], list[_Rate | _Number], list[_Rate | _Number] | None]:
    """The arms by key, and their results on the goal's metric and on the bar's."""
    keys = _keys(arms)
    for key in keys:
        if not isinstance(arms[key], Mapping):
            route = "a mapping of metrics to the arm's results"
            refuse("invalid_option", field=f"arms.{key}", value=arms[key], route=route)
    for said, metric in named:
        if not any(metric in arms[key] for key in keys):
            route = f"{said}: a metric every arm reports"
            refuse("unknown_metric", field=said, value=metric, route=route)
    for _, metric in named:
        for key in keys:
            if metric not in arms[key]:
                route = f"arms.{key}.{metric}: the arm's results, or {{'n': 0, ...}} if it has none"
                refuse("missing_values", field=f"arms.{key}", value=metric, route=route)
    kinds = [[_is_rate(arms[key][metric], key, metric) for key in keys] for _, metric in named]
    for (_, metric), kind in zip(named, kinds, strict=True):
        if len(set(kind)) > 1:
            key = keys[kind.index(not kind[0])]
            route = f"{metric}: the same fields in every arm, as in {keys[0]}"
            value = list(arms[key][metric])
            refuse("invalid_option", field=f"arms.{key}.{metric}", value=value, route=route)
    read = [
        [_summary(arms[key][metric], f"arms.{key}.{metric}", rate=kind[0]) for key in keys]
        for (_, metric), kind in zip(named, kinds, strict=True)
    ]
    return keys, read[0], read[1] if len(read) > 1 else None


def _is_rate(given: object, key: str, metric: str) -> bool:
    fields = set(given) if isinstance(given, Mapping) else set()
    if fields != {"n", "successes"} and fields | {"sd"} != {"n", "mean", "sd"}:
        route = "{'n', 'mean', 'sd'} for a number per unit, {'n', 'successes'} for yes or no"
        refuse("invalid_option", field=f"arms.{key}.{metric}", value=given, route=route)
    return "successes" in fields


def _summary(given: Mapping[str, object], where: str, *, rate: bool) -> _Rate | _Number:
    """One arm's results on one metric; what its `n` makes meaningless is not looked at (§1.4)."""
    n = _count(given["n"], f"{where}.n", MOST_UNITS)
    if rate:
        return _Rate(n, _count(given["successes"], f"{where}.successes", n))
    mean = _number(given["mean"], f"{where}.mean") if n else 0.0
    if n < 2:
        return _Number(n, mean, 0.0)
    if given.get("sd") is None:
        route = f"{where}.sd: the standard deviation of the {n} results"
        refuse("missing_values", field=f"{where}.sd", value=None, route=route)
    sd = _number(given["sd"], f"{where}.sd")
    if sd < 0:
        refuse("out_of_range", field=f"{where}.sd", value=sd, route=f"{where}.sd: 0 or more")
    return _Number(n, mean, sd)


def _number(value: object, where: str) -> float:
    route = f"{where}: 0, or a number of size 1e-100 to 1e100"
    if isinstance(value, bool) or not isinstance(value, Real | Decimal):
        refuse("invalid_option", field=where, value=value, route=route)
    try:
        number = float(value)
    except (OverflowError, ValueError):  # a huge integer; a signalling NaN
        number = math.nan
    if not _sized(number):
        refuse("out_of_range", field=where, value=value, route=route)
    return number


def _sized(number: float) -> bool:
    """Whether a number is 0 or of a size whose squares the rule can add (§1.4)."""
    return not number or 1e-100 <= abs(number) <= 1e100


def _count(value: object, where: str, most: int) -> int:
    number = _number(value, where)
    if not number.is_integer() or not 0 <= number <= most:
        route = f"{where}: a whole number from 0 through {most}"
        refuse("out_of_range", field=where, value=value, route=route)
    return int(number)
