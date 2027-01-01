"""From a table of units, or a summary of one, to a `Reading`: arms, labels and sums per arm.

`read` serves one analysis; `summary_of` keeps the same sums without the rows. What the design or a
warehouse reads itself goes to its unit. Section numbers are those of
docs/development/methods/plain.md.
"""

import math
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import replace
from functools import partial
from itertools import combinations

import numpy as np
from narwhals.dependencies import is_ibis_table
from scipy import special

from increment import _units
from increment.cells import SIZE, Arms, Needs, Note, Reading, Slice, Trigger
from increment.columns import holds, open_table, spelling_route
from increment.design import in_order
from increment.errors import SHOWN, listed, refuse
from increment.metrics import Metric, written
from increment.moments import GAPS, Moments
from increment.numerics import p_value, welch_df
from increment.segments import MISSING, Split, split_by
from increment.spec import Spec
from increment.summary import (
    PER_UNIT,
    Summary,
    refuse_summed,
    single_precision,
    summable,
    summed_as,
    units_of,
    uptake_of,
)
from increment.table_checks import as_spelled, check_table, known_arms, known_control
from increment.unit_table import NO_NEEDS, UnitTable

DIFFERS = 0.001
# Shares are in [0, 1]; a spread within a few ulps of 1 is rounding of equal shares, not a spread.
ROUNDING = 4 * np.spacing(1.0)
# p-value below which what differs by arm is noted: missing values, segments (§10.3)
LEAST = 5  # units expected in a cell from which a chi-square is trusted
FILLED = {  # what became of a covariate's missing values, by `covariate_missing`
    "zero": "were given 0",
    "mean": "were given the mean of the others",
    "indicator": "are kept, and the gap is a covariate of its own where enough units have it",
}


def source_of(data: object) -> str | None:
    """The word of the unit that reads this data where it is stored; None for a table in memory."""
    if is_ibis_table(data):
        return "ibis"
    kind = getattr(data, "kind", None)
    return kind if isinstance(kind, str) and _units.find(kind, "summary") else None


def schema(data: object) -> dict[str, str]:
    """What each column of the data holds, for a unit's `needs`; one of no use is left out."""
    if word := source_of(data):
        return _units.require(word, "schema")(data)
    frame = open_table(data)
    found = {column: holds(frame[column]) for column in frame.columns}
    return {column: word for column, word in found.items() if word}


def read(data: object, spec: Spec, needs: Mapping[str, Needs] | None = None) -> Reading:
    """The data of one analysis: a table with a row per unit, or unit and day, a `Summary`, or what
    the design or a data source reads itself; the design comes first, as its table has its own shape.

    `needs` holds, by metric name, what its unit asks for; the plain estimator needs moments only.
    """
    needs = needs or {}
    if own := _units.find(spec.design.kind, "read"):
        return own(data, spec, needs)
    if isinstance(data, Summary):
        return read_summary(data, spec, needs)
    if word := source_of(data):
        return _units.require(word, "read")(data, spec, needs)
    control = spec.names()["control"]
    table = check_table(data, spec, needs, split_by(None, spec), control=control)
    by = table.splits.get(spec.by)
    arms, control = _arms(table.assigned(), spec, control)
    sums = table.moments(_summed(table, needs), by, spec.trend, needs)
    left = {m.name: table.count(table.left_out(m)) for m in table.metrics if m.missing == "skip"}
    skewness = {}
    once = spec.trend is None and spec.sequential is None  # else other notes and rules hold
    if by is not None and once and table.cluster is None:  # over clusters, their totals decide
        skewness = _skewness(table, by)
    units = values = None
    if any(need.values for need in needs.values()):
        order = table.arrival()
        units, values = table.units(order, by), partial(table.values, order, needs=needs)
        if spec.trend is not None:
            values = table.values_by_day(order, spec.trend)
    counted = {} if by is None else table.in_segments(by)
    return Reading(
        table.metrics,
        control,
        arms,
        sums,
        segments=() if by is None else by.labels,
        dates=() if spec.trend is None else table.panel.shown,
        units=units,
        values=values,
        notes=(
            *_notes(
                table.metrics,
                arms,
                left,
                table.fills(),
                sums,
                arms.units,
                _way(spec),
                shares=table.gap_shares(),
            ),
            *(() if by is None else _segments_by_arm(counted, arms)),
            *(() if by is None else _without_value(spec.by, by.labels)),
            *table.day_notes(spec.trend),
            *single_precision(table.metrics, sums, table.single(), spec.by, spec.trend),
        ),
        backend=str(table.frame.implementation),
        payload={},
        skewness=skewness,
        segment_arms=counted,
    )


def summary_of(
    data: object, spec: Spec, by: object = None, needs: Mapping[str, Needs] = NO_NEEDS
) -> Summary:
    """The summary of a table with one row per unit, whole and split by each column of `by`."""
    if _units.find(spec.design.kind, "read"):
        value, route = spec.design.kind, "incr.analyze(<the table>, design=<the design>)"
        reason = "it reads its whole table, and a summary holds sums per arm"
        refuse("unsupported", field="design", value=value, route=route, reason=reason)
    if word := source_of(data):
        return _units.require(word, "summary")(data, spec, by, needs)
    spec.names()
    _check_summed(spec.metrics, spec, needs)
    if spec.trend is not None:
        reason, route = "a summary of a table holds whole windows and no days", PER_UNIT["route"]
        refuse("unsupported", field="trend", value=spec.trend, route=route, reason=reason)
    table = check_table(data, spec, needs, split_by(by, spec), control=None)
    summed = _summed(table, needs)
    sums = partial(table.moments, summed, needs=needs)
    whole, splits = sums(None), {name: sums(held) for name, held in table.splits.items()}
    single = partial(single_precision, table.metrics, single=table.single())
    told = [note for by, held in {None: whole, **splits}.items() for note in single(held, by=by)]
    return Summary(
        table.metrics,
        table.assigned(),
        whole,
        splits,
        {role: column for role, column in table.names.items() if column is not None},
        table.fills(),
        str(table.frame.implementation),
        uptake_of(spec),
        notes=(*table.day_notes(), *told),
        segment_arms={
            (name, segment, arm): n
            for name, by in table.splits.items()
            for segment, held in table.in_segments(by).items()
            for arm, n in held.items()
        },
        waiting={
            Slice(metric.name, arm): units
            for metric in summed
            if metric is not table.uptake
            for arm, units in table.waiting(metric).items()
        },
        control=spec.control,
    )


def _summed(table: UnitTable, needs: Mapping[str, Needs]) -> list[Metric]:
    """What to sum: uptake, and each metric, without its covariates if its unit takes the values."""
    found = [] if table.uptake is None else [table.uptake]
    for metric in table.metrics:
        need = needs.get(metric.name, Needs())
        # A metric with limits is summed for its counts, also where its unit wants values alone.
        if need.moments or (metric.floor, metric.cap) != (None, None):
            found.append(replace(metric, columns=metric.measured) if need.values else metric)
    return found


def _check_summed(metrics: Iterable[Metric], spec: Spec, needs: Mapping[str, Needs]) -> None:
    """Refuse what no sums per arm can answer."""
    for metric in metrics:
        need = needs.get(metric.name, Needs())
        if not (need.moments or need.values):
            continue  # it is named, and nothing of it is asked
        clustered = getattr(spec.design, "cluster", None) is not None
        if need.values or not summable(metric, clustered=clustered):
            refuse_summed(metric)
    if spec.sequential is not None:
        refuse("unsupported", field="sequential", value=spec.sequential.method, **PER_UNIT)


# A summary


def read_summary(
    summary: Summary, spec: Spec, needs: Mapping[str, Needs], *, units: bool = False
) -> Reading:
    """The reading of the metrics a spec names, or of all of them. `units`: the source it was just
    made from is at hand, and gives a row per unit where that is asked for.
    """
    _check_summed(spec.metrics or summary.metrics, spec, needs)
    control = spec.control or summary.control
    if control is None:
        route, reason = "control='<the control arm>'", "it is the arm others are compared with"
        refuse("missing_option", field="control", value=None, route=route, reason=reason)
    metrics = check_summary(summary, spec)
    if asked := [one for one in metrics if needs.get(one.name, Needs()).clusters]:
        # A summary saved before clusters kept their rows has none.
        lacking = {key.metric for key, one in summary.moments.items() if one.by_cluster is None}
        for metric in asked:
            if metric.name in lacking:
                refuse_summed(metric)
    arms, control = _arms(summary.arms, spec, control)
    for metric in metrics:
        # Rows always give an arm its sums; a table of your own may lack control's.
        if Slice(metric.name, control) not in summary.moments:
            reason = f"it has no row of {metric.name!r} for control"
            route = "stats=<the table with a row for control under every metric>"
            refuse("too_few_arms", field="control", value=control, route=route, reason=reason)
    held, segments, moved, assigned = summary.moments, (), [], {}
    told = (summary.trigger or summary).arms
    if spec.by is not None:
        held = _by_segment(summary, spec.by)
        assigned = split_arms(summary.segment_arms, spec.by)
        segments = tuple(in_order({key.segment for key in held} or assigned))
        counted = assigned
        if summary.trigger is not None or not assigned:  # the rows are of the triggered units
            counted = _counted_in_segments(held, segments, told.units)
        moved = _segments_by_arm(counted, arms)
    if spec.trend is not None:
        held = _by_day(summary, spec.trend, spec.by)
    return Reading(
        metrics,
        control,
        arms,
        held,
        segments=segments,
        dates=() if spec.trend is None else summary.days,
        notes=(
            *summary_notes(summary, spec, metrics, arms, held, units=units),
            *moved,
            *_without_value(spec.by, segments),
        ),
        backend=summary.backend,
        source=summary.source,
        trigger=triggered(summary.trigger, arms),
        segment_arms=assigned,
    )


def check_summary(summary: Summary, spec: Spec) -> tuple[Metric, ...]:
    """The metrics to read, refused where the summary was made from other columns or options."""
    given = {role: getattr(spec, role) for role in ("arm", "unit", "exposed", "date")}
    given["cluster"] = getattr(spec.design, "cluster", None)
    for role, column in given.items():
        if column is not None and column != summary.columns.get(role):
            route = f"incr.summarize(<the table>, ..., {role}={column!r}) or without {role}="
            reason = f"the summary was made with {role}={summary.columns.get(role)!r}"
            refuse("conflicting_option", field=role, value=column, route=route, reason=reason)
    uptake = uptake_of(spec)
    if uptake not in (None, summary.uptake):
        value, days = uptake
        design = f"design=incr.Encouragement(uptake={value!r}, uptake_days={days})"
        route = f"incr.summarize(<the table>, ..., {design})"
        reason = "the summary was made without this uptake"
        refuse("conflicting_option", field="uptake", value=value, route=route, reason=reason)
    return _held(summary, spec.metrics or summary.metrics)


def summary_notes(
    summary: Summary,
    spec: Spec,
    metrics: Sequence[Metric],
    arms: Arms,
    held: Mapping[Slice, Moments],
    *,
    units: bool = False,
) -> tuple[Note, ...]:
    """The notes on a summary's values: its own, and those on values left out, filled or limited."""
    told = (summary.trigger or summary).arms
    left = {
        metric.name: {
            arm: n - units_of(summary.moments[Slice(metric.name, arm)])
            for arm, n in told.units.items()
        }
        for metric in metrics
        # A warehouse leaves units out without `missing=`: those whose window is not over. By day
        # they count on the days they have.
        if (spec.trend is None if summary.source else metric.missing == "skip")
        and told.unchecked != "not_counted"
    }
    return told_once(
        (
            *(note for note in summary.notes if _is_shown(note, spec)),
            *_notes(
                metrics,
                arms,
                left,
                summary.fills,
                held,
                told.units,
                _way(spec, units=units),
                shares=_shares(summary.moments, metrics),
            ),
        ),
        clustered=arms.clusters is not None,
    )


def split_arms(
    counts: Mapping[tuple[str, str, str], int], by: str | None
) -> dict[str, dict[str, int]]:
    """Of `Summary.segment_arms`, the segments of one column, in order, each by arm."""
    found: dict[str, dict[str, int]] = {}
    for (column, segment, arm), n in counts.items():
        if column == by:
            found.setdefault(segment, {})[arm] = n
    return {segment: found[segment] for segment in in_order(found)}


def triggered(trigger: Trigger | None, planned: Arms) -> Trigger | None:
    """What a source knows of its trigger, with the shares the design plans for all units."""
    if trigger is None:
        return None
    return replace(trigger, arms=replace(trigger.arms, shares=planned.shares))


def _held(summary: Summary, metrics: tuple[Metric, ...]) -> tuple[Metric, ...]:
    """The metrics as the analysis declares them, refused when the sums of one are not here."""
    known = {held.name: held for held in summary.metrics}
    for metric in metrics:
        own = known.get(metric.name)
        if own is not None and summed_as(own) == summed_as(metric):
            continue
        reason = None if own is None else "the summary holds it with other columns or options"
        route = f"incr.summarize(<the table>, ..., metrics=[{written(metric)}])"
        refuse(
            "unknown_metric",
            field="metrics",
            value=metric.name,
            allowed=tuple(known),
            route=route,
            reason=reason,
        )
    return metrics


def _by_segment(summary: Summary, by: str) -> Mapping[Slice, Moments]:
    """The moments in the segments of a column, refused when they were not kept."""
    if by not in summary.splits:
        allowed = tuple(summary.splits)
        route = f"incr.summarize(<the table>, ..., by={[*allowed, by]}) or without by="
        reason = "the summary was not split by it"
        refuse("unsupported", field="by", value=by, allowed=allowed, route=route, reason=reason)
    return summary.splits[by]


def _by_day(summary: Summary, trend: str, by: str | None) -> Mapping[Slice, Moments]:
    """The moments of each day, refused when they were not kept."""
    if (trend, by) not in summary.trends:
        reason, route = "the summary holds whole windows and not these days", PER_UNIT["route"]
        refuse("unsupported", field="trend", value=trend, route=route, reason=reason)
    return summary.trends[trend, by]


# What both say of the arms


def spelled_allocation(
    arms: Collection[str],
    allocation: Mapping[str, float] | None,
    design: str,
    argument: str = "data",
) -> dict[str, float] | None:
    """The allocation with its arms spelled as the arms of the data are; refused for an arm of the
    data that it lacks, with the route through `design` or `argument`.
    """
    if allocation is None:
        return None
    shares = {as_spelled(arm, arms): share for arm, share in allocation.items()}
    for arm in arms:
        if arm not in shares:
            route = f"design=incr.{design}(..., allocation={{..., {arm!r}: <its share>}})"
            route += f" or {argument}=<the table without that arm>" + spelling_route(arm, shares)
            allowed = tuple(shares)
            refuse("undeclared_arm", field="allocation", value=arm, allowed=allowed, route=route)
    return shares


def _arms(counted: Arms, spec: Spec, control: str) -> tuple[Arms, str]:
    """The counts beside what was planned, and the control; refused without two arms to compare,
    except at a look, whose other arm may not have come yet.
    """
    control = known_control(control, known_arms(counted.units, spec), spec.arm)
    alone = not any(units for arm, units in counted.units.items() if arm != control)
    if alone and spec.sequential is None:
        route = f"data=<the table with the units of an arm beside {control!r}>"
        reason = "a lift compares another arm with control"
        refuse("too_few_arms", field="arm", value=control, route=route, reason=reason)
    shares = spelled_allocation(
        counted.units, getattr(spec.design, "allocation", None), type(spec.design).__name__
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
    sums: Mapping[Slice, Moments],
    whole: Mapping[str, int],
    way: str,
    *,
    shares: Mapping[tuple[str, str], Sequence[np.ndarray]] = {},
) -> tuple[Note, ...]:
    """What the reader should know of missing and limited values; `left` has the units a metric
    leaves out, of the `whole` number it could have counted, and `way` is `_way`'s.
    """
    notes = _untidy(arms.units)
    capped: dict[str, list[tuple[Slice, Moments]]] = {}
    for key, one in sums.items():
        if one.clipped is not None:
            capped.setdefault(key.metric, []).append((key, one))
    for metric in metrics:
        if metric.name in capped:
            notes += limited(metric, capped[metric.name], clustered=arms.clusters is not None)
        gone = {arm: n for arm, n in left.get(metric.name, {}).items() if whole[arm]}
        if any(gone.values()):
            clustered = arms.clusters is not None
            notes.append(_skipped(metric.name, gone, whole, clustered=clustered))
        for name in metric.covariates:
            filled = {arm: fills.get((metric.name, name, arm), 0) for arm in whole}
            if any(filled.values()) and filled != whole:  # without any value there is no row
                clustered = arms.clusters is not None
                shares_of = shares.get((metric.name, name), ())
                found = _gaps(
                    metric, name, filled, whole, way, clustered=clustered, shares=shares_of
                )
                notes.append(found)
    return tuple(notes)


def _untidy(arms: Iterable[str]) -> list[Note]:
    """A note on labels that a reader may take for another arm's; none is changed or merged."""
    found = [arm for arm in arms if not arm or arm != arm.strip()]
    if not found:
        return []
    named = listed(map(repr, found))
    message = (
        f"each of these is an arm of its own, empty or with a space at an end: {named}. If one "
    )
    message += "is another arm, written differently, mend the column first"
    details = {"arms": tuple(found)} if len(found) <= SHOWN else {"labels": len(found)}
    return [Note("untidy_arms", message, details=details)]


def _way(spec: Spec, *, units: bool = True) -> str:
    """What to do about a number in the gaps of one arm. Marking them takes a row per unit, and some
    options refuse it; without `units` there are only the sums, which hold the covariate.
    """
    if spec.design.kind != "randomized" or spec.sequential is not None or spec.trend is not None:
        return "leave out covariate="
    if getattr(spec.design, "cluster", None) is not None:
        return "use a covariate missing about as often in every arm, or leave out covariate="
    if units:
        return "use covariate_missing='indicator', or leave out covariate="
    return (
        "summarize the units again without covariate=, or analyze them with "
        "covariate_missing='indicator'"
    )


def _gaps(
    metric: Metric,
    name: str,
    filled: Mapping[str, int],
    whole: Mapping[str, int],
    way: str,
    *,
    clustered: bool,
    shares: Sequence[np.ndarray] = (),
) -> Note:
    """What became of a covariate's gaps, with a warning when a number fills more of them in one arm:
    the units of that arm are then taken for others than they were, and the difference for an effect.
    """
    code, rule = "covariate_filled", metric.covariate_missing
    message = f"units without a value of {name!r} {FILLED[rule]}"
    there = {arm: n for arm, n in filled.items() if whole[arm]}
    # Units of one cluster go missing together: over clusters, each cluster's share is one value.
    p = _clusters_differ(shares) if clustered else _differing(there, whole)
    if rule != "indicator" and p is not None and p < DIFFERS:
        code = "covariate_gaps_differ_by_arm"
        counts = ", ".join(f"{n:,} of {whole[arm]:,} in {arm!r}" for arm, n in there.items())
        message = (
            f"values of {name!r} are missing more often in one arm than another ({counts}) and "
        )
        message += f"{FILLED[rule]}, which can make a large false effect: {way}"
    details = {"covariate": name, "filled": dict(filled), "units": dict(whole), "p_value": p}
    return Note(code, message, metric.name, details=details)


def _is_shown(note: Note, spec: Spec) -> bool:
    """Whether a summary's note is on what this analysis shows, and not on another split of it."""
    shown = {"by": spec.by, "trend": spec.trend}
    said = {name: note.details.get(name) for name in shown}
    return note.code != "single_precision" or said == shown


def told_once(notes: Iterable[Note], *, clustered: bool) -> tuple[Note, ...]:
    """The notes, with units whose window is not over only in the note that says so."""
    notes = tuple(notes)
    late = {one.metric: one.details["left_out"] for one in notes if one.code == "window_not_over"}
    found = []
    for note in notes:
        if note.metric in late and note.code in ("values_skipped", "missing_differs_by_arm"):
            unfinished = late[note.metric]
            gone, whole = (
                {arm: units - unfinished.get(arm, 0) for arm, units in note.details[name].items()}
                for name in ("missing", "units")
            )
            if any(gone.values()):
                found.append(_skipped(note.metric, gone, whole, clustered=clustered))
        else:
            found.append(note)
    return tuple(found)


def _skipped(
    metric: str, gone: Mapping[str, int], whole: Mapping[str, int], *, clustered: bool
) -> Note:
    """How many units of each arm a metric leaves out, and whether the arms differ in it."""
    counts = ", ".join(f"{gone[arm]:,} of {whole[arm]:,} in {arm!r}" for arm in gone)
    code, message = "values_skipped", f"units without a value are left out: {counts}"
    # Units of one cluster go missing together, which this test does not allow for.
    p = None if clustered else _differing(gone, whole)
    if p is not None and p < DIFFERS:
        code = "missing_differs_by_arm"
        message = f"values are missing more often in one arm than another ({counts}): the units "
        message += "left may no longer compare"
    details = {"missing": dict(gone), "units": {arm: whole[arm] for arm in gone}, "p_value": p}
    return Note(code, message, metric, details=details)


def limited(
    metric: Metric, sums: Iterable[tuple[Slice, Moments]], *, clustered: bool
) -> list[Note]:
    """How many values of each arm `floor` and `cap` moved, in all segments; none if none moved."""
    held: dict[str | None, list[tuple[str, Moments]]] = {}
    for key, one in sums:
        held.setdefault(key.segment, []).append((key.arm, one))
    counts = _moved_by_arm([pair for pairs in held.values() for pair in pairs])
    units, said, p = {arm: n for arm, n in counts["units"].items() if n}, [], {}
    for word, side in (("cut", f"above {metric.cap}"), ("raised", f"below {metric.floor}")):
        moved = {arm: counts[word][arm] for arm in units}
        if not any(moved.values()):
            continue
        by_arm = (
            f"{arm} {k} of {units[arm]}, {100 * k / units[arm]:.3g}%" for arm, k in moved.items()
        )
        said.append(f"values {side} {word} to it ({'; '.join(by_arm)})")
        # Units of one cluster are moved together, which this test does not allow for.
        p[word] = None if clustered else _differing(moved, units)
        if p[word] is not None and p[word] < DIFFERS:
            limit = "cap" if word == "cut" else "floor"
            said[-1] += f", more often in one arm than another, so the {limit} may hide an effect"
    if not said:
        return []
    details = {"cap": metric.cap, "floor": metric.floor, **counts, "p_value": p}
    split = {segment: pairs for segment, pairs in held.items() if segment is not None}
    details["segments"] = {segment: _moved_by_arm(pairs) for segment, pairs in split.items()}
    message = f"{' and '.join(said)}: the effect is on the limited values"
    return [Note("values_limited", message, metric.name, details=details)]


def _moved_by_arm(held: Iterable[tuple[str, Moments]]) -> dict[str, dict[str, int]]:
    """The units, and those cut to `cap` or raised to `floor`, by arm."""
    found = {"units": Counter(), "cut": Counter(), "raised": Counter()}
    for arm, one in held:
        found["units"][arm] += one.n if one.units is None else one.units
        found["raised"][arm] += one.clipped[0]
        found["cut"][arm] += one.clipped[1]
    return {word: dict(counts) for word, counts in found.items()}


@np.errstate(all="ignore")  # a segment without a value, or past the floats, is not beyond noise
def _skewness(table: UnitTable, by: Split) -> dict[tuple[str, str], float]:
    """The skewness of the values of each mean or ratio in each segment, around their arm's own, so
    that an effect does not count as skewness; only where it is more than noise.
    """
    group, found = by.place * len(table.arms) + table.arm, {}
    for metric in table.metrics:
        if metric.kind not in ("mean", "ratio"):
            continue
        columns = table.values(None, metric)
        kept = ~np.isnan(columns[metric.outcome])
        arm, segment = group[kept], by.place[kept]
        away, *below = (columns[name][kept] for name in metric.measured)
        size = np.bincount(arm)
        if below:  # what a unit adds to the numerator beyond its share of the denominator
            away = away - (np.bincount(arm, away) / np.bincount(arm, below[0]))[arm] * below[0]
        else:
            away = away - (np.bincount(arm, away) / size)[arm]
        square = away * away
        n, square, cube = (
            np.bincount(segment, weights, len(by.labels))
            for weights in (None, square, square * away)
        )
        skewness = cube / n / (square / n) ** 1.5
        for at in np.flatnonzero(np.abs(skewness) > 4.0 * np.sqrt(6.0 / n)):  # Normal values' error
            found[metric.name, by.labels[at]] = float(skewness[at])
    return found


def _without_value(by: str | None, segments: Sequence[str]) -> list[Note]:
    """What the label of a segment that no value has stands for."""
    if MISSING not in segments:
        return []
    message = f"the segment {MISSING!r} is the units without a value of {by!r}"
    return [Note("segment_without_value", message, details={"by": by})]


def _counted_in_segments(
    held: Mapping[Slice, Moments], segments: Sequence[str], units: Mapping[str, int]
) -> dict[str, dict[str, int]]:
    """The units of each segment by arm, from the sums of a metric that every unit has a value of;
    empty if there is none.
    """
    found: dict[str | None, dict[str, Counter]] = {}
    for key, sums in held.items():
        counts = found.setdefault(key.metric, {segment: Counter() for segment in segments})
        counts[key.segment][key.arm] += units_of(sums)
    every = +Counter(units)
    return next((one for one in found.values() if sum(one.values(), Counter()) == every), {})


def _segments_by_arm(units: Mapping[str, Mapping[str, int]], arms: Arms) -> list[Note]:
    """A note when segment and arm are related, as they are if treatment moves units between
    segments: a segment's arms then hold units that were not alike to begin with.
    """
    # The units of a cluster share a segment more often than chance.
    if not units or arms.clusters is not None:
        return []
    units = {
        segment: {arm: held.get(arm, 0) for arm in arms.units} for segment, held in units.items()
    }
    table = np.array([list(held.values()) for held in units.values()], float)
    p = _related(_rare_together(table[:, table.any(axis=0)]))
    if p is None or p >= DIFFERS:
        return []
    message = f"the arms' shares differ between the segments (p = {p:.3g}), by more than chance "
    message += "explains: if treatment can change a unit's segment, its rows compare unlike units"
    details = {"units": units, "p_value": p}
    return [Note("segments_differ_by_arm", message, details=details)]


def _rare_together(table: np.ndarray) -> np.ndarray:
    """The rows of counts, those too small to test added up as one, or left out if still too small."""
    small = _expected(table).min(axis=1, initial=LEAST) < LEAST
    if not small.any():
        return table
    one = np.vstack([table[~small], table[small].sum(axis=0)])
    return one if _expected(one)[-1].min() >= LEAST else one[:-1]


def _shares(
    sums: Mapping[Slice, Moments], metrics: Sequence[Metric]
) -> dict[tuple[str, str], list[np.ndarray]]:
    """Over clusters, for each metric and covariate whose gaps a rule fills: each arm's clusters'
    shares of their units that had a gap, from the whole arms' rows of a summary.
    """
    whole = {}
    for key in sums:
        if key.segment is None and key.date is None:
            whole.setdefault(key.metric, []).append(key)
    found = {}
    for metric in metrics:
        for name in metric.covariates:
            shares = []
            for key in whole.get(metric.name, ()):
                rows = sums[key].by_cluster
                if rows is None or GAPS + name not in rows.names:
                    shares.append(np.empty(0))
                    continue
                size = rows.of(SIZE)
                have = size > 0
                shares.append(rows.of(GAPS + name)[have] / size[have])
            if any(len(one) for one in shares):
                found[(metric.name, name)] = shares
    return found


def _clusters_differ(shares: Sequence[np.ndarray]) -> float | None:
    """The least two-sided Welch p-value over every two arms' clusters' shares; each arm's standard
    error is its shares' deviation over the root of its clusters. Where both arms' shares are each
    one value, and the values differ, the chance of that split, and of its mirror in equal arms.
    None where no pair is testable.
    """
    found = [
        (one.mean(), one.std(ddof=1) / math.sqrt(len(one)), len(one) - 1, len(one))
        for one in shares
        if len(one) >= 2
    ]
    best = None
    for (mean, se, df, n), (other, other_se, other_df, other_n) in combinations(found, 2):
        if se <= ROUNDING and other_se <= ROUNDING:
            if abs(mean - other) <= ROUNDING:
                continue
            p = (2 if n == other_n else 1) / math.comb(n + other_n, n)
        else:
            z = (mean - other) / math.hypot(se, other_se)
            p = p_value(z, welch_df(se, df, other_se, other_df), "two-sided")
        best = p if best is None else min(best, p)
    return best


def _differing(gone: Mapping[str, int], units: Mapping[str, int]) -> float | None:
    """The p-value of missing against present by arm."""
    return _related(np.array([(n, units[arm] - n) for arm, n in gone.items()], dtype=float))


def _related(table: np.ndarray) -> float | None:
    """The chi-square p-value of rows against columns of counts; None for counts too small."""
    if min(table.shape) < 2 or (expected := _expected(table)).min() < LEAST:
        return None
    freedom = (len(table) - 1) * (table.shape[1] - 1)
    return float(special.chdtrc(freedom, ((table - expected) ** 2 / expected).sum()))


def _expected(table: np.ndarray) -> np.ndarray:
    """What each cell would hold if rows and columns had nothing to do with each other."""
    return np.outer(table.sum(axis=1), table.sum(axis=0)) / table.sum()
