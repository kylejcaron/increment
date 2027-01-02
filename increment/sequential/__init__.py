"""Results that may be read at every look while units arrive, and an experiment stopped at any of
them: `sequential=`, `previous=` and `freeze=`.

The plan fixes each test before the first look; a look tests the units whose outcomes are final, and
a family of rows is selected by evidence that holds at every look. Section numbers are those of
docs/development/methods/sequential.md.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import partial

import numpy as np

from increment import compare
from increment.cells import (
    UNCALIBRATED,
    UPTAKE,
    Effect,
    Key,
    Needs,
    Note,
    Reading,
    Row,
    Schema,
    Test,
    note_on,
)
from increment.columns import among
from increment.errors import listed, one_of, refuse
from increment.metrics import Metric, written
from increment.moments import Moments, bernoulli, covariance, exact_mean, mean
from increment.numerics import Ends, down, gap_skewness, nearest
from increment.plan import beyond_margin, finished, first_test, select
from increment.sample_ratio import SampleRatio, worst
from increment.sequential.boundary import (
    ADMITTED,
    Boundary,
    JointArms,
    LiftBounds,
    comparable,
    contrast,
    least,
    lone_skewness,
)
from increment.sequential.counts import SeenCounts
from increment.sequential.seen import Seen
from increment.sequential.sizing import solve as solve
from increment.spec import Spec
from increment.unit_table import group_moments, group_rows

PRICE = (  # sized for 14 looks
    "which to find +10% on a 10% rate needs 4.6 times the users of one test at the end, or 3.8 times"
    " with baseline_rate="
)
UNBALANCED = 0.001  # the level at which a covariate's difference is noted, at any look
GOLDEN = (math.sqrt(5.0) - 1.0) / 2.0
unfilled = ("p_value",)  # default columns a look has nothing for


# What may be combined (§7.1, §7.2)


def check(spec: Spec) -> None:
    """Refuse what has no test that holds at every look."""
    exact = spec.sequential.method == "exact"
    for metric in spec.metrics or ():
        _check_metric(spec, metric, exact=exact)
    _check_design(spec, exact=exact)
    _check_segments(spec, exact=exact)
    if spec.trend is not None:
        _refuse("trend", spec.trend, "without trend=", "each day's look is a call of its own")


def _check_metric(spec: Spec, metric: Metric, *, exact: bool) -> None:
    own = written(metric)
    if metric.kind not in ("mean", "ratio", "conversion", "long_term"):
        reason = "it is read once, at the end"
        _refuse("metrics", metric.name, f"without {own}", reason)
    if exact and metric.kind != "conversion":
        reason = "the exact method tests conversions only"
        route = f"sequential=incr.Sequential(method='asymptotic') or without {own}"
        _refuse("metrics", metric.name, route, reason)
    if exact and metric.adjusted:
        reason = "the exact method takes no covariate"
        route = f"sequential=incr.Sequential(method='asymptotic') or {own} without covariate="
        _refuse("covariate", metric.covariates[0], route, reason)
    if metric.prior is not None:
        _refuse("prior", metric.prior, f"{own} without prior=", "it has no rule for looks")
    if metric.margin_diff is not None and (exact or metric.method == "exact"):
        route = f"{own} with margin_lift= in place of margin_diff="
        _refuse("margin_diff", metric.margin_diff, route, "the exact method tests the lift")
    if metric.missing == "skip":
        route = written(metric, "missing='zero'") + " or without missing="
        _refuse("missing", "skip", route, "who is left out may depend on the outcome")
    if metric.covariate_missing == "mean":
        route = written(metric, "covariate_missing='zero'") + " or without covariate_missing="
        reason = "the mean changes with every look, and what a look has read may not"
        _refuse("covariate_missing", "mean", route, reason)
    if spec.date is not None and metric.days is None and (metric.band or (0, None))[1] is None:
        route = written(metric, "days=<days after exposure>")
        if metric.band:
            route = written(metric, f"band=({metric.band[0]}, <the first day left out>)")
        _refuse("days", None, route, "a total that never ends is never final")


def _check_design(spec: Spec, *, exact: bool) -> None:
    design = spec.design
    if design.cluster is not None:
        _refuse("cluster", design.cluster, "without cluster=", "looks need units drawn one by one")
    arms = len(design.allocation)
    if not exact and arms != 2:
        reason = "the asymptotic method compares one treatment arm with control; the exact one"
        reason += f" compares several, {PRICE}"
        route = "sequential=incr.Sequential(method='exact') or allocation=<control and one arm>"
        _refuse("allocation", arms, route, reason)
    if design.kind != "encouragement":
        return
    for metric in spec.metrics or ():
        for name in ("margin_lift", "margin_diff"):
            if (margin := getattr(metric, name)) is not None:
                route = f"{written(metric)} without {name}= or without role='guardrail'"
                _refuse(name, margin, route, "an encouragement takes no margins")
    if design.one_sided:
        reason = "uptake is compared between the arms, and here control never has any"
        _refuse("one_sided", True, "without one_sided=", reason)
    if spec.date is not None and design.uptake_days is None:
        _refuse(
            "uptake_days", None, "uptake_days=<days>", "uptake that may still come is not final"
        )


def _check_segments(spec: Spec, *, exact: bool) -> None:
    declared, (correction, _) = spec.sequential.segments or {}, spec.segment_rule
    if tuple(declared) != (() if spec.by is None else (spec.by,)):
        column = next(name for name in declared if name != spec.by)
        reason = "one plan of looks is read by the one column of segments it declares"
        route = f"by={column!r} or without segments="
        if spec.by is not None:
            route = f"segments={{{spec.by!r}: <its values>}}"
        _refuse("segments", column, route, reason)
    if spec.by is None:
        return
    if spec.design.kind == "encouragement" and correction != "none":
        reason = "segments of an encouragement are reported without a correction"
        _refuse("segment_correction", correction, "segment_correction='none'", reason)
    if correction == "fdr" and not exact:
        reason = "evidence from the asymptotic method is too rough to select many segments by"
        route = "segment_correction='bonferroni' or sequential=incr.Sequential(method='exact')"
        _refuse("segment_correction", correction, route, reason)
    if correction == "bonferroni" and exact and spec.segment_fdr is not None:
        reason = "here Bonferroni's correction divides alpha alone"
        _refuse("segment_fdr", spec.segment_fdr, "without segment_fdr=", reason)


def _refuse(field_name: str, value: object, route: str, reason: str) -> None:
    refuse("unsupported", field=field_name, value=value, route=route, reason=reason)


def needs(metric: Metric, spec: Spec, schema: Schema) -> Needs:
    """Every unit's values: a look checks each of them against the look before."""
    for name in metric.covariates:
        if schema.get(name) == "category":
            route = f"{written(metric, 'covariate=<a column of numbers>')} or without covariate="
            _refuse("covariate", name, route, "a look adjusts for one number")
    encouraged = spec.design.kind == "encouragement"
    return Needs(moments=False, values=True, columns=(UPTAKE,) if encouraged else ())


# The plan: a test per cell, fixed before the first look (§4.2)


@dataclass(slots=True, eq=False)
class _PlannedCell:
    """One comparison of the plan, whether or not its units have come."""

    key: Key
    metric: Metric | None  # None: uptake, which decides nothing
    test: Test
    arms: tuple[Moments | None, Moments | None]
    estimate: JointArms | SeenCounts | None = None  # None: there is not even a value for each arm
    reason: str | None = None  # why, a word of REASONS
    row: Row | None = None
    today: JointArms | None = None  # the comparison before it was calibrated, where it was
    calibration: Mapping[str, float | bool] | None = None  # the columns that say so


def _tests(spec: Spec, arms: int) -> tuple[dict[str, Test], float | None]:
    """The first test of each metric, by name, and the rate its family is selected at; no rate when
    every member is judged at its own level.
    """
    exact, segments, rate = spec.sequential.method == "exact", 1, spec.fdr
    correction = None
    if spec.by is not None:
        correction, rate = spec.segment_rule
        segments = len(spec.sequential.segments[spec.by])
    members = [metric.name for metric in spec.metrics if metric.role == "secondary"]
    if spec.by is not None:
        together = correction == "fdr" or (correction == "bonferroni" and not exact)
        members = [metric.name for metric in spec.metrics] if together else []
    tests = {}
    for metric in spec.metrics:
        test = first_test(metric, spec, arms, segments if correction == "bonferroni" else 1)
        if metric.name in members:
            most = down(Fraction(rate) / (len(members) * arms * segments))
            if not most:
                field, reason = "segment_fdr" if spec.segment_fdr else "fdr", "too small to divide"
                route = f"{field}=<a larger rate>"
                refuse("out_of_range", field=field, value=rate, route=route, reason=reason)
            tests[metric.name] = replace(test, level=min(test.level, most), use="member")
        else:
            tests[metric.name] = replace(test, use="alone")
    return tests, None if correction == "bonferroni" else rate


# A look


def look(
    reading: Reading,
    spec: Spec,
    previous: Mapping[str, object] | None,
    freeze: Sequence[str],
    sizes: SampleRatio,
) -> tuple[list[Row], list[Note], dict[str, object], SampleRatio]:
    """The rows of one look, its notes, what the next look needs of it, and the check of the arm
    sizes, which is the worst of this look, whose `sizes` is, and of those before.

    `previous` is what the look before kept; a metric in `freeze` keeps to the units of that look, as
    does one frozen before.
    """
    arms = tuple(reading.arms.units)
    segments = (None,) if spec.by is None else spec.sequential.segments[spec.by]
    _check_freeze(spec, freeze)
    ids, group, columns, exposed = _final(reading, arms, segments)
    # Adding 0 makes the two zeros one: a value is the same if it is the same number.
    values = [column + 0.0 for held in columns.values() for column in held.values()]
    seen, frozen = Seen(spec, ids, group, values, exposed), {}
    if previous is not None:
        seen.check(previous)
        frozen = dict.fromkeys(freeze, previous["units"]) | previous["frozen"]
        sizes = worst(sizes, previous["arms"])
    sums = _sums(reading.metrics, columns, group, (len(segments) + 1) * len(arms), frozen)
    tests, rate = _tests(spec, len(arms) - 1)
    metrics = {metric.name: metric for metric in reading.metrics}
    encouraged = spec.design.kind == "encouragement"
    cells, notes = [], []
    # A family's evidence and the intervals cut afterwards widen a calibrated variance alike.
    smallest = min((test.level for test in tests.values() if test.use == "member"), default=None)
    levels = {  # as `JointArms.spent`
        name: smallest if test.use == "member" else test.spent() for name, test in tests.items()
    }
    for name, held in sums.items():
        estimand = ("uptake" if name is None else "itt") if encouraged else None
        test = Test(spec.alpha) if name is None else tests[name]
        for at, segment in enumerate(segments):
            here = dict(zip(arms, held[at * len(arms) :], strict=False))
            control = here.pop(reading.control)
            for arm, treatment in here.items():
                key = Key(name, arm, segment, None, estimand)
                cell = _cell(spec, key, metrics.get(name), test, (control, treatment))
                if isinstance(cell.estimate, JointArms) and cell.estimate.variance is not None:
                    labels, read = (reading.control, arm), group[: frozen.get(name)]
                    pair = [read == at * len(arms) + arms.index(one) for one in labels]
                    cell, said = _level_arms(spec, cell, columns[name], pair, labels)
                    notes += said
                    _calibrate(cell, levels[name])
                cells.append(cell)
    _select(spec, cells, rate)
    rests, expected = [], spec.sequential.expected_units
    for metric in reading.metrics:  # what the long-term rows rest on, and if a look can settle them
        if metric.index is not None:
            used = [cell.today for cell in cells if cell.key.metric == metric.name]
            rests += metric.index.notes(metric.name, calibrated=any(used))
            test, spent = tests[metric.name], levels[metric.name]
            if any(used) and not test.null:
                level = spent if test.use == "member" else test.level
                square = Boundary.tuned(level, expected, expected).square(spent)
                rests += metric.index.unsettled(metric.name, spent / 2.0, math.sqrt(square))
    notes = [*rests, *notes, *(note for cell in cells if (note := _imbalance(cell)))]
    if unplanned := [label for label in reading.segments if label not in segments]:
        message = "no row has the units of segments the plan does not name: "
        message += listed(unplanned, "segments")
        notes.append(Note("unplanned_segments", message, details={"segments": len(unplanned)}))
    if encouraged:
        message = "a look compares the arms as assigned; the effect on takers has no such method"
        notes.append(Note("late_not_sequential", message))
    return [cell.row for cell in cells], notes, seen.state(frozen, sizes), sizes


def _final(
    reading: Reading, arms: Sequence[str], segments: Sequence[str | None]
) -> tuple[list[str], np.ndarray, dict[str, dict[str, np.ndarray]], np.ndarray]:
    """The units with a value of every outcome, a ratio's denominator and an index's every input,
    which on a table of days are those whose windows are all over: their ids, a number for the arm
    and segment of each, each metric's columns, and when they entered.
    """
    columns = {metric.name: reading.values(metric, None) for metric in reading.metrics}
    group = among(reading.units.arm, arms)
    if segments != (None,):  # units of a segment the plan does not name are read, and in no row
        group += len(arms) * among(reading.units.segment, segments)
    needed = {
        (metric.name, name) for metric in reading.metrics for name in (*metric.measured, UPTAKE)
    }
    gone = np.zeros(len(group), dtype=bool)
    for metric, name in needed:
        if name in columns[metric]:
            gone |= np.isnan(columns[metric][name])
    ids, exposed = reading.units.id, reading.units.exposed
    if gone.any():
        kept = ~gone
        ids, group, exposed = ids[kept], group[kept], exposed[kept]
        columns = {
            metric: {name: column[kept] for name, column in held.items()}
            for metric, held in columns.items()
        }
    return list(map(str, ids.tolist())), group, columns, exposed


def _check_freeze(spec: Spec, freeze: Sequence[str]) -> None:
    """Refuse to freeze a metric that the plan does not have."""
    names = tuple(metric.name for metric in spec.metrics)
    for name in freeze:
        if name not in names:
            route = one_of("freeze", names)
            refuse("unknown_metric", field="freeze", value=name, allowed=names, route=route)


def _sums(
    metrics: Sequence[Metric],
    columns: Mapping[str, Mapping[str, np.ndarray]],
    group: np.ndarray,
    count: int,
    frozen: Mapping[str, int],
) -> dict[str | None, list[Moments | None]]:
    """Each metric's moments by group, and under None those of uptake; None for an empty group."""
    groups = {units: group_rows(group[:units], count) for units in {len(group), *frozen.values()}}
    found = {}
    for metric in metrics:
        units = frozen.get(metric.name, len(group))
        held = {name: columns[metric.name][name] for name in metric.columns}
        found[metric.name] = group_moments(metric, held, groups[units])
    uptake = columns[metrics[0].name].get(UPTAKE)
    if uptake is not None:
        units = np.bincount(group, minlength=count).tolist()
        takers = np.bincount(group, weights=uptake, minlength=count).tolist()
        found[None] = [
            bernoulli(UPTAKE, n, int(x)) if n else None for n, x in zip(units, takers, strict=True)
        ]
    return found


def _cell(
    spec: Spec,
    key: Key,
    metric: Metric | None,
    test: Test,
    pair: tuple[Moments | None, Moments | None],
) -> _PlannedCell:
    """A comparison with its first row."""
    cell, plan = _PlannedCell(key, metric, test, pair), spec.sequential
    if None in pair:
        cell.reason = "too_few_units"
    elif metric is None or "exact" in (plan.method, metric.method):
        counts = [(arm.successes, arm.n) for arm in pair]
        cell.estimate = SeenCounts(*counts, plan.baseline_rate if metric else None)
    else:
        boundary = Boundary.tuned(test.level, plan.expected_units, pair[0].n + pair[1].n)
        covariate = next(iter(metric.covariates), None)
        index = metric.index
        arms = pair if index is None else index.weighted_pair(pair, covariate)
        found = contrast(metric.kind, arms, covariate, boundary, spec.alpha, test.level)
        if index is not None and isinstance(found, JointArms) and found.variance is not None:
            parts = zip(found.variance, index.weights_variance(pair, covariate), strict=True)
            found = replace(found, variance=tuple(own + Fraction(more) for own, more in parts))
        if isinstance(found, str):
            cell.reason = found
        else:
            cell.estimate = found
    cell.row = _row(cell, test)
    return cell


def _calibrate(cell: _PlannedCell, level: float) -> None:
    """Move a long-term comparison by the slope that its index's check learned, if it did."""
    index, found = cell.metric.index, cell.estimate
    if index is None or found is None or found.variance is None:
        return
    if moved := index.calibrated(found.control, found.treatment, found.variance, level):
        treatment, variance, cell.calibration = moved
        cell.today, cell.estimate = found, replace(found, treatment=treatment, variance=variance)
        cell.row = _row(cell, cell.test)


def _select(spec: Spec, cells: Sequence[_PlannedCell], rate: float | None) -> None:
    """Select within the family, cut the selected rows again and finish them all (§4.3)."""
    family = [cell for cell in cells if cell.test.use == "member"]
    cut, chosen = None, [bool(cell.row.rejected) for cell in family]
    if rate is not None:
        # One over the evidence is a p-value at any look, and the step up on it is e-BH.
        evidence = [
            cell.estimate.log_e(cell.test) if cell.estimate else -math.inf for cell in family
        ]
        p_values = [None if one == -math.inf else math.exp(min(-one, 0.0)) for one in evidence]
        chosen, cut = select(p_values, rate, "fdr" if spec.by is None else "segment_fdr")
    numbers = {"family_size": len(family), "family_threshold": cut}
    for cell, won in zip(family, chosen, strict=True):
        if won and cut is not None:
            cell.test = replace(cell.test, level=min(cut, spec.alpha), use="selected")
            cell.row = _row(cell, cell.test)
        cell.row = replace(cell.row, selected=won, extra={**cell.row.extra, **numbers})
    for cell in cells:  # a row that is not selected did not reject at its first level either
        again = partial(_row, cell)
        cell.row, cell.test = beyond_margin(again, cell.row, cell.test, cell.test.level)
        cell.row = finished(spec, cell.metric, cell.row, cell.test, lost=False)


def _row(cell: _PlannedCell, test: Test) -> Row:
    """The comparison under a test."""
    estimate, (control, treatment) = cell.estimate, cell.arms
    found = estimate.cut(test) if estimate else LiftBounds(reason=cell.reason)
    lift = estimate.lift if estimate else None
    point = None if lift is None else nearest(lift)
    lower, upper = found.pieces[0] if len(found.pieces) == 1 else (None, None)
    reason = found.reason
    spent = estimate.spent(test) if estimate else test.level
    difference, shown = None, (lower, upper)
    if isinstance(estimate, JointArms) and (lift is None or test.scale == "diff"):
        shown = found.difference
        gap = nearest(estimate.treatment - estimate.control)
        difference = _effect(gap, shown, spent)
    if reason is None and point is None:
        reason = "nonpositive_mean" if lift is None else "not_representable"
    if reason is None and None in shown:
        one_end = test.opens and shown != (None, None)
        reason = "one_sided" if one_end else "disconnected_interval"
    extra = {}
    if isinstance(estimate, SeenCounts) and math.isfinite(evidence := estimate.log_e(test)):
        extra["log_evidence"] = evidence
    if len(found.pieces) > 1:
        (_, below), (above, _) = found.pieces
        extra["lift_pieces"] = f"up to {below!r}, and from {above!r}"
    scale = "lift" if difference is None else "diff"
    if cell.metric is not None and cell.metric.index is not None:
        extra |= cell.metric.index.extras(control)
    if cell.today is not None:
        today = getattr(_row(replace(cell, estimate=cell.today, today=None), test), scale)
        was = (today.point, today.lower, today.upper)
        extra |= cell.calibration | dict(zip(UNCALIBRATED, was, strict=True))
    counted = cell.metric is None or cell.metric.kind == "conversion"
    index = None if cell.metric is None else cell.metric.index
    plain = _plain_arms(cell)
    # A fitted index's own error in its weights, or a slope's, is not in an arm's plain error.
    plain_errors = (index is None or index.units is None) and cell.today is None
    for side, (_, error) in zip(("control", "treatment"), plain, strict=True):
        if error is not None and plain_errors:
            extra[f"{side}_se"] = error
    shown_treatment = plain[1][0]
    if cell.today is not None and plain[0][0] is not None and isinstance(estimate, JointArms):
        fit = index.learned() if index is not None else None
        if fit is not None and fit.scale == "lift":
            shown_treatment = plain[0][0] * float(estimate.treatment / estimate.control)
        else:
            shown_treatment = plain[0][0] + float(estimate.treatment - estimate.control)
    return Row(
        key=cell.key,
        method="exact" if isinstance(estimate, SeenCounts) else "asymptotic",
        n_control=control.n if control else 0,
        n_treatment=treatment.n if treatment else 0,
        successes=(control.successes, treatment.successes) if counted and estimate else None,
        control=plain[0][0],
        treatment=shown_treatment,
        lift=_effect(point, (lower, upper), spent),
        diff=difference,
        scale=scale,
        rejected=found.rejected,
        direction=found.direction,
        reason=reason,
        extra=extra,
    )


def _plain_arms(cell: _PlannedCell) -> list[tuple[float | None, float | None]]:
    """Each arm's plain average and its standard error, as a look shows them.

    A long-term index's arms are its inputs, so its averages are of the predicted outcome, which
    needs both arms.
    """
    metric, arms = cell.metric, cell.arms
    if metric is not None and metric.index is not None:
        if arms[0] is None or arms[1] is None:
            return [(None, None)] * 2
        arms = metric.index.weighted_pair(arms, next(iter(metric.covariates), None))
    ratio = metric is not None and metric.kind == "ratio"
    return [_plain(arm, ratio=ratio) for arm in arms]


def _plain(arm: Moments | None, *, ratio: bool) -> tuple[float | None, float | None]:
    """An arm's plain average and its standard error, the error none for one unit. A ratio is the
    arm's sum of its first column over its sum of its second, which has to be positive; the error is
    the delta method's.
    """
    if arm is None or not arm.n or (ratio and mean(arm, 1) <= 0):
        return None, None
    if arm.n < 2:
        return float(exact_mean(arm) / (exact_mean(arm, 1) if ratio else 1)), None
    found = compare.ratio_of(arm) if ratio else compare.mean_of(arm)
    return float(found.value), found.se


def _effect(point: float | None, ends: Ends, spent: float) -> Effect:
    lower, upper = ends
    confidence = None if lower is None and upper is None else 1.0 - spent
    return Effect(point, lower=lower, upper=upper, confidence=confidence)


def _imbalance(cell: _PlannedCell) -> Note | None:
    """A note when a covariate differs between the arms by more than chance explains at any look
    (§10).
    """
    adjusted = cell.metric is not None and cell.metric.adjusted
    if not adjusted or cell.row.rejected is None:
        return None
    name = cell.metric.covariates[0]
    x = cell.arms[0].names.index(name)
    control, treatment = (exact_mean(arm, x) for arm in cell.arms)
    variance = sum(covariance(arm, x, x) * (arm.n - 1) / arm.n**2 for arm in cell.arms)
    square = (treatment - control) ** 2 / Fraction(variance)
    evidence = cell.estimate.boundary.log_e(square)
    if evidence <= -math.log(UNBALANCED):
        return None
    message = f"{name!r} differs between the arms by more than chance explains"
    return note_on(
        cell.key,
        "covariate_imbalance",
        message,
        covariates=[name],
        difference=float(treatment - control),
        se=math.sqrt(variance),
        p_value=math.exp(-evidence),
    )


def _level_arms(
    spec: Spec,
    cell: _PlannedCell,
    columns: Mapping[str, np.ndarray],
    pair: Sequence[np.ndarray],
    labels: tuple[str, str],
) -> tuple[_PlannedCell, list[Note]]:
    """The comparison without the units of the larger arm that skewed values do not allow, and what
    is to be said of its arms. `pair` marks the units of control and of treatment.

    Between unequal arms the gap of skewed values is skewed too, which the asymptotic method takes
    for a difference too often. So all of the smaller arm is compared with a part of the larger one,
    never fewer units, that leaves the gap nearly symmetric. It follows from the units of this comparison
    and not from the plan, from which a segment may be far.
    """
    sizes, cut, lent = [arm.n for arm in cell.arms], None, None
    larger, (small, large) = int(sizes[1] > sizes[0]), sorted(sizes)
    skewness = _skewness(cell.metric, columns, cell.estimate, pair) if small < large else 0.0
    fewest = max(small, least(cell.test.level))
    left_out = _left_out(large, comparable(skewness, small) / large, fewest)
    if len(left_out):
        kept = pair[0] | pair[1]
        kept[np.flatnonzero(pair[larger])[left_out]] = False
        pair = [one & kept for one in pair]
        held = {name: columns[name][: len(kept)][kept] for name in cell.metric.columns}
        arms = group_moments(cell.metric, held, group_rows(pair[1][kept].astype(np.intp), 2))
        cell = _cell(spec, cell.key, cell.metric, cell.test, tuple(arms))
        needed = math.ceil(sum(sizes) * (gap_skewness(skewness, small, large) / ADMITTED) ** 2)
        within = needed <= spec.sequential.expected_units
        cut = _held_note(cell, skewness, sizes, needed, labels, within=within)
    if isinstance(cell.estimate, JointArms) and cell.estimate.flat is not None:
        cell, lent = _lend_spread(cell, columns, pair, labels)
    if not isinstance(cell.estimate, JointArms) or cell.estimate.variance is None:
        return cell, []  # its reason says why there is no verdict
    return cell, [note for note in (cut, lent) if note]


def _lend_spread(
    cell: _PlannedCell,
    columns: Mapping[str, np.ndarray],
    pair: Sequence[np.ndarray],
    labels: tuple[str, str],
) -> tuple[_PlannedCell, Note | None]:
    """The comparison of an arm without a spread, with a note that the other's stands in; or none
    yet.

    A metric that died is 0 for all of an arm, beside values of one sign, and is told at once. An arm
    with another value may have the other's average, and does not cancel its skewness: of values
    that are mostly 0, the few that matter have not come yet. It waits until they are symmetric.
    """
    estimate, metric, flat = cell.estimate, cell.metric, cell.estimate.flat
    values = _values(metric, columns)
    own, others = (values[: len(one)][one] for one in (pair[flat], pair[1 - flat]))
    died = not own.any() and (others.min() >= 0 or others.max() <= 0)
    if not died and metric.kind != "conversion":
        alone = _skewness(metric, columns, estimate, pair, arms=[1 - flat])
        if lone_skewness(alone, cell.arms[1 - flat].n, cell.arms[flat].n) > ADMITTED:
            cell.estimate = replace(estimate, variance=None, flat=None)
            cell.row = _row(cell, cell.test)
            return cell, None
    why = "all have the same value"
    if metric.adjusted and own.min() < own.max():
        why = f"do not differ but for what {metric.covariates[0]!r} explains"
    message = (
        f"the {cell.arms[flat].n} units of {labels[flat]!r} {why}, so the spread of "
        f"{labels[1 - flat]!r} stands in for theirs"
    )
    return cell, note_on(cell.key, "no_spread", message, units=cell.arms[flat].n)


def _left_out(units: int, part: float, fewest: int) -> np.ndarray:
    """The places of those of an arm's units, by arrival, that are not compared when `part` are, or
    the `fewest` if that is more.

    Those compared lie evenly over all that have come: were they the earliest, a metric that moves
    with time would look like an effect. The multiples of the golden ratio, less their whole part,
    fall evenly over 0 to 1 however many are taken. So a unit is compared while its own lies below
    `part`. The part is measured anew at each look and often shrinks a little as values come, so that
    some units leave the comparison again.
    """
    ranks = np.arange(units) * GOLDEN % 1.0
    most = max(np.count_nonzero(ranks < part), fewest)
    return np.argpartition(ranks, most)[most:] if most < units else np.arange(0)


def _held_note(
    cell: _PlannedCell,
    skewness: float,
    sizes: Sequence[int],
    needed: int,
    labels: Sequence[str],
    *,
    within: bool,
) -> Note:
    """What part of the larger arm is compared, why, and until when; `within`: before the units run
    out that the plan expects.
    """
    larger = int(sizes[1] > sizes[0])
    until = f"all of them from about {float(f'{needed:.2g}'):,.0f} units in both arms on"
    if not within:
        until = "though not all of them within this plan"
    message = (
        f"its values are skewed ({skewness:.2g}) and the arms unequal ({sizes[0]} and {sizes[1]} "
        f"units). Compared whole, such arms are called different too often when they are not. So "
        f"this look compares the {sizes[1 - larger]} units of {labels[1 - larger]!r} with "
        f"{cell.arms[larger].n} of {labels[larger]!r}, spread evenly over their arrival; more join "
        f"as units arrive, {until}. In simulations false alarms stayed within alpha; the verdict comes "
        "later than in equal arms"
    )
    if cell.metric.kind == "conversion":
        route = written(cell.metric, "method='exact'")
        route += " without covariate=" if cell.metric.adjusted else ""
        message += f". With {route} all are compared at any look"
    details = {"skewness": skewness, "n_control": sizes[0], "n_treatment": sizes[1]}
    details |= {"units_compared": cell.arms[larger].n, "units_needed": needed}
    return note_on(cell.key, "skewed_for_looks", message, **details)


def _values(metric: Metric, columns: Mapping[str, np.ndarray]) -> np.ndarray:
    """What a look tests of each unit: the outcome, or a long-term metric's index."""
    return columns[metric.outcome] if metric.index is None else metric.index.values(columns)


def _skewness(
    metric: Metric,
    columns: Mapping[str, np.ndarray],
    estimate: JointArms,
    pair: Sequence[np.ndarray],
    arms: Sequence[int] = (0, 1),
) -> float:
    """The skewness of what the test averages: the outcome, a ratio's less its share of the
    denominator, less what the covariate explains of it. Each arm of the pair, a mask of its units,
    is taken around its own mean, so that an effect does not count as skewness; `arms` picks one.
    """
    outcome, parts = _values(metric, columns), []
    for arm in arms:
        mine, value = pair[arm], (estimate.control, estimate.treatment)[arm]
        by, *below = estimate.slopes
        weights = {}
        if metric.denominator is not None:
            weights[metric.denominator] = -float(value)
            by -= value * below[0]
        weights |= dict.fromkeys(metric.covariates, -float(by))
        rest = (weight * columns[name][: len(mine)][mine] for name, weight in weights.items())
        away = sum(rest, outcome[: len(mine)][mine])
        parts.append(away - away.mean())
    away = np.concatenate(parts)
    away = away / np.abs(away).max()  # a cube of large values passes the floats
    return float((away**3).mean() / (away**2).mean() ** 1.5)
