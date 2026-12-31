"""The check of an index on past experiments: each effect on the outcome beside that on the index.

An experiment is read once, as a long-term metric whose columns are the outcome and the index's
inputs; every effect is a weighted sum of their sums.
Formulas: docs/development/methods/surrogate.md.
"""

import math
from collections.abc import Mapping
from dataclasses import replace
from functools import reduce
from operator import add
from typing import Any, NamedTuple, NoReturn

from increment import _units, compare
from increment.analysis import needs_of
from increment.cells import Cell, Key, Note, Reading, Test
from increment.errors import CODES, IncrementError, check_choice, check_text, refuse
from increment.metrics import BETTER, conflict, long_term
from increment.moments import Moments, covariance, mean, weighted
from increment.plan import first_test
from increment.reading import read, source_of
from increment.sample_ratio import check_all, notes_on
from increment.spec import Spec
from increment.summary import Summary
from increment.surrogate import unit
from increment.surrogate.index import MISSING, Index
from increment.surrogate.record import ArmGap, ExperimentGap, IndexCheck, LevelGap

EXPERIMENTS = "experiments={'<name>': <the experiment's table>, ...}"
APART = "; if the other experiments are read otherwise, check this one in a call of its own and add them with +"

Weights = list[tuple[int, float]]  # a column's place in the moments, and its weight
Estimates = tuple[Any, compare.Estimate | None, compare.Estimate, Any]  # as `unit.estimates`


class _Sides(NamedTuple):
    outcome: Estimates
    index: Estimates  # with the weights taken as known
    gap: Estimates  # of outcome - index
    log_se: float | None  # of the gap of the lifts, where both have one
    no_lift: str | None  # why not, else


TENTH = "(tenth)"  # the name a tenth is read by, made free of the table's own columns


def check(
    index: Index,
    experiments: Mapping[str, Any],
    spec: Spec | None = None,
    *,
    better: str | None = None,
    missing: str = "refuse",
    **keywords: Any,
) -> IndexCheck:
    """The index's gap to the outcome on past experiments that ran until the outcome was seen.

    `experiments` maps a name to a table, or an `incr.Exposures`, with the outcome and the index's
    columns; `spec` and the keywords say how each is read, as in `incr.analyze`, but two-sided.
    `better`, "higher" or "lower", adds the precision and recall of that call to launch. A gap
    refuses the call, or with `missing="skip"` leaves the user out.
    """
    if not isinstance(index, Index):
        route = "index=incr.surrogate.fit(...) or index=incr.surrogate.scored(...)"
        value = type(index).__name__
        refuse("invalid_option", field="index", value=value, route=route)
    if not isinstance(experiments, Mapping) or not experiments:
        value = type(experiments).__name__
        refuse("invalid_option", field="experiments", value=value, route=EXPERIMENTS)
    for name, table in experiments.items():
        check_text("experiments", name, "an experiment's name")
        if isinstance(table, Summary):
            route = f"experiments[{name!r}]=<the table, or its incr.Exposures of a warehouse>"
            reason = "a summary does not hold the outcome beside the index's columns"
            refuse("unsupported", field="experiments", value=name, route=route, reason=reason)
    if better is not None:
        check_choice("better", better, BETTER)
    check_choice("missing", missing, MISSING)  # as `fit`: an outcome not yet seen is no zero
    spec = _spec(index, spec, missing, keywords)
    test = first_test(spec.metrics[0], spec)
    arms: list[ArmGap] = []
    gaps: list[ExperimentGap] = []
    notes: list[Note] = []
    levels: list[LevelGap] = []
    for name, table in experiments.items():
        try:
            found, gap, told, tenths = _experiment(name, table, spec, index, test)
        except IncrementError as fault:
            _refuse_in(name, table, fault)
        arms += found
        gaps.append(gap)
        notes += told
        levels += tenths
    return IndexCheck(
        outcome=index.outcome,
        columns=index.columns,
        constant=index.constant,
        weights=index.weights,
        alpha=spec.alpha,
        better=better,
        arms=tuple(arms),
        experiments=tuple(gaps),
        notes=tuple(notes),
        levels=tuple(levels),
    )


def _spec(index: Index, spec: Spec | None, missing: str, keywords: dict[str, Any]) -> Spec:
    """How each experiment is read; what a check cannot take is refused with its own way out."""
    if spec is not None and not isinstance(spec, Spec):
        refuse("invalid_option", field="spec", value=spec, route="spec=incr.Spec(...)")
    own = "a check reads the index's outcome and columns itself"
    if keywords.get("metrics") is not None or (spec is not None and spec.metrics is not None):
        conflict("metrics", "a list of metrics", "without metrics=", own)
    given = (spec or Spec()).adding(**keywords)
    if fault := unit.fault_of(given):
        field, value, route, reason = fault
        if field == "cluster":
            rows = f"<a table with one row per {value}, averaged>"
            route = f"experiments={{'<name>': {rows}, ...}} {route}"
        refuse("unsupported", field=field, value=value, route=route, reason=reason)
    if given.by is not None:
        reason = "each experiment is read whole"
        refuse("unsupported", field="by", value=given.by, route="without by=", reason=reason)
    if given.date is not None:
        route = "experiments={'<name>': <a table with one row per user, or an incr.Exposures>, ...}"
        route += " without date="
        reason = "each experiment is read with one row per user"
        refuse("unsupported", field="date", value=given.date, route=route, reason=reason)
    gap = replace(index, short_term=(index.outcome, *index.short_term))  # for its columns alone
    # Named by its columns, as a refusal calls it: any of them may hold the huge number.
    metric = long_term(gap, name=", ".join(gap.columns), missing=missing)
    # A gap may lie on either side: the check reads both effects two-sided.
    return given.replace(metrics=[metric], alternative="two-sided")


def _refuse_in(name: str, table: object, fault: IncrementError) -> NoReturn:
    """The refusal of one experiment's data: named, with a route that a check can follow."""
    route, column, code = fault.route, fault.value, fault.code
    own = fault.field == "metrics"  # its route would change what the check reads
    if own and code == "missing_values":
        route = f"missing='skip', with a null for any infinite value of {column!r}"
    else:
        if own and code == "unknown_column" and source_of(table) == "exposures":
            route = f"data=incr.Exposures(..., measures={{..., {column!r}: <its measure>}})"
        elif own and code == "unknown_column":
            route = f"data=<the table with a column {column!r}>"
        elif own and code == "not_numeric":
            route = f"data=<the table with {column!r} as numbers>"
        elif code == "duplicate_units":
            route = route.split(" or date=")[0]  # a check reads no days
        if route.startswith("data="):
            route = f"experiments[{name!r}]={route.removeprefix('data=')}"
        else:
            route = f"{route}, in experiments[{name!r}]"
    if fault.field in (
        "arm",
        "control",
        "unit",
        "exposed",
        "allocation",
    ):  # `spec` and keywords say them for all
        route += APART
    refuse(
        fault.code,
        field=fault.field,
        value=column,
        allowed=fault.allowed,
        route=route,
        reason=f"in experiment {name!r}: {fault.reason or CODES[fault.code][1]}",
        details=fault.details,
    )


def _experiment(
    name: str, table: object, spec: Spec, index: Index, test: Test
) -> tuple[list[ArmGap], ExperimentGap, list[Note], list[LevelGap]]:
    """Each treatment arm's gap, the experiment's, its tenths of the index, and what the reader
    left out or doubts."""
    needs = needs_of(table, spec)
    reading = read(table, spec, needs)
    pairs = list(reading.pairs(reading.metrics[0].name))
    arms = [_arm(name, key, control, one, index, test) for key, control, one in pairs]
    key, control, _ = pairs[0]
    # An arm without an estimate is not added in: a lone user's value would move the whole.
    used = [p[2] for p, arm in zip(pairs, arms, strict=True) if arm.gap_diff_se is not None]
    total = reduce(add, used) if used else None
    gap = _gap(name, key, control, total, index, len(used))
    if not used:
        gap = gap._replace(reason=arms[0].reason, n_treatment=sum(arm.n_treatment for arm in arms))
    kept = [
        key.arm for (key, _, _), arm in zip(pairs, arms, strict=True) if arm.gap_diff_se is not None
    ]
    levels = _by_tenth(name, table, spec, index, needs, [reading.control, *kept]) if kept else []
    sizes = check_all(reading.arms, reading.trigger)
    told = [*reading.notes, *notes_on(sizes, reading.arms, spec.exposed, alone=True)]
    notes = [
        replace(note, metric=None, details={**note.details, "experiment": name}) for note in told
    ]
    return arms, gap, notes, levels


def _by_tenth(
    name: str, table: object, spec: Spec, index: Index, needs: Any, labels: list[str]
) -> list[LevelGap]:
    """Each tenth of the index's gap, from the users the experiment's reading counted.

    An Exposures gives the units its spec needs, as the whole reading does; a table is read as it
    is. The tenths use the same spec, so they hold the experiment's users.
    """
    given = spec
    if source_of(table) == "exposures":
        found = spec.names(table.declares)  # type: ignore[attr-defined]
        # A units table has a row per unit; the log's days do not read it.
        kept = {key: value for key, value in found.items() if value is not None and key != "date"}
        given = spec.replace(**kept)
        table, given = _units.require(source_of(table), "units")(table, given)
    tenthed, tenth = index.tenths_of(
        table,
        given.names()["arm"],
        labels,
        TENTH,
    )
    return _level_gaps(name, read(tenthed, given.replace(by=tenth), needs), index)


def _level_gaps(name: str, reading: Reading, index: Index) -> list[LevelGap]:
    """Each tenth's gap: its control, its treatment arms added up, and the index of its users."""
    metric = reading.metrics[0].name
    tenths: dict[str | None, list[tuple[Key, Moments | None, Moments | None]]] = {}
    for row in reading.pairs(metric):
        tenths.setdefault(row[0].segment, []).append(row)
    found = []
    for rows in tenths.values():
        key, control = rows[0][0], rows[0][1]
        arms = [arm for _, _, arm in rows if arm is not None]
        treatment = reduce(add, arms) if arms else None
        held = [one for one in (control, treatment) if one is not None]  # a tenth has users
        index_mean = mean(weighted(reduce(add, held), "index", _fitted(index), index.constant))
        control_gap = None
        if control is not None:
            index_of = weighted(control, "index", _fitted(index), index.constant)
            control_gap = mean(control) - mean(index_of)
        residual = [(0, 1.0), *((at, -weight) for at, weight in _fitted(index))]
        gap = gap_se = reason = None
        estimate = unit.estimates(key, control, treatment, residual, -index.constant)
        if isinstance(estimate, Cell):
            reason = str(estimate.reason)
            if control is not None and treatment is not None:  # no spread, but a gap
                gap = _difference(metric, control, treatment, residual, -index.constant)
        else:
            gap, gap_se = estimate[2].point, estimate[2].se
        n_control = 0 if control is None else control.n
        n_treatment = 0 if treatment is None else treatment.n
        level = LevelGap(
            name,
            int(key.segment or 0),
            n_control,
            n_treatment,
            index_mean,
            control_gap,
            gap,
            gap_se,
            reason,
        )
        found.append(level)
    return found


def _difference(
    metric: str, control: Moments, treatment: Moments, weights: Weights, constant: float
) -> float:
    """The treatment's mean of the weighted column less the control's, for a tenth with no error."""
    return mean(weighted(treatment, metric, weights, constant)) - mean(
        weighted(control, metric, weights, constant)
    )


def _fitted(index: Index) -> Weights:
    """The index's weights by place: its columns come after the outcome."""
    return list(enumerate(index.weights, 1))


def _effects(
    key: Key, control: Moments | None, treatment: Moments | None, index: Index
) -> _Sides | str:
    """The effects on the outcome, the index and their gap, or why there are none."""
    outcome: Weights = [(0, 1.0)]
    residual = [*outcome, *((at, -weight) for at, weight in _fitted(index))]
    sums = (outcome, 0.0), (_fitted(index), index.constant), (residual, -index.constant)
    found = [unit.estimates(key, control, treatment, *one) for one in sums]
    if reasons := [one.reason for one in found if isinstance(one, Cell)]:
        return str(reasons[0])
    y, fitted, gap = found
    log_se, no_lift = None, y[0].reason or fitted[0].reason
    if y[1] is not None and fitted[1] is not None:
        parts = [_level(arm, index) for arm in (control, treatment)]
        log_se = math.hypot(*(se / ratio for ratio, se in parts)) or None
        no_lift = None if log_se else "zero_variance"
    return _Sides(y, fitted, gap, log_se, no_lift)


def _level(arm: Moments, index: Index) -> tuple[float, float]:
    """An arm's mean outcome over its mean index, and its error; the index's mean is positive."""
    y = mean(arm)
    fitted = mean(weighted(arm, "index", _fitted(index), index.constant))
    ratio = y / fitted
    residual = [(0, 1.0 / fitted), *((at, -by * ratio / fitted) for at, by in _fitted(index))]
    return ratio, math.sqrt(covariance(weighted(arm, "residual", residual)) / arm.n)


def _arm(
    name: str,
    key: Key,
    control: Moments | None,
    treatment: Moments | None,
    index: Index,
    test: Test,
) -> ArmGap:
    """One treatment arm: both effects, the error of their gap and each one's call."""
    n = (0 if control is None else control.n, 0 if treatment is None else treatment.n)
    found = _effects(key, control, treatment, index)
    if isinstance(found, str):
        blank = [None] * 10
        return ArmGap(name, key.arm, *n, *blank, "inconclusive", "inconclusive", found)
    # What the long-term row of this arm would have been tested by, the weights' error included.
    row = unit.estimates(key, control, treatment, _fitted(index), index.constant, index=index)
    _, log, diff, _ = found.outcome
    _, index_log, index_diff, _ = found.index
    test = replace(test, scale="lift" if log and row[1] else "diff")
    return ArmGap(
        name,
        key.arm,
        *n,
        diff.point,
        diff.se,
        index_diff.point,
        index_diff.se,
        found.gap[2].se,
        log and log.point,
        log and log.se,
        index_log and index_log.point,
        index_log and index_log.se,
        found.log_se,
        _call(found.outcome, test),
        _call(row, test),
        found.no_lift,
    )


def _call(found: Estimates, test: Test) -> str:
    """Which way the test says the effect goes, or "inconclusive"."""
    known, log, diff, _ = found
    row = compare.unit_row(known, log, diff, test)
    return (row.rejected and row.direction) or "inconclusive"


def _gap(
    name: str,
    key: Key,
    control: Moments | None,
    treatment: Moments | None,
    index: Index,
    arms: int,
) -> ExperimentGap:
    """The experiment's gap on both scales, and its control's level."""
    n = (0 if control is None else control.n, 0 if treatment is None else treatment.n)
    level = (None, None)
    if control is not None and control.n > 1:
        if mean(weighted(control, "index", _fitted(index), index.constant)) > 0.0:
            ratio, error = _level(control, index)
            level = ratio - 1.0, error
    shift = index.inputs_shift(control)
    found = _effects(key, control, treatment, index)
    if isinstance(found, str):
        return ExperimentGap(name, arms, *n, None, None, None, None, *level, found, shift=shift)
    diff, log, log_se = found.gap[2], None, found.log_se
    if log_se is not None:
        log = found.outcome[1].point - found.index[1].point
    return ExperimentGap(
        name, arms, *n, diff.point, diff.se, log, log_se, *level, found.no_lift, shift=shift
    )
