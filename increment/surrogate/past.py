"""The check of an index on past experiments: each effect on the outcome beside that on the index.

An experiment is read once, as a long-term metric whose columns are the outcome and the index's
inputs; every effect is a weighted sum of their sums.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import reduce
from operator import add
from typing import Any, NamedTuple, NoReturn

from increment import compare
from increment.analysis import needs_of
from increment.cells import Cell, Key, Test
from increment.errors import IncrementError, check_choice, check_text, refuse
from increment.metrics import BETTER, long_term
from increment.moments import Moments, covariance, mean, weighted
from increment.plan import first_test
from increment.reading import read
from increment.spec import Spec
from increment.summary import Summary
from increment.surrogate import unit
from increment.surrogate.index import Index
from increment.surrogate.record import ArmGap, ExperimentGap, IndexCheck

GAP = "gap"  # the metric an experiment is read as
EXPERIMENTS = "experiments={'<name>': <the experiment's table>, ...}"

Weights = list[tuple[int, float]]  # a column's place in the moments, and its weight
Estimates = tuple[Any, compare.Estimate | None, compare.Estimate, Any]  # as `unit.estimates`


class _Effects(NamedTuple):
    outcome: Estimates
    index: Estimates  # with the weights taken as known
    gap: Estimates  # of outcome - index
    log_se: float | None  # of the gap of the lifts, where both have one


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
    columns; `spec` and the keywords say how each is read, as in `incr.analyze`.
    """
    if not isinstance(index, Index):
        route = "index=incr.surrogate.fit(...) or index=incr.surrogate.scored(...)"
        value = type(index).__name__
        refuse("invalid_option", field="index", value=value, route=route)
    if not isinstance(experiments, Mapping) or not experiments:
        value = type(experiments).__name__
        refuse("invalid_option", field="experiments", value=value, route=EXPERIMENTS)
    for name, table in experiments.items():
        check_text("experiments", name)
        if isinstance(table, Summary):
            route = f"experiments[{name!r}]=<the table, or its incr.Exposures of a warehouse>"
            reason = "a summary does not hold the outcome beside the index's columns"
            refuse("unsupported", field="experiments", value=name, route=route, reason=reason)
    if better is not None:
        check_choice("better", better, BETTER)
    spec = _spec(index, spec, missing, keywords)
    test = first_test(spec.metrics[0], spec)
    arms: list[ArmGap] = []
    gaps: list[ExperimentGap] = []
    for name, table in experiments.items():
        try:
            found, gap = _experiment(name, table, spec, index, test)
        except IncrementError as fault:
            _refuse_in(name, fault)
        arms += found
        gaps.append(gap)
    return IndexCheck(
        columns=index.columns,
        constant=index.constant,
        weights=index.weights,
        alpha=spec.alpha,
        better=better,
        arms=tuple(arms),
        experiments=tuple(gaps),
    )


def _spec(index: Index, spec: Spec | None, missing: str, keywords: dict[str, Any]) -> Spec:
    """How each experiment is read; what a check cannot take is refused with its own way out."""
    if spec is not None and not isinstance(spec, Spec):
        refuse("invalid_option", field="spec", value=spec, route="spec=incr.Spec(...)")
    own = "a check reads the index's outcome and columns itself"
    if keywords.get("metrics") is not None or (spec is not None and spec.metrics is not None):
        route, value = "without metrics=", "a list of metrics"
        refuse("conflicting_option", field="metrics", value=value, route=route, reason=own)
    keywords = {name: value for name, value in keywords.items() if name != "metrics"}
    given = (spec or Spec()).adding(**keywords)
    if given.trend is not None:
        reason = "each experiment is read once, not day by day"
        route = "without trend="
        refuse("unsupported", field="trend", value=given.trend, route=route, reason=reason)
    if given.by is not None:
        reason = "each experiment is read whole"
        refuse("unsupported", field="by", value=given.by, route="without by=", reason=reason)
    if given.date is not None:
        route = "experiments={'<name>': <a table with one row per user, or an incr.Exposures>, ...}"
        route += " without date="
        reason = "each experiment is read with one row per user"
        refuse("unsupported", field="date", value=given.date, route=route, reason=reason)
    if given.design.kind != "randomized":
        reason = "it compares units assigned at random, one by one"
        value, route = given.design.kind, "design=incr.Randomized()"
        refuse("unsupported", field="design", value=value, route=route, reason=reason)
    if (cluster := getattr(given.design, "cluster", None)) is not None:
        route = f"experiments={{'<name>': <a table with one row per {cluster}, averaged>, ...}}"
        route += " without cluster="
        reason = "it takes units for independent, and those of one cluster are not"
        refuse("unsupported", field="cluster", value=cluster, route=route, reason=reason)
    if given.sequential is not None:
        reason = "each experiment is read once, at its end"
        value, route = given.sequential.method, "without sequential="
        refuse("unsupported", field="sequential", value=value, route=route, reason=reason)
    short_term = (index.outcome, *index.short_term)
    weights = (1.0, *(-weight for weight in index.weights))
    gap = replace(
        index,
        short_term=short_term,
        constant=-index.constant,
        weights=weights,
        covariance=(),
        tenths=(),
        check=None,
    )
    return given.replace(metrics=[long_term(gap, name=GAP, missing=missing)])


def _refuse_in(name: str, fault: IncrementError) -> NoReturn:
    """The refusal of one experiment's data: named, with a route that a check can follow."""
    route, column = fault.route, fault.value
    if fault.field == "metrics":  # its route would change the metric that the check reads by
        if fault.code == "missing_values":
            route = f"missing='skip', with a null for any infinite value of {column!r}"
        elif fault.code == "unknown_column":
            route = f"experiments[{name!r}]=<the table with a column {column!r}>"
        else:
            route = f"experiments[{name!r}]=<the table with {column!r} as numbers>"
    reason = f"in experiment {name!r}: {str(fault).splitlines()[0].split(': ', 1)[1]}"
    refuse(
        fault.code,
        field=fault.field,
        value=column,
        allowed=fault.allowed,
        route=route.replace("data=", f"experiments[{name!r}]="),
        reason=reason,
        details=fault.details,
    )


def _experiment(
    name: str, table: object, spec: Spec, index: Index, test: Test
) -> tuple[list[ArmGap], ExperimentGap]:
    """Each treatment arm's gap, and the experiment's with those arms added up."""
    pairs = list(read(table, spec, needs_of(table, spec)).pairs(GAP))
    arms = [_arm(name, key, control, one, index, test) for key, control, one in pairs]
    key, control, _ = pairs[0]
    treated = [one for _, _, one in pairs if one is not None]
    total = reduce(add, treated) if treated else None
    return arms, _gap(name, key, control, total, index, len(pairs))


def _fitted(index: Index) -> Weights:
    """The index's weights by place: its columns come after the outcome."""
    return list(enumerate(index.weights, 1))


def _effects(
    key: Key, control: Moments | None, treatment: Moments | None, index: Index
) -> _Effects | str:
    """The effects on the outcome, the index and their gap, or why there are none."""
    outcome: Weights = [(0, 1.0)]
    residual = [*outcome, *((at, -weight) for at, weight in _fitted(index))]
    sums = (outcome, 0.0), (_fitted(index), index.constant), (residual, -index.constant)
    found = [unit.estimates(key, control, treatment, *one) for one in sums]
    if reasons := [one.reason for one in found if isinstance(one, Cell)]:
        return str(reasons[0])
    y, fitted, gap = found
    log_se = None
    if y[1] is not None and fitted[1] is not None:
        parts = [_level(arm, index) for arm in (control, treatment)]
        log_se = math.hypot(*(se / (1.0 + level) for level, se in parts)) or None
    return _Effects(y, fitted, gap, log_se)


def _level(arm: Moments, index: Index) -> tuple[float, float]:
    """An arm's mean outcome over its mean index, less one, and its error; the index's mean is
    positive.
    """
    y = mean(arm)
    fitted = mean(weighted(arm, GAP, _fitted(index), index.constant))
    ratio = y / fitted
    residual = [(0, 1.0 / fitted), *((at, -by * ratio / fitted) for at, by in _fitted(index))]
    return ratio - 1.0, math.sqrt(covariance(weighted(arm, GAP, residual)) / arm.n)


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
    row = unit.estimates(
        key,
        control,
        treatment,
        _fitted(index),
        index.constant,
        covariance=index.covariance,
        units=index.units,
    )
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
    level: Sequence[float | None] = (None, None)
    if control is not None and control.n > 1:
        if mean(weighted(control, GAP, _fitted(index), index.constant)) > 0.0:
            level = _level(control, index)
    found = _effects(key, control, treatment, index)
    if isinstance(found, str):
        return ExperimentGap(name, arms, *n, None, None, None, None, *level, found)
    diff, log, log_se = found.gap[2], None, found.log_se
    if log_se is not None:
        log = found.outcome[1].point - found.index[1].point
    return ExperimentGap(name, arms, *n, diff.point, diff.se, log, log_se, *level)
