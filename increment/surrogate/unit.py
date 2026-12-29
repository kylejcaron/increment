"""The long-term row: the plain comparison of an index, with the error of its weights added.

The weights' error joins that of the comparison by the delta method (Athey and others, "The
surrogate index", Theorem 2), with degrees of freedom by Satterthwaite's rule. Formulas:
docs/development/methods/surrogate.md.
"""

import math
from collections.abc import Sequence
from dataclasses import replace
from fractions import Fraction
from functools import partial
from typing import cast

from increment import compare
from increment.cells import Cell, Key, Needs, Note, Reading, Row, Schema, Test
from increment.errors import refuse
from increment.metrics import Metric, scored_route, written
from increment.moments import Moments, exact_mean, exact_sum, mean, weighted
from increment.spec import Spec
from increment.surrogate.index import Index
from increment.surrogate.record import IndexCheck


def check(spec: Spec) -> None:
    """Refuse what the long-term row does not combine with, before any data is read."""
    for metric in spec.metrics or ():
        if metric.kind == "long_term":
            _check_call(metric, spec)
            _check_columns(metric, spec)


def _check_call(metric: Metric, spec: Spec) -> None:
    if spec.trend is not None:  # first: no other route holds with it
        reason = "it is read once, not day by day"
        route = "without trend="
        refuse("unsupported", field="trend", value=spec.trend, route=route, reason=reason)
    cluster = getattr(spec.design, "cluster", None)
    if spec.design.kind != "randomized":
        field, value, route = "design", spec.design.kind, "design=incr.Randomized()"
        reason = "it compares units assigned at random, one by one"
    elif cluster is not None:
        field, value, route = "cluster", cluster, "without cluster="
        reason = "it takes units for independent, and those of one cluster are not"
    elif spec.sequential is not None:
        field, value, route = "sequential", spec.sequential, "without sequential="
        reason = "its interval holds for one look, at the end"
    else:
        return
    scored = scored_route(metric, by_day=spec.date is not None)
    if spec.sequential is not None and spec.sequential.method == "exact":
        scored += " and sequential=incr.Sequential(method='asymptotic', ...)"
    route = f"{scored}; it leaves out the weights' error and the check's note; or {route}"
    refuse("unsupported", field=field, value=value, route=route, reason=reason)


def _check_columns(metric: Metric, spec: Spec) -> None:
    if len(metric.covariates) > 1:
        route = written(metric, "covariate='<one column of numbers>'")
        value, reason = ", ".join(metric.covariates), "it takes one covariate"
        refuse("unsupported", field="covariate", value=value, route=route, reason=reason)
    if spec.date is None:
        return
    if metric.days is None:
        route = "incr.long_term(index, days=<the days its short-term columns cover>)"
        reason = "in a table by day each unit's columns are added up over a short window"
        refuse("missing_option", field="days", value=None, route=route, reason=reason)
    if metric.before:
        route = "data=<a table with one row per user> without date=, or an incr.Exposures"
        route += " of a warehouse"
        reason = f"a table by day would add {metric.before[0]!r} up over the days"
        refuse("unsupported", field="date", value=spec.date, route=route, reason=reason)


def needs(metric: Metric, spec: Spec, schema: Schema) -> Needs:
    """Sums alone, so the covariate has to be numbers."""
    for name in metric.covariates:
        if schema.get(name) == "category":
            route = f"{written(metric, 'covariate=<a column of numbers>')} or without covariate="
            reason = "it is one number per unit"
            refuse("unsupported", field="covariate", value=name, route=route, reason=reason)
    return Needs()


def cells(reading: Reading, metric: Metric, spec: Spec) -> list[Cell]:
    """The long-term metric's cells, in the order of `Reading.pairs`."""
    index = cast(Index, metric.index)
    covariate = next(iter(metric.covariates), None)
    # The inputs are the first columns of the sums, each once.
    weights = tuple(enumerate(index.weights))
    given = {"covariate": covariate, "covariance": index.covariance, "units": index.units}
    found = []
    for key, control, treatment in reading.pairs(metric.name):
        build = partial(_cell, key, control, treatment, weights, index.constant, **given)
        found.append(_named(compare.apart(key, build), index, control))
    if found:
        found[0] = replace(found[0], notes=(*_notes(metric.name, index), *found[0].notes))
    return found


def _cell(key: Key, *pair: object, **given: object) -> Cell:
    found = estimates(key, *pair, **given)
    if isinstance(found, Cell):
        return found
    known, log, diff, notes = found
    return Cell(key, partial(compare.unit_row, known, log, diff), notes=notes)


def _named(cell: Cell, index: Index, control: Moments | None) -> Cell:
    """The cell whose row names the input whose mean in control lies furthest from its history."""
    name = shift = None
    if index.means and control is not None and control.n:
        past = zip(index.columns, index.means, index.spreads, strict=True)
        shifts = (
            (abs(mean(control, j) - centre) / spread, column)
            for j, (column, centre, spread) in enumerate(past)
        )
        shift, name = max(shifts, key=lambda one: one[0])
    added = {"furthest_input": name, "furthest_input_shift": shift}

    def cut(test: Test) -> Row:
        row = cell.cut(test)
        return replace(row, extra={**row.extra, **added})

    return replace(cell, cut=cut)


def _notes(metric: str, index: Index) -> list[Note]:
    """What a row of this index rests on."""
    conditions = (
        f"the interval holds only if the change reaches {index.outcome!r} through these columns "
        "alone, the weights are what moving a column does, the outcome is a straight line in them "
        "and these users are like the history's"
    )
    if index.check is None:
        message = f"{conditions}; no past experiment has shown whether that held"
        notes = [Note("not_checked", message, metric)]
    else:
        notes = [_checked(metric, conditions, index.check)]
    if index.units is None:
        message = "the error of the model that scored the column is not in the interval"
        notes.append(Note("own_model_error_not_counted", message, metric))
    return notes


def _checked(metric: str, conditions: str, check: IndexCheck) -> Note:
    """The note of an index that past experiments have checked, with what they showed."""
    pooled = check.pooled("lift")
    outliers = check.outliers()  # what an average hides, however few the experiments
    message = f"{conditions}; {check.finding()}"
    if outliers:
        message += f"; {outliers}; this row's interval includes none of it"
    details = {
        "experiments": pooled.experiments,
        "gap": None if pooled.mean is None else math.expm1(pooled.mean),
        "spread": pooled.spread,
        "beyond": pooled.beyond,
    }
    return Note("checked", message, metric, details=details)


def estimates(
    key: Key,
    control: Moments | None,
    treatment: Moments | None,
    weights: Sequence[tuple[int, float]],
    constant: float = 0.0,
    *,
    covariate: str | None = None,
    covariance: Sequence[Sequence[float]] | None = None,
    units: int | None = None,
) -> Cell | tuple[Row, compare.Estimate | None, compare.Estimate, tuple[Note, ...]]:
    """The row of `constant + sum(weight * column)` of the moments' columns, not yet tested.

    `weights` pairs a column's place with its weight. `covariance` is that of (constant, *weights),
    fitted on `units` past users; without it the weights are taken as known.
    """
    if control is None or treatment is None or not control.n or not treatment.n:
        return compare.unavailable(key, compare.fault(key, "mean", control, treatment))
    name = cast(str, key.metric)
    keep = () if covariate is None else (control.names.index(covariate),)
    arms = tuple(weighted(one, name, weights, constant, keep) for one in (control, treatment))
    further = 0.0, 0.0, math.inf
    if covariance is not None and units is not None and not compare.fault(key, "mean", *arms):
        at = None if covariate is None else keep[0]
        errors = _weights_error((control, treatment), weights, constant, at, covariance)
        further = *errors, units - len(weights) - 1
    found = compare.unit_estimates(key, "mean", *arms, covariate, further)
    if isinstance(found, Cell):
        return found
    known, log, diff, notes = found
    known = replace(known, method="index", reported=True)
    if any(further[:2]):
        # The errors of these users alone, which segments of one index are compared by. The arms
        # alone say whether there is an estimate, so there is one here too.
        _, own_log, own_diff, _ = cast(tuple, compare.unit_estimates(key, "mean", *arms, covariate))
        users = {"_users_diff_se": own_diff.se, "_users_log_lift_se": own_log and own_log.se}
        known = replace(known, extra=users)
    return known, log, diff, notes


def _weights_error(
    arms: tuple[Moments, Moments],
    weights: Sequence[tuple[int, float]],
    constant: float,
    x: int | None,
    covariance: Sequence[Sequence[float]],
) -> tuple[float, float]:
    """The error that the weights' own error gives the log ratio and the difference.

    Both rest on each arm's input means, adjusted by the covariate at `x` as an outcome's are.
    Zeros where there is no estimate to put an error on.
    """
    means = [[exact_mean(arm, j) for j, _ in weights] for arm in arms]
    if x is not None:
        if any(math.isnan(mean(arm, x)) for arm in arms):
            return 0.0, 0.0
        slopes = [compare.slope(arms, x, j) for j, _ in weights]
        if None in slopes or not all(map(math.isfinite, slopes)):
            return 0.0, 0.0
        at = [exact_mean(arm, x) for arm in arms]
        centre = (arms[0].n * at[0] + arms[1].n * at[1]) / (arms[0].n + arms[1].n)
        means = [
            [m - Fraction(by) * (own - centre) for m, by in zip(row, slopes, strict=True)]
            for row, own in zip(means, at, strict=True)
        ]
    d = [compare.as_float(t - c) for c, t in zip(*means, strict=True)]
    size = [
        Fraction(constant) + sum(Fraction(w) * m for (_, w), m in zip(weights, row, strict=True))
        for row in means
    ]
    log = 0.0
    if min(size) > 0:  # else there is no lift
        c, t = ([1 / top, *(m / top for m in row)] for row, top in zip(means, size, strict=True))
        g = [compare.as_float(one - other) for one, other in zip(t, c, strict=True)]
        log = _quadratic(g, covariance)
    return log, _quadratic(d, [row[1:] for row in covariance[1:]])


def _quadratic(a: Sequence[float], v: Sequence[Sequence[float]]) -> float:
    """The root of a' v a; 0 where rounding leaves less."""
    total = exact_sum([a[i] * v[i][j] * a[j] for i in range(len(a)) for j in range(len(a))])
    return math.sqrt(max(total, 0.0))
