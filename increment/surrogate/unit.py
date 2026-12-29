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
from typing import NoReturn, cast

from increment import compare
from increment.cells import Cell, Key, Needs, Note, Reading, Row, Schema, Test
from increment.errors import refuse
from increment.metrics import Metric, written
from increment.moments import Moments, exact_sum, weighted
from increment.numerics import welch_df
from increment.spec import Spec
from increment.surrogate.index import Index, adjusted_means


def check(spec: Spec) -> None:
    """Refuse what the long-term row does not combine with, before any data is read."""
    for metric in spec.metrics or ():
        if metric.kind == "long_term":
            _check_call(metric, spec)
            _check_columns(metric, spec)


def fault_of(spec: Spec) -> tuple[str, str, str, str] | None:
    """The option that no index is read beside: its name and value, the way without it, and why."""
    if spec.trend is not None:  # first: no other route holds with it
        return "trend", spec.trend, "without trend=", "it is read once, not day by day"
    if spec.design.kind != "randomized":
        reason = "it compares units assigned at random, one by one"
        return "design", spec.design.kind, "design=incr.Randomized()", reason
    if (cluster := getattr(spec.design, "cluster", None)) is not None:
        reason = "it takes units for independent, and those of one cluster are not"
        return "cluster", cluster, "without cluster=", reason
    if spec.sequential is not None:
        reason = "its interval holds for one look, at the end"
        return "sequential", spec.sequential.method, "without sequential=", reason
    return None


# What a long-term metric does not read yet, by the option that refuses it.
NOT_READ = {
    "trend": "a long-term metric is not read with trend= yet",
    "design": "a long-term metric is not read with a design other than incr.Randomized yet",
    "cluster": "a long-term metric is not read with cluster= yet",
}


def _check_call(metric: Metric, spec: Spec) -> None:
    fault = fault_of(spec)
    if fault is None or fault[0] == "sequential":  # looks add the weights' error themselves
        return
    field, value, option_route, _ = fault
    # without trend= the long-term row stays; the other options drop the metric
    route = option_route if field == "trend" else f"without {written(metric)}"
    refuse("unsupported", field=field, value=value, route=route, reason=NOT_READ[field])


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
        route = "data=<a table with one row per user> without date= and days=, or an"
        route += " incr.Exposures of a warehouse"
        reason = f"a table by day would add {metric.before[0]!r} up over the days"
        refuse("unsupported", field="date", value=spec.date, route=route, reason=reason)


def baseline(data: object, metric: Metric, spec: Spec) -> NoReturn:
    unsized(metric)


def unsized(metric: Metric) -> NoReturn:
    """No size is planned for a long-term metric, from data or from a baseline."""
    reason = (
        "the weights' share of the error depends on which inputs a change moves, which a baseline "
        "does not say"
    )
    # Without fitted weights the column is the prediction itself, which no plan should rest on.
    fitted = cast(Index, metric.index).units is not None
    column = metric.measured[0] if fitted else "<a short-term column>"
    short = f"incr.mean({column!r})"
    route = f"incr.Baseline.from_data(<the same past users>, {short}) and {short} as the primary "
    route += "of the plan"
    refuse("unsupported", field="feature", value="long_term", route=route, reason=reason)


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
    found = []
    for key, control, treatment in reading.pairs(metric.name):
        pair = key, control, treatment, weights, index.constant
        build = partial(_cell, *pair, covariate=covariate, index=index)
        found.append(_named(compare.apart(key, build), index, control))
    if found:
        found[0] = replace(found[0], notes=(*index.notes(metric.name), *found[0].notes))
    return found


def _cell(key: Key, *pair: object, **given: object) -> Cell:
    found = estimates(key, *pair, **given)
    if isinstance(found, Cell):
        return found
    known, log, diff, notes = found
    return Cell(key, partial(compare.unit_row, known, log, diff), notes=notes)


def _named(cell: Cell, index: Index, control: Moments | None) -> Cell:
    """The cell whose row names the input whose mean in control lies furthest from its history."""
    name, shift = index.furthest(control)
    added = {"furthest_input": name, "furthest_input_shift": shift}

    def cut(test: Test) -> Row:
        row = cell.cut(test)
        return replace(row, extra={**row.extra, **added})

    return replace(cell, cut=cut)


def estimates(
    key: Key,
    control: Moments | None,
    treatment: Moments | None,
    weights: Sequence[tuple[int, float]],
    constant: float = 0.0,
    *,
    covariate: str | None = None,
    index: Index | None = None,
) -> Cell | tuple[Row, compare.Estimate | None, compare.Estimate, tuple[Note, ...]]:
    """The row of `constant + sum(weight * column)` of the moments' columns, not yet tested.

    `weights` pairs a column's place with its weight. With `index`, whose weights these are, their
    error is added; without it they are taken as known.
    """
    if control is None or treatment is None or not control.n or not treatment.n:
        return compare.unavailable(key, compare.fault(key, "mean", control, treatment))
    name = cast(str, key.metric)
    keep = () if covariate is None else (control.names.index(covariate),)
    arms = tuple(weighted(one, name, weights, constant, keep) for one in (control, treatment))
    found = compare.unit_estimates(key, "mean", *arms, covariate)
    if isinstance(found, Cell):
        return found
    known, log, diff, notes = found
    known = replace(known, method="index")
    if index is None:
        return known, log, diff, notes
    pair, at = (control, treatment), keep[0] if keep else None
    places = [place for place, _ in weights]
    variance = index.weights_variance(pair, at, places=places)
    if variance is None:
        return known, log, diff, notes
    log_error = 0.0 if log is None else _log_error(pair, at, weights, constant, variance)
    errors = log_error, math.sqrt(variance[0])
    if any(errors):
        # The errors of these users alone, which segments of one index are compared by.
        users = {"_users_diff_se": diff.se, "_users_log_lift_se": log and log.se}
        known, df = replace(known, extra=users), cast(int, index.units) - len(weights) - 1
        log, diff = log and _with_error(log, errors[0], df), _with_error(diff, errors[1], df)
        if log and log.se >= compare.UNRELIABLE:
            known, log = replace(known, reason="unreliable_lift"), None
    return known, log, diff, notes


def _with_error(estimate: compare.Estimate, se: float, df: int) -> compare.Estimate:
    """The estimate with the weights' error added to its own, if it has one."""
    if not (se and estimate.se):
        return estimate
    joint = welch_df(estimate.se, estimate.df, se, df)
    return compare.Estimate(estimate.point, math.hypot(estimate.se, se), joint)


def _log_error(
    arms: tuple[Moments, Moments],
    at: int | None,
    weights: Sequence[tuple[int, float]],
    constant: float,
    variance: tuple[float, float, float],
) -> float:
    """The error that `Index.weights_variance` gives the log ratio, at the estimated lift; 0
    where there is no lift.
    """
    means = adjusted_means(arms, at, [place for place, _ in weights])
    control, treatment = (
        Fraction(constant) + sum(Fraction(w) * m for (_, w), m in zip(weights, row, strict=True))
        for row in means
    )
    if min(control, treatment) <= 0:
        return 0.0
    gap, cross, base = variance
    lift = compare.as_float(treatment / control - 1)
    total = exact_sum([gap, 2.0 * cross * lift, base * lift * lift])
    return math.sqrt(max(total, 0.0)) / compare.as_float(treatment)
