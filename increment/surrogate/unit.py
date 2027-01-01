"""The long-term row: the plain comparison of an index, with the error of its weights added.

The weights' error joins that of the comparison by the delta method (Athey and others, "The
surrogate index", Theorem 2), with degrees of freedom by Satterthwaite's rule. Formulas:
docs/development/methods/surrogate.md.
"""

import math
from collections.abc import Sequence
from dataclasses import replace
from functools import partial
from typing import NoReturn, cast

from increment import compare
from increment.cells import (
    USERS_DIFF_SE,
    USERS_LOG_LIFT_SE,
    WEIGHTS_DF,
    Cell,
    Key,
    Needs,
    Note,
    Reading,
    Row,
    Schema,
    Test,
)
from increment.errors import refuse
from increment.metrics import Metric, written
from increment.moments import Moments, exact_sum, weighted
from increment.numerics import welch_df
from increment.spec import Spec
from increment.surrogate.index import Index, adjusted_means
from increment.surrogate.slope import Slope, at_lift, carried

# What a calibrated row says beside the core's columns; None on every other long-term row.
CALIBRATION = (
    "slope",
    "uncalibrated",
    "uncalibrated_lower",
    "uncalibrated_upper",
    "beyond_checked",
)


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
    field, value, route, _ = fault
    if field != "trend":
        route = f"without {written(metric)}"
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
    found = []
    for key, control, treatment in reading.pairs(metric.name):
        held = treatment if control is None else control
        # The inputs are found by name in the sums of the pair.
        weights = () if held is None else index.places(held.names)
        pair = key, control, treatment, weights, index.constant
        build = partial(_cell, *pair, covariate=covariate, index=index)
        found.append(_named(compare.apart(key, build), index, control))
    if found:
        notes = index.notes(metric.name, calibrate=True)
        found[0] = replace(found[0], notes=(*notes, *found[0].notes))
    return found


def _cell(
    key: Key,
    control: Moments | None,
    treatment: Moments | None,
    weights: Sequence[tuple[int, float]],
    constant: float,
    *,
    covariate: str | None,
    index: Index,
) -> Cell:
    """The row of the index, calibrated where its check learned a slope that it can be moved by."""
    pair = control, treatment
    found = estimates(key, *pair, weights, constant, covariate=covariate, index=index)
    if isinstance(found, Cell):
        return found
    known, log, diff, notes = found
    plain = partial(compare.unit_row, known, log, diff)
    fit = None if index.check is None else index.check.slope()
    if fit is None or fit.slope is None:
        return Cell(key, plain, notes=notes)
    tested = log if fit.scale == "lift" else diff
    if tested is None or not tested.se:
        return Cell(key, plain, notes=notes)
    pair = cast("tuple[Moments, Moments]", pair)
    moved, added = _calibrated(fit, index, pair, covariate, known, log, tested)

    def cut(test: Test) -> Row:
        row = compare.unit_row(*moved, test)
        today = getattr(plain(test), row.scale)
        ends = {"uncalibrated_lower": today.lower, "uncalibrated_upper": today.upper}
        return replace(row, extra=row.extra | added | ends | {"uncalibrated": today.point})

    return Cell(key, cut, notes=notes)


def _calibrated(
    fit: Slope,
    index: Index,
    pair: tuple[Moments, Moments],
    covariate: str | None,
    known: Row,
    log: compare.Estimate | None,
    tested: compare.Estimate,
) -> tuple[tuple[Row, compare.Estimate | None, compare.Estimate], dict]:
    """What the calibrated row is tested by, and its columns but for the uncalibrated ones."""
    found = compare.arm_values("mean", index.weighted_pair(pair, covariate), covariate)
    _, one, other, _ = cast(tuple, found)  # `estimates` has refused what has no values
    weights = index.weights_variance(pair, covariate)
    own = one.se**2 + other.se**2, one.se**2, one.se**2
    total = tuple(map(math.fsum, zip(own, weights, strict=True)))
    done = fit.applied(one.value, other.value, total, cast(float, tested.df))
    c, b, e = float(one.value), fit.slope, done.effect
    lifted = fit.scale == "lift"
    step = c * math.expm1(b * e) if lifted else b * e
    users = carried(own, done.p, done.q)
    diff = compare.Estimate(step, math.sqrt(done.variance[0]), done.df)
    extra = {USERS_DIFF_SE: math.sqrt(users[0]), USERS_LOG_LIFT_SE: None}
    reason = known.reason
    if log is not None:
        if done.treatment <= 0:
            log, reason = None, "nonpositive_mean"
        else:
            x = step / c
            se = math.sqrt(at_lift(done.variance, x)) / done.treatment
            log = compare.Estimate(b * e if lifted else math.log1p(x), se, done.df)
            extra[USERS_LOG_LIFT_SE] = math.sqrt(at_lift(users, x)) / done.treatment
            if se >= compare.UNRELIABLE:
                log, reason = None, "unreliable_lift"
    # The weights' part of the error on the slope's scale, which every segment shares.
    if lifted:
        x = compare.as_float(other.value / one.value - 1)
        part = math.sqrt(at_lift(weights, x)) / float(other.value)
    else:
        part = math.sqrt(weights[0])
    if part or done.history:
        df = math.inf if index.units is None else index.units - len(index.weights) - 1
        shared = abs(b) * part, df, math.sqrt(done.history), done.history_df
        extra[WEIGHTS_DF] = welch_df(*shared)
    shown = cast(float, known.control)
    moved = shown * math.exp(b * e) if lifted else shown + step
    known = replace(known, method="calibrated_index", treatment=moved, reason=reason, extra=extra)
    low, high = cast(tuple, fit.reach)
    return (known, log, diff), {"slope": b, "beyond_checked": not low <= e <= high}


def _named(cell: Cell, index: Index, control: Moments | None) -> Cell:
    """The cell whose row names the inputs: the one whose mean in control lies furthest from its
    history, and how far all of them lie together."""
    added = index.extras(control)

    def cut(test: Test) -> Row:
        row = cell.cut(test)
        return replace(row, extra={**dict.fromkeys(CALIBRATION), **row.extra, **added})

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
    keep = () if covariate is None else (control.names.index(covariate),)
    pair, name = (control, treatment), cast(str, key.metric)
    arms = tuple(weighted(one, name, weights, constant, keep) for one in pair)
    found = compare.unit_estimates(key, "mean", *arms, covariate)
    if isinstance(found, Cell):
        return found
    known, log, diff, notes = found
    known = replace(known, method="index")
    if index is None:
        return known, log, diff, notes
    gap, cross, base = index.weights_variance(pair, covariate)
    errors = 0.0, math.sqrt(gap)
    if log:  # at the estimated lift
        (one,), (other,) = adjusted_means(arms, covariate, (name,))
        lift = compare.as_float(other / one - 1)
        total = exact_sum([gap, 2.0 * cross * lift, base * lift * lift])
        errors = math.sqrt(max(total, 0.0)) / compare.as_float(other), errors[1]
    # The errors of these users alone, which segments of one index are compared by.
    users = {USERS_DIFF_SE: diff.se, USERS_LOG_LIFT_SE: log and log.se}
    known = replace(known, extra=users)
    if any(errors):
        df = cast(int, index.units) - len(weights) - 1
        known = replace(known, extra=users | {WEIGHTS_DF: df})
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
