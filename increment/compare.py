"""The plain comparison: from two arms' moments to a cell whose cut gives a mean's, a ratio's or a
conversion's row. Section numbers are those of docs/development/methods/plain.md.

`cells` serves a whole reading, `compare` any two arms, both with or without one numeric covariate;
"cuped" before a section means docs/development/methods/cuped.md. The pieces other units call on their
own moments are `mean_of`, `ratio_of`, `per_unit`, `slope`, `error_of` and `balance_note`; one
with an estimate of its own makes the same rows by `fault`, `apart`, `unit_estimates` (which
gives a ratio its whole cell), `unavailable`, `unit_row` and, where the arms' values share an
error, `joint_row`; one with a fit of whole clusters' totals by `over_cluster_rows`,
`cluster_checks` and `cluster_cell`.
"""

import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from fractions import Fraction
from functools import partial
from typing import NamedTuple

import numpy as np
from scipy import special

from increment import exact as finite
from increment import least_squares
from increment.cells import Cell, Effect, Key, Note, Reading, Row, Slice, Test, note_on
from increment.errors import OutOfRange, refuse
from increment.exact import Counts
from increment.metrics import Metric
from increment.moments import Moments, covariance, exact_mean, mean, spread
from increment.numerics import (
    ALIKE,
    LOG_LARGEST,
    LOST,
    UNIT,
    Ends,
    critical,
    fieller_p_value,
    fieller_set,
    interval,
    leftover,
    lift_interval,
    p_value,
    root,
    welch_df,
)

DENSE = 412, 145  # least count at any level, and its growth with the critical value (§12.5)
UNRELIABLE = 0.5  # standard error of a log ratio from which the lift is withheld
IMPRECISE = 0.15  # relative standard error of a mean denominator worth a note (§12.6)
SKEWED = 0.30  # skewness of a mean denominator worth a note (§12.6)
# cautions about a ratio's interval, which a row that shows none does not take
DENOMINATOR_CODES = frozenset(
    {"imprecise_denominator", "skewed_denominator", "unchecked_denominator"}
)
FEW_CLUSTERS = 40  # both arms together
UNBALANCED = 0.001  # p-value of a covariate's difference below which it is noted
SMALL_ARM = 30  # units from which one covariate no longer narrows an interval too much
DIFFERS = (
    "differs between the arms by more than chance explains: if assignment could change it, the "
    "adjusted effect is wrong"
)
KEYS = ("arm", "segment", "date")


class ArmValue(NamedTuple):
    """One arm's mean or ratio of means."""

    value: Fraction  # exact in the sums held
    se: float  # 0.0 when nothing varies
    log_se: float  # of its logarithm; 0.0 too when the value is not positive and has none


class Estimate(NamedTuple):
    """The contrast on one scale, before the level of a test is known."""

    point: float  # the log ratio for a lift
    se: float
    df: float | None  # None: a Normal reference


def cells(reading: Reading, metric: Metric) -> list[Cell]:
    """A mean's, ratio's or conversion's cells, adjusted by its one covariate if it has it: by day,
    then segment, then arm, each in the reading's order.
    """
    given = {"exact": metric.method == "exact", "covariate": next(iter(metric.covariates), None)}
    return [compare(key, metric.kind, *pair, **given) for key, *pair in reading.pairs(metric.name)]


def compare(
    key: Key,
    kind: str,
    control: Moments | None,
    treatment: Moments | None,
    *,
    exact: bool = False,
    covariate: str | None = None,
) -> Cell:
    """The cell of two arms, from the moments of the outcome and, second, any denominator.

    `kind` is "mean", "ratio" or "conversion"; a rate given as a "mean", or one with a covariate,
    never takes the exact test. `covariate` names the column of the moments to adjust by.
    """
    return apart(
        key, partial(_compare, key, kind, control, treatment, exact=exact, covariate=covariate)
    )


def apart(key: Key, build: Callable[[], Cell]) -> Cell:
    """The cell `build` makes. A number no float can hold refuses the call; by segment it is the
    row's reason, as one segment must not take the others with it.
    """
    if key.segment is None:
        return build()
    lost = unavailable(key, "not_representable")
    try:
        cell = build()
    except OutOfRange:
        return lost

    def cut(test: Test) -> Row:
        try:
            return cell.cut(test)
        except OutOfRange:
            return lost.cut(test)

    return replace(cell, cut=cut)


def _compare(
    key: Key,
    kind: str,
    control: Moments | None,
    treatment: Moments | None,
    *,
    exact: bool,
    covariate: str | None,
) -> Cell:
    counted = kind == "conversion" and covariate is None
    if control is None or treatment is None or not control.n or not treatment.n:
        return unavailable(key, fault(key, kind if counted else "mean", control, treatment))
    if control.units is not None:
        return _over_clusters(key, kind, control, treatment)
    if not counted:
        return _over_units(key, kind, control, treatment, covariate)
    cell = _over_units(key, kind, control, treatment)
    counts = Counts(control.successes, control.n, treatment.successes, treatment.n)
    small = partial(_exact_row, key, counts)
    row = partial(_conversion_row, counts=counts, exact=exact, small=small, large=cell.cut)
    return replace(cell, cut=row, reason=None)  # the exact test needs no second unit


def fault(key: Key, kind: str, control: Moments | None, treatment: Moments | None) -> str | None:
    """Why two arms of units have no estimate, from their counts and mean denominators alone."""
    if control is None or treatment is None:
        return "no_units"
    least, most = sorted((control.n, treatment.n))
    if not least:
        # By segment, a single value is read first: that cell leaves the family (segments 3.2).
        lone = key.segment is not None and kind != "conversion" and most == 1
        return "too_few_units" if lone else "no_values"
    if least < 2:
        return "too_few_units"
    if math.isnan(control.c2[0][0]) or math.isnan(treatment.c2[0][0]):
        return "unknown_spread"  # only totals of your own can leave it out
    return _denominator_fault(control, treatment) if kind == "ratio" else None


def unavailable(key: Key, reason: str, notes: tuple[Note, ...] = ()) -> Cell:
    """The cell of a pair with nothing to show, whatever the test."""
    row = Row(key=key, method="welch", scale="diff", reason=reason)
    return Cell(key, lambda _: row, notes=notes, reason=reason)


# One arm


def mean_of(moments: Moments, y: int = 0) -> ArmValue:
    """The mean of a column."""
    variance, centre = covariance(moments, y, y), mean(moments, y)
    log_se = 0.0
    if variance and centre > 0:
        # Through logarithms: a lift at exactly the limit of UNRELIABLE turns on the last digit (§11).
        half = (math.log(variance) - math.log(moments.n) - 2.0 * math.log(centre)) / 2.0
        log_se = _held(math.exp(half) if half < LOG_LARGEST else None, moments.names[y])
    return ArmValue(exact_mean(moments, y), math.sqrt(variance) / math.sqrt(moments.n), log_se)


def ratio_of(moments: Moments, y: int = 0, w: int = 1) -> ArmValue:
    """The mean of one column over the positive mean of another."""
    top, bottom = Fraction(mean(moments, y)), Fraction(mean(moments, w))
    variance = residual_variance(moments, top / bottom, y, w) / moments.n
    se = log_se = 0.0
    if variance:
        se = _held(root(variance / bottom**2), moments.names[y])
        log_se = _held(root(variance / top**2), moments.names[y]) if top > 0 else 0.0
    return ArmValue(exact_mean(moments, y) / exact_mean(moments, w), se, log_se)


def _held(error: float | None, column: str) -> float:
    """A standard error that is not zero, refused when no float holds it."""
    if not error:
        reason = "the column's spread is outside what a floating-point number can hold"
        route = f"the column {column!r} multiplied or divided by a power of ten"
        refuse("not_representable", field="metrics", value=column, route=route, reason=reason)
    return error


def residual_variance(moments: Moments, slope: Fraction, y: int = 0, x: int = 1) -> Fraction:
    """The variance of y - slope * x over the units, exact in the rounded variances (§3.2).

    What rounding explains, above zero or below, is zero; moments that no data has are refused.
    """
    n = moments.n
    var_y, var_x, cov = (Fraction(covariance(moments, *ij)) for ij in ((y, y), (x, x), (y, x)))
    mean_y, mean_x = Fraction(mean(moments, y)), Fraction(mean(moments, x))
    square_y, square_x = mean_y**2, mean_x**2
    # Another tool's sums may be a plain running total, which loses more the more units it adds.
    rounding = Fraction((4.0 + math.sqrt(n)) * 2.0 * UNIT)
    slack = rounding + 16 * Fraction(UNIT)
    noise = 2 * n * rounding / (n - 1)  # of a variance, relative to the square of its mean
    possible = cov**2 <= (var_y + noise * square_y) * (var_x + noise * square_x)
    if not possible and var_y and var_x:
        possible = cov**2 - var_y * var_x <= slack * (var_y * var_x + 3 * cov**2)
    elif not possible:
        possible = cov**2 <= slack**2 * (var_y + square_y) * (var_x + square_x)
    if not (var_y and var_x):
        cov = Fraction(0)
    cross, part = 2 * slope * cov, slope**2 * var_x
    total = var_y - cross + part
    least = max(noise * (square_y + slope**2 * square_x), slack * (var_y + abs(cross) + part))
    if not possible and not (var_y and var_x):  # tiny values: the squares vanish, not the products
        _held(None, moments.names[x if var_y else y])
    if not possible or total < -least:
        reason = "no data has this covariance beside these variances"
        route = "the units themselves, or moments made together from the same rows"
        value = moments.names[y]
        refuse("impossible_moments", field="metrics", value=value, route=route, reason=reason)
    size = Fraction(math.sqrt(var_y)) + abs(slope) * Fraction(math.sqrt(var_x))
    return total if total > leftover(size, abs(mean_y) + abs(slope * mean_x)) else Fraction(0)


# Units assigned one by one (§3.1, §3.2, §4.1)


def _over_units(
    key: Key, kind: str, control: Moments, treatment: Moments, covariate: str | None = None
) -> Cell:
    """The log ratio and the difference of two arms, each with its own Welch t."""
    found = unit_estimates(key, kind, control, treatment, covariate)
    if isinstance(found, Cell):
        return found
    known, log, diff, notes = found
    return Cell(key, partial(unit_row, known, log, diff), notes=notes)


def unit_estimates(
    key: Key,
    kind: str,
    control: Moments,
    treatment: Moments,
    covariate: str | None = None,
) -> Cell | tuple[Row, Estimate | None, Estimate, tuple[Note, ...]]:
    """What two arms of units are tested by, or the cell that says why there is no estimate.

    The row is not yet tested; the estimates are of the log ratio, None without a lift, and of the
    difference. A ratio's is always a cell: whether its denominator is too close to zero depends
    on the level.
    """
    if reason := fault(key, kind, control, treatment):
        return unavailable(key, reason)
    arms, notes = (control, treatment), ()
    one, other = raw = tuple(map(ratio_of if kind == "ratio" else mean_of, arms))
    errors = tuple(map(denominator_error, arms)) if kind == "ratio" else ()
    if covariate is not None:
        x = control.names.index(covariate, 1)  # the first column is the outcome, whatever named
        found = _adjusted(kind, arms, x)
        if isinstance(found, str):
            return unavailable(key, found)
        one, other, errors = found
        notes = tuple(filter(None, [balance_note(key, control, treatment, x)]))
    if errors:
        notes += _denominator_notes(key, control, treatment, errors)
    unresolved = max(errors, default=0.0) > IMPRECISE
    df = control.n - 1, treatment.n - 1
    reason = None
    if not any((one.se, other.se, one.log_se, other.log_se)):
        reason = "zero_variance"
    elif min(one.value, other.value) <= 0:
        reason = "nonpositive_mean"
    elif not (one.log_se and other.log_se):
        reason = "zero_variance"
    elif math.hypot(one.log_se, other.log_se) >= UNRELIABLE:
        reason = "unreliable_lift"
    withheld = None
    if reason and (unresolved or not (one.se or other.se)):
        if kind != "ratio":
            return unavailable(key, reason, notes)
        withheld = unavailable(key, reason, notes).cut
    known = Row(
        key=key,
        method="welch",
        reason=reason,
        n_control=control.n,
        n_treatment=treatment.n,
        successes=(control.successes, treatment.successes) if kind == "conversion" else None,
        control=float(raw[0].value),
        treatment=float(raw[1].value),
    )
    log = None
    if not reason:
        log = _estimate(log_ratio(other.value / one.value), one.log_se, other.log_se, df)
    diff = _estimate(as_float(other.value - one.value), one.se, other.se, df)
    if kind == "ratio":
        # Whether a denominator is too weak depends on the level, known only at the cut.
        weights = tuple((error * error, size) for error, size in zip(errors, df, strict=True))
        return Cell(key, partial(_ratio_row, known, log, diff, weights, withheld), notes=notes)
    return known, log, diff, notes


def weak(relative: float | Fraction, square: float | Fraction) -> bool:
    """Whether an arm's mean denominator lies within a critical value of zero, from the squares of
    its relative error and of that value (§6.4).
    """
    return relative * square >= 1


def _ratio_row(
    known: Row,
    log: Estimate | None,
    diff: Estimate,
    denominators: tuple[tuple[float, int], ...],
    withheld: Callable[[Test], Row] | None,
    test: Test,
) -> Row:
    """A ratio's row: its points alone where a denominator is too close to zero (§6.4), else the
    row of `withheld` where §6.1 gives none, else that of the two tests.
    """
    if any(weak(relative, critical(test.tail, df) ** 2) for relative, df in denominators):
        shown = log is not None and log.point <= LOG_LARGEST  # past it, no float holds the lift
        lift = Effect(math.expm1(log.point)) if shown else None
        scale = "diff" if test.scale == "diff" or lift is None else "lift"
        point = Effect(diff.point)
        return replace(known, scale=scale, lift=lift, diff=point, reason="weak_denominator")
    return withheld(test) if withheld else unit_row(known, log, diff, test)


def _estimate(point: float, se_one: float, se_other: float, df: tuple[int, int]) -> Estimate:
    se = math.hypot(se_one, se_other)
    return Estimate(point, se, welch_df(se_one, df[0], se_other, df[1]) if se else 0.0)


def log_ratio(ratio: Fraction) -> float:
    """The logarithm of a positive ratio, to full precision near 1 and past the floats."""
    if abs(ratio - 1) <= 0.5:
        return math.log1p(float(ratio - 1))
    return math.log(ratio.numerator) - math.log(ratio.denominator)


def as_float(value: Fraction) -> float:
    try:
        return float(value)
    except OverflowError:
        route = "the metric's column divided by a power of ten"
        refuse("not_representable", field="metrics", value=math.inf, route=route)


def unit_row(known: Row, log: Estimate | None, diff: Estimate, test: Test) -> Row:
    """The row of two Welch tests; without `log` the lift is withheld (§6.1)."""
    tail, on_diff = test.tail, test.scale == "diff" or (log is None and not test.null)
    spent = test.spent(clustered=known.clusters is not None, tested=on_diff)
    lift, reason, difference = None, known.reason, _effect(diff, spent)
    if log is not None:
        point, lower, upper = lift_interval(*log, tail)
        reason = "one_sided" if test.opens else reason
        ends = test.shown(lower, upper)
        lift = Effect(point, log.se, log.df, *ends, test.confidence(*ends, spent))
    known = replace(known, lift=lift, diff=difference, reason=reason)
    if log is None and not on_diff:
        # There is no lift to hold a relative margin against: a p-value of 1, no verdict.
        return replace(known, scale="diff", p_value=1.0)
    if on_diff:
        scale, shown, tested, null = "diff", difference, diff, test.null
    else:
        scale, shown, tested, null = "lift", lift, log, math.log1p(test.null)
    if not tested.se:
        # A covariate that explains the whole outcome leaves an error to the lift only.
        return replace(known, scale=scale, reason="zero_variance")
    rejected, direction = _verdict(((shown.lower, shown.upper),), test.null, test.side)
    p = p_value((tested.point - null) / tested.se, tested.df, test.side)
    return replace(known, scale=scale, p_value=p, rejected=rejected, direction=direction)


# From a test to an interval


def _effect(estimate: Estimate, spent: float) -> Effect:
    """An estimate with its interval; without an error it has none."""
    if not estimate.se:
        return Effect(estimate.point)
    lower, upper = interval(*estimate, spent / 2.0)
    return Effect(*estimate, lower, upper, 1.0 - spent)


def _verdict(pieces: tuple[Ends, ...], null: float, side: str) -> tuple[bool, str | None]:
    """Whether the null lies outside the interval or set, and the side of it the values lie on.

    A one-sided test extends the set without end toward its alternative.
    """
    if side == "greater":
        pieces = tuple((low, None) for low, _ in pieces[:1])
    elif side == "less":
        pieces = tuple((None, high) for _, high in pieces[-1:])
    above = [low is not None and low > null for low, _ in pieces]
    below = [high is not None and high < null for _, high in pieces]
    if not all(one or other for one, other in zip(above, below, strict=True)):
        return False, None
    if not pieces or any(above) == any(below):
        return True, None  # values on both sides, or none at all
    return True, "higher" if any(above) else "lower"


# Whole clusters assigned (§4.2)


class ClusterFit(NamedTuple):
    """Two arms fitted over their clusters' totals."""

    joint: tuple[Fraction, ...]  # as `joint_row` takes it
    diff: Estimate
    df: float  # NaN where no error is left
    alone: bool  # one cluster alone informs a direction


def _over_clusters(key: Key, kind: str, control: Moments, treatment: Moments) -> Cell:
    """The lift of two totals per unit, from the values their joint error does not rule out."""
    notes = cluster_checks(key, control, treatment)
    if isinstance(notes, Cell):
        return notes
    known = _cluster_row(key, kind, control, treatment)
    one, other = ratio_of(control), ratio_of(treatment)
    change, var_base = other.value - one.value, Fraction(one.se) ** 2
    joint = change, one.value, var_base + Fraction(other.se) ** 2, var_base, -var_base
    diff = _estimate(as_float(change), one.se, other.se, (control.n - 1, treatment.n - 1))
    cut = partial(joint_row, known, joint, float(min(control.n, treatment.n) - 1), diff)
    return Cell(key, cut, notes=notes)


def cluster_checks(key: Key, control: Moments, treatment: Moments) -> Cell | tuple[Note, ...]:
    """The notes on two arms of whole clusters, or the cell that says why there is no estimate."""
    least, both = min(control.n, treatment.n), control.n + treatment.n
    if least < 2 and key.segment is not None:  # one segment must not take the others with it
        return unavailable(key, "too_few_units")
    if least < 2:
        reason = "the error is read from how the clusters of an arm differ"
        route = "data with two or more clusters in every arm"
        refuse("too_few_clusters", field="cluster", value=least, route=route, reason=reason)
    notes = ()
    if both < FEW_CLUSTERS and key.segment is None:  # segments have one note together
        message = f"with {both} clusters in both arms, intervals can be too narrow"
        notes = (note_on(key, "few_clusters", message, clusters=both),)
    if reason := _denominator_fault(control, treatment):
        return unavailable(key, reason, notes)
    return notes


def _cluster_row(key: Key, kind: str, control: Moments, treatment: Moments) -> Row:
    """The row of two arms of whole clusters, not yet tested."""
    return Row(
        key=key,
        method="fieller",
        n_control=control.units,
        n_treatment=treatment.units,
        clusters=(control.n, treatment.n),
        control=None if kind == "ratio" else per_unit(control),
        treatment=None if kind == "ratio" else per_unit(treatment),
        reason="unsupported_construction" if kind == "ratio" else None,
    )


def over_cluster_rows(
    numerators: np.ndarray, weights: np.ndarray, treated: np.ndarray, columns: np.ndarray
) -> ClusterFit:
    """Control's and treatment's values per unit of weight, each cluster one row, at the mean of
    the `columns` (centred by the caller), with CR2 errors (§4.2)."""
    # In an order of their values, so that the row never depends on the table's order.
    order = np.lexsort((*columns.T[::-1], numerators, weights, treated))
    numerators, weights, treated, columns = (
        x[order] for x in (numerators, weights, treated, columns)
    )
    positive = weights > 0
    top = float(np.abs(numerators[positive] / weights[positive]).max()) if positive.any() else 1.0
    power = math.frexp(top or 1.0)[1]  # by a power of two, which rounds nothing
    z = np.column_stack([~treated, treated, *columns.T]).astype(float)
    contrast = np.zeros(z.shape[1])
    contrast[:2] = -1.0, 1.0
    fit = least_squares.in_totals(z, np.ldexp(numerators, -power), weights, contrast)
    base, other = (Fraction(math.ldexp(float(one), power)) for one in fit.b[:2])
    v = np.ldexp(fit.v[:2, :2], 2 * power)
    var_base, cov = Fraction(float(v[0, 0])), Fraction(float(v[0, 1]))
    var_change = Fraction(float(v[0, 0] + v[1, 1] - 2.0 * v[0, 1]))
    joint = other - base, base, max(var_change, Fraction(0)), var_base, cov - var_base
    diff = Estimate(as_float(other - base), math.sqrt(float(joint[2])), fit.df)
    return ClusterFit(joint, diff, fit.df, fit.alone)


def cluster_cell(
    key: Key,
    kind: str,
    control: Moments,
    treatment: Moments,
    fit: ClusterFit,
    notes: tuple[Note, ...],
) -> Cell:
    """The cell of two arms of whole clusters, from a fit of their totals."""
    known = _cluster_row(key, kind, control, treatment)
    df = float(min(control.n, treatment.n) - 1) if math.isnan(fit.df) else fit.df
    cut = partial(joint_row, known, fit.joint, df, fit.diff, on_diff="regression")
    return Cell(key, cut, notes=notes)


def per_unit(moments: Moments) -> float:
    """The mean per unit of a column of cluster totals."""
    return float(exact_mean(moments) * moments.n / moments.units)


def joint_row(
    known: Row,
    joint: tuple[Fraction, ...],
    df: float | None,
    diff: Estimate,
    test: Test,
    on_diff: str = "welch",
) -> Row:
    """The row of two estimates that share an error: a set of lifts by Fieller's method, beside
    the difference with an interval of its own.

    `joint` is the change, control's value, their variances and their covariance; `df` is of the
    lift's Student-t reference, None for Normal; `on_diff` names the test of the difference.
    """
    change, base, var_change, var_base, cov = joint
    clustered = known.clusters is not None
    spent = test.spent(clustered=clustered)
    lift, reason, pieces = None, "nonpositive_mean", None
    if (
        base > 0
    ):  # else a lift's sign would contradict the arms' values: see docs/development/core.md
        at = change / base
        size = root(var_change) or 0.0, root(at * at * var_base) or 0.0
        if var_change - 2 * at * cov + at * at * var_base > leftover(sum(map(Fraction, size)), 0):
            pieces = _lifts_not_ruled_out(joint, critical(test.tail, df))
        lift, reason = _joint_lift(as_float(at), df, pieces, spent, test)
    if lift is None or test.scale == "diff":
        row = unit_row(replace(known, method=on_diff, reason=reason), None, diff, test)
        if clustered and test.scale == "diff":  # such a row shows no p-value
            return replace(row, lift=lift, p_value=None, reason=reason or "interval_only")
        return replace(row, lift=lift, reason=row.reason or known.reason if lift else reason)
    row = replace(known, lift=lift, diff=_effect(diff, spent), reason=reason or known.reason)
    if pieces is None:
        return row
    rejected, direction = _verdict(pieces, test.null, test.side)
    p = fieller_p_value(*joint, df, test.null, test.side)
    return replace(row, p_value=p, rejected=rejected, direction=direction)


def _lifts_not_ruled_out(joint: tuple[Fraction, ...], quantile: float) -> tuple[Ends, ...]:
    try:
        return fieller_set(*joint, quantile)
    except ArithmeticError:  # an end lies beyond the floats
        return ((None, None),)


def _joint_lift(
    point: float, df: float | None, pieces: tuple[Ends, ...] | None, spent: float, test: Test
) -> tuple[Effect, str | None]:
    """The lift with the ends its set has, if it is one piece, and why a number is missing."""
    if pieces is None:
        return Effect(point, None, df), "zero_relative_variance"
    lower, upper = pieces[0] if len(pieces) == 1 else (None, None)
    reason = "disconnected_interval" if None in (lower, upper) else None
    if reason is None and test.opens:
        lower, upper = test.shown(lower, upper)
        reason = "one_sided"
    return Effect(point, None, df, lower, upper, test.confidence(lower, upper, spent)), reason


# Conversions with small counts (§3.3)


def _conversion_row(
    test: Test,
    *,
    counts: Counts,
    exact: bool,
    small: Callable[..., Row],
    large: Callable[[Test], Row],
) -> Row:
    """The large-count row where the counts allow it at this level, else the exact test's."""
    tail = large_from(counts)
    if exact or test.tail < tail:
        return small(test)
    row, limit = large(test), 2.0 * tail if test.side == "two-sided" else tail
    # A family compares p-values with far stricter levels, at which the same counts are small.
    if test.use == "member" and test.scale == "lift" and row.p_value < limit:
        return small(test, large=row, limit=limit)
    return row


def large_from(counts: Counts) -> float:
    """The least chance beyond an end at which counts are tested as large; infinite if at none."""
    x_c, n_c, x_t, n_t = counts
    least = min(x_c, n_c - x_c, x_t, n_t - x_t)
    return math.inf if least < DENSE[0] else float(special.ndtr(-((least / DENSE[1]) ** 0.25)))


def _exact_row(
    key: Key, counts: Counts, test: Test, *, large: Row | None = None, limit: float = 1.0
) -> Row:
    """The exact test's row, or `large` with the exact p-value, at most `limit`, in it."""
    if large is not None:
        p = limit
        if finite.resolves(counts, limit):
            p = min(finite.p_value(counts, test.scale, test.side, test.null), limit)
        return replace(large, method="exact", p_value=p)
    if not finite.resolves(counts, test.tail):  # one cell's counts, so the others of the call stand
        return Row(key=key, method="exact", scale="diff", reason="beyond_exact_test")
    x_c, n_c, x_t, n_t = counts
    # Without a conversion in control there is no lift to show, and no effect is the same on both.
    on_diff = test.scale == "diff" or not (x_c or test.null)
    spent = test.spent(tested=on_diff)
    ends = None if test.side == "less" else test.tail, None if test.side == "greater" else test.tail
    both = spent / 2.0, spent / 2.0
    scale = "diff" if on_diff else "lift"
    found = finite.compare(counts, scale, test.side, test.null, both if on_diff else ends)
    other = finite.interval(counts, *(("lift", ends) if on_diff else ("diff", both)))
    if not test.null and found.direction is None:  # one question on both scales, so one answer
        other = finite.holding(0.0, *other)
    lift, diff = (other, found[2:4]) if on_diff else (found[2:4], other)
    reason = None
    if not x_c:  # no conversion in control: the lifts not rejected have a lower end and no point
        reason = "nonpositive_mean"
    elif not on_diff and None in lift:  # the difference shows both its ends
        reason = "one_sided"
    point = float(Fraction(x_t * n_c, x_c * n_t) - 1) if x_c else None
    return Row(
        key=key,
        method="exact",
        scale=scale,
        n_control=n_c,
        n_treatment=n_t,
        successes=(x_c, x_t),
        control=x_c / n_c,
        treatment=x_t / n_t,
        lift=Effect(point, None, None, *lift, test.confidence(*lift, spent)),
        diff=Effect(
            float(Fraction(x_t, n_t) - Fraction(x_c, n_c)),
            _spread(counts),
            None,
            *diff,
            test.confidence(*diff, spent),
        ),
        p_value=found.p_value,
        rejected=found.direction is not None,
        direction=found.direction,
        reason=reason,
    )


def _spread(counts: Counts) -> float | None:
    """The standard error of the difference of two rates, which no exact interval uses."""
    x_c, n_c, x_t, n_t = counts
    if min(n_c, n_t) < 2:
        return None
    return (
        math.sqrt(sum(x * (n - x) / (n * n * (n - 1)) for x, n in ((x_c, n_c), (x_t, n_t)))) or None
    )


# Denominators (§6.3, §10)


def _denominator_fault(control: Moments, treatment: Moments) -> str | None:
    """Why there is no ratio: a mean denominator that is not positive."""
    least = min(mean(control, 1), mean(treatment, 1))
    if least > 0.0:
        return None
    return "nonpositive_denominator" if least else "zero_denominator"


def denominator_error(moments: Moments) -> float:
    """The relative standard error of the mean denominator."""
    n = moments.n
    # Root by root: at exactly the limit of IMPRECISE the last digit decides.
    root_sum = math.sqrt(covariance(moments, 1, 1) * (n - 1))
    return root_sum / math.sqrt(n) / math.sqrt(n - 1) / mean(moments, 1)


def _denominator_skew(moments: Moments) -> float | None:
    """The skewness of the mean denominator (§10.2); None when no float held its sum of cubes."""
    n, off, c3 = moments.n, moments.c1[1] / moments.n, moments.c3
    square = covariance(moments, 1, 1) * (n - 1)
    if c3 is None or not square:
        return None if c3 is None else 0.0
    cube = c3 - 3.0 * off * moments.c2[1][1] + 2.0 * n * off * off * off
    return cube / square / math.sqrt(square)


def _denominator_notes(
    key: Key, control: Moments, treatment: Moments, errors: Sequence[float]
) -> tuple[Note, ...]:
    """What makes a ratio's interval doubtful: a denominator's mean that is imprecise or skewed."""
    notes = []
    if max(errors) > IMPRECISE:
        message = "a mean denominator is imprecise, so the ratio's interval may be unreliable"
        error = dict(zip(("control", "treatment"), errors, strict=True))
        notes.append(note_on(key, "imprecise_denominator", message, **error))
    skew = {"control": _denominator_skew(control), "treatment": _denominator_skew(treatment)}
    if any(one is not None and one > SKEWED for one in skew.values()):
        message = "a denominator is skewed for this many units; the interval may be unreliable"
        notes.append(note_on(key, "skewed_denominator", message, **skew))
    if None in skew.values():
        message = "the skew of a denominator could not be checked from its sums"
        notes.append(note_on(key, "unchecked_denominator", message, **skew))
    return tuple(notes)


# One covariate


def slope(arms: Sequence[Moments], x: int, y: int = 0) -> float | None:
    """The slope of y on a covariate, shared by the arms, that leaves their differences the least
    variance; None when the covariate is constant in each arm.
    """
    varying = [arm for arm in arms if covariance(arm, x, x)]
    if not varying:
        return None
    shared = sum(covariance(arm, y, x) / arm.n for arm in varying)
    return shared / sum(covariance(arm, x, x) / arm.n for arm in varying)


def _adjusted(
    kind: str, arms: tuple[Moments, Moments], x: int
) -> tuple[ArmValue, ArmValue, tuple[float, ...]] | str:
    """Both arms' values at one mean of the covariate, and the relative errors of a ratio's
    denominators; or why there are none (cuped §3.1, §3.2, §10.1).

    Each of the metric's columns loses its own slope times the covariate. The slopes count as
    known; the common mean of the covariate is estimated too, and moves a log ratio.
    """
    if any(math.isnan(mean(arm, x)) for arm in arms):
        return "missing_covariate"
    slopes = [slope(arms, x, y) for y in range(2 if kind == "ratio" else 1)]
    if slopes[0] is None:
        return "constant_covariate"
    if not all(map(math.isfinite, slopes)):
        _held(None, arms[0].names[x])
    slopes = list(map(Fraction, slopes))
    n = [Fraction(arm.n) for arm in arms]
    at = [exact_mean(arm, x) for arm in arms]
    centre = (n[0] * at[0] + n[1] * at[1]) / sum(n)
    tops, bottoms = [], []
    for arm, mean_x in zip(arms, at, strict=True):
        means = [exact_mean(arm, y) - by * (mean_x - centre) for y, by in enumerate(slopes)]
        tops.append(means[0])
        bottoms.append(means[1] if kind == "ratio" else Fraction(1))
    if min(bottoms) <= 0:
        return "nonpositive_denominator" if min(bottoms) else "zero_denominator"

    def errors(*weights: tuple[Fraction, Fraction]) -> list[float]:
        """Each arm's part of the error of a contrast, from its columns' weights there."""
        # What the covariate weighs is the same in both arms: the slopes at the other arm's share.
        parts = zip(slopes, *weights, strict=False)
        shared = sum(by * (one * n[1] + other * n[0]) for by, one, other in parts) / sum(n)
        return [
            error_of(arm, [*zip(range(len(slopes)), own, strict=False), (x, -shared)])
            for arm, own in zip(arms, weights, strict=True)
        ]

    values = [top / bottom for top, bottom in zip(tops, bottoms, strict=True)]
    on_diff = [(1 / b, -v / b) for v, b in zip(values, bottoms, strict=True)]
    diff_errors, log_errors = errors(*on_diff), [0.0, 0.0]
    if not any(diff_errors):
        # The covariate gives the metric exactly: is there a difference, or only what rounding left?
        size = sum(
            abs(weight) * (_size(arm, y) + abs(by) * _size(arm, x))
            for arm, own in zip(arms, on_diff, strict=True)
            for y, (by, weight) in enumerate(zip(slopes, own, strict=False))
        )
        moved = sum(  # and of the products that are taken from the means
            abs(weight * by * (mean_x - centre))
            for mean_x, own in zip(at, on_diff, strict=True)
            for by, weight in zip(slopes, own, strict=False)
        )
        if abs(values[1] - values[0]) <= Fraction(ALIKE) * size + Fraction(LOST) * moved:
            return "zero_variance"
    if min(tops) > 0:
        log_errors = errors(*((1 / t, -1 / b) for t, b in zip(tops, bottoms, strict=True)))
    one, other = map(ArmValue, values, diff_errors, log_errors)
    if kind != "ratio":
        return one, other, ()
    imprecision = []
    for own, there in ((0, 1), (1, 0)):
        moved = slopes[1] * n[there] / sum(n)  # by the other arm's part of the common mean
        parts = error_of(arms[own], [(1, 1), (x, -moved)]), error_of(arms[there], [(x, moved)])
        imprecision.append(math.hypot(*parts) / float(bottoms[own]))
    return one, other, tuple(imprecision)


def _size(moments: Moments, y: int) -> Fraction:
    """How large a column's values are: the root of their mean square."""
    return Fraction(math.hypot(math.sqrt(covariance(moments, y, y)), mean(moments, y)))


def error_of(moments: Moments, weights: Sequence[tuple[int, Fraction]]) -> float:
    """The standard error of the mean of a weighted sum of columns; 0.0 where rounding leaves none."""
    variance = spread(moments, weights)
    if not variance:
        return 0.0
    return _held(root(variance / moments.n), moments.names[weights[0][0]])


def balance_note(key: Key, control: Moments, treatment: Moments, x: int) -> Note | None:
    """A note when a covariate from before assignment differs between the arms beyond chance."""
    if min(control.n, treatment.n) < 2:
        return None
    one, other = mean_of(control, x), mean_of(treatment, x)
    if not (one.se or other.se):
        return None
    gap = as_float(other.value - one.value)
    found = _estimate(gap, one.se, other.se, (control.n - 1, treatment.n - 1))
    p = p_value(found.point / found.se, found.df, "two-sided")
    if p >= UNBALANCED:
        return None
    name = control.names[x]
    details = {"covariates": [name], "difference": gap, "se": found.se, "p_value": p}
    return note_on(key, "covariate_imbalance", f"{name!r} {DIFFERS}", **details)


def adjusted_notes(reading: Reading, rows: Iterable[Row]) -> list[Note]:
    """Where finished rows that a covariate adjusts are less sure than they look: one note for each
    metric with a small arm, and one for each whose counts would be tested exactly without it.
    """
    metrics = {metric.name: metric for metric in reading.metrics if metric.adjusted}
    thin, inexact = defaultdict(dict), defaultdict(dict)  # by metric's name, then row's key
    for row in rows:
        key, metric = row.key, metrics.get(row.key.metric)
        # A switchback has no moments of units, and notes of its own.
        # Over clusters the fit counts its slopes, and a conversion is never tested exactly.
        if metric is None or row.clusters or not (reading.moments and (row.lift or row.diff)):
            continue
        arms = [
            reading.moments[Slice(key.metric, arm, key.segment, key.date)]
            for arm in (reading.control, key.arm)
        ]
        fewest = min(arm.n for arm in arms)
        # The regression counts that its slopes are fitted, and so holds with few units (cuped §3.5).
        ends = any(one and one.confidence for one in (row.lift, row.diff))  # an interval to narrow
        if ends and row.method != "regression" and fewest < SMALL_ARM:
            thin[metric.name][key] = fewest
        if metric.kind == "conversion" and key.estimand in (None, "itt"):
            counts = Counts(arms[0].successes, arms[0].n, arms[1].successes, arms[1].n)
            if _tested_exactly(row, counts):
                inexact[metric.name][key] = min(counts.x_c, counts.x_t)
    notes = []
    for name, found in thin.items():
        message = f"an arm has fewer than {SMALL_ARM} units: adjusting for "
        message += f"{metrics[name].covariates[0]!r} then makes intervals too narrow"
        notes.append(_over_keys("adjusted_small_arm", message, found, "units"))
    for name, found in inexact.items():
        message = (
            "with so few conversions this row is approximate: leave out covariate= for the exact "
            f"test, incr.conversion({metrics[name].outcome!r})"
        )
        notes.append(_over_keys("adjusted_small_counts", message, found, "successes"))
    return notes


def _tested_exactly(row: Row, counts: Counts) -> bool:
    """Whether a finished row's test would be the exact one if it had no covariate."""
    least = large_from(counts)
    if math.isinf(least):
        return True
    # A covariate that explains the whole outcome can leave an error to one scale only.
    shown = next((one for one in (row.lift, row.diff) if one and one.confidence), None)
    if shown is None:
        return False
    two_sided, spent = row.alternative == "two-sided", 1.0 - shown.confidence
    tail = spent if None in (shown.lower, shown.upper) else spent / 2.0
    in_family = row.selected is not None and row.scale == "lift"
    return tail < least or (in_family and row.p_value < (2.0 if two_sided else 1.0) * least)


def _over_keys(code: str, message: str, found: Mapping[Key, int], counted: str) -> Note:
    """One note on several rows of a metric, with the keys that all of them share."""
    arms, segments, dates = ({getattr(key, name) for key in found} for name in KEYS)
    shared = [next(iter(one)) if len(one) == 1 else None for one in (arms, segments, dates)]
    details = {"rows": len(found), counted: min(found.values())}
    details["segments"] = sorted(segments - {None})
    return Note(code, message, next(iter(found)).metric, *shared, details)
