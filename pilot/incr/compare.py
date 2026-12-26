"""The plain comparison: from two arms' moments to a cell whose cut gives a mean's, a ratio's or a
conversion's row. Section numbers are those of pilot/features/plain/method.md.

`cells` serves a whole reading, `compare` any two arms, both with or without one numeric covariate;
"cuped" before a section means pilot/features/cuped/method.md. The pieces other units call on their
own moments are `mean_of`, `ratio_of`, `slope`, `adjusted_difference` and `balance_note`; one with
an estimate of its own makes the same rows by `fault`, `apart`, `unavailable` and `unit_row`.
"""

import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import replace
from fractions import Fraction
from functools import partial
from itertools import product
from typing import NamedTuple

from scipy import special

from incr.cells import Cell, Effect, Key, Note, Reading, Row, Slice, Test
from incr.errors import OutOfRange, refuse
from incr.exact import Conversions, Counts, difference, difference_p_value
from incr.metrics import Metric
from incr.moments import Moments, bernoulli, covariance, exact_mean, mean
from incr.numerics import (
    LOG_LARGEST,
    UNIT,
    Ends,
    critical,
    fieller_p_value,
    fieller_set,
    interval,
    lift_interval,
    near_flat,
    p_value,
    root,
    welch_df,
)

DENSE = 412, 145  # least count at any level, and its growth with the critical value (§12.5)
UNRELIABLE = 0.5  # standard error of a log ratio from which the lift is withheld
IMPRECISE = 0.15  # relative standard error of a mean denominator worth a note (§12.6)
SKEWED = 0.30  # skewness of a mean denominator worth a note (§12.6)
FEW_CLUSTERS = 40  # both arms together
UNBALANCED = 0.001  # p-value of a covariate's difference below which it is noted
# Reasons that follow from the numbers of units alone, so the cell has them before any test.
COUNTED = frozenset({"no_units", "no_values", "too_few_units"})
# Below this mean square, cubed deviations are lost to the smallest float.
CUBES_LOST = (sys.float_info.min / (2.0 * UNIT)) ** (2.0 / 3.0)


class ArmValue(NamedTuple):
    """One arm's mean or ratio of means."""

    value: Fraction  # exact in the sums held
    se: float  # 0.0 when nothing varies
    log_se: float  # of its logarithm; 0.0 too when the value is not positive and has none


class Estimate(NamedTuple):
    """The contrast on one scale, before the level of a test is known."""

    point: float  # the log ratio for a lift
    se: float
    df: float


def cells(reading: Reading, metric: Metric) -> list[Cell]:
    """A mean's, ratio's or conversion's cells, adjusted by its one covariate if it has it: by day,
    then segment, then arm, each in the reading's order.
    """
    found, covariate = [], next(iter(metric.covariates), None)
    arms = [arm for arm in reading.arms.units if arm != reading.control]
    for date, segment, arm in product(reading.dates or (None,), reading.segments or (None,), arms):
        control, treatment = (
            reading.moments.get(Slice(metric.name, one, segment, date))
            for one in (reading.control, arm)
        )
        key = Key(metric.name, arm, segment, date)
        exact = metric.method == "exact"
        found.append(
            compare(key, metric.kind, control, treatment, exact=exact, covariate=covariate)
        )
    return found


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
    if control.successes is None or treatment.successes is None:
        reason = "a conversion is tested on its counts, and this source gives only sums"
        route = f"metrics=[incr.mean({control.names[0]!r})] or a source with the counts"
        refuse("unsupported", field="metrics", value=key.metric, route=route, reason=reason)
    if not (_counts_agree(control) and _counts_agree(treatment)):
        return unavailable(key, "inconsistent_counts")
    # From the counts alone, so that no rounding of the sums shows in the row (§3.3).
    control, treatment = (
        bernoulli(arm.names[0], arm.n, arm.successes) for arm in (control, treatment)
    )
    cell = _over_units(key, kind, control, treatment)
    counts = Counts(control.successes, control.n, treatment.successes, treatment.n)
    # One for the cell: a second cut goes on where the first one's searches stopped.
    small = partial(_exact_row, key, Conversions(counts))
    row = partial(_conversion_row, counts=counts, exact=exact, small=small, large=cell.cut)
    return replace(cell, cut=row, reason=None)  # the exact test needs no second unit


def fault(key: Key, kind: str, control: Moments | None, treatment: Moments | None) -> str | None:
    """Why two arms of units have no estimate, from their counts and mean denominators alone."""
    if control is None or treatment is None:
        return "no_units"
    least, most = sorted((control.n, treatment.n))
    if not least:
        # By segment, today reads the single value first: that cell leaves the family (segments 3.2).
        lone = key.segment is not None and kind != "conversion" and most == 1
        return "too_few_units" if lone else "no_values"
    if least < 2:
        return "too_few_units"
    return _denominator_fault(control, treatment) if kind == "ratio" else None


def unavailable(key: Key, reason: str, notes: tuple[Note, ...] = ()) -> Cell:
    """The cell of a pair with nothing to show, whatever the test."""
    row = Row(key=key, method="welch", scale="diff", reason=reason)
    return Cell(key, lambda _: row, notes=notes, reason=reason if reason in COUNTED else None)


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
    # The slope is the quotient of the rounded means: the tiny error today gives a ratio that is
    # the same in every unit is what that rounding leaves (§11).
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

    A deficit that rounding explains counts as zero; moments that no data has are refused.
    """
    n = moments.n
    var_y, var_x, cov = (Fraction(covariance(moments, *ij)) for ij in ((y, y), (x, x), (y, x)))
    square_y, square_x = Fraction(mean(moments, y)) ** 2, Fraction(mean(moments, x)) ** 2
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
    return max(total, Fraction(0))


# Units assigned one by one (§3.1, §3.2, §4.1)


def _over_units(
    key: Key, kind: str, control: Moments, treatment: Moments, covariate: str | None = None
) -> Cell:
    """The log ratio and the difference of two arms, each with its own Welch t."""
    if reason := fault(key, kind, control, treatment):
        return unavailable(key, reason)
    arms, notes = (control, treatment), ()
    one, other = raw = tuple(map(ratio_of if kind == "ratio" else mean_of, arms))
    errors = tuple(map(denominator_error, arms)) if kind == "ratio" else ()
    if covariate is not None:
        x = control.names.index(covariate)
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
    if reason and (unresolved or not (one.se or other.se)):
        return unavailable(key, reason, notes)
    known = Row(key=key, method="welch", reason=reason)
    # Today such a mean loses its counts and its arms' values (defect 14), by segment the values only.
    if reason == "nonpositive_mean" and kind != "ratio":
        if key.segment is not None:
            known = replace(known, n_control=control.n, n_treatment=treatment.n)
    else:
        counts = control.successes, treatment.successes
        known = replace(
            known,
            n_control=control.n,
            n_treatment=treatment.n,
            control=float(raw[0].value),
            treatment=float(raw[1].value),
            successes=counts if kind == "conversion" else None,
        )
    log = (
        None
        if reason
        else _estimate(log_ratio(other.value / one.value), one.log_se, other.log_se, df)
    )
    diff = _estimate(as_float(other.value - one.value), one.se, other.se, df)
    return Cell(key, partial(unit_row, known, log, diff), notes=notes)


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
    spent, tail = test.spent(clustered=known.clusters is not None), test.tail
    lift, reason, difference = None, known.reason, _effect(diff, spent)
    if log is not None:
        point, lower, upper = lift_interval(*near_flat(log.point, log.se), log.df, tail)
        reason = "one_sided" if test.opens else reason
        lift = Effect(point, log.se, log.df, *test.shown(lower, upper), 1.0 - spent)
    known = replace(known, lift=lift, diff=difference, reason=reason)
    if log is None and test.scale == "lift" and test.null:
        # There is no lift to hold a relative margin against: today's p-value of 1, no verdict.
        return replace(known, scale="diff", p_value=1.0)
    if log is None or test.scale == "diff":
        scale, shown, tested, null = "diff", difference, diff, test.null
    else:
        scale, shown, tested, null = "lift", lift, log, math.log1p(test.null)
    if (
        not tested.se
    ):  # a covariate that explains the whole outcome leaves an error to the lift only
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


def _over_clusters(key: Key, kind: str, control: Moments, treatment: Moments) -> Cell:
    """The lift of two totals per unit, from the values their joint error does not rule out."""
    least, both = min(control.n, treatment.n), control.n + treatment.n
    if least < 2:
        reason = "the error is read from how the clusters of an arm differ"
        route = "data with two or more clusters in every arm"
        refuse("too_few_clusters", field="cluster", value=least, route=route, reason=reason)
    notes = ()
    if both < FEW_CLUSTERS:
        message = f"with {both} clusters in both arms, intervals can be too narrow"
        notes = (_note(key, "few_clusters", message, clusters=both),)
    if reason := _denominator_fault(control, treatment):
        return unavailable(key, reason, notes)
    one, other = ratio_of(control), ratio_of(treatment)
    df = control.n - 1, treatment.n - 1
    known = Row(
        key=key,
        method="fieller",
        n_control=control.units,
        n_treatment=treatment.units,
        clusters=(control.n, treatment.n),
        control=None if kind == "ratio" else _per_unit(control),
        treatment=None if kind == "ratio" else _per_unit(treatment),
        reason="unsupported_construction" if kind == "ratio" else None,
    )
    diff = _estimate(as_float(other.value - one.value), one.se, other.se, df)
    cut = partial(_cluster_row, known, one, other, min(df), diff)
    return Cell(key, cut, notes=notes)


def _per_unit(moments: Moments) -> float:
    """The mean per unit of a column of cluster totals."""
    return float(exact_mean(moments) * moments.n / moments.units)


def _cluster_row(
    known: Row, control: ArmValue, treatment: ArmValue, df: int, diff: Estimate, test: Test
) -> Row:
    """The row of clusters: a set of lifts by Fieller's method, a Welch interval for the diff."""
    spent = test.spent(clustered=True)
    change, base = treatment.value - control.value, control.value
    if base <= 0:  # a ruling of CORE.md: today shows a lift whose sign the arms' values contradict
        reason = "nonpositive_mean"
        if test.scale == "diff":
            return _cluster_margin_row(replace(known, diff=_effect(diff, spent)), reason, test)
        row = unit_row(replace(known, method="welch", reason=reason), None, diff, test)
        return replace(row, reason=reason)  # also where the difference has no error
    var_base = Fraction(control.se) ** 2
    joint = change, base, var_base + Fraction(treatment.se) ** 2, var_base, -var_base
    quantile = critical(test.tail, df)
    certain = not treatment.se and not (control.se and treatment.value)
    pieces = None if certain else _lifts_not_ruled_out(joint, quantile)
    lift, reason = _cluster_lift(as_float(change / base), df, pieces, spent, test)
    known = replace(known, lift=lift, diff=_effect(diff, spent), reason=reason or known.reason)
    if test.scale == "diff":
        return _cluster_margin_row(known, reason, test)
    if certain:
        return known
    rejected, direction = _verdict(pieces, test.null, test.side)
    p = fieller_p_value(*joint, df, test.null, test.side)
    return replace(known, p_value=p, rejected=rejected, direction=direction)


def _lifts_not_ruled_out(joint: tuple[Fraction, ...], quantile: float) -> tuple[Ends, ...]:
    try:
        return fieller_set(*joint, quantile)
    except ArithmeticError:  # an end lies beyond the floats
        return ((None, None),)


def _cluster_lift(
    point: float, df: int, pieces: tuple[Ends, ...] | None, spent: float, test: Test
) -> tuple[Effect, str | None]:
    """The lift with the ends its set has, if it is one piece, and why a number is missing."""
    if pieces is None:
        return Effect(point, None, float(df)), "zero_relative_variance"
    lower, upper = pieces[0] if len(pieces) == 1 else (None, None)
    reason = "disconnected_interval" if None in (lower, upper) else None
    if reason is None and test.opens:
        lower, upper = test.shown(lower, upper)
        reason = "one_sided"
    confidence = None if lower is None and upper is None else 1.0 - spent
    return Effect(point, None, float(df), lower, upper, confidence), reason


def _cluster_margin_row(row: Row, reason: str | None, test: Test) -> Row:
    """The row judged by its difference; today such a row has no p-value (defect 17)."""
    verdict = None, None
    if row.diff.se:
        verdict = _verdict(((row.diff.lower, row.diff.upper),), test.null, test.side)
    rejected, direction = verdict
    row = replace(row, method="welch", scale="diff", reason=reason or "interval_only")
    return replace(row, rejected=rejected, direction=direction)


# Conversions with small counts (§3.3)


def dense_level(least: int, side: str) -> float:
    """The smallest level at which arms with this least count are tested as large (§3.3)."""
    tail = float(special.ndtr(-((least / DENSE[1]) ** 0.25)))
    return 2.0 * tail if side == "two-sided" else tail


def _conversion_row(
    test: Test,
    *,
    counts: Counts,
    exact: bool,
    small: Callable[..., Row],
    large: Callable[[Test], Row],
) -> Row:
    """The large-count row where the counts allow it at this level, else the exact test's."""
    x_c, n_c, x_t, n_t = counts
    least = min(x_c, n_c - x_c, x_t, n_t - x_t)
    needed = max(DENSE[0], DENSE[1] * float(special.ndtri(test.tail)) ** 4)
    if exact or least < needed:
        return small(test)
    row = large(test)
    limit = dense_level(least, test.side)
    # A family compares p-values with far stricter levels, at which the same counts are small.
    if test.use == "member" and test.scale == "lift" and row.p_value < limit:
        return small(test, large=row, limit=limit)
    return row


def _exact_row(
    key: Key, pair: Conversions, test: Test, *, large: Row | None = None, limit: float = 1.0
) -> Row:
    """The exact test's row, or `large` with the exact p-value, at most `limit`, in it."""
    if large is not None:
        try:
            p = min(pair.p_value(test.level, test.side, test.null), limit)
        except OutOfRange:
            p = limit
        return replace(large, method="exact", p_value=p)
    on_diff, spent = test.scale == "diff", test.spent()
    try:
        found = pair.cut(test.level, test.side, 0.0 if on_diff else test.null)
    except OutOfRange:  # one cell's counts, so the others of the call stand
        return Row(key=key, method="exact", scale="diff", reason="beyond_exact_test")
    x_c, n_c, x_t, n_t = pair.counts
    point, se, *ends = difference(pair.counts, spent)
    if known := found.point is not None:
        reason = "one_sided" if found.upper is None else None
    else:  # no conversion in control: the lifts not rejected have a lower end and no point
        reason = "nonpositive_mean"
    row = Row(
        key=key,
        method="exact",
        scale="lift" if known and not on_diff else "diff",
        n_control=n_c,
        n_treatment=n_t,
        successes=(x_c, x_t),
        control=x_c / n_c,
        treatment=x_t / n_t,
        lift=Effect(found.point, None, None, found.lower, found.upper, 1.0 - spent),
        diff=Effect(point, se, None, *ends, 1.0 - spent),
        p_value=found.p_value,
        rejected=found.direction is not None,
        direction=found.direction,
        reason=reason,
        extra={"p_value_excess": found.excess} if found.excess else {},
    )
    if not on_diff:
        return row
    rejected, direction = _verdict((tuple(ends),), test.null, test.side)
    p = difference_p_value(pair.counts, test.side, test.null)
    return replace(row, method="score", p_value=p, rejected=rejected, direction=direction)


def _counts_agree(moments: Moments) -> bool:
    """Whether a conversion's sums are those of its counts, within rounding (§3.3)."""
    n, x, ref = moments.n, moments.successes, moments.ref[0]
    if not 0 <= x <= n:
        return False
    rounding = (n + 8) * UNIT / (1.0 - (n + 8) * UNIT)
    size = x * abs(1.0 - ref) + (n - x) * abs(ref)
    if abs(n * ref + moments.c1[0] - x) > max(1e-6, rounding * size):
        return False
    square, expected = moments.c2[0][0], x * (n - x) / n
    size = max(abs(square), expected, 1.0)
    allowed = max(2048.0 * UNIT * (4.0 + math.sqrt(n)), rounding) * size
    return abs(square - expected) <= allowed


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
    # Root by root, as today: at exactly the limit of IMPRECISE the last digit decides.
    root_sum = math.sqrt(covariance(moments, 1, 1) * (n - 1))
    return root_sum / math.sqrt(n) / math.sqrt(n - 1) / mean(moments, 1)


def _denominator_skew(moments: Moments) -> float | None:
    """The skewness of the mean denominator; None when its sum of cubes cannot tell (§10.2)."""
    n, c1, c2, c3 = moments.n, moments.c1[1], moments.c2[1][1], moments.c3
    square = covariance(moments, 1, 1) * (n - 1)
    if c3 is None or (c3 == 0.0 and 0.0 < square / n < CUBES_LOST):
        return None
    off = c1 / n
    terms = c3, -3.0 * off * c2, 2.0 * n * off * off * off
    cube, size, rounding = sum(terms), sum(map(abs, terms)), 2.0 * UNIT * (4.0 + math.sqrt(n))
    if not math.isfinite(cube):
        return None
    if not square:
        return 0.0 if abs(cube) <= rounding * max(size, c2) else None
    # No sample's cubes can exceed this bound (Kirby); beyond it the sums contradict each other.
    found, bound = abs(cube) / square, (n - 2) / math.sqrt(n - 1) * math.sqrt(square / n)
    allowed = 2.0 * rounding * max(bound, found, math.sqrt(square), size / square)
    return cube / square / math.sqrt(square) if found - bound <= allowed else None


def _denominator_notes(
    key: Key, control: Moments, treatment: Moments, errors: Sequence[float]
) -> tuple[Note, ...]:
    """What makes a ratio's interval doubtful: a denominator's mean that is imprecise or skewed."""
    notes = []
    if max(errors) > IMPRECISE:
        message = "a mean denominator is imprecise, so the ratio's interval may be unreliable"
        error = dict(zip(("control", "treatment"), errors, strict=True))
        notes.append(_note(key, "imprecise_denominator", message, **error))
    skew = {"control": _denominator_skew(control), "treatment": _denominator_skew(treatment)}
    if any(one is not None and one > SKEWED for one in skew.values()):
        message = "a denominator is skewed for this many units; the interval may be unreliable"
        notes.append(_note(key, "skewed_denominator", message, **skew))
    if None in skew.values():
        message = "the skew of a denominator could not be checked from its sums"
        notes.append(_note(key, "unchecked_denominator", message, **skew))
    return tuple(notes)


def _note(key: Key, code: str, message: str, **details: object) -> Note:
    return Note(code, message, key.metric, key.arm, key.segment, key.date, details)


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


def adjusted_difference(
    control: Moments, treatment: Moments, theta: float, x: int, y: int = 0
) -> Estimate:
    """The difference of means less `theta` times the covariate's, with its Welch reference."""
    arms, by = (control, treatment), Fraction(theta)
    one, other = (exact_mean(arm, y) - by * exact_mean(arm, x) for arm in arms)
    errors = (math.sqrt(as_float(residual_variance(arm, by, y, x)) / arm.n) for arm in arms)
    return _estimate(as_float(other - one), *errors, (control.n - 1, treatment.n - 1))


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
            _error_of(arm, [*zip(range(len(slopes)), own, strict=False), (x, -shared)])
            for arm, own in zip(arms, weights, strict=True)
        ]

    values = [top / bottom for top, bottom in zip(tops, bottoms, strict=True)]
    on_diff = [(1 / b, -v / b) for v, b in zip(values, bottoms, strict=True)]
    log_errors = [0.0, 0.0]
    if min(tops) > 0:
        log_errors = errors(*((1 / t, -1 / b) for t, b in zip(tops, bottoms, strict=True)))
    one, other = map(ArmValue, values, errors(*on_diff), log_errors)
    if kind != "ratio":
        return one, other, ()
    imprecision = []
    for own, there in ((0, 1), (1, 0)):
        moved = slopes[1] * n[there] / sum(n)  # by the other arm's part of the common mean
        parts = _error_of(arms[own], [(1, 1), (x, -moved)]), _error_of(arms[there], [(x, moved)])
        imprecision.append(math.hypot(*parts) / float(bottoms[own]))
    return one, other, tuple(imprecision)


def _error_of(moments: Moments, weights: Sequence[tuple[int, Fraction]]) -> float:
    """The standard error of the mean of a weighted sum of columns; 0.0 where rounding leaves none."""
    variance = sum(
        a * b * Fraction(covariance(moments, i, j)) for (i, a), (j, b) in product(weights, repeat=2)
    )
    return _held(root(variance / moments.n), moments.names[weights[0][0]]) if variance > 0 else 0.0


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
    message = f"{name!r} differs between the arms by more than chance explains"
    details = {"covariate": name, "difference": gap, "se": found.se, "p_value": p}
    return _note(key, "covariate_imbalance", message, **details)
