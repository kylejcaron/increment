"""The plain comparison: from two arms' moments to a cell whose cut gives a mean's, a ratio's or a
conversion's row. Section numbers are those of pilot/features/plain/method.md.

`cells` serves a whole reading, `compare` any two arms. The pieces other units call on their own
moments are `mean_of`, `ratio_of`, `slope`, `adjusted_difference` and `balance_note`.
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

from incr.cells import Cell, Effect, Key, Moments, Note, Reading, Row, Slice, Test
from incr.errors import OutOfRange, refuse
from incr.exact import Conversions, Counts, difference, difference_p_value
from incr.metrics import Metric
from incr.numerics import (
    LOG_LARGEST,
    UNIT,
    Ends,
    bernoulli,
    covariance,
    critical,
    exact_mean,
    fieller_p_value,
    fieller_set,
    interval,
    lift_interval,
    mean,
    near_flat,
    nearest,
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
    """A mean's, ratio's or conversion's cells: by day, then segment, then treatment arm."""
    if metric.adjusted:
        reason = "this release does not adjust for a covariate yet"
        value, route = metric.name, "without covariate="
        refuse("unsupported", field="covariate", value=value, route=route, reason=reason)
    found = []
    arms = sorted(arm for arm in reading.arms.units if arm != reading.control)
    for date, segment, arm in product(reading.dates or (None,), reading.segments or (None,), arms):
        control, treatment = (
            reading.moments.get(Slice(metric.name, one, segment, date))
            for one in (reading.control, arm)
        )
        key = Key(metric.name, arm, segment, date)
        exact = metric.method == "exact"
        found.append(compare(key, metric.kind, control, treatment, exact=exact))
    return found


def compare(
    key: Key,
    kind: str,
    control: Moments | None,
    treatment: Moments | None,
    *,
    exact: bool = False,
) -> Cell:
    """The cell of two arms, from the moments of the outcome and, second, any denominator.

    `kind` is "mean", "ratio" or "conversion"; a rate given as a "mean" never takes the exact test.
    """
    if control is None or treatment is None:
        return _unavailable(key, "no_units")
    if not control.n or not treatment.n:
        # By segment, today reads the single value first: that cell leaves the family (segments 3.2).
        lone = key.segment is not None and kind != "conversion" and 1 in (control.n, treatment.n)
        return _unavailable(key, "too_few_units" if lone else "no_values")
    if control.units is not None:
        return _over_clusters(key, kind, control, treatment)
    if kind != "conversion":
        return _over_units(key, kind, control, treatment)
    if control.successes is None or treatment.successes is None:
        reason = "a conversion is tested on its counts, and this source gives only sums"
        route = f"metrics=[incr.mean({control.names[0]!r})] or a source with the counts"
        refuse("unsupported", field="metrics", value=key.metric, route=route, reason=reason)
    if not (_counts_agree(control) and _counts_agree(treatment)):
        return _unavailable(key, "inconsistent_counts")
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


def _unavailable(key: Key, reason: str, notes: tuple[Note, ...] = ()) -> Cell:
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


def _over_units(key: Key, kind: str, control: Moments, treatment: Moments) -> Cell:
    """The log ratio and the difference of two arms, each with its own Welch t."""
    if min(control.n, treatment.n) < 2:
        return _unavailable(key, "too_few_units")
    notes, unresolved = (), False
    if kind == "ratio":
        if reason := _denominator_fault(control, treatment):
            return _unavailable(key, reason)
        unresolved = max(map(_denominator_error, (control, treatment))) > IMPRECISE
        notes = _denominator_notes(key, control, treatment)
    one, other = map(ratio_of if kind == "ratio" else mean_of, (control, treatment))
    df = control.n - 1, treatment.n - 1
    reason = None
    if not (one.se or other.se):
        reason = "zero_variance"
    elif min(one.value, other.value) <= 0:
        reason = "nonpositive_mean"
    elif not (one.log_se and other.log_se):
        reason = "zero_variance"
    elif math.hypot(one.log_se, other.log_se) >= UNRELIABLE:
        reason = "unreliable_lift"
    if reason and (unresolved or not (one.se or other.se)):
        return _unavailable(key, reason, notes)
    known = Row(key=key, method="welch", reason=reason)
    if reason != "nonpositive_mean" or kind == "ratio":  # defect 14: today such a mean loses these
        counts = control.successes, treatment.successes
        known = replace(
            known,
            n_control=control.n,
            n_treatment=treatment.n,
            control=float(one.value),
            treatment=float(other.value),
            successes=counts if kind == "conversion" else None,
        )
    log = None if reason else _estimate(_log(other.value / one.value), one.log_se, other.log_se, df)
    diff = _estimate(_float(other.value - one.value), one.se, other.se, df)
    return Cell(key, partial(_unit_row, known, log, diff), notes=notes)


def _estimate(point: float, se_one: float, se_other: float, df: tuple[int, int]) -> Estimate:
    se = math.hypot(se_one, se_other)
    return Estimate(point, se, welch_df(se_one, df[0], se_other, df[1]) if se else 0.0)


def _log(ratio: Fraction) -> float:
    """The logarithm of a positive ratio, to full precision near 1 and past the floats."""
    if abs(ratio - 1) <= 0.5:
        return math.log1p(float(ratio - 1))
    return math.log(ratio.numerator) - math.log(ratio.denominator)


def _float(value: Fraction) -> float:
    try:
        return float(value)
    except OverflowError:
        route = "the metric's column divided by a power of ten"
        refuse("not_representable", field="metrics", value=math.inf, route=route)


def _unit_row(known: Row, log: Estimate | None, diff: Estimate, test: Test) -> Row:
    """The row of units assigned one by one; without `log` the lift is withheld (§6.1)."""
    spent, tail = _spent(test), _tail(test)
    lift, reason, difference = None, known.reason, _effect(diff, spent)
    if log is not None:
        point, lower, upper = lift_interval(*near_flat(log.point, log.se), log.df, tail)
        if _opens(test):
            lower, upper = (lower, None) if test.side == "greater" else (None, upper)
            reason = "one_sided"
        lift = Effect(point, log.se, log.df, lower, upper, 1.0 - spent)
    known = replace(known, lift=lift, diff=difference, reason=reason)
    if log is None and test.scale == "lift" and test.null:
        # There is no lift to hold a relative margin against: today's p-value of 1, no verdict.
        return replace(known, scale="diff", p_value=1.0)
    if log is None or test.scale == "diff":
        scale, shown, tested, null = "diff", difference, diff, test.null
    else:
        scale, shown, tested, null = "lift", lift, log, math.log1p(test.null)
    rejected, direction = _verdict(((shown.lower, shown.upper),), test.null, test.side)
    p = p_value((tested.point - null) / tested.se, tested.df, test.side)
    return replace(known, scale=scale, p_value=p, rejected=rejected, direction=direction)


# From a test to an interval


def _opens(test: Test) -> bool:
    """Whether the lift shows one end only: a selected one-sided row (§4.4)."""
    return test.use == "selected" and test.side != "two-sided"


def _spent(test: Test, *, clustered: bool = False) -> float:
    """One minus the confidence of the interval shown: a one-sided test shows both its bounds.

    A selected one spends the family's level on both sides together, except over clusters (§4.4).
    """
    halved = _opens(test) and not clustered
    return test.level if test.side == "two-sided" or halved else 2.0 * test.level


def _tail(test: Test) -> float:
    """The chance beyond each end a row of units shows for its lift."""
    return _spent(test) if _opens(test) else _spent(test) / 2.0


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
        return _unavailable(key, reason, notes)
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
    diff = _estimate(_float(other.value - one.value), one.se, other.se, df)
    cut = partial(_cluster_row, known, one, other, min(df), diff)
    return Cell(key, cut, notes=notes)


def _per_unit(moments: Moments) -> float:
    """The mean per unit of a column of cluster totals."""
    return float(exact_mean(moments) * moments.n / moments.units)


def _cluster_row(
    known: Row, control: ArmValue, treatment: ArmValue, df: int, diff: Estimate, test: Test
) -> Row:
    """The row of clusters: a set of lifts by Fieller's method, a Welch interval for the diff."""
    spent = _spent(test, clustered=True)
    change, base = treatment.value - control.value, control.value
    var_base = Fraction(control.se) ** 2
    joint = change, base, var_base + Fraction(treatment.se) ** 2, var_base, -var_base
    quantile = critical(spent / 2.0, df)
    certain = base and not treatment.se and not (control.se and treatment.value)
    pieces = None if certain else _lifts_not_ruled_out(joint, quantile)
    point = nearest(change / base) if base else None
    lift, reason = _cluster_lift(point, df, pieces, spent, test)
    known = replace(
        known,
        scale="lift" if lift else "diff",
        lift=lift,
        diff=_effect(diff, spent),
        reason=reason or known.reason,
    )
    if test.scale == "diff":
        return _cluster_margin_row(known, reason, test)
    if certain:
        return known
    rejected, direction = _verdict(pieces, test.null, test.side)
    if direction and base < 0:  # a larger lift of a negative control is a smaller value
        direction = "lower" if direction == "higher" else "higher"
    p = fieller_p_value(*joint, df, test.null, test.side)
    return replace(known, p_value=p, rejected=rejected, direction=direction)


def _lifts_not_ruled_out(joint: tuple[Fraction, ...], quantile: float) -> tuple[Ends, ...]:
    try:
        return fieller_set(*joint, quantile)
    except ArithmeticError:  # an end lies beyond the floats
        return ((None, None),)


def _cluster_lift(
    point: float | None, df: int, pieces: tuple[Ends, ...] | None, spent: float, test: Test
) -> tuple[Effect | None, str | None]:
    """The lift with the ends its set has, if it is one piece, and why a number is missing."""
    if point is None:
        return None, "nonpositive_mean"
    if pieces is None:
        return Effect(point, None, float(df)), "zero_relative_variance"
    lower, upper = pieces[0] if len(pieces) == 1 else (None, None)
    reason = "disconnected_interval" if None in (lower, upper) else None
    if reason is None and _opens(test):
        lower, upper = (lower, None) if test.side == "greater" else (None, upper)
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
    needed = max(DENSE[0], DENSE[1] * float(special.ndtri(_tail(test))) ** 4)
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
    on_diff, spent = test.scale == "diff", _spent(test)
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


def _denominator_error(moments: Moments) -> float:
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


def _denominator_notes(key: Key, control: Moments, treatment: Moments) -> tuple[Note, ...]:
    """What makes a ratio's interval doubtful: a denominator's mean that is imprecise or skewed."""
    notes = []
    error = {"control": _denominator_error(control), "treatment": _denominator_error(treatment)}
    if max(error.values()) > IMPRECISE:
        message = "a mean denominator is imprecise, so the ratio's interval may be unreliable"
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


# One covariate, for the units that adjust by it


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
    errors = (math.sqrt(_float(residual_variance(arm, by, y, x)) / arm.n) for arm in arms)
    return _estimate(_float(other - one), *errors, (control.n - 1, treatment.n - 1))


def balance_note(key: Key, control: Moments, treatment: Moments, x: int) -> Note | None:
    """A note when a covariate from before assignment differs between the arms beyond chance."""
    if min(control.n, treatment.n) < 2:
        return None
    one, other = mean_of(control, x), mean_of(treatment, x)
    if not (one.se or other.se):
        return None
    gap = _float(other.value - one.value)
    found = _estimate(gap, one.se, other.se, (control.n - 1, treatment.n - 1))
    p = p_value(found.point / found.se, found.df, "two-sided")
    if p >= UNBALANCED:
        return None
    name = control.names[x]
    message = f"{name!r} differs between the arms by more than chance explains"
    details = {"covariate": name, "difference": gap, "se": found.se, "p_value": p}
    return _note(key, "covariate_imbalance", message, **details)
