"""Numbers shared by every estimator: tails and quantiles, intervals, rounding outward.

Section numbers are those of docs/development/methods/plain.md.
"""

import math
import sys
from decimal import Context, Decimal, localcontext
from fractions import Fraction
from functools import partial
from typing import NoReturn

import numpy as np
from scipy import special

from increment.errors import refuse

DIGITS = 80  # decimal digits of a root before it is rounded to a float
UNIT = 2.0**-53  # half the spacing of floats at 1
LOG_LARGEST = math.log(sys.float_info.max)
SKEWED_GAP = 0.1  # `gap_skewness` from which false alarms exceed their level too much
# A number that is one in every unit (§11): its values are one of the two floats beside it, so their
# standard deviation is at most the first of these, relative to it; and a covariance, a few roundings
# of sums that are each rounded once, is off by less than the second, relative to what it multiplies.
ALIKE, LOST = 1.5 * UNIT, 64.0 * UNIT
# The larger squared errors that `narrowest_df` tries, as shares of `more^2`.
_LARGER = np.concatenate(([0.0], np.geomspace(1e-3, 1e3, 200)))


# Exact values and rounding


def exact(value: object) -> Fraction | None:
    """The exact rational of an input scalar (a float is its binary value); None for null or NaN."""
    if value is None:
        return None
    if isinstance(value, float):
        return None if math.isnan(value) else Fraction(value)
    if isinstance(value, bool | int | Fraction | Decimal):
        return Fraction(int(value) if isinstance(value, bool) else value)
    return exact(value.item())  # a numpy scalar


def down(value: Fraction) -> float:
    """The largest float not above the value; OverflowError when there is none."""
    return _directed(value, -math.inf)


def up(value: Fraction) -> float:
    """The smallest float not below the value; OverflowError when there is none."""
    return _directed(value, math.inf)


def _directed(value: Fraction, toward: float) -> float:
    rounded = float(value)
    if (Fraction(rounded) < value) if toward > 0 else (Fraction(rounded) > value):
        rounded = math.nextafter(rounded, toward)
    if not math.isfinite(rounded):
        raise OverflowError("no finite float on that side")
    return rounded


def nearest(value: Fraction) -> float | None:
    """The nearest float; None when it overflows or a non-zero value rounds to zero."""
    try:
        rounded = float(value)
    except OverflowError:
        return None
    return None if value and not rounded else rounded


def rounded(level: Fraction) -> Fraction:
    """The most variance that values have which are all `level` but for their own rounding."""
    return (Fraction(ALIKE) * level) ** 2


def leftover(spread: Fraction, level: Fraction) -> Fraction:
    """The variance up to which a weighted sum of columns is one number in every unit (§11).

    `spread` and `level` add up the columns' weighted standard deviations and means. The products
    that cancel are as large as the square of `spread`; the values themselves are as large as `level`.
    """
    return Fraction(LOST) * spread * spread + rounded(level)


def scaled_root(value: Fraction) -> float:
    """The float square root of a positive rational that need not fit a float itself (§3.2).

    A power of four brings the value near one; the root is scaled back by the power of two.
    """
    half = (value.numerator.bit_length() - value.denominator.bit_length()) // 2
    return math.ldexp(math.sqrt(float(value / Fraction(4) ** half)), half)


def root(variance: Fraction) -> float | None:
    """The standard error of an exact variance; None when it is zero or not a float."""
    try:
        return scaled_root(variance) or None
    except OverflowError:
        return None


def welch_df(se_one: float, df_one: float, se_other: float, df_other: float) -> float:
    """Welch-Satterthwaite degrees of freedom of the difference of two estimates (§12.2)."""
    largest = max(se_one, se_other)
    one, other = (se_one / largest) ** 2, (se_other / largest) ** 2
    return (one + other) ** 2 / (one * one / df_one + other * other / df_other)


def narrowest_df(own: float, own_df: float, more: float, more_df: float, tail: float) -> float:
    """The degrees of freedom at which `hypot(own, more)` has the least half-width that any error in
    place of `own`, and no smaller, gives by `welch_df`, never above `own_df`.

    A larger error of one's own is always allowed, so a smaller one never widens an interval.
    """
    if not more:
        return own_df
    if not 1e-100 <= tail < 0.5:  # no quantile to search by
        return min(own_df, more_df)
    ratio = min(own / more, 1e60)  # whose square and fourth power are floats
    total = ratio * ratio + _LARGER
    df = np.minimum((total + 1.0) ** 2 / (total * total / own_df + 1.0 / more_df), own_df)
    width = float(np.min(-special.stdtrit(df, tail) * np.sqrt(total + 1.0))) / math.hypot(
        ratio, 1.0
    )
    if width <= -special.stdtrit(own_df, tail):
        return own_df
    return min(float(special.stdtridf(tail, -width)), own_df)


# Tails, quantiles and intervals (§4.1)


def p_value(z: float, df: float | None, side: str) -> float:
    """The tail of a standardized estimate under Student t, or Normal when df is None."""
    below = special.ndtr if df is None else partial(special.stdtr, df)
    if side == "two-sided":
        return float(2.0 * below(-abs(z)))
    return float(below(-z if side == "greater" else z))


def t_quantile(tail: float, df: float) -> float:
    """The Student-t value with this upper tail, for `df` of 1 or more; infinite for a tail below
    1e-100, where SciPy can err.
    """
    return -float(special.stdtrit(df, tail)) if tail >= 1e-100 else math.inf


def critical(tail: float, df: float | None) -> float:
    """The quantile an interval is built with; refused unless finite and positive."""
    found = -float(special.ndtri(tail)) if df is None else t_quantile(tail, df)
    if not 0.0 < found < math.inf:
        _beyond("tail", tail, "a larger alpha=, or fewer metrics and arms sharing it")
    return found


def interval(point: float, se: float, df: float | None, tail: float) -> tuple[float, float]:
    """The point plus and minus the critical value at `tail` times the standard error."""
    half = critical(tail, df) * se
    if not (math.isfinite(point - half) and math.isfinite(point + half)):
        _beyond("interval", point, "the metric column divided by a power of ten")
    return point - half, point + half


def lift_interval(
    log: float, se: float, df: float | None, tail: float
) -> tuple[float, float, float]:
    """The lift and its two ends from a log ratio and its standard error."""
    ends = (log, *interval(log, se, df, tail))
    if ends[2] > LOG_LARGEST or math.expm1(ends[1]) == -1.0:
        _beyond("lift", log, "more units: the lift of so noisy a metric has no float")
    lift, lower, upper = map(math.expm1, ends)
    return lift, lower, upper


def _beyond(field: str, value: float, route: str) -> NoReturn:
    """Refuse a number that no float can hold."""
    reason = "the result is outside what a floating-point number can hold"
    refuse("not_representable", field=field, value=value, route=route, reason=reason)


# The ratio of two correlated estimates: Fieller's set (§4.2, §12.3)

Ends = tuple[float | None, float | None]  # None: unbounded on that side


def quadratic_set(a: Fraction, b: Fraction, c: Fraction) -> tuple[Ends, ...]:
    """The floats enclosing a x^2 + b x + c <= 0: no, one or two pieces, in order.

    A finite end is rounded once, out of the piece; ArithmeticError when no float is there.
    """
    if a == 0:
        if b == 0:
            return ((None, None),) if c <= 0 else ()
        return ((None, up(-c / b)),) if b > 0 else ((down(-c / b), None),)
    discriminant, middle = b * b - 4 * a * c, -b / (2 * a)
    if discriminant < 0 or (discriminant == 0 and a < 0):
        return ((None, None),) if a < 0 else ()
    if discriminant == 0:
        return ((down(middle), up(middle)),)
    with localcontext(Context(prec=DIGITS)):
        spread = _decimal(discriminant).sqrt()
        # The root on b's side has no cancellation; the other follows from the product c / a.
        stable = -(_decimal(b) + spread.copy_sign(_decimal(b))) / 2
        low, high = sorted((Fraction(stable / _decimal(a)), Fraction(_decimal(c) / stable)))
    if a > 0:
        return ((down(low), up(high)),)
    low, high = up(low), down(high)
    if low >= high:
        raise ArithmeticError("the two pieces cannot be told apart")
    return ((None, low), (high, None))


def _decimal(value: Fraction) -> Decimal:
    return Decimal(value.numerator) / Decimal(value.denominator)


def fieller_set(
    a: Fraction, c: Fraction, var_a: Fraction, var_c: Fraction, cov: Fraction, quantile: float
) -> tuple[Ends, ...]:
    """Every ratio a / c the two estimates do not reject at a critical value (§4.2 step 4)."""
    square = Fraction(quantile) ** 2
    return quadratic_set(c * c - square * var_c, 2 * (square * cov - a * c), a * a - square * var_a)


def fieller_p_value(
    a: Fraction,
    c: Fraction,
    var_a: Fraction,
    var_c: Fraction,
    cov: Fraction,
    df: float | None,
    null: float,
    side: str,
) -> float:
    """The p-value that matches `fieller_set` (§4.2 step 6); `df` None is Normal."""
    at, inside = Fraction(null), False  # whether the estimate itself lies in a one-sided null

    def statistic(ratio: Fraction) -> Fraction | None:
        """The squared t statistic of a - ratio c; None when it has no variance."""
        gap, variance = a - ratio * c, var_a - 2 * ratio * cov + ratio * ratio * var_c
        return Fraction(0) if not gap else gap * gap / variance if variance else None

    least = [statistic(at)]
    if side != "two-sided":

        def in_null(ratio: Fraction) -> bool:
            return ratio <= at if side == "greater" else ratio >= at

        if a == 0 and c == 0:
            return 1.0
        inside = bool(c) and in_null(a / c)  # then it is tested at the null's end, as a mean is
        # Past a / c the statistic falls only toward its limit; its other turn is its largest value.
        if var_c and not inside:
            least.append(c * c / var_c)
        elif not c:
            least.append(a * a / var_a if var_a else None)
    square = min((value for value in least if value is not None), default=None)
    if square is None:
        return 1.0 if inside else 0.0
    if not square:
        return 0.5 if inside else 1.0
    with localcontext(Context(prec=DIGITS)):
        z = float(_decimal(square).sqrt())
    if inside:
        z = -z
    return min(1.0, p_value(z, df, "two-sided" if side == "two-sided" else "greater"))


def gap_skewness(skewness: float, one: int, other: int) -> float:
    """How skewed the difference of two arms' means is, for values of this skewness and spread in
    both: arms of equal size cancel it, whatever the values.
    """
    return abs(skewness) * abs(one - other) / math.sqrt(one * other * (one + other))
