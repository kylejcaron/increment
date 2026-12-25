"""Numbers shared by every estimator: exact sums, tails and quantiles, intervals, rounding outward.

Section numbers are those of pilot/features/plain/method.md.
"""

import math
import sys
from collections.abc import Mapping
from decimal import Context, Decimal, localcontext
from fractions import Fraction
from typing import NoReturn

import numpy as np
from scipy import special
from scipy import stats as st

from incr.cells import Moments
from incr.errors import InternalError, refuse

DIGITS = 80  # decimal digits of a root before it is rounded to a float
UNIT = 2.0**-53  # half the spacing of floats at 1
LOG_LARGEST = math.log(sys.float_info.max)
FLAT = 1e6  # spread of the near-flat centre at 0 that `near_flat` allows for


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


def share(alpha: float, parts: int) -> float:
    """The largest float not above alpha / parts: a level split evenly."""
    return down(Fraction(alpha) / parts)


# Sums and moments (§1.4)


def exact_sum(values: np.ndarray) -> float:
    """The correctly rounded sum in any order; an infinity stays one, both signs give NaN."""
    if not np.isfinite(values).all():
        with np.errstate(invalid="ignore"):
            return float(np.sum(values[~np.isfinite(values)]))
    listed = values.tolist()
    try:
        return math.fsum(listed)
    except OverflowError:  # a partial sum, perhaps not the sum itself
        total = sum(map(Fraction, listed), Fraction(0))
    try:
        return float(total)
    except OverflowError:
        return math.inf if total > 0 else -math.inf


@np.errstate(over="ignore", invalid="ignore")
def centred(
    columns: Mapping[str, np.ndarray],
    *,
    third: bool = False,
    successes: int | None = None,
    units: int | None = None,
    clipped: tuple[int, int] | None = None,
) -> Moments:
    """The moments of one group's columns, in order; `third` adds the second column's c3."""
    values = [np.asarray(column, dtype=float) for column in columns.values()]
    n = len(values[0]) if values else 0
    if any(len(column) != n for column in values):
        raise InternalError("the columns of one group differ in length")
    ref = tuple(exact_sum(column) / n if n else 0.0 for column in values)
    residuals = [column - at for column, at in zip(values, ref, strict=True)]
    c2 = [[0.0] * len(ref) for _ in ref]
    for i, one in enumerate(residuals):
        for j in range(i + 1):
            c2[i][j] = c2[j][i] = exact_sum(one * residuals[j])
    c3 = exact_sum(residuals[1] * residuals[1] * residuals[1]) if third else None
    return Moments(
        tuple(columns),
        n,
        ref,
        tuple(map(exact_sum, residuals)),
        tuple(map(tuple, c2)),
        None if c3 is None or math.isnan(c3) else c3,
        successes,
        units,
        clipped,
    )


def bernoulli(name: str, n: int, successes: int) -> Moments:
    """The moments of n zeros and ones from their exact counts (§3.3)."""
    ref = successes / n
    c1 = float(successes - n * Fraction(ref))
    c2 = float(Fraction(successes * (n - successes), n)) + (c1 / math.sqrt(n)) ** 2
    return Moments((name,), n, (ref,), (c1,), ((c2,),), successes=successes)


def mean(moments: Moments, column: int = 0) -> float:
    """A column's mean, as a float."""
    return moments.ref[column] + moments.c1[column] / moments.n


def exact_mean(moments: Moments, column: int = 0) -> Fraction:
    """A column's mean, exact in the sums held: use it wherever two means are subtracted."""
    return Fraction(moments.ref[column]) + Fraction(moments.c1[column]) / moments.n


def covariance(moments: Moments, one: int = 0, other: int = 0) -> float:
    """The sample covariance (n - 1) of two columns, or one column's variance, never negative."""
    size = math.sqrt(moments.n)
    left = moments.c2[one][other] - (moments.c1[one] / size) * (moments.c1[other] / size)
    return (max(left, 0.0) if one == other else left) / (moments.n - 1)


def welch_df(se_one: float, df_one: float, se_other: float, df_other: float) -> float:
    """Welch-Satterthwaite degrees of freedom of the difference of two estimates (§12.2)."""
    largest = max(se_one, se_other)
    one, other = (se_one / largest) ** 2, (se_other / largest) ** 2
    return (one + other) ** 2 / (one * one / df_one + other * other / df_other)


# Tails, quantiles and intervals (§4.1, §12.1)


def p_value(z: float, df: float | None, side: str) -> float:
    """The tail of a standardized estimate under Student t, or Normal when df is None."""
    law = st.norm if df is None else st.t(df)
    if side == "two-sided":
        return float(2.0 * law.sf(abs(z)))
    return float(law.sf(z) if side == "greater" else law.cdf(z))


def t_quantile(tail: float, df: float) -> float:
    """The Student-t value with this upper tail: NaN outside the domain, infinity past the floats.

    ArithmeticError in the two corners this procedure does not serve: df below about 1e-8, and a
    quantile within rounding of the largest float.
    """
    if not (0.0 < tail < 1.0 and df > 0.0):
        return math.nan
    if tail == 0.5:
        return 0.0
    if tail > 0.5:
        return -t_quantile(1.0 - tail, df)
    normal = -float(special.ndtri(tail))
    # Below a quarter of a float's rounding unit the t and normal quantiles are the same float.
    if math.isinf(df) or (
        df > 0.5 and 0.5 * (-math.log1p(-0.5 / df) + normal * (normal / (df - 0.5))) <= UNIT / 4.0
    ):
        return normal
    if df <= math.sqrt(UNIT):
        raise ArithmeticError("t quantile at degrees of freedom this small")
    if 2.0 * tail >= sys.float_info.min:
        low = float(special.betaincinv(df / 2.0, 0.5, 2.0 * tail))
        high = float(special.betainccinv(0.5, df / 2.0, 2.0 * tail))
        if min(low, high) > sys.float_info.min:
            quantile = math.sqrt(df) * math.sqrt(high) / math.sqrt(low)
            if math.isfinite(quantile) and quantile > 0.0:
                return quantile
    return _far_quantile(tail, df, normal)


def _far_quantile(tail: float, df: float, normal: float) -> float:
    """The quantile from the logarithm of the tail, where the tail itself is not a normal float.

    Safeguarded Newton steps on w = ln T, between the Normal quantile and the leading-order root.
    """
    log_tail = math.log(2.0 * tail)
    leading = 0.5 * math.log(df) - (log_tail + _log_df_beta(df) - math.log(2.0)) / df
    if abs(leading - LOG_LARGEST) <= 1e-10:
        raise ArithmeticError("t quantile at the edge of the floats")
    past = math.exp(min(math.log(df) - 2.0 * leading, 0.0))  # 1 - df / T^2 is 1 below this
    if past < 1.0 and -0.5 * math.log1p(-past) <= UNIT:
        return math.inf if leading > LOG_LARGEST else math.exp(leading)
    target = math.log(tail)
    error = UNIT * abs(target)
    lower = math.log(normal) - 8.0 * UNIT * max(1.0, abs(math.log(normal)))
    upper = min(leading + 8.0 * UNIT * max(1.0, abs(leading)), LOG_LARGEST)
    w = min(upper, max(lower, math.log(normal) + 0.5))
    for _ in range(128):
        low, high, slope = _log_t_tail(w, df)
        flattest = df * math.exp(-_softplus(math.log(df) - 2.0 * lower))  # least |slope| from here
        if high < target - error:
            upper = w
        elif low > target + error:
            lower = w
        else:
            radius = (max(target - low, high - target) + error) / flattest
            lower, upper = max(lower, w - radius), min(upper, w + radius)
        within = max(8.0 * UNIT * max(1.0, abs(w)), 4.0 * (high - low + 2.0 * error) / flattest)
        if upper - lower <= within:
            return math.exp((lower + upper) / 2.0)
        step = w - ((low + high) / 2.0 - target) / slope
        inside = lower < step < upper and abs(step - w) > math.ulp(w)
        w = step if inside else (lower + upper) / 2.0
    raise ArithmeticError("t quantile did not converge")


def _log_t_tail(w: float, df: float) -> tuple[float, float, float]:
    """Bounds on ln P(T > e^w), and its slope in w, from an alternating series (§12.1 step 3)."""
    log_df = math.log(df)
    log_x, log_y = -_softplus(2.0 * w - log_df), -_softplus(log_df - 2.0 * w)
    base = (df / 2.0) * log_x - _log_df_beta(df) - 0.5 * log_y
    total = term = upper = 1.0
    for k in range(1, 128):
        step = term * ((2.0 * k - 1.0) * math.exp(-2.0 * w)) * (df / (df + 2.0 * k))
        if step >= term:
            break
        term = step
        total += -term if k % 2 else term
        if k % 2 == 0:
            upper = total
            continue
        if total > 0.0 and upper - total <= 4.0 * UNIT * total:
            rounding = 8.0 * UNIT * (abs(base) + abs(log_y) + k + 1.0)
            spread = abs(log_df) + abs(2.0 * w - log_df)
            rounding += 2.0 * UNIT * spread * (abs((df / 2.0) * log_x) + 1.0)
            slope = -df * math.exp(log_y) / ((total + upper) / 2.0)
            return base + math.log(total) - rounding, base + math.log(upper) + rounding, slope
    raise ArithmeticError("the series of the t tail does not settle here")


def _log_df_beta(df: float) -> float:
    """ln(df B(df/2, 1/2))."""
    if df < 128.0:
        return math.log(df) + float(special.betaln(df / 2.0, 0.5))
    square = 1.0 / (df * df)
    series = 0.25 + square * (-1.0 / 24.0 + square * (1.0 / 20.0 - square * 17.0 / 112.0))
    return 0.5 * (math.log(2.0 * math.pi) + math.log(df)) + series / df


def _softplus(value: float) -> float:
    return max(value, 0.0) + math.log1p(math.exp(-abs(value)))


def critical(tail: float, df: float | None) -> float:
    """The quantile an interval is built with; refused unless finite and positive."""
    try:
        found = float(st.norm.isf(tail)) if df is None else t_quantile(tail, df)
    except ArithmeticError:
        found = math.nan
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


def near_flat(log: float, se: float) -> tuple[float, float]:
    """A log ratio and its error after a Normal(0, 1e6) update; it moves last digits only (§4.1)."""
    r = se / FLAT
    h = 1.0 + r * r
    centre = log + r * ((r * (0.0 - log)) / h) if log >= 0.0 else log / h
    return centre, se / math.hypot(1.0, r)


def _beyond(field: str, value: float, route: str) -> NoReturn:
    """Refuse a number that no float can hold."""
    reason = "the result is outside what a floating-point number can hold"
    refuse("not_representable", field=field, value=value, route=route, reason=reason)


# The ratio of two correlated estimates: Fieller's set (§4.2, §12.3)

Ends = tuple[float | None, float | None]  # None: unbounded on that side


def quadratic_set(a: Fraction, b: Fraction, c: Fraction) -> tuple[Ends, ...]:
    """The floats enclosing a x^2 + b x + c <= 0: no, one or two pieces, in order.

    A finite end is the nearest float outside the piece; ArithmeticError when there is none.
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
        guesses = sorted((float(stable / _decimal(a)), float(_decimal(c) / stable)))

    def end(guess: float, side: int) -> float:
        """The float at or next to the root on that side of the middle, outside the set."""

        def outside(x: float) -> bool:
            if not math.isfinite(x):
                raise ArithmeticError("a root is beyond the floats")
            at = Fraction(x)
            past = side * (at - middle) > 0  # on this root's side of the middle
            value = a * at * at + b * at + c
            return past and value >= 0 if a > 0 else not past or value >= 0

        away = side * math.inf if a > 0 else -side * math.inf
        while not outside(guess):
            guess = math.nextafter(guess, away)
        while outside(inward := math.nextafter(guess, -away)):
            guess = inward
        return guess

    low, high = end(guesses[0], -1), end(guesses[1], 1)
    if a > 0:
        return ((low, high),)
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
    df: float,
    null: float,
    side: str,
) -> float:
    """The p-value that matches `fieller_set`, rounded up (§4.2 step 6)."""
    at = Fraction(null)

    def statistic(ratio: Fraction) -> Fraction | None:
        """The squared t statistic of a - ratio c; None when it has no variance."""
        gap, variance = a - ratio * c, var_a - 2 * ratio * cov + ratio * ratio * var_c
        return Fraction(0) if not gap else gap * gap / variance if variance else None

    least = [statistic(at)]
    if side != "two-sided":

        def in_null(ratio: Fraction) -> bool:
            return ratio <= at if side == "greater" else ratio >= at

        if (c and in_null(a / c)) or (a == 0 and c == 0):
            return 1.0
        if var_c:
            least.append(c * c / var_c)
        elif not c:
            least.append(a * a / var_a if var_a else None)
        bend = a * var_c - c * cov
        if bend and in_null(turn := (a * cov - c * var_a) / bend):
            least.append(statistic(turn))
    square = min((value for value in least if value is not None), default=None)
    if not square:
        return 0.0 if square is None else 1.0
    with localcontext(Context(prec=DIGITS)):
        if square >= 256:
            log_z = math.nextafter(float(_decimal(square).ln() / 2), -math.inf)
        else:
            z = float(_decimal(square).sqrt())
            z = math.nextafter(z, 0.0) if Fraction(z) ** 2 > square else z
    log_tail = _log_t_tail(log_z, df)[1] if square >= 256 else float(st.t.logsf(z, df))
    sides = math.log(2.0) if side == "two-sided" else 0.0
    return min(1.0, math.nextafter(math.exp(min(0.0, sides + log_tail)), math.inf))
