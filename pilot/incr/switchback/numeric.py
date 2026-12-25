"""Exact conversion, directed rounding, and the tail and quantile recipes of the method (§10)."""

import math
import sys
from decimal import ROUND_CEILING, Context, Decimal, localcontext
from fractions import Fraction

from scipy import special
from scipy import stats as st

SPLIT_FLOOR = 1e-6  # a realized order split with a binomial p-value below this is refused (§2.2)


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
    """The nearest float, or None when the value overflows or a non-zero value rounds to zero."""
    try:
        rounded = float(value)
    except OverflowError:
        return None
    return rounded if rounded or not value else None


def root(variance: Fraction) -> float | None:
    """The float square root of a positive exact variance; None when the root is not a float.

    The variance is scaled by a power of four first, so it need not fit a float itself.
    """
    shift = (variance.numerator.bit_length() - variance.denominator.bit_length()) // 2
    try:
        rounded = math.ldexp(math.sqrt(float(variance / Fraction(4) ** shift)), shift)
    except OverflowError:
        return None
    return rounded or None


def root_up(value: Fraction) -> float:
    """The smallest float whose square is not below the value."""
    if not value:
        return 0.0
    with localcontext(Context(prec=80)):
        guess = float((Decimal(value.numerator) / Decimal(value.denominator)).sqrt())
    while Fraction(guess) ** 2 < value:
        guess = math.nextafter(guess, math.inf)
    while guess > 0 and Fraction(math.nextafter(guess, 0.0)) ** 2 >= value:
        guess = math.nextafter(guess, 0.0)
    return guess


def share(alpha: float, parts: int) -> float:
    """The largest float not above alpha / parts (§4.4)."""
    return down(Fraction(alpha) / parts)


def t_quantile(tail: float, dof: float) -> float:
    """The Student-t value with this upper-tail probability (§10)."""
    if tail == 0.5:
        return 0.0
    if tail > 0.5:
        return -t_quantile(1.0 - tail, dof)
    z = -float(special.ndtri(tail))
    if dof > 0.5 and 0.5 * (-math.log1p(-0.5 / dof) + z * (z / (dof - 0.5))) <= 2.0**-55:
        return z
    x = float(special.betaincinv(dof / 2.0, 0.5, 2.0 * tail))
    y = float(special.betainccinv(0.5, dof / 2.0, 2.0 * tail))
    if min(x, y) > sys.float_info.min:
        quantile = math.sqrt(dof) * math.sqrt(y) / math.sqrt(x)
        if math.isfinite(quantile) and quantile > 0.0:
            return quantile
    raise ArithmeticError("t quantile outside the range this recipe resolves")


def tail_exact(
    centre: Fraction, se: float, dof: float, null: float, alternative: str
) -> tuple[float, str]:
    """The t tail of the exact (centre - null) / se, and the side the difference lies on (§4.2)."""
    distance = centre - Fraction(null)
    try:
        z = float(distance / Fraction(se))
    except OverflowError:
        z = math.inf if distance > 0 else -math.inf
    if alternative == "two-sided":
        p = 2 * special.stdtr(dof, -abs(z))
    else:
        p = special.stdtr(dof, -z if alternative == "greater" else z)
    return float(p), "greater" if distance > 0 else "less" if distance < 0 else "split"


def tail_float(point: float, se: float, dof: float, null: float, alternative: str) -> float:
    """The t tail of the rounded (point - null) / se, as the paired laws report it (§4.2)."""
    if not math.isfinite(point - null):
        point, null, se = point / se, null / se, 1.0
    z = (point - null) / se
    if alternative == "greater":
        return float(st.t.sf(z, dof))
    if alternative == "less":
        return float(st.t.cdf(z, dof))
    return float(2.0 * st.t.sf(abs(z), dof))


def split_p(ct: int, draws: int, probability_ct: float) -> float:
    """The two-sided exact binomial p-value of a realized control-first count (§2.2)."""
    return float(st.binomtest(ct, draws, probability_ct).pvalue)


def split_refusal_bound(draws: int, probability_ct: float) -> float:
    """An upper bound on the chance that the split rule refuses an honest schedule (§4.6)."""
    accepted = [k for k in range(draws + 1) if split_p(k, draws, probability_ct) >= SPLIT_FLOOR]
    low, high = accepted[0], accepted[-1]
    bound = Fraction(0)
    if low > 0:
        bound += _chernoff(draws, low - 1, probability_ct)
    if high < draws:
        bound += _chernoff(draws, high + 1, probability_ct)
    return up(min(Fraction(1), bound))


def _chernoff(n: int, k: int, p: float) -> Fraction:
    """exp(-n KL(k/n, p)), rounded up through 80-digit decimal logarithms."""
    with localcontext(Context(prec=80, rounding=ROUND_CEILING, Emin=-999999, Emax=999999)) as ctx:
        chance = Decimal.from_float(p)
        ctx.prec = max(80, len(str(n)) + 32, 4 - int(chance.as_tuple().exponent))
        terms = (n, Decimal(n)), (k, chance), (n - k, 1 - chance)
        terms += (-k, Decimal(k)), (k - n, Decimal(n - k))
        log_bound = Decimal(0)
        for weight, argument in terms:
            if weight:
                log = argument.ln()
                log_bound += weight * (log.next_plus() if weight > 0 else log.next_minus())
        if log_bound >= 0:
            return Fraction(1)
        if log_bound < -800:
            return Fraction(math.ulp(0.0))
        return min(Fraction(1), Fraction(log_bound.exp().next_plus()))


def quadratic_interval(a: Fraction, b: Fraction, c: Fraction) -> tuple[float, float] | None:
    """Floats enclosing the roots of a x^2 + b x + c <= 0 when that set is bounded, else None."""
    discriminant = b * b - 4 * a * c
    if a <= 0 or discriminant < 0:
        return None
    if discriminant == 0:
        return down(-b / (2 * a)), up(-b / (2 * a))
    with localcontext(Context(prec=80)):
        spread = _decimal(discriminant).sqrt()
        q = -(_decimal(b) + (spread if b >= 0 else -spread)) / 2
        low, high = sorted((q / _decimal(a), _decimal(c) / q))
    return _enclose(a, b, c, float(low), -math.inf), _enclose(a, b, c, float(high), math.inf)


def _decimal(value: Fraction) -> Decimal:
    return Decimal(value.numerator) / Decimal(value.denominator)


def _enclose(a: Fraction, b: Fraction, c: Fraction, guess: float, toward: float) -> float:
    """Move a root's float guess outward until exact sign tests show it is past the root (a > 0)."""
    middle = -b / (2 * a)
    for _ in range(4):
        x = Fraction(guess)
        beyond_middle = x > middle if toward < 0 else x < middle
        if not beyond_middle and a * x * x + b * x + c >= 0:
            return guess
        guess = math.nextafter(guess, toward)
    raise ArithmeticError("a root could not be enclosed")
