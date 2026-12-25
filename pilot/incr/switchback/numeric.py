"""Exact conversion, directed rounding, and the tail and quantile procedures of the method (§10)."""

import math
import sys
from decimal import ROUND_CEILING, Context, Decimal, localcontext
from fractions import Fraction

from scipy import special
from scipy import stats as st

SPLIT_FLOOR = 1e-6  # a realized order split with a binomial p-value below this is refused (§2.2)
DIGITS = 80  # decimal digits of a first guess or a bound; far beyond a float's 17 (§10.1)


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
    """The largest float not above the value; OverflowError when there is none (§10.1)."""
    return _directed(value, -math.inf)


def up(value: Fraction) -> float:
    """The smallest float not below the value; OverflowError when there is none (§10.1)."""
    return _directed(value, math.inf)


def _directed(value: Fraction, toward: float) -> float:
    rounded = float(value)
    if (Fraction(rounded) < value) if toward > 0 else (Fraction(rounded) > value):
        rounded = math.nextafter(rounded, toward)
    if not math.isfinite(rounded):
        raise OverflowError("no finite float on that side")
    return rounded


def nearest(value: Fraction) -> float | None:
    """The nearest float; None when it overflows or a non-zero value rounds to zero (§10.1)."""
    try:
        rounded = float(value)
    except OverflowError:
        return None
    return None if value and not rounded else rounded


def _scaled_root(value: Fraction) -> float:
    """The float square root of a positive rational that need not fit a float itself (§10.2).

    A power of four brings the value near one; the root is scaled back by the power of two.
    """
    half = (value.numerator.bit_length() - value.denominator.bit_length()) // 2
    return math.ldexp(math.sqrt(float(value / Fraction(4) ** half)), half)


def root(variance: Fraction) -> float | None:
    """The standard error of a positive exact variance; None when it is zero or overflows."""
    try:
        return _scaled_root(variance) or None
    except OverflowError:
        return None


def root_up(value: Fraction) -> float:
    """The smallest float whose square is not below the value (§10.2)."""
    if not value:
        return 0.0
    found = _scaled_root(value)  # within a float or two of the answer; the walk below settles it
    while Fraction(found) ** 2 < value:
        found = math.nextafter(found, math.inf)
    while found > 0.0 and Fraction(math.nextafter(found, 0.0)) ** 2 >= value:
        found = math.nextafter(found, 0.0)
    if not math.isfinite(found):
        raise OverflowError("the root is above every float")
    return found


def share(alpha: float, parts: int) -> float:
    """The largest float not above alpha / parts (§4.4)."""
    return down(Fraction(alpha) / parts)


def t_quantile(tail: float, dof: float) -> float:
    """The Student-t value with this upper-tail probability (§10.3)."""
    if tail == 0.5:
        return 0.0
    if tail > 0.5:
        return -t_quantile(1.0 - tail, dof)
    normal = -float(special.ndtri(tail))
    # Below a quarter of a float's rounding unit the t and normal quantiles are the same float.
    if dof > 0.5 and 0.5 * (-math.log1p(-0.5 / dof) + normal * (normal / (dof - 0.5))) <= 2.0**-55:
        return normal
    low = float(special.betaincinv(dof / 2.0, 0.5, 2.0 * tail))
    high = float(special.betainccinv(0.5, dof / 2.0, 2.0 * tail))
    if min(low, high) > sys.float_info.min:
        quantile = math.sqrt(dof) * math.sqrt(high) / math.sqrt(low)
        if math.isfinite(quantile) and quantile > 0.0:
            return quantile
    raise ArithmeticError("t quantile outside the range this procedure resolves")


def tail_exact(
    centre: Fraction, se: float, dof: float, null: float, alternative: str
) -> tuple[float, str]:
    """The t tail of the exact (centre - null) / se, and the side the difference lies on (§4.2)."""
    difference = centre - Fraction(null)
    side = "greater" if difference > 0 else "less" if difference < 0 else "split"
    try:
        z = float(difference / Fraction(se))  # rounded once, after the exact subtraction
    except OverflowError:
        z = math.inf if difference > 0 else -math.inf
    if alternative == "two-sided":
        return float(2 * special.stdtr(dof, -abs(z))), side
    return float(special.stdtr(dof, -z if alternative == "greater" else z)), side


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


def accepted_counts(draws: int, probability_ct: float) -> tuple[int, int]:
    """The least and greatest control-first counts the split rule accepts (§10.4).

    The accepted counts are one run that holds the most likely count, so each end is found by
    halving the range between that count and the end of the scale.
    """
    mode = min(draws, math.floor((draws + 1) * Fraction(probability_ct)))

    def accepted(count: int) -> bool:
        return split_p(count, draws, probability_ct) >= SPLIT_FLOOR

    refused, least = -1, mode  # the least accepted count lies in (refused, least]
    while least - refused > 1:
        middle = (refused + least) // 2
        if accepted(middle):
            least = middle
        else:
            refused = middle
    greatest, refused = mode, draws + 1  # the greatest accepted count lies in [greatest, refused)
    while refused - greatest > 1:
        middle = (greatest + refused) // 2
        if accepted(middle):
            greatest = middle
        else:
            refused = middle
    return least, greatest


def split_refusal_bound(draws: int, probability_ct: float) -> float:
    """An upper bound on the chance that the split rule refuses an honest schedule (§10.4)."""
    least, greatest = accepted_counts(draws, probability_ct)
    bound = Fraction(0)
    if least > 0:
        bound += _tail_bound(draws, least - 1, probability_ct)
    if greatest < draws:
        bound += _tail_bound(draws, greatest + 1, probability_ct)
    return up(min(Fraction(1), bound))


def envelope_level(alpha: float, draws: int, probability_ct: float) -> tuple[float, float]:
    """The level left to a variance envelope, and the split rule's refusal bound it gives up (§4.6).

    The level is 0.0 when the bound uses up alpha: such an analysis is refused at admission.
    """
    refusal = split_refusal_bound(draws, probability_ct)
    return down(max(Fraction(0), Fraction(alpha) - Fraction(refusal))), refusal


def _tail_bound(n: int, k: int, p: float) -> Fraction:
    """A rational not below exp(-n KL(k/n, p)), the Chernoff bound of a binomial tail (§10.4).

    The exponent is n ln n + k ln p + (n-k) ln(1-p) - k ln k - (n-k) ln(n-k), every step
    rounded so that the sum cannot fall below its true value.
    """
    chance = Decimal.from_float(p)  # exact
    # Digits: enough to hold 1 - p exactly, and 32 beyond the digits of n in each product.
    digits = max(DIGITS, len(str(n)) + 32, 4 - chance.as_tuple().exponent)
    upward = Context(prec=digits, rounding=ROUND_CEILING, Emin=-999999, Emax=999999)
    with localcontext(upward):
        exponent = Decimal(0)
        for weight, argument in (
            (n, Decimal(n)),
            (k, chance),
            (n - k, 1 - chance),
            (-k, Decimal(k)),
            (k - n, Decimal(n - k)),
        ):
            if weight:  # a correctly rounded ln lies strictly between its two neighbours
                log = argument.ln()
                exponent += weight * (log.next_plus() if weight > 0 else log.next_minus())
        if exponent >= 0:
            return Fraction(1)
        if exponent < -800:  # exp(-745) is already below the smallest positive float
            return Fraction(math.ulp(0.0))
        return min(Fraction(1), Fraction(exponent.exp().next_plus()))


def quadratic_interval(a: Fraction, b: Fraction, c: Fraction) -> tuple[float, float] | None:
    """Floats enclosing the set a x^2 + b x + c <= 0 when it is bounded, else None (§10.5).

    The lower float is the largest not above the smaller root, the upper the smallest not below
    the larger root; ArithmeticError when a root is beyond the floats.
    """
    discriminant = b * b - 4 * a * c
    if a <= 0 or discriminant < 0:
        return None
    middle = -b / (2 * a)
    if discriminant == 0:
        return down(middle), up(middle)

    def beyond(x: float, sign: int) -> bool:
        """Whether x is at or past the root on that side of the middle (exact)."""
        if not math.isfinite(x):
            raise ArithmeticError("a root is beyond the floats")
        exact_x = Fraction(x)
        return sign * (exact_x - middle) >= 0 and a * exact_x**2 + b * exact_x + c >= 0

    with localcontext(Context(prec=DIGITS)):
        spread = _decimal(discriminant).sqrt()
        # The root on b's side has no cancellation; the other follows from the product c / a.
        stable = -(_decimal(b) + spread.copy_sign(_decimal(b))) / 2
        guesses = sorted((float(stable / _decimal(a)), float(_decimal(c) / stable)))
    bounds = []
    for guess, sign in zip(guesses, (-1, 1), strict=True):
        outward = sign * math.inf
        while not beyond(guess, sign):
            guess = math.nextafter(guess, outward)
        while beyond(inward := math.nextafter(guess, -outward), sign):
            guess = inward
        bounds.append(guess)
    return bounds[0], bounds[1]


def _decimal(value: Fraction) -> Decimal:
    return Decimal(value.numerator) / Decimal(value.denominator)
