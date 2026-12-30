"""The finite-sample comparison of two conversion rates, valid however small the counts are.

Words used here, and what the literature calls them:

    counts      the two binomial counts and their sizes, a table; `turned`: with the arms exchanged
    effect      treatment's rate over control's less 1 ("lift"), or the difference ("diff")
    far         the test statistic at a null: the score, with its skewness taken out, a Normal score
    order       the null at which tables are ranked by `far`; one may be ranked at the null of
                another, and that is what makes an end the tightest its ranking allows
    allowed     a confidence interval of each arm's own rate, far stricter than any level
    most        the largest chance of a table ranked as high, over the allowed rates (the nuisance)

Why it holds. Take any ranking of the tables, a true effect and true rates, and of the tables that
allow those rates the ones whose own largest chance is at most `tail`. The lowest ranked of them has
all of them ranked as high as itself, and the true rates are among those tried for it, so together
they have a chance of at most `tail`. A table that does not allow the true rates comes with a chance
of at most UNSEEN, so that is added (Berger and Boos 1994). A poor ranking costs power, not validity.

- The p-value ranks by `far` at the null (Chan and Zhang 1999). It does not depend on the level.
- An end of the interval ranks by approximate ends: the effect at which a table is `far` by just the
  critical value (Miettinen and Nurminen 1985; Gart and Nam 1990). The end is the effect at which
  `most` is `tail`, and `most` only rises with the effect (Buehler 1957; Kabaila and Lloyd 1997).
- The two rank a little differently, so an effect is found only where both leave out the null.

Three steps are numerical, and checked by summing over all tables, not proved: `far` falls as the
null rises, so that a table has one approximate end; the rates tried lie a STEP apart, with a
parabola between them and ROOM for what it misses; an end is searched to NARROW and reported that
much outside.
"""

import math
from collections.abc import Callable
from functools import lru_cache
from typing import NamedTuple

import numpy as np
from scipy import special
from scipy.optimize import brentq

from increment.cells import EXACT_FLOOR

MOST_UNITS = 10**9  # per arm: up to where the sums were checked
UNSEEN = EXACT_FLOOR  # the chance, part of every p-value, that the true rates are not among those allowed
STEP = 0.3  # between two rates tried, in standard errors
ROOM = 1.004  # what the largest chance found is raised by, for what lies between two rates
NARROW = 0.002  # how near an end is found, in standard errors; it is reported that much outside
SKEWED = 3.0  # skewness beyond which no more is taken out: a ninth of one event expected
SAME = 1e-9  # two tables are equally far when they differ by less, relative to 1 plus the distance
LAST = 1e-13  # how near an approximate end is found, in standard errors: to the last digits
REACH = 7.5, 25.0  # likely counts lie within so many standard deviations plus so many counts
AT_ONCE = 4_000_000  # chances held in memory together
KNOTS = 400  # places at which the length of the line of rates is measured
NOTHING = 1e-60  # the least variance of a difference, below that of any rate told from 0
WHOLE = 8192  # tables up to which every one is ranked, and not only those that a halving meets
LOWEST = -36.0  # the logarithm of the lowest ratio of the rates told from 0


class Counts(NamedTuple):
    """The conversions and the units of control, then of treatment."""

    x_c: int
    n_c: int
    x_t: int
    n_t: int

    @property
    def turned(self) -> "Counts":
        """The same with the arms exchanged."""
        return Counts(self.x_t, self.n_t, self.x_c, self.n_c)


class Tested(NamedTuple):
    """The test of one null and the interval on its scale."""

    p_value: float
    direction: str | None  # side of the null, "higher" or "lower"; None: the null is not rejected
    lower: float | None  # None: not asked for
    upper: float | None  # None: not asked for, or no lift is too high: control has no conversion


def resolves(counts: Counts, tail: float) -> bool:
    """Whether so small a chance beyond one end can be told."""
    return tail > 2.0 * UNSEEN and max(counts.n_c, counts.n_t) <= MOST_UNITS


def p_value(counts: Counts, scale: str, side: str, null: float) -> float:
    """The p-value against an effect of `null`."""
    if side == "two-sided":  # twice that of the side the data lie on, so each keeps half the level
        return min(1.0, 2.0 * p_value(counts, scale, _nearer(counts, scale, null), null))
    if side == "less":
        counts, null = counts.turned, turned(null, scale)
    seen = float(far(np.float64(counts.x_c), np.float64(counts.x_t), counts, scale, null))
    return most(counts, scale, null, seen, null)


def compare(
    counts: Counts, scale: str, side: str, null: float, tails: tuple[float | None, float | None]
) -> Tested:
    """The interval with these chances beyond its two ends, and the test of `null`.

    The null is rejected where the p-value is below the level and the interval leaves it out. Where
    only one of the two says so the other gives way to the safe side: the interval is widened to
    the null, or the p-value raised to just above the level. On a one-sided test only the tested
    end is widened: the far end is a bound of its own, and gives way only where its own test does
    not find.
    """
    lower, upper = interval(counts, scale, tails, null)
    way = _nearer(counts, scale, null) if side == "two-sided" else side
    p, tail = p_value(counts, scale, side, null), tails[way == "less"]
    level = 2.0 * tail if side == "two-sided" else tail
    beyond = lower > null if way == "greater" else upper is not None and upper < null
    if p < level and beyond:
        return Tested(p, "higher" if way == "greater" else "lower", lower, upper)
    held = widened(counts, scale, side, null, tails, lower, upper)
    return Tested(max(p, math.nextafter(level, 1.0)), None, *held)


def holding(
    null: float, lower: float | None, upper: float | None
) -> tuple[float | None, float | None]:
    """The interval, widened to hold the null."""
    lower = None if lower is None else min(lower, null)
    return lower, None if upper is None else max(upper, null)


def widened(
    counts: Counts,
    scale: str,
    side: str,
    null: float,
    tails: tuple[float | None, float | None],
    lower: float | None,
    upper: float | None,
) -> tuple[float | None, float | None]:
    """The interval widened to hold the null; a one-sided far end stays where its test finds."""
    held = holding(null, lower, upper)
    far = tails[side == "greater"]
    if side == "two-sided" or far is None:
        return held
    other = "less" if side == "greater" else "greater"
    if p_value(counts, scale, other, null) < far:  # the far end is a bound of its own
        return (held[0], upper) if side == "greater" else (lower, held[1])
    return held


def interval(
    counts: Counts, scale: str, tails: tuple[float | None, float | None], null: float = 0.0
) -> tuple[float | None, float | None]:
    """The effects not rejected, with these chances of missing the true one below and above.

    An end right beside the null is put on its true side.
    """
    below, above = tails
    lower = None if below is None else _lower_end(counts, scale, below, null)
    upper = None
    if above is not None:
        upper = _lower_end(counts.turned, scale, above, turned(null, scale))
    if upper is not None:
        upper = None if scale == "lift" and upper == -1.0 else turned(upper, scale)
    return lower, upper


def _nearer(counts: Counts, scale: str, null: float) -> str:
    """The side of the null that the data lie on."""
    x_c, n_c, x_t, n_t = counts
    at_null = x_c / n_c * (1.0 + null) if scale == "lift" else x_c / n_c + null
    return "greater" if x_t / n_t >= at_null else "less"


def turned(effect: float, scale: str) -> float:
    """The effect of control over treatment."""
    return -effect / (1.0 + effect) if scale == "lift" else -effect


# How far a table lies above an effect


def far(i: np.ndarray, j: np.ndarray, arms: Counts, scale: str, null: float) -> np.ndarray:
    """The Normal score of i conversions in control and j in treatment, under an effect of `null`.

    The score z of the difference has mean 0, spread 1 and a skewness g. By Cornish and Fisher
    z = y + g(y² - 1)/6 for a Normal y, and this is solved for y.
    """
    _, n, _, m = arms
    times = 1.0 + null if scale == "lift" else 1.0
    q = _likeliest(i, n, j, m, scale, null)
    p = treated(q, scale, null)
    gap = j / m - (times * i / n if scale == "lift" else i / n + null)
    first, second = times**2 * q * (1.0 - q) / n, p * (1.0 - p) / m
    variance = np.maximum(first + second, NOTHING)  # none is left where both rates are 0 or 1
    error = np.sqrt(variance)
    z = gap / error * math.sqrt((n + m - 1.0) / (n + m))
    third = second * (1.0 - 2.0 * p) / m - times * first * (1.0 - 2.0 * q) / n
    sixth = np.clip(third / variance / error, -SKEWED, SKEWED) / 6.0
    return 2.0 * (z + sixth) / (1.0 + np.sqrt(np.maximum(1.0 + 4.0 * sixth * (z + sixth), 0.0)))


def treated(q: np.ndarray, scale: str, effect: np.ndarray | float) -> np.ndarray:
    """Treatment's rate where control's is q, as near to the effect as a rate can be."""
    return np.clip(q * (1.0 + effect) if scale == "lift" else q + effect, 0.0, 1.0)


def _likeliest(i: np.ndarray, n: int, j: np.ndarray, m: int, scale: str, null: float) -> np.ndarray:
    """Control's likeliest rate under the null: a root of Miettinen and Nurminen's polynomials."""
    if np.ndim(null) == 0 and null == 0.0:
        return (i + j) / (n + m)
    if scale == "lift":
        a, b = (n + m) * (1.0 + null), (1.0 + null) * (m + i) + n + j
        return 2.0 * (i + j) / (b + np.sqrt(np.maximum(b * b - 4.0 * a * (i + j), 0.0)))
    # Treatment's rate solves x³ + 3b x² + 3c x + 2d = 0, by the cosine of a third of an angle.
    share, q, p = n / m, i / n, j / m
    a = 3.0 * (1.0 + share)
    b = -(1.0 + share + p + share * q + null * (share + 2.0)) / a
    c = (null * (null + 2.0 * p + share + 1.0) + p + share * q) / a
    d = -1.5 * p * null * (1.0 + null) / a
    v = b**3 - 1.5 * b * c + d
    u = np.copysign(np.sqrt(np.maximum(b * b - c, 0.0)), v)
    cosine = np.divide(v, u**3, out=np.zeros(np.shape(v)), where=u != 0.0)
    third = (math.pi + np.arccos(np.clip(cosine, -1.0, 1.0))) / 3.0
    return np.clip(2.0 * u * np.cos(third) - b - null, max(0.0, -null), min(1.0, 1.0 - null))


# The largest chance of a table at least so far


def most(counts: Counts, scale: str, order: float, least: float, effect: float) -> float:
    """The largest chance, under an effect, of tables that lie at least `least` above `order`.

    It only rises with the effect: from allowed rates one arm's can be moved toward the tables
    summed until the effect is the higher one, or none allowed is as high; then the answer is 1.
    """
    rates = _tried(counts, scale, effect)
    if isinstance(rates, float):
        return rates
    least -= SAME * (1.0 + abs(least))

    def chance(q: np.ndarray) -> np.ndarray:
        """That of the tables, for each of these rates of control."""
        p = treated(q, scale, effect)
        i, j = likely(counts.n_c, q), likely(counts.n_t, p)
        if q.size > 1 and q.size * (i.size + j.size) > AT_ONCE:  # each half has fewer counts too
            return np.concatenate([chance(half) for half in np.array_split(q, 2)])
        first = first_where(i, j, lambda i, j: far(i, j, counts, scale, order) >= least)
        beyond = np.cumsum(chances(j, counts.n_t, p)[:, ::-1], axis=1)[:, ::-1]
        beyond = np.pad(beyond, ((0, 0), (0, 1)))  # none lies beyond the last count
        return np.einsum("ij,ij->i", chances(i, counts.n_c, q), beyond[:, first])

    return min(1.0, UNSEEN + ROOM * _peak(chance(rates)))


def _peak(values: np.ndarray) -> float:
    """The largest value, by the parabola through each three in a row.

    Through all of them, as the highest top need not lie beside the largest value tried. Through the
    values and not their logarithms, a top is never far above them where the chance falls to nothing.
    """
    left, middle, right = values[:-2], values[1:-1], values[2:]
    slope, bend = (right - left) / 2.0, 2.0 * middle - left - right
    inside = abs(slope) < bend  # its top lies between the outer two
    tops = middle[inside] + slope[inside] ** 2 / (2.0 * bend[inside])
    return max(float(values.max()), float(tops.max(initial=0.0)))


def _tried(counts: Counts, scale: str, effect: float) -> np.ndarray | float:
    """Control's rates to try: the allowed ones that the effect takes to an allowed one.

    They lie a STEP apart by the errors of both arms, and the two ends are among them. Where the
    effect takes a rate past 0 or 1 it is that very end. Without any such rate it is the largest
    chance itself: 1 if no allowed effect is as high, UNSEEN if none is as low.
    """
    (a, b), (c, d) = _allowed(*counts[:2]), _allowed(*counts[2:])
    times = 1.0 + effect
    low, high = (c / times, d / times) if scale == "lift" else (c - effect, d - effect)
    if a > high:
        return 1.0
    if b < low:
        return UNSEEN
    return line(counts, scale, effect, max(a, low), min(b, high))


def line(
    arms: Counts, scale: str, effect: float, low: float, high: float, step: float = STEP
) -> np.ndarray:
    """Control's rates from low to high, a step apart by the errors of both arms."""
    ends = [math.asin(math.sqrt(min(rate, 1.0))) for rate in (low, high)]
    rates = np.sin(np.linspace(*ends, KNOTS)) ** 2
    # In the arcsine of its root a rate has an error of half over the root of the units.
    pairs = (arms.n_c, rates), (arms.n_t, treated(rates, scale, effect))
    moves = sum(units * np.diff(np.arcsin(np.sqrt(at))) ** 2 for units, at in pairs)
    along = np.append(0.0, np.cumsum(2.0 * np.sqrt(moves)))
    return np.interp(np.linspace(0.0, along[-1], 3 + math.ceil(along[-1] / step)), along, rates)


def allowed(x: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """The rates an arm's count allows, by Clopper and Pearson; for both arms UNSEEN is missed."""
    each = UNSEEN / 4.0
    low = special.betaincinv(np.maximum(x, 1), n - x + 1, each)
    high = special.betainccinv(x + 1, np.maximum(n - x, 1), each)
    return np.where(x > 0, low, 0.0), np.where(x < n, high, 1.0)


@lru_cache(maxsize=16)
def _allowed(x: int, n: int) -> tuple[float, float]:
    """The same for one count, asked again and again."""
    return tuple(float(end) for end in allowed(x, n))


def likely(n: int, rates: np.ndarray) -> np.ndarray:
    """The counts of n that these rates can give, but for a chance of about 1e-13."""

    def reach(q: float) -> float:
        return REACH[0] * math.sqrt(n * q * (1.0 - q)) + REACH[1]

    first, last = float(rates.min()), float(rates.max())
    low, high = math.floor(n * first - reach(first)), math.ceil(n * last + reach(last))
    return np.arange(max(0, low), min(n, high) + 1, dtype=float)


def chances(counts: np.ndarray, n: int, rates: np.ndarray) -> np.ndarray:
    """The binomial chance of each count, a row for each rate; all likely counts must be there."""
    rates = np.clip(rates, 1e-300, 1.0 - 2.0**-53)[:, None]
    ways = np.append(0.0, np.cumsum(np.log((n - counts[:-1]) / (counts[:-1] + 1.0))))
    logs = ways + (counts - counts[0]) * (np.log(rates) - np.log1p(-rates))
    found = np.exp(logs - logs.max(axis=1, keepdims=True))
    return found / found.sum(axis=1, keepdims=True)


def first_where(
    i: np.ndarray, j: np.ndarray, holds: Callable[[np.ndarray, np.ndarray], np.ndarray]
) -> np.ndarray:
    """For each count of control, the place in j of the first count of treatment where it holds.

    What holds for some counts holds for more in treatment and for fewer in control. Where an
    order turns round, at an arm almost without conversions or almost without others, those are
    taken in all the same: a larger set of tables is on the safe side.
    """
    if i.size * j.size <= WHOLE:
        held = holds(i[:, None], j[None, :])
        high = np.where(held.any(axis=1), held.argmax(axis=1), j.size)
    else:
        low, high = np.full(i.size, -1), np.full(i.size, j.size)
        middle = np.zeros(i.size, dtype=int)  # the first by itself
        for _ in range(j.size.bit_length() + 1):
            inside = middle > low
            reached = inside & holds(i, j[np.maximum(middle, 0)])
            low, high = np.where(inside & ~reached, middle, low), np.where(reached, middle, high)
            middle = (low + high) // 2
    return np.minimum.accumulate(high[::-1])[::-1]


# The end of an interval


def _lower_end(counts: Counts, scale: str, tail: float, null: float) -> float:
    """The effect up to which every one is rejected as too low: -1.0 when none is."""
    x, n, y, m = counts
    q, p = (x + 0.5) / (n + 1.0), (y + 0.5) / (m + 1.0)
    if scale == "lift":
        point, into, back, limits = math.log(p / q), math.log1p, math.expm1, (LOWEST, -LOWEST)
        error = math.sqrt((1.0 - q) / (n * q) + (1.0 - p) / (m * p))
    else:
        point, into, back, limits = p - q, float, float, (-1.0, 1.0)
        error = math.sqrt(q * (1.0 - q) / n + p * (1.0 - p) / m)
    critical = score(tail)
    pair = np.float64(x), np.float64(y)

    def approximate(at: float) -> float:
        return critical - float(far(*pair, counts, scale, back(at)))

    # To the last digits: two tables must never each be ranked before the other.
    order = crossing(approximate, point - critical * error, error, limits, LAST)
    if order <= limits[0]:
        return -1.0

    # The table itself is always summed, also where `far` is good to fewer digits than SAME.
    own = min(critical, float(far(*pair, counts, scale, back(order))))

    def exact(at: float) -> float:
        return critical - score(most(counts, scale, back(order), own, back(at)))

    end = crossing(exact, order, error, limits, NARROW) - NARROW * error
    if abs(end - into(null)) <= 2.0 * NARROW * error:
        if most(counts, scale, back(order), own, null) < tail:
            return max(back(end), math.nextafter(null, math.inf))
        return min(back(end), null)
    return back(end) if end > limits[0] else -1.0


def crossing(
    rising: Callable[[float], float],
    at: float,
    error: float,
    limits: tuple[float, float],
    near: float,
) -> float:
    """Where a function that rises by about one in an `error` crosses zero; a limit if beyond it.

    It is sought from `at` in steps that double, and half the way to a limit that a step would pass.
    """
    span = limits[1] - limits[0]
    at = min(max(at, limits[0] + span / 64.0), limits[1] - span / 64.0)
    ends = {rising(at) > 0.0: at}
    stride = 0.1 * error
    while len(ends) < 2:
        limit = limits[0] if True in ends else limits[1]
        if abs(at - limit) < 1e-12 * span:
            return limit
        way = -1.0 if True in ends else 1.0
        at += way * min(stride, abs(at - limit) / 2.0)
        ends[rising(at) > 0.0] = at
        stride *= 2.0
    return brentq(rising, ends[False], ends[True], xtol=near * error, rtol=1e-15)


def score(p: float) -> float:
    """The Normal score of a chance, within what a float tells from 0 and 1."""
    return -float(special.ndtri(min(max(p, 1e-300), 1.0 - 2.0**-53)))
