"""The finite-sample comparison of two conversion rates, valid however small the counts are.

The lift is tested by Berger and Boos (1994): the p-value is the largest any control rate gives,
over an interval that all but surely holds the true one, and the lifts not rejected are the
confidence set. The difference is tested by the score test of Miettinen and Nurminen (1985).
Section numbers are those of pilot/features/conversion_exact/method.md. The searches stop early,
so their order and their stopping rules are part of the result: another search, other digits.
"""

import heapq
import math
import sys
from bisect import bisect_left
from collections.abc import Callable
from functools import lru_cache, partial
from typing import NamedTuple, NoReturn

import numpy as np
from scipy import special
from scipy.optimize import brentq

from incr.cells import Test
from incr.errors import refuse
from incr.numerics import critical

EPS = 2.0**-52
MOST_UNITS = 10**9  # per arm: the count thresholds must fit 64-bit whole numbers
ALL_COUNTS = 256  # units up to which every control count is summed
OMITTED = 5e-13  # the most probability a cut end of the control counts leaves out
KEPT_BYTES = 24 * 2**20  # of each kind of vector, while one cut runs
GAP, MOST_SPLITS = 2.0**-14, 2048  # when a search over the control rate stops
FINEST, COARSEST = 2.0**-40, 2.0**-11  # log width at which the search for an end stops


class Counts(NamedTuple):
    """The conversions and the units of control, then of treatment."""

    x_c: int
    n_c: int
    x_t: int
    n_t: int


class Lift(NamedTuple):
    """What the exact test says of the lift."""

    point: float | None  # None when control has no conversion
    lower: float  # -1.0 when nothing rules out a treatment rate of 0
    upper: float | None  # None: no upper end
    p_value: float
    direction: str | None  # side of the null, "higher" or "lower"; None: the null is not rejected
    excess: float  # how much too large a p-value can be where a search ran out of steps, else 0.0


class Conversions:
    """Two arms' counts under the exact test, at any level, side and null.

    Keep one for as long as its counts are cut again: it goes on where an earlier search stopped.
    """

    def __init__(self, counts: Counts) -> None:
        self.counts = counts
        self._searches: dict[tuple[str, float, float, float], Search] = {}
        # Two, because the test of a large lift cuts the interval of the control rate short.
        self._window = lru_cache(maxsize=2)(partial(Window, counts))

    def cut(self, level: float, side: str = "two-sided", null: float = 0.0) -> Lift:
        """The lifts not rejected at a level, spent on `side`, and the test of `null`.

        OutOfRange when no float can tell so small a level with so many units.
        """
        x_c, n_c, x_t, n_t = self.counts
        test = _Test(self, level, side)
        ratio = 1.0 + null
        test.check(ratio)
        start = (n_c * x_t) / (n_t * x_c) if x_c and x_t else 1.0
        scale = math.sqrt(
            (n_c - x_c + 0.5) / ((n_c + 1.0) * (x_c + 0.5))
            + (n_t - x_t + 0.5) / ((n_t + 1.0) * (x_t + 0.5))
        )
        width = min(max(scale * 2.0**-7, FINEST), COARSEST)
        lower, upper = -1.0, None
        greater = partial(test.p_value, "greater", settle=True)
        if side != "less" and greater(0.0) < test.tail:
            bracket = _Bracket(greater, test.tail, rising=True)
            bracket.close(start, 1e12, width, ratio)
            if bracket.low:
                lower = math.nextafter(bracket.low - 1.0, -math.inf)
        if side != "greater" and x_c:
            # Past 1 / a the test rejects by the control rate alone, so there is an end below.
            farthest = min(2.0 / test.rates[0], sys.float_info.max)
            less = partial(test.p_value, "less", settle=True)
            bracket = _Bracket(less, test.tail, rising=False)
            bracket.close(start, farthest, width, ratio)
            upper = math.nextafter(bracket.high - 1.0, math.inf)
        p, found = test.at_null(ratio)
        self._window.cache_clear()
        point = (n_c * x_t) / (n_t * x_c) - 1.0 if x_c else None
        direction = None if p >= level else "higher" if found == "greater" else "lower"
        return Lift(point, lower, upper, p, direction, test.excess)

    def p_value(self, level: float, side: str = "two-sided", null: float = 0.0) -> float:
        """The p-value of `cut`, read against `level`; OutOfRange as there."""
        test = _Test(self, level, side)
        test.check(1.0 + null)
        p, _ = test.at_null(1.0 + null)
        self._window.cache_clear()
        return p


# One level of the test (§2.1, §2.2, §2.5)


class _Test:
    """The one-sided p-values of any ratio of the rates, read against one level."""

    def __init__(self, pair: Conversions, level: float, side: str) -> None:
        self.pair, self.level, self.side = pair, level, side
        self.tail = Test(level, side).tail
        self.beta = min(1e-6, level / 32.0)  # the chance the control rate is not in `rates`
        self.excess = 0.0

    def check(self, ratio: float) -> None:
        """Refuse counts and levels the test cannot serve; set the interval of the control rate."""
        x_c, n_c, _, n_t = self.pair.counts
        if max(n_c, n_t) > MOST_UNITS:
            _refuse("units", max(n_c, n_t), "metrics=[incr.mean(...)]")
        if self.beta < 1e-9 and n_c > 1:  # past what the beta quantile is accurate to
            self._refuse_level()
        self.rates = control_rates(x_c, n_c, self.beta)
        # A sum is known to its margin: where that fills the level only a ratio that the control
        # rate alone rules out can be rejected.
        by_control = self.side != "greater" and self._highest(ratio) < self.rates[0]
        if self.tail - self.beta <= rounding_margin(1, n_c, n_t) and not by_control:
            self._refuse_level()

    def _refuse_level(self) -> None:
        _refuse("alpha", self.level, "alpha=<a larger level>")

    def _highest(self, ratio: float) -> float:
        """The largest control rate for which the treatment rate, ratio times it, is a rate."""
        return min(self.rates[1], 1.0 / ratio) if ratio > 0.0 else self.rates[1]

    def p_value(
        self, side: str, ratio: float, *, settle: bool = False, ceiling: float = math.inf
    ) -> float:
        """The p-value against treatment's true rate being `ratio` times control's.

        `side` is where the true ratio must lie to be found, "greater" or "less". `settle` asks only
        which side of the level the p-value is on, and `ceiling` only whether it is below that.
        """
        a, b = self.rates
        if side == "less":
            b = self._highest(ratio)
            if b < a:
                return self.beta
        window = self.pair._window(a, b)
        key = side, ratio, a, b
        search = self.pair._searches.get(key)
        if search is None:
            search = self.pair._searches[key] = Search(window, side, ratio, a, b)
        upper, gap = search.run(window, self.beta, self.tail, settle=settle, ceiling=ceiling)
        self.excess = max(self.excess, 2.0 * gap if self.side == "two-sided" else gap)
        return min(1.0, self.beta + upper)

    def at_null(self, ratio: float) -> tuple[float, str]:
        """The p-value at the null, and the side that has the smaller one."""
        x_c, n_c, x_t, n_t = self.pair.counts
        if self.side != "two-sided":
            return self.p_value(self.side, ratio), self.side
        sides = ["greater", "less"] if x_t * n_c >= ratio * x_c * n_t else ["less", "greater"]
        first = self.p_value(sides[0], ratio)
        second = self.p_value(sides[1], ratio, ceiling=first)  # only the smaller is reported
        return min(1.0, 2.0 * min(first, second)), sides[second < first]


def _refuse(field: str, value: float, route: str) -> NoReturn:
    reason = "the finite-sample test cannot resolve a level this strict with this many units"
    refuse("out_of_range", field=field, value=value, route=route, reason=reason)


def control_rates(x: int, n: int, beta: float) -> tuple[float, float]:
    """Clopper and Pearson's interval, a millionth wider for the error of the beta quantiles."""

    def widened(rate: float, way: float) -> float:
        slack = way * 1e-6
        wide = rate * (1.0 + slack) if rate < 0.5 else 1.0 - (1.0 - rate) * (1.0 - slack)
        return min(max(math.nextafter(wide, way * math.inf), 0.0), 1.0)

    half = beta / 2.0
    if n == 1:  # closed forms
        return (half, 1.0) if x else (0.0, min(math.nextafter(1.0 - half, math.inf), 1.0))
    low = widened(float(special.betaincinv(x, n - x + 1, half)), -1.0) if x else 0.0
    high = widened(float(special.betainccinv(x + 1, n - x, half)), 1.0) if x < n else 1.0
    return low, high


# The tail of K = n_c X_t - n_t X_c, the difference of the two rates in whole numbers (§2.3)


def rounding_margin(terms: int, n_c: int, n_t: int) -> float:
    """The rounding error allowed for in a sum of this many products of binomial numbers."""
    return (max(2048, n_c) + max(2048, n_t) + terms) * EPS


class Window:
    """P(K >= k) and P(K <= k) for control rates in [a, b], at the observed k.

    They are summed over the control counts such rates can give, and rounded up.
    """

    def __init__(self, counts: Counts, a: float, b: float) -> None:
        self.counts = counts
        _, n_c, _, n_t = counts
        first, last = 0, n_c
        if n_c > ALL_COUNTS:
            first, last = _likely_counts(n_c, a, b)
        self.controls = np.arange(first, last + 1, dtype=np.int64)
        self.omitted = OMITTED * ((first > 0) + (last < n_c))
        self.margin = rounding_margin(self.controls.size, n_c, n_t)
        self.noise = self.omitted + 2.0 * self.margin  # the most a tail lies above the true one
        # No cache holds the window itself, so its vectors are freed the moment it is dropped.
        kept = KEPT_BYTES // self.controls.nbytes + 1
        thresholds = lru_cache(maxsize=2)(partial(_thresholds, counts, self.controls))
        self._weights = lru_cache(maxsize=kept)(partial(binomial_chances, self.controls, n_c))
        self._tails = lru_cache(maxsize=kept)(partial(_tails, thresholds, self.controls.size))

    def tail(self, side: str, q: float, p: float) -> float:
        """The tail at a control rate q and a treatment rate p."""
        total = float(np.dot(self._weights(q), self._tails(side, p)))
        return min(1.0, (total + self.omitted) + self.margin)


def binomial_chances(controls: np.ndarray, n: int, q: float) -> np.ndarray:
    """The probability of each control count."""
    try:
        return special._ufuncs._binom_pmf(controls, n, q)  # not public, and `stats` is slow to load
    except OverflowError:
        reason = "a margin this large asks for control rates too small to compute with"
        route = "margin_lift=<a smaller margin>"
        refuse("not_representable", field="margin_lift", value=None, route=route, reason=reason)


class _Thresholds(NamedTuple):
    """The treatment counts beyond which K is in the tail, one per control count.

    Only those from `start` to `stop` can go either way. Each distinct one is computed once, from
    the arguments `over` and `under` of its beta integral, and `places` repeats it.
    """

    start: int
    stop: int
    over: np.ndarray
    under: np.ndarray
    places: np.ndarray


def _thresholds(counts: Counts, controls: np.ndarray, side: str) -> _Thresholds:
    x_c, n_c, x_t, n_t = counts
    reached = (n_c * x_t - n_t * x_c) + n_t * controls
    c = -(-reached // n_c) - 1 if side == "greater" else reached // n_c
    start, stop = map(int, np.searchsorted(c, (0, n_t)))
    distinct, places = np.unique(c[start:stop], return_inverse=True)
    return _Thresholds(start, stop, distinct + 1.0, (n_t - distinct).astype(float), places)


def _tails(thresholds: Callable[[str], _Thresholds], size: int, side: str, p: float) -> np.ndarray:
    """For each control count, the probability that treatment's puts K in the tail."""
    start, stop, over, under, places = thresholds(side)
    found = np.empty(size)
    found[:start], found[stop:] = (1.0, 0.0) if side == "greater" else (0.0, 1.0)
    # The binomial tails as beta integrals: P(X > c) and P(X <= c).
    integral = special.betainc if side == "greater" else special.betaincc
    found[start:stop] = integral(over, under, p)[places]
    return found


def _likely_counts(n: int, a: float, b: float) -> tuple[int, int]:
    """The first and last count that a rate in [a, b] gives with more than a negligible chance.

    Chernoff's bound: P(X <= m) and P(X >= m) are at most exp(-n D(m/n || q)) on their sides of q.
    """

    def dropped(m: int, q: float) -> bool:
        x = m / n
        entropy = special.rel_entr(x, q) + special.rel_entr(1.0 - x, 1.0 - q)
        return bool(n * entropy >= -math.log(OMITTED))

    first = bisect_left(range(int(n * a) + 1), True, key=lambda m: not dropped(m, a))
    beyond = range(int(n * b) + 1, n + 1)
    last = int(n * b) + bisect_left(beyond, True, key=lambda m: dropped(m, b))
    return first, last


# The largest tail over the control rate (§2.4)


class Search:
    """Bounds on the largest tail for control rates in [a, b] at one ratio, split by split.

    Each piece of [a, b] has an upper bound and the piece with the largest is halved. The order of
    the splits does not depend on the question asked, only the split at which it is answered, so
    the bounds after each split are kept and another question reads them again.
    """

    def __init__(self, window: Window, side: str, ratio: float, a: float, b: float) -> None:
        self.side, self.ratio = side, ratio
        at_a, at_b = self._tail(window, a, a), self._tail(window, b, b)
        self.best = max(at_a, at_b)
        # Pieces as (-bound, start, end, tail at start, tail at end), the largest bound on top.
        self.pieces = [(-self._bound(window, a, b, at_a, at_b), a, b, at_a, at_b)]
        self.steps = [self._bounds(window)]

    def run(
        self, window: Window, beta: float, level: float, *, settle: bool, ceiling: float
    ) -> tuple[float, float]:
        """An upper bound on the largest tail, tight enough to compare beta plus it with `level`.

        The second number is the gap left when the splits ran out before that, else 0.0.
        """
        for step in range(MOST_SPLITS + 1):
            if step == len(self.steps) and not self._split(window):
                break
            upper, lower = self.steps[step]
            if (
                upper - lower <= GAP * max(beta + lower, level) + window.noise
                or beta + lower >= ceiling
                or (settle and (beta + upper < level or beta + lower >= level))
            ):
                return upper, 0.0
        return upper, max(0.0, upper - lower)

    def _tail(self, window: Window, q: float, at: float) -> float:
        """The tail at the control rate q and the treatment rate that goes with the rate `at`."""
        return window.tail(self.side, q, min(self.ratio * at, 1.0))

    def _bound(self, window: Window, s: float, e: float, at_s: float, at_e: float) -> float:
        """An upper bound on the tail between s and e."""
        # The tail is monotone in each rate, so its value at the worst corner bounds it.
        worst = (s, e) if self.side == "greater" else (e, s)
        corner = self._tail(window, *worst)
        # Its second derivative is at most twice the information, which is largest at an end.
        information = max(self._information(window.counts, s), self._information(window.counts, e))
        if information == math.inf:
            return corner
        return min(1.0, corner, max(at_s, at_e) + information * (e - s) ** 2 / 4.0)

    def _information(self, counts: Counts, q: float) -> float:
        p = self.ratio * q
        if not 0.0 < q < 1.0 or p >= 1.0:
            return math.inf
        room = q * (1.0 - p)
        treatment = (counts.n_t * self.ratio) / room if room else math.inf
        return counts.n_c / (q * (1.0 - q)) + treatment

    def _bounds(self, window: Window) -> tuple[float, float]:
        upper = min(1.0, max(-self.pieces[0][0], self.best))
        return upper, max(0.0, self.best - window.noise)

    def _split(self, window: Window) -> bool:
        """Halve the piece with the largest bound; False when no float lies inside it."""
        _, s, e, at_s, at_e = self.pieces[0]
        middle = (s + e) / 2.0
        if not s < middle < e:
            return False
        at_middle = self._tail(window, middle, middle)
        self.best = max(self.best, at_middle)
        left = self._bound(window, s, middle, at_s, at_middle)
        right = self._bound(window, middle, e, at_middle, at_e)
        heapq.heapreplace(self.pieces, (-left, s, middle, at_s, at_middle))
        heapq.heappush(self.pieces, (-right, middle, e, at_middle, at_e))
        self.steps.append(self._bounds(window))
        return True


# The end of the confidence set (§2.6)


class _Bracket:
    """Two ratios with the end of the set between them; the outer one is reported.

    The p-value rises with the ratio up to a lower end and falls with it from an upper end.
    """

    def __init__(self, p_value: Callable[[float], float], level: float, *, rising: bool) -> None:
        self.p_value, self.level, self.rising = p_value, level, rising
        self.low = self.high = 0.0
        self.scores: dict[float, float] = {}

    def close(self, start: float, farthest: float, width: float, null: float) -> None:
        """Find the end from `start` to a log width, and leave the null on its true side."""
        if self._probe(start):
            while self.high / 2.0 >= start * FINEST and self._probe(self.high / 2.0):
                pass
        else:
            while not self._probe(min(2.0 * self.low, farthest)):
                pass
        if self.low:
            self._narrow(width)
        if self.low < null < self.high:
            self._probe(null)
        for _ in range(60):
            if (self.low if self.rising else self.high) != null or not self._halve():
                break

    def _probe(self, ratio: float) -> bool:
        """Move one side to this ratio; whether the end is at it or below."""
        p = self.p_value(ratio)
        self.scores[ratio] = float(special.ndtri(min(max(p, 1e-300), 1.0 - 2.0**-53)))
        below = (p >= self.level) == self.rising
        if below:
            self.high = ratio
        else:
            self.low = ratio
        return below

    def _halve(self) -> bool:
        """Probe the middle; False when no float lies inside."""
        middle = math.sqrt(self.low) * math.sqrt(self.high) if self.low else self.high / 2.0
        inside = self.low < middle < self.high
        if inside:
            self._probe(middle)
        return inside

    def _log_width(self) -> float:
        return math.log1p((self.high - self.low) / self.low)

    def _narrow(self, width: float) -> None:
        """Probe where the normal scores of the p-values cross the level's, on a line in log ratio.

        Each probe also stays so near the middle that plain halving can finish in those left.
        """
        target = float(special.ndtri(self.level))
        probes = max(0, math.ceil(math.log2(self._log_width() / width))) + 2
        for left in range(probes, 0, -1):
            if self._log_width() <= width:
                return
            a, b = math.log(self.low), math.log(self.high)
            at_a, at_b = self.scores[self.low] - target, self.scores[self.high] - target
            middle = 0.5 * (a + b)
            guess = middle if at_a == at_b else a + (b - a) * (at_a / (at_a - at_b))
            guess = min(max(guess, a + 0.5 * width), b - 0.5 * width)
            goal = width - 2.0**-48 * (1.0 + max(abs(a), abs(b)))  # less the rounding of the logs
            reach = max(0.5 * goal * 2.0**left - 0.5 * (b - a), 0.0)
            ratio = math.exp(min(max(guess, middle - reach), middle + reach))
            if self.low < ratio < self.high:
                self._probe(ratio)
            elif not self._halve():
                return
        while self._log_width() > width and self._halve():
            pass


# The difference of the rates (§2.8)


def difference(counts: Counts, spent: float) -> tuple[float, float | None, float, float]:
    """Treatment's rate less control's, its standard error, and the two ends of its interval.

    `spent` is the chance the interval may miss, both ends together. The ends are those of the
    score test and do not use the standard error, which is None when no spread is seen.
    """
    x_c, n_c, x_t, n_t = counts
    point, se = _observed(counts), None
    if min(n_c, n_t) > 1:
        control, treatment = (x * (n - x) / (n * n * (n - 1)) for x, n in ((x_c, n_c), (x_t, n_t)))
        se = math.sqrt(control + treatment) or None
    limit = math.atan(critical(spent / 2.0, None))

    def end(wall: float) -> float:
        if point == wall:
            return wall
        aim = math.copysign(limit, point - wall)
        # The arctangent keeps the statistic finite at the wall.
        return brentq(lambda at: math.atan(_score(counts, at)) - aim, wall, point, xtol=2.0**-60)

    return point, se, end(-1.0), end(1.0)


def difference_p_value(counts: Counts, side: str, null: float) -> float:
    """The score test's p-value against a difference of the rates."""
    z = _score(counts, null)
    if side == "two-sided":
        return 2.0 * float(special.ndtr(-abs(z)))
    return float(special.ndtr(-z if side == "greater" else z))


def _observed(counts: Counts) -> float:
    """The difference of the observed rates, rounded once so that it can equal a null."""
    x_c, n_c, x_t, n_t = counts
    return (x_t * n_c - x_c * n_t) / (n_t * n_c)


def _score(counts: Counts, null: float) -> float:
    """How many standard errors the difference lies above the null, the error taken at the null."""
    if abs(null) > 1.0:
        return math.copysign(math.inf, -null)
    gap = _observed(counts) - null
    if not gap:
        return 0.0
    _, n_c, _, n_t = counts
    p_c = _rate_under(counts, null)
    p_t = min(max(p_c + null, 0.0), 1.0)
    units = n_c + n_t
    variance = (p_t * (1.0 - p_t) / n_t + p_c * (1.0 - p_c) / n_c) * units / (units - 1)
    return gap / math.sqrt(variance) if variance > 0.0 else math.copysign(math.inf, gap)


def _rate_under(counts: Counts, null: float) -> float:
    """The likeliest control rate when treatment's is `null` above it."""
    x_c, n_c, x_t, n_t = counts

    def pull(count: int, rate: float) -> float:
        """How hard this many units draw their rate up."""
        return (count / rate if rate > 0.0 else math.inf) if count else 0.0

    def slope(p: float) -> float:
        """The slope of the log likelihood, which only falls as p rises."""
        up = pull(x_t, p + null) + pull(x_c, p)
        return up - pull(n_t - x_t, (1.0 - p) - null) - pull(n_c - x_c, 1.0 - p)

    low, high = max(0.0, -null), min(1.0, 1.0 - null)
    if not slope(low) > 0.0:
        return low
    if not slope(high) < 0.0:
        return high
    p = 0.5 * (low + high)
    while low < p < high:  # Newton's steps, or the middle where one would leave the bracket
        rise = slope(p)
        low, high = (p, high) if rise > 0.0 else (low, p)
        fall = pull(x_t, p + null) / (p + null) + pull(x_c, p) / p
        fall += pull(n_t - x_t, (1.0 - p) - null) / ((1.0 - p) - null)
        fall += pull(n_c - x_c, 1.0 - p) / (1.0 - p)
        step = rise / fall
        if abs(step) <= math.ulp(p):
            break
        p = p + step if low < p + step < high else 0.5 * (low + high)
    return p
