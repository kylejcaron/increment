"""Sizing a conversion for the test its counts will get: power summed over every pair of counts.

At given sizes the analysis rejects at some pairs of counts and not at others: by the usual test
where all four counts are large, else by the exact test. Power is the chance of the pairs that
reject. It does not rise evenly with the arms or the effect, so the order in which sizes and effects
are tried is part of the answer. Section numbers are those of
pilot/features/conversion_exact/method.md.
"""

import math
from collections.abc import Callable
from functools import lru_cache
from typing import NamedTuple, NoReturn

import numpy as np
from scipy import special
from scipy.optimize import brentq

from incr.closed_form import MOST_UNITS as MOST_ASSIGNED
from incr.closed_form import Effects, NoEffect, PlannedTest, Shift, SizedPlan, first_whole
from incr.compare import DENSE
from incr.errors import refuse
from incr.exact import (
    ALL_COUNTS,
    MOST_SPLITS,
    MOST_UNITS,
    OMITTED,
    Counts,
    Search,
    Window,
    binomial_chances,
    control_rates,
    rounding_margin,
)
from incr.numerics import LOG_LARGEST, critical

RESOLVED = 1e-6  # the error up to which a power is stated as exact
RARE = 1e-6  # the chance of a small count up to which the counts are taken as large
MOST_EXACT, MOST_LARGE = 150_000, 100_000  # decisions by each test in one sum
MOST_PAIRS = 10_000_000  # pairs of counts in one sum
FEW_PAIRS = 100_000  # up to which large counts are summed too, and not planned by formula
MOST_STEPS = 512  # powers and bounds in one search for an effect
CLEAR = 2.0**-14  # of the level: how far from it a p-value settles the pairs beyond


class Power(NamedTuple):
    """The power of one plan; when some pairs were left undecided, the least and the most it can be."""

    power: float
    upper: float
    basis: str  # "asymptotic" by formula, "exact" within RESOLVED, else "lower_bound"


UNKNOWN = Power(0.0, 1.0, "lower_bound")


class _Unanswered(Exception):
    """The exact test cannot tell so strict a level with this many units."""


# The binomial law


def _above(count: object, n: int, p: float) -> object:
    """P(X > count), for counts from -1 to n."""
    count = np.asarray(count, dtype=float)
    inside = (count >= 0) & (count < n)
    at = np.where(inside, count, 0.0)
    return np.where(inside, special.betainc(at + 1.0, n - at, p), np.where(count < 0, 1.0, 0.0))


def _up_to(count: object, n: int, p: float) -> object:
    """P(X <= count), for counts from -1 to n."""
    return 1.0 - _above(count, n, p)


def _likely(n: int, p: float, omitted: float = OMITTED) -> tuple[int, int]:
    """The first and last count, leaving out at most `omitted` on each side."""
    if p <= 0.0 or p >= 1.0:
        return (0, 0) if p <= 0.0 else (n, n)
    first = special._ufuncs._binom_ppf(omitted, n, p)  # not public; `stats` is slow to load
    last = special._ufuncs._binom_isf(omitted, n, p)
    return max(0, int(first)), min(n, int(last))


@lru_cache(maxsize=64)
def _span(n: int, p: float) -> tuple[int, np.ndarray]:
    """The first likely count of an arm, and the chance of it and of each one after it."""
    first, last = _likely(n, p)
    if first == last:
        return first, np.ones(1)
    return first, binomial_chances(np.arange(first, last + 1), n, p)


# What the analysis decides at a pair of counts (§2.9)


class _Decisions:
    """The analysis's decisions at two analysed sizes, each pair's found once."""

    def __init__(
        self, model: PlannedTest, control: int, treatment: int, *, rough: bool = False
    ) -> None:
        self.model, self.n_c, self.n_t = model, control, treatment
        self.rough = rough  # a Normal law in place of the exact tail, to propose a size
        self.ratio, self.tail = 1.0 + model.test.null, model.test.tail
        self.beta = min(1e-6, model.test.level / 32.0)
        self.sides = ("greater", "less") if model.test.side == "two-sided" else (model.test.side,)
        self.large = None
        if model.counted == "auto":
            needed = DENSE[1] * critical(self.tail, None) ** 4
            self.large = max(DENSE[0], math.ceil(needed))
        self.rows: dict[tuple[str, int], _ControlCount] = {}
        # Whether the exact test can tell a level this strict with this many units.
        known = max(control, treatment) <= MOST_UNITS and (self.beta >= 1e-9 or control == 1)
        filled = self.tail - self.beta <= rounding_margin(1, control, treatment)
        self.answers = known and not filled
        self._grid: _Grid | None = None

    def interval(self, side: str, x_c: int) -> tuple[float, float] | None:
        """The control rates the exact test tries; None when they alone rule out the null."""
        a, b = control_rates(x_c, self.n_c, self.beta)
        if side == "less" and self.ratio > 0.0:
            b = min(b, 1.0 / self.ratio)
        return (a, b) if a <= b else None

    def grid(self) -> "_Grid":
        """The exact tail on a grid of control rates, made when first needed."""
        if self._grid is None:
            self._grid = _Grid(self)
        return self._grid

    def is_large(self, n: int, first: int, size: int) -> np.ndarray:
        """Which of an arm's counts are large enough for the usual test."""
        counts = np.arange(first, first + size)
        if self.large is None:
            return np.zeros(counts.size, dtype=bool)
        return (counts >= self.large) & (counts <= n - self.large)

    def exact(self, side: str, x_c: int, treated: np.ndarray) -> np.ndarray:
        """Whether the exact test rejects toward a side at treatment counts in order."""
        row = self.rows.get((side, x_c))
        near = None
        if row is None:
            row = self.rows[side, x_c] = _ControlCount(self, side, x_c)
            near = self._near(side, x_c)
        return row.rejects(treated, near)

    def _near(self, side: str, x_c: int) -> int | None:
        """Where a row should begin to reject, from a row beside it."""
        for step in (1, -1, 2, -2, 3, -3):
            other = self.rows.get((side, x_c - step))
            if other is not None and other.edge is not None:
                return other.edge + round(step * self.ratio * self.n_t / self.n_c)
        return None

    def usual(self, x_c: np.ndarray, x_t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Whether the usual test rejects upward and downward, pair by pair."""
        n_c, n_t = self.n_c, self.n_t
        var_c = (n_c - x_c) / (x_c * (n_c - 1.0))
        var_t = (n_t - x_t) / (x_t * (n_t - 1.0))
        df = (var_c + var_t) ** 2 / (var_c**2 / (n_c - 1.0) + var_t**2 / (n_t - 1.0))
        z = np.log((x_t / n_t) / (x_c / n_c)) - math.log1p(self.model.test.null)
        z /= np.sqrt(var_c + var_t)
        tails = special.stdtr(df, -z), special.stdtr(df, z)
        up, down = (tail < self.tail for tail in tails)
        return up & ("greater" in self.sides), down & ("less" in self.sides)


class _ControlCount:
    """The exact test's decisions toward one side at one control count.

    The p-value falls (or rises) with treatment's count, so a clear answer at one count settles all
    beyond it. The few between a clear yes and a clear no are asked one by one.
    """

    def __init__(self, test: _Decisions, side: str, x_c: int) -> None:
        self.test, self.side, self.x_c = test, side, x_c
        self.up = 1 if side == "greater" else -1
        # The outermost counts known to be rejected, and not.
        self.yes, self.no = (test.n_t + 1, -1) if self.up > 0 else (-1, test.n_t + 1)
        self.known: dict[int, bool] = {}
        self.interval = test.interval(side, x_c)
        if self.interval is None:
            self.yes, self.no = test.n_t, test.n_t + 1

    @property
    def edge(self) -> int | None:
        """About where the row begins to reject."""
        ends = (one for one in (self.no, self.yes) if 0 <= one <= self.test.n_t)
        return next(ends, None)

    def rejects(self, treated: np.ndarray, near: int | None) -> np.ndarray:
        """Whether each of these counts, in order, is rejected; `near` is where to ask first."""
        first, last = int(treated[0]), int(treated[-1])
        step, before = 2, None
        while left := self._open(first, last):
            at = left[len(left) // 2]
            if near is not None:
                near = min(max(near, left[0]), left[-1])
                at = near if near in left else at
            found = self._ask(at)
            if near is not None:
                turned = before is not None and before != found
                near = None if turned else at + (-step if found else step) * self.up
                step, before = 3 * step, found
        found = treated >= self.yes if self.up > 0 else treated <= self.yes
        for count, answer in self.known.items():
            if first <= count <= last and (self.yes - count) * self.up > 0:
                found[treated == count] = answer and (count - self.no) * self.up > 0
        return found

    def _open(self, first: int, last: int) -> list[int]:
        """The counts in a range that nothing has settled."""
        low, high = sorted((self.no, self.yes))
        between = range(max(first, low + 1), min(last, high - 1) + 1)
        return [count for count in between if count not in self.known] if self.known else between

    def _ask(self, x_t: int) -> bool:
        """Decide one count, and with it those beyond when the answer is clear."""
        test = self.test
        found = test.grid().rejects(self.side, self.x_c, x_t, self.interval)
        clear = found is not None
        if not clear:
            a, b = self.interval
            counts = Counts(self.x_c, test.n_c, x_t, test.n_t)
            window = (_RoughWindow if test.rough else Window)(counts, a, b)
            search = Search(window, self.side, test.ratio, a, b)
            upper, gap = search.run(window, test.beta, test.tail, settle=True, ceiling=math.inf)
            found = test.beta + upper < test.tail
            slack = CLEAR * test.tail + 4.0 * window.noise
            clear = found and test.beta + upper + slack < test.tail
            clear = clear or (not found and gap == 0.0 and test.beta + upper - test.tail > slack)
            self.known[x_t] = found
        if clear and found:
            self.yes = x_t
        elif clear:
            self.no = x_t
        return found


class _RoughWindow(Window):
    """The window with a Normal tail, half a step inward, as long as neither rate is certain."""

    def tail(self, side: str, q: float, p: float) -> float:
        """The tail at a control rate q and a treatment rate p."""
        x_c, n_c, x_t, n_t = self.counts
        if not (0.0 < q < 1.0 and 0.0 < p < 1.0):
            return super().tail(side, q, p)
        z = _rough_score(self.counts, side, q, p)
        return min(1.0, float(special.ndtr(z)) + self.omitted + self.margin)


def _rough_score(counts: Counts, side: str, q: object, p: object) -> object:
    x_c, n_c, x_t, n_t = counts
    up = 1.0 if side == "greater" else -1.0
    half = math.gcd(n_c, n_t) / (n_c * n_t) / 2.0
    gap = x_t / n_t - x_c / n_c - up * half
    return -up * (gap - (p - q)) / np.sqrt(p * (1.0 - p) / n_t + q * (1.0 - q) / n_c)


class _Grid:
    """The exact test's tail at control rates close together, for all pairs of counts at once.

    The largest tail lies at a rate of the grid, between two of them by a sliver of the bend there,
    or at an end of the interval, found from the parabola through the three rates beside it. How much
    either can be off is seen from how the bend itself changes. That answers all pairs but those
    right beside the level, for which it says None.
    """

    STEP = 0.15  # between two rates, as angles where a standard error is 0.5 / sqrt(units)
    MOST = 30_000_000  # numbers held

    def __init__(self, test: _Decisions) -> None:
        self.test = test
        first, last = _likely(test.n_c, test.model.average)
        low = control_rates(first, test.n_c, test.beta)[0]
        high = control_rates(last, test.n_c, test.beta)[1]
        ends = math.asin(math.sqrt(low)), math.asin(math.sqrt(high))
        steps = math.ceil((ends[1] - ends[0]) * math.sqrt(max(test.n_c, test.n_t)) / self.STEP)
        self.start, self.step = ends[0], (ends[1] - ends[0]) / steps
        self.control = np.sin(np.linspace(*ends, steps + 1)) ** 2
        self.treated = np.minimum(self.control * test.ratio, 1.0)
        self.noise = 2.0 * OMITTED + 2.0 * rounding_margin(test.n_c + 1, test.n_c, test.n_t)
        self.usable = test.rough or self._fill()

    def _fill(self) -> bool:
        """The chances of control's counts and the tails of treatment's; False when too many."""
        n_c, n_t = self.test.n_c, self.test.n_t
        ends = self.control[[0, -1]], self.treated[[0, -1]]
        self.counts = _around(n_c, *ends[0]) if n_c > ALL_COUNTS else (0, n_c)
        self.thresholds = _around(n_t, *ends[1])
        sizes = [last - first + 1 for first, last in (self.counts, self.thresholds)]
        if sum(sizes) * self.control.size > self.MOST:
            return False
        counts = np.arange(self.counts[0], self.counts[1] + 1)
        self.chances = binomial_chances(counts, n_c, self.control[:, None])
        thresholds = np.arange(self.thresholds[0] - 1, self.thresholds[1] + 2)
        self.tails = _above(np.clip(thresholds, -1, n_t), n_t, self.treated[:, None])
        # The columns that matter at each rate: the rest have next to no chance.
        seen = self.chances > 1e-17
        self.from_, self.to = seen.argmax(axis=1), sizes[0] - seen[:, ::-1].argmax(axis=1)
        return True

    def rejects(self, side: str, x_c: int, x_t: int, rates: tuple[float, float]) -> bool | None:
        """Whether the exact test rejects toward a side; None when the grid cannot tell."""
        highest = self.test.ratio * rates[1]
        if not self.usable or (
            self.test.rough and (rates[0] == 0.0 or max(rates[1], highest) >= 1)
        ):
            return (
                None  # too many counts, or a certain arm, for which the rough law has a rule apart
            )
        a, b = ((math.asin(math.sqrt(rate)) - self.start) / self.step for rate in rates)
        first = max(math.floor(a), 0)
        last = min(math.ceil(b), self.control.size - 1)
        if last - first < 3:
            return None
        counts = Counts(x_c, self.test.n_c, x_t, self.test.n_t)
        places = slice(first, last + 1)
        found = (self._rough if self.test.rough else self._exact)(side, counts, places)
        inside = found[1:-1].max()
        most = max(_parabola(found[:3], a - first), _parabola(found[:-4:-1], last - b))
        slack = abs(np.diff(found, 3)).max() + CLEAR * self.test.tail + 4.0 * self.noise
        if not most > inside:
            most, slack = inside, slack + abs(np.diff(found, 2)).max() / 4.0
        most += self.test.beta
        if most + slack + self._looseness(*rates) < self.test.tail:
            return True
        return False if most - slack >= self.test.tail else None

    def _looseness(self, a: float, b: float) -> float:
        """How far above the largest tail the search's own bound can stay when its splits run out.

        The analysis decides by that bound, so a pair this near the level is for the search.
        """
        test, piece = self.test, (b - a) / MOST_SPLITS
        information = 0.0
        for q in (max(a, piece), min(b, 1.0 - piece)):
            p = min(test.ratio * q, 1.0 - piece)
            information = max(
                information, test.n_c / (q * (1.0 - q)) + test.n_t * test.ratio / (q * (1.0 - p))
            )
        return information * piece * piece / 4.0

    def _rough(self, side: str, counts: Counts, places: slice) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):  # at a rate of 0 or 1 beyond the ends
            z = _rough_score(counts, side, self.control[places], self.treated[places])
        return special.ndtr(z)

    def _exact(self, side: str, counts: Counts, places: slice) -> np.ndarray:
        """P(K >= k) or P(K <= k) at the observed k, by control rate (§2.3)."""
        x_c, n_c, x_t, n_t = counts
        one, end = self.from_[places.start], self.to[places.stop - 1]
        ahead = n_t * (np.arange(one, end) + (self.counts[0] - x_c))
        beyond = x_t + (-(-ahead // n_c) - 1 if side == "greater" else ahead // n_c)
        low = self.thresholds[0] - 1
        columns = np.clip(beyond - low, 0, self.tails.shape[1] - 1)
        tails = self.tails[places].take(columns, axis=1)
        chances = self.chances[places, one:end]
        found = np.einsum("ij,ij->i", chances, tails)
        return found if side == "greater" else chances.sum(axis=1) - found


def _parabola(values: np.ndarray, at: float) -> float:
    """The parabola through values at 0, 1 and 2, read between the first two."""
    one, two, three = values.tolist()
    return one + at * (two - one) + at * (at - 1.0) / 2.0 * (three - 2.0 * two + one)


def _around(n: int, low: float, high: float) -> tuple[int, int]:
    """The counts that rates between these two give with any chance that matters."""
    # A smaller chance than 1e-16 is lost beside 1, and SciPy then gives n for the last count.
    return _likely(n, low, 1e-16)[0], _likely(n, high, 1e-16)[1]


# Power by summing over the counts (§2.10)


class _Powers:
    """The powers of one plan against any treatment rate, and bounds on them between two."""

    def __init__(self, test: _Decisions, rate: float) -> None:
        self.test, self.rate = test, rate
        self.first, self.control = _span(test.n_c, rate)
        # Treatment count -> per control count: rejected upward, downward, and decided at all.
        self.columns: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def power(self, treated: float) -> Power:
        """The power when treatment's true rate is this one."""
        test, control = self.test, self.control
        first, last = _likely(test.n_t, treated)
        new = sum(count not in self.columns for count in range(first, last + 1))
        if (pairs := control.size * (len(self.columns) + new)) > MOST_PAIRS:
            refuse_pairs(test, pairs)
        first, treatment = _span(test.n_t, treated)
        rows = test.is_large(test.n_c, self.first, control.size)
        columns = test.is_large(test.n_t, first, treatment.size)
        large = rows[:, None] & columns[None, :]
        usual = _heaviest(large, control, treatment, MOST_LARGE, 1)
        exact = np.zeros_like(large)
        off = (
            control[~rows].sum() * treatment.sum() + control[rows].sum() * treatment[~columns].sum()
        )
        if off > RESOLVED / 2.0:  # the chance of a pair with a small count
            if not test.answers:
                raise _Unanswered
            exact = _heaviest(~large, control, treatment, MOST_EXACT, len(test.sides))
        up, down = self._decide(usual, exact, first)
        self._keep(first, up, down, usual | exact)
        found = min(1.0, float(control @ (up | down) @ treatment))
        lost = float(control @ ~(usual | exact) @ treatment)
        basis = "exact" if lost <= RESOLVED else "lower_bound"
        return Power(found, min(1.0, found + lost), basis)

    def _decide(
        self, usual: np.ndarray, exact: np.ndarray, start: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Which of the chosen pairs reject upward, and which downward."""
        test, first = self.test, self.first
        up, down = np.zeros_like(usual), np.zeros_like(usual)
        rows, columns = np.nonzero(usual)
        if rows.size:
            up[rows, columns], down[rows, columns] = test.usual(
                (first + rows).astype(float), (start + columns).astype(float)
            )
        for i in np.flatnonzero(exact.any(axis=1)):
            chosen = np.flatnonzero(exact[i])
            for side in test.sides:
                found = test.exact(side, int(first + i), start + chosen)
                (up if side == "greater" else down)[i, chosen] = found
        return up, down

    def _keep(self, first: int, *found: np.ndarray) -> None:
        for j in range(found[0].shape[1]):
            new = tuple(one[:, j] for one in found)
            old = self.columns.get(first + j)
            if old is not None:
                new = tuple(a | b for a, b in zip(old, new, strict=True))
            self.columns[first + j] = new

    def most(self, low: float, high: float) -> float:
        """A bound on the power for treatment rates between two, from the pairs decided (§2.11).

        Each control count rejects at most from its first count that may reject upward, at the
        higher rate, and up to its last that may reject downward, at the lower one.
        """
        test, n = self.test, self.test.n_t
        first, last = _likely(n, low)[0], _likely(n, high)[1]
        size = self.control.size
        from_, to = np.full(size, first), np.full(size, last)
        held = [self.columns.get(count) for count in range(first, last + 1)]
        if None not in held:
            up, down, known = (np.array(one) for one in zip(*held, strict=True))
            may_up, may_down = up | ~known, down | ~known
            from_ = np.where(may_up.any(axis=0), first + may_up.argmax(axis=0), last + 1)
            to = np.where(may_down.any(axis=0), last - may_down[::-1].argmax(axis=0), first - 1)
        if "greater" not in test.sides:
            from_ = np.full(size, n + 1)
        if "less" not in test.sides:
            to = np.full(size, -1)
        outside = float(_up_to(first - 1, n, low) + _above(last, n, high))
        row = np.minimum(1.0, _above(from_ - 1, n, high) + _up_to(to, n, low) + outside)
        return min(1.0, float(self.control @ row))


def _chance_small(n: int, p: float, large: int) -> float:
    """The chance that an arm has too few of either outcome for the usual test."""
    if n < 2 * large:
        return 1.0
    return min(1.0, float(_up_to(large - 1, n, p) + _above(n - large, n, p)))


def _heaviest(
    pairs: np.ndarray, control: np.ndarray, treatment: np.ndarray, most: int, each: int
) -> np.ndarray:
    """The likeliest pairs that the budget pays for, cut on a ladder of 32 steps a decade."""
    if np.count_nonzero(pairs) * each <= most:
        return pairs
    steps = 60 * 32
    weight = np.outer(control, treatment)
    level = np.clip(np.floor(32.0 * np.log10(np.maximum(weight, 1e-300))), -steps, 0)
    counts = np.bincount((level[pairs] + steps).astype(np.int64), minlength=steps + 1)
    fits = np.flatnonzero(np.cumsum(counts[::-1])[::-1] * each <= most)
    if not fits.size:
        return np.zeros_like(pairs)
    return pairs & (weight >= 10.0 ** ((int(fits[0]) - steps) / 32.0))


# One plan


class _CountedPlan:
    """A conversion's plan at its sizes: by formula where the counts are surely large (§2.9)."""

    def __init__(self, arms: SizedPlan, *, rough: bool = False) -> None:
        self.arms, self.model = arms, arms.model
        control, treatment = map(int, arms.analysed)
        self.test = _Decisions(arms.model, control, treatment, rough=rough)
        self.sums: _Powers | None = None

    def treated(self, shift: Shift) -> float:
        """Treatment's true rate."""
        return min(1.0, math.exp(math.log(self.model.average) + shift.log_ratio))

    def large(self, rate: float) -> bool:
        """Whether all four counts are almost surely large, with treatment at this rate."""
        test = self.test
        if test.large is None:
            return False
        control = _chance_small(test.n_c, self.model.average, test.large)
        treatment = _chance_small(test.n_t, rate, test.large)
        return control + treatment - control * treatment <= RARE

    def pairs(self, rate: float) -> int:
        """The pairs of likely counts, with treatment at this rate."""
        sizes = _likely(self.test.n_c, self.model.average), _likely(self.test.n_t, rate)
        return math.prod(last - first + 1 for first, last in sizes)

    def by_formula(self, rate: float) -> bool:
        """Whether the closed form plans it."""
        return self.large(rate) and self.pairs(rate) > FEW_PAIRS

    def power(self, shift: Shift, sums: _Powers | None = None) -> Power:
        """The power against one shift; `sums` holds the pairs a search has decided."""
        rate = self.treated(shift)
        if self.by_formula(rate):
            found = self.arms.power(shift)
            return Power(found, found, "asymptotic")
        if sums is None:
            sums = self.sums = self.sums or _Powers(self.test, self.model.average)
        return sums.power(rate)

    def check(self) -> None:
        """Refuse sizes and levels that the exact test, asked for by name, cannot serve."""
        if self.model.counted != "exact":
            return
        if not self.test.answers:
            refuse_level(self.test)
        pairs = self.pairs(min(1.0, self.test.ratio * self.model.average))
        if pairs > MOST_PAIRS:
            refuse_pairs(self.test, pairs)


def _by_estimate(model: PlannedTest) -> str:
    """The route around the exact test: the same rate, planned as a mean."""
    spread = math.sqrt(model.average * (1.0 - model.average))
    return f"incr.Baseline.mean({model.average:g}, {spread:.6g})"


def refuse_pairs(test: _Decisions, pairs: int) -> NoReturn:
    """Refuse a sum that would take too long."""
    units = max(test.n_c, test.n_t)
    reason = f"{pairs} pairs of counts would have to be summed, and {MOST_PAIRS} is the most"
    route = f"{_by_estimate(test.model)}, for metrics=[incr.mean(...)]"
    refuse("out_of_range", field="units", value=units, route=route, reason=reason)


def refuse_level(test: _Decisions) -> NoReturn:
    """Refuse what the exact test has no answer for."""
    units = max(test.n_c, test.n_t)
    route = f"alpha=<a larger level> or {_by_estimate(test.model)}, for metrics=[incr.mean(...)]"
    if units > MOST_UNITS:
        reason = "the exact test serves at most a thousand million units in an arm"
        refuse("out_of_range", field="units", value=units, route=route, reason=reason)
    reason = f"the exact test cannot resolve a level this strict with {units} units in an arm"
    refuse("out_of_range", field="alpha", value=test.model.test.level, route=route, reason=reason)


def power(arms: SizedPlan, shift: Shift) -> Power:
    """The power of a conversion's plan against one shift."""
    plan = _CountedPlan(arms)
    plan.check()
    try:
        return plan.power(shift)
    except _Unanswered:
        refuse_level(plan.test)


# The smallest effect (§2.11)


def smallest_effect(arms: SizedPlan) -> tuple[float, Power]:
    """The lift nearest the null whose power surely reaches the target."""
    plan = _CountedPlan(arms)
    plan.check()
    search = _EffectSearch(plan)
    lift = search.by_formula()
    if lift is None:
        lift = search.enumerate()
    return lift, plan.power(arms.model.shift(lift), search.sums)


class _EffectSearch(Effects):
    """The first effect with the power, found by halving and by bounds on whole stretches.

    Power has steps, so a stretch is left only when no effect in it can reach the target.
    """

    def __init__(self, plan: _CountedPlan) -> None:
        super().__init__(plan.arms)
        self.plan, self.sums = plan, _Powers(plan.test, plan.model.average)
        self.steps = 0
        self.unresolved: float | None = None  # where a stretch begins that may hold the answer
        self.passed = False  # a stretch whose power the budget leaves on both sides of the target

    def by_formula(self) -> float | None:
        """The closed form's answer, when it plans every effect up to there."""
        if self.model.counted != "auto":
            return None
        lost = None
        try:
            effect, _ = Effects(self.arms).smallest()
        except NoEffect as found:
            if found.reason != "at_or_below_null_power":
                return None
            effect, lost = self.nearest, found
        shift, null = map(self.model.shift, (effect, self.nearest))
        if not self._formula_between(null, shift)[1]:
            return None
        if lost is not None:
            raise lost
        return effect

    def _formula_between(self, one: Shift, other: Shift) -> tuple[bool, bool]:
        """Whether some, and whether every, shift between two is planned by the closed form."""
        plan = self.plan
        low, high = sorted((plan.treated(one), plan.treated(other)))
        # An arm's two counts are likeliest to be large nearest a rate of one half.
        if not plan.large(min(max(0.5, low), high)):
            return False, False
        first, last = _likely(plan.test.n_t, low), _likely(plan.test.n_t, high)
        rows = self.sums.control.size
        every = plan.large(low) and plan.large(high)
        some = rows * (last[1] - first[0] + 1) > FEW_PAIRS
        return some, every and rows * max(1, first[1] - last[0] + 1) > FEW_PAIRS

    def _power(self, shift: Shift) -> Power:
        self._step()
        try:
            return self.plan.power(shift, self.sums)
        except _Unanswered:
            return UNKNOWN

    def _step(self) -> None:
        self.steps += 1
        if self.steps > MOST_STEPS:
            self.refuse("numerical_resolution")

    def _most(self, one: Shift, other: Shift, found: tuple[Power, Power]) -> float:
        """A bound on the power of every shift between two whose powers are known."""
        self._step()
        low, high = sorted((self.plan.treated(one), self.plan.treated(other)))
        some, every = self._formula_between(one, other)
        most = 0.0 if every else self.sums.most(low, high)
        if some:
            return max(most, self._most_by_formula(one, other))
        # Between two rates a power lies above the higher end by at most this: its second
        # derivative in the rate is bounded for any rule of rejection.
        n = self.arms.analysed[1]
        bend = 2.0 * n * (n - 1.0)
        if 0.0 < low <= high < 1.0:
            bend = min(bend, 2.0 * n / min(low * (1.0 - low), high * (1.0 - high)))
        above = bend * (high - low) ** 2 / 8.0
        return min(most, max(one.upper for one in found) + above) if above < 1.0 else most

    def _most_by_formula(self, one: Shift, other: Shift) -> float:
        low, high = sorted((one.log_ratio, other.log_ratio))
        if self.sign > 0:
            return self.arms.power(Shift(high, high - self.log_null))
        distance = min(max(self.peak(), self.log_null - high), self.log_null - low)
        return self.arms.power(Shift(self.log_null - distance, -distance))

    def enumerate(self) -> float:
        """The answer by the ordered search, refused with the reason when there is none."""
        nearest, farthest = self.nearest, self.farthest()
        first = self._power(self.model.shift(nearest))
        if first.power >= self.model.target:
            self.check_null(first.power)
            return nearest
        last = self._power(self.model.shift(farthest))
        effect = self._first(nearest, farthest, first, last)
        if effect is not None:
            return effect
        if self.unresolved is not None or self.passed or self._straddles(last):
            self.refuse("numerical_resolution")
        self.refuse("unattainable", reached=last.upper)

    def _straddles(self, found: Power) -> bool:
        """Whether the pairs left undecided could take the power to either side of the target."""
        unsure = found.basis == "lower_bound"
        return unsure and found.power < self.model.target <= found.upper

    def _first(self, near: float, far: float, at_near: Power, at_far: Power) -> float | None:
        """The first effect from `near` to `far` with the power, the nearer half first."""
        target = self.model.target
        self._check_order(near)
        if at_near.power >= target:
            return near
        ends = self.model.shift(near), self.model.shift(far)
        if self._most(*ends, (at_near, at_far)) < target:
            return None
        if self._straddles(at_near) and self._straddles(at_far):
            self.passed = True
            return None
        if abs(far - near) <= _apart(far) / 4.0 or math.nextafter(near, far) == far:
            if at_far.power >= target:
                self._check_order(far)
                return far
            if self._straddles(at_near) or self._straddles(at_far):
                self.passed = True
            elif self.unresolved is None:
                self.unresolved = near
            return None
        middle = self._middle(near, far)
        at_middle = self._power(self.model.shift(middle))
        found = self._first(near, middle, at_near, at_middle)
        return self._first(middle, far, at_middle, at_far) if found is None else found

    def _check_order(self, effect: float) -> None:
        """Refuse to go on when a stretch well before this effect may hold the answer."""
        if self.unresolved is not None and abs(effect - self.unresolved) > _apart(effect):
            self.refuse("numerical_resolution")

    def _middle(self, near: float, far: float) -> float:
        """The effect halfway in logarithms."""
        uptake = self.model.uptake
        a, b = math.log1p(near * uptake), math.log1p(far * uptake)
        found = math.expm1(a + (b - a) / 2.0) / uptake
        return found if min(near, far) < found < max(near, far) else near + (far - near) / 2.0


def _apart(effect: float) -> float:
    """How near two effects are taken as one."""
    return 1e-8 + 1e-8 * abs(effect)


# The sample size (§2.12)


def smallest_size(
    model: PlannedTest, lift: float, shift: Shift
) -> tuple[SizedPlan, Power, str | None] | None:
    """The size where the search first finds the power beside a size without it, and its `set_by`.

    None when no arms small enough to find have it.
    """
    start = _start(model, lift, shift)
    if start is None:
        return None
    rate = min(1.0, math.exp(math.log(model.average) + shift.log_ratio))

    def arms(n: int) -> SizedPlan:
        return SizedPlan(model, model.control_beside(n), n)

    def plan(n: int) -> _CountedPlan:
        return _CountedPlan(arms(n))

    most = _largest_size(model, rate, plan)
    start = min(max(start, model.least), most)
    held: dict[int, Power] = {}

    def evaluate(n: int, *, rough: bool = False) -> Power:
        try:
            return _CountedPlan(arms(n), rough=rough).power(shift)
        except _Unanswered:
            return UNKNOWN

    def exactly(n: int) -> tuple[float, bool]:
        if n not in held:
            held[n] = evaluate(n)
        return held[n].power, held[n].power >= model.target

    def roughly(n: int) -> tuple[float, bool]:
        found = evaluate(n, rough=True).power
        return found, found >= model.target

    slope = None
    if not plan(start).large(rate):  # a rough law finds the neighbourhood at little cost
        near, slope = _crossing(model, roughly, start, most, None)
        start = most if near is None else near
    found, _ = _crossing(model, exactly, start, most, slope)
    if found is not None:
        # More units than the exact test takes give a result only once every count is large.
        by_counts = held.get(found - 1) is UNKNOWN
        return arms(found), held[found], "counts" if by_counts else None
    if model.counted == "auto":
        return None
    reason = f"the largest arms whose counts can be summed reach {held[most].power:.4g}"
    route = f"power=<a lower one> or a larger lift or {_by_estimate(model)}"
    refuse("out_of_range", field="power", value=model.target, route=route, reason=reason)


def _start(model: PlannedTest, lift: float, shift: Shift) -> int | None:
    """The closed form's size at the two rates, without the test's smaller refinements."""
    beyond = critical(model.test.tail, None)
    if model.test.side != "two-sided":
        reach = (
            beyond + float(special.ndtri(model.target)) if model.target > model.test.tail else 0.0
        )
    elif model.target > 2.0 * model.test.tail:

        def short(x: float) -> float:
            return float(special.ndtr(x - beyond) + special.ndtr(-x - beyond)) - model.target

        reach = brentq(short, 0.0, beyond + 40.0, xtol=1e-14, rtol=1e-14)
    else:
        reach = 0.0
    if not reach:
        return model.least
    share = model.share

    def log_odds(rate: float) -> float:  # against converting
        if not 0.0 < rate < 1.0:
            return math.inf if rate <= 0.0 else -math.inf
        return math.log1p(-rate) - math.log(rate)

    treated = log_odds(model.average * (1.0 + lift * model.uptake)) - math.log(share)
    spread = np.logaddexp(treated, log_odds(model.average) - math.log1p(-share))
    size = float(spread) + 2.0 * math.log(reach) - 2.0 * math.log(abs(shift.distance))
    if size >= LOG_LARGEST:
        return None
    return math.ceil(max(2, math.ceil(math.exp(size) * share)) / model.eligible)


def _largest_size(model: PlannedTest, rate: float, plan: Callable[[int], _CountedPlan]) -> int:
    """The largest size to try: where counts are surely large, or the last the exact test serves."""
    under_null = min(1.0, (1.0 + model.test.null) * model.average)

    def too_large(n: int) -> bool:
        tried = plan(n)
        if model.counted == "auto":
            return max(tried.test.n_c, tried.test.n_t) > MOST_ASSIGNED
        pairs = max(tried.pairs(rate), tried.pairs(under_null))
        return not tried.test.answers or pairs > MOST_PAIRS

    plan(model.least).check()
    end = math.ceil(2 * MOST_ASSIGNED / model.eligible)  # surely too large
    return first_whole(too_large, model.least, model.least, end) - 1


def _crossing(
    model: PlannedTest,
    power_at: Callable[[int], tuple[float, bool]],
    n: int,
    most: int,
    carried: float | None,
) -> tuple[int | None, float | None]:
    """Two neighbouring sizes of which only the upper has the power, and the slope between them.

    The steps follow a line of the power's Normal score in the root of the size; `carried` is the
    slope to begin with. None when even the largest size has not got it.
    """
    goal, base = float(special.ndtri(model.target)), critical(model.test.tail, None)
    scores: dict[int, float] = {}

    def slope(a: int, b: int) -> float:
        return (scores[b] - scores[a]) * (math.sqrt(a) + math.sqrt(b)) / (b - a)

    def guess(a: int, b: int | None) -> float:
        """Where the line through one or two sizes meets the target."""
        if b is not None and a != b:
            rise = slope(a, b)
            root = math.sqrt(a) + (goal - scores[a]) / rise if rise > 0.0 else math.inf
        elif carried is not None and 0.0 < carried < math.inf:
            root = math.sqrt(a) + (goal - scores[a]) / carried
        else:
            rise = (scores[a] + base) / math.sqrt(a)
            root = (goal + base) / rise if rise > 0.0 else math.inf
        return root * root if 0.0 < root < math.inf else math.inf

    low = high = before = None  # the largest size without the power, the smallest with it
    stalls = strides = 0
    beside = False
    while True:
        width = None if low is None or high is None else high - low
        found, reached = power_at(n)
        scores[n] = float(special.ndtri(min(max(found, 1e-15), 1.0 - 1e-15)))
        if reached:
            high = n if high is None else min(high, n)
        else:
            low = n if low is None else max(low, n)
        if high is not None and (high <= model.least or (low is not None and high - low <= 1)):
            return high, None if low is None else slope(low, high)
        if high is None:
            if low >= most:
                return None, None
            strides += 1
            step = math.floor(min(guess(low, before), 4.0 * low + 4.0))
            n, before = min(most, max(low + 2 ** max(0, strides - 2), step)), n
        elif low is None and before is None:
            n, before = high - 1, n
        elif low is None:
            strides += 1
            step = guess(high, before)
            step = max(math.floor(step) if step < math.inf else 0, high // 4)
            n, before = max(model.least, min(high - 2 ** max(0, strides - 2), step)), n
        else:
            if width is not None and 2 * (high - low) > width:
                stalls += not beside
            else:
                stalls = 0
            step = guess(low, high)
            if stalls >= 2 or step == math.inf:
                n = low + (high - low) // 2
            else:
                n = min(high - 1, max(low + 1, round(step)))
            beside = n in (low + 1, high - 1) and not beside
