"""Sizing a conversion for the test its counts will get: power summed over the counts.

At given sizes the analysis rejects, for each count of one arm, from some count of the other on: by
the usual test where all four counts are large, else by the exact test. Power is the chance of the
counts that reject. `exact.py` seeks a largest chance table by table; here it is found for all the
tables near the edge at once, on one grid of rates. Power does not rise evenly with the arms, so a
size is one from which the sizes right after it have the power too.
"""

import contextlib
import math
from dataclasses import replace
from functools import cache
from typing import NamedTuple, NoReturn

import numpy as np
from scipy import special

from increment import exact
from increment.cells import Test
from increment.closed_form import MOST_UNITS as MOST_ASSIGNED
from increment.closed_form import Effects, NoEffect, PlannedTest, Shift, SizedPlan
from increment.compare import DENSE
from increment.errors import refuse
from increment.exact import Counts
from increment.numerics import critical

RARE = 1e-6  # the chance of a small count up to which the counts are taken as large
LEFT_OUT = 1e-5  # the most that a side's tables add to a power without being asked for
SLIGHT = 1e-9  # the chance of one count up to which a power leaves it out
CLOSE = 1e-10  # how near two lifts are taken as one, over 1 plus the lift
NEXT = 8  # the sizes right after a size that must have the power too
FINER = 0.1  # between two rates of the grid, in standard errors: it has no parabola
TOGETHER = 8  # rates of the grid whose tables are found together
AT_ONCE = 400_000  # tables, over all rates, whose chances are held in memory, or those of one rate
NEAR = 0.01, 1.0  # from the critical value to the edge: this, and this over the root of the events
MOST_TABLES = 10_000_000  # near one edge: held in memory together, and over a second to rank
WIDEST = 8.0  # from the critical value: further than any table's rejection was seen to turn


class Power(NamedTuple):
    """The power of one plan."""

    power: float
    basis: str  # "asymptotic" by formula, else "exact"


class _Unanswered(Exception):
    """The exact test cannot tell so strict a level with this many units."""


class _TooMany(_Unanswered):
    """More tables near the edge than can be summed."""


# Which counts reject


class _OneSide:
    """The tables at which the second arm is found above the first: "greater", or with the arms
    turned "less". Units and nulls are of the arms in that order.
    """

    def __init__(
        self, n: int, m: int, test: Test, large: int | None, *, from_control: bool
    ) -> None:
        self.n, self.m, self.large = n, m, large
        self.scale, self.null, self.tail = test.scale, test.null, test.tail
        self.from_control = from_control  # the first arm is control
        self.arms = Counts(0, n, 0, m)
        self.critical = exact.score(self.tail)
        self._found: dict[int, float] = {}  # for a count of the first arm, `_by_exact`

    def chance(self, first: float, second: float) -> float:
        """The chance to reject at these true rates."""
        i, j = (
            exact.likely(n, np.array([rate])) for n, rate in ((self.n, first), (self.m, second))
        )
        of_i = exact.chances(i, self.n, np.array([first]))[0]
        i, of_i = i[of_i > SLIGHT], of_i[of_i > SLIGHT]
        beyond = np.cumsum(exact.chances(j, self.m, np.array([second]))[0][::-1])[::-1]
        beyond = np.append(beyond, 0.0)  # the chance of the count at a place in j, or a later one
        large = np.zeros(i.size, dtype=bool)
        found, start, stop = np.zeros(i.size), 0, 0
        if self.large is not None and self.m >= 2 * self.large:
            large = (i >= self.large) & (i <= self.n - self.large)
            start, stop = np.searchsorted(j, (self.large, self.m - self.large + 1))
            usual = np.clip(exact.first_where(i[large], j, self._usual), start, stop)
            found[large] = beyond[usual] - beyond[stop]
        small = beyond[0] - np.where(large, beyond[start] - beyond[stop], 0.0)
        most = exact.first_where(i, j, lambda i, j: self._far(i, j) >= self.critical - 0.3)
        if of_i @ np.minimum(small, beyond[most]) > LEFT_OUT:  # surely more than reject
            by_exact = np.searchsorted(j, self._by_exact(i))
            found += beyond[by_exact]  # less those between, which the usual test decides
            found[large] -= beyond[np.clip(by_exact[large], start, stop)] - beyond[stop]
        return float(of_i @ found)

    def of_first(self, rate: np.ndarray | float) -> np.ndarray | float:
        """The first arm's rate that the null takes to this rate of the second."""
        return rate - self.null if self.scale == "diff" else rate / (1.0 + self.null)

    def _far(self, i: np.ndarray, j: np.ndarray) -> np.ndarray:
        return exact.far(i, j, self.arms, self.scale, self.null)

    def _usual(self, i: np.ndarray, j: np.ndarray) -> np.ndarray:
        """Whether the usual test rejects; asked only of large counts."""
        n, m = self.n, self.m
        j = np.clip(j, 1.0, m - 1.0)
        if self.scale == "diff":
            first = i / n * (1.0 - i / n) / (n - 1.0)
            second = j / m * (1.0 - j / m) / (m - 1.0)
            gap = j / m - i / n - self.null
        else:
            first, second = (n - i) / (i * (n - 1.0)), (m - j) / (j * (m - 1.0))
            gap = np.log((j / m) / (i / n)) - math.log1p(self.null)
        df = (first + second) ** 2 / (first**2 / (n - 1.0) + second**2 / (m - 1.0))
        z = gap / np.sqrt(first + second)
        return special.stdtr(df, -z) < self.tail

    def _by_exact(self, i: np.ndarray) -> np.ndarray:
        """For counts of the first arm, that of the second from which the exact test rejects."""
        new = [count for count in i.tolist() if count not in self._found]
        if new:
            counts = np.arange(new[0], new[-1] + 1.0)
            rate = (counts.mean() + 0.5) / (self.n + 1.0)
            few = max(min(self.n, self.m) * min(rate, 1.0 - rate), 0.5)
            whole = self.n * self.m <= exact.WHOLE
            width = WIDEST if whole else NEAR[0] + NEAR[1] / math.sqrt(few)
            edge, some = np.empty(counts.size), counts
            while True:  # wider, for those counts whose edge the width could not tell
                found, unsure = _Edge(self, some, width).found()
                edge[int(some[0] - counts[0]) :][: some.size] = found
                if width >= WIDEST or unsure.sum() < 0.01 * counts.size:
                    break
                some, width = some[unsure.argmax() : some.size - unsure[::-1].argmax()], 2 * width
            self._found |= zip(counts.tolist(), edge.tolist(), strict=True)
            if self.from_control and new[0] == 0.0 and self.null == 0.0:
                self._found[0.0] = self._without_a_lift(int(edge[0]))
        return np.array([self._found[count] for count in i.tolist()])

    def _without_a_lift(self, near: int) -> float:
        """The same where control has no conversion, beside the count found on the lift: the analysis
        then tests the difference, whose ends rank the tables a little differently.
        """

        def rejects(j: int) -> bool:
            counts = Counts(0, self.n, j, self.m)
            return bool(exact.compare(counts, "diff", "greater", 0.0, (self.tail, None)).direction)

        while near <= self.m and not rejects(near):
            near += 1
        while near and rejects(near - 1):
            near -= 1
        return float(near)


class _Edge:
    """The tables near the edge of one side, whose `far` is within a width of the critical value."""

    def __init__(self, side: _OneSide, counts: np.ndarray, width: float) -> None:
        self.side, self.counts, self.width = side, counts, width
        n, m = side.n, side.m
        # All rates that a table near the edge allows, at these counts of the first arm.
        a, b = exact.allowed(int(counts[0]), n)[0], exact.allowed(int(counts[-1]), n)[1]
        j = exact.likely(m, exact.treated(np.array([a, b]), side.scale, side.null))
        first, last = self._places(counts, j)
        c = exact.allowed(int(j[min(first.min(), j.size - 1)]), m)[0]
        d = exact.allowed(int(j[min(last.max(), j.size - 1)]), m)[1]
        low, high = max(a, side.of_first(c)), min(b, side.of_first(d))
        self.rates = exact.line(side.arms, side.scale, side.null, low, max(low, high), FINER)
        # All tables that such rates give.
        likely = exact.likely(n, self.rates)
        self.i = np.arange(min(likely[0], counts[0]), max(likely[-1], counts[-1]) + 1.0)
        self.j = exact.likely(m, exact.treated(self.rates, side.scale, side.null))
        # On the difference with few units, one table is much of the power and its chance can turn
        # at an end of its allowed rates: the grid holds those ends, as the analysis tries them.
        # Elsewhere nearest-rate rounding can pass an end (later.md, rates on the grid).
        self.with_ends = side.scale == "diff" and n * m <= exact.WHOLE
        if self.with_ends:
            of_j = (side.of_first(end) for end in exact.allowed(self.j.astype(int), m))
            ends = np.concatenate([*exact.allowed(self.i.astype(int), n), *of_j])
            ends = ends[(ends > self.rates[0]) & (ends < self.rates[-1])]
            self.rates = np.union1d(self.rates, ends)
        self.first, self.last = self._places(self.i, self.j)
        size = self.last - self.first
        if size.sum() > MOST_TABLES:
            raise _TooMany
        self.rows = np.repeat(np.arange(self.i.size), size)
        within = np.arange(self.rows.size) - np.repeat(np.cumsum(size) - size, size)
        self.places = self.first[self.rows] + within

    def _places(self, i: np.ndarray, j: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The places in j where the tables near the edge begin and end."""
        critical, far = self.side.critical, self.side._far
        ends = critical - self.width, critical + self.width
        return tuple(exact.first_where(i, j, lambda i, j, at=at: far(i, j) >= at) for at in ends)

    def found(self) -> tuple[np.ndarray, np.ndarray]:
        """`_OneSide._by_exact`, and the counts for which the width was not enough to tell."""
        rows, places = self.rows, self.places
        mine = (self.i[rows] >= self.counts[0]) & (self.i[rows] <= self.counts[-1])
        rejected = np.ones(mine.sum(), dtype=bool)
        low, high = self._allowed(self.i[rows[mine]].astype(int), self.j[places[mine]].astype(int))
        # Where the test's two sides of the edge meet, no table is near enough to be ranked.
        for rank, reached in self._ranked() if rows.size else ():
            rejected &= rank[mine] < _least(reached, low, high)
        # From the last table that is not rejected on, all are.
        start = int(self.counts[0] - self.i[0])
        some = slice(start, start + self.counts.size)
        edge, own = self.first[some].copy(), rows[mine] - start
        np.maximum.at(edge, own[~rejected], places[mine][~rejected] + 1)
        beyond = np.append(self.j, self.side.m + 1.0)
        unsure = (edge == self.first[some]) & (edge > 0) | (edge == self.last[some])
        unsure &= self.first[some] < self.j.size
        return beyond[edge], unsure

    def _allowed(self, i: np.ndarray, j: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The places of the first and the last rate of the grid that each table allows."""
        side, ends = self.side, []
        for counts, n in ((i, side.n), (j, side.m)):
            known, back = np.unique(counts, return_inverse=True)
            ends.append([end[back] for end in exact.allowed(known, n)])
        (a, b), (c, d) = ends
        low, high = np.maximum(a, side.of_first(c)), np.minimum(b, side.of_first(d))
        middle = (self.rates[1:] + self.rates[:-1]) / 2.0  # to the nearest rate
        first, last = np.searchsorted(middle, low), np.searchsorted(middle, high)
        if self.with_ends:  # no rate past an end, where the grid holds the end itself
            some = low <= high
            first = np.where(some, np.searchsorted(self.rates, low), first)
            last = np.where(some, np.searchsorted(self.rates, high, side="right") - 1, last)
        return first, np.maximum(first, last)

    def _ranked(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """The tables' ranks in the two orders, and how many ranks each rate lets the test reject."""
        side, i, j = self.side, self.i[self.rows], self.j[self.places]
        ranks = [_ranks(side._far(i, j)), _ranks(self._approximate(i, j))]
        reached = [np.empty(self.rates.size, dtype=int) for _ in ranks]
        limit = (side.tail - exact.UNSEEN) / exact.ROOM
        most = max(TOGETHER, AT_ONCE // max(self.rows.size, 1))
        for some in np.array_split(np.arange(self.rates.size), math.ceil(self.rates.size / most)):
            rates = self.rates[some]
            here = exact.likely(side.n, rates)
            start, stop = (int(at) for at in np.searchsorted(self.i, (here[0], here[-1] + 1.0)))
            of_i = exact.chances(self.i[start:stop], side.n, rates)
            # A count of the second arm that these rates cannot give adds nothing.
            treated = exact.treated(rates, side.scale, side.null)
            there = exact.likely(side.m, treated)
            low, high = (int(at) for at in np.searchsorted(self.j, (there[0], there[-1] + 1.0)))
            of_j = exact.chances(self.j[low:high], side.m, treated)
            beyond = np.pad(np.cumsum(of_j[:, ::-1], axis=1)[:, ::-1], ((0, 0), (0, 1)))
            to = np.clip(self.last[start:stop] - low, 0, high - low)
            surely = np.einsum("ij,ij->i", of_i, beyond[:, to])
            first, last = np.searchsorted(self.rows, (start, stop))
            places = self.places[first:last]
            near = first + np.flatnonzero((places >= low) & (places < high))
            for rank, into in zip(ranks, reached, strict=True):
                tables = near[np.argsort(rank[near], kind="stable")]
                row, place = self.rows[tables] - start, self.places[tables] - low
                step = max(1, AT_ONCE // max(tables.size, 1))
                for at in range(0, some.size, step):
                    part = slice(at, at + step)
                    each = of_i[part][:, row] * of_j[part][:, place]
                    fits = (surely[part, None] + np.cumsum(each, axis=1) < limit).sum(axis=1)
                    into[some[part]] = np.append(rank[tables], rank.size)[fits]
        return list(zip(ranks, reached, strict=True))

    def _approximate(self, i: np.ndarray, j: np.ndarray) -> np.ndarray:
        """The approximate end of each table, by secants from the null; in standard errors."""
        side = self.side
        q, p = (i + 0.5) / (side.n + 1.0), (j + 0.5) / (side.m + 1.0)
        # The search is on the difference itself, or on the logarithm of the ratio of the rates.
        if side.scale == "diff":
            error = np.sqrt(q * (1.0 - q) / side.n + p * (1.0 - p) / side.m)
            start, limit, effect = side.null, 1.0, np.asarray
        else:
            error = np.sqrt((1.0 - q) / (side.n * q) + (1.0 - p) / (side.m * p))
            start, limit, effect = math.log1p(side.null), math.inf, np.expm1
        before = np.full(i.size, start)
        above = side._far(i, j) - side.critical
        at = np.clip(before + above * error, -limit, limit)
        for _ in range(12):
            now = exact.far(i, j, side.arms, side.scale, effect(at)) - side.critical
            slope = np.divide(now - above, at - before, out=-1.0 / error, where=at != before)
            step = np.clip(now / np.minimum(slope, -0.2 / error), -2.0 * error, 2.0 * error)
            before, above, at = at, now, np.clip(at - step, -limit, limit)
            if (abs(step) <= 1e-12 * error).all():
                break
        return at / np.median(error)


def _ranks(values: np.ndarray) -> np.ndarray:
    """Each value's rank from the largest, equal ones together."""
    order = np.argsort(-values, kind="stable")
    new = -np.diff(values[order]) > 1e-8 * (1.0 + abs(values[order[1:]]))
    rank = np.empty(values.size, dtype=int)
    rank[order] = np.append(0, np.cumsum(new))[: values.size]
    return rank


def _least(values: np.ndarray, first: np.ndarray, last: np.ndarray) -> np.ndarray:
    """The least of the values between two places, both included, for many such pairs."""
    levels = [values]  # each holds the least of twice as many in a row
    while (half := 1 << (len(levels) - 1)) < values.size:
        after = np.append(levels[-1][half:], np.full(half, values.max()))
        levels.append(np.minimum(levels[-1], after))
    level = np.log2(last - first + 1).astype(int)
    table = np.array(levels)
    return np.minimum(table[level, first], table[level, last + 1 - (1 << level)])


# One plan


class _CountedPlan:
    """A conversion's plan at its sizes: by formula where the counts are surely large."""

    def __init__(self, arms: SizedPlan) -> None:
        self.arms, self.model = arms, arms.model
        test = arms.model.test
        n_c, n_t = self.sizes = tuple(map(int, arms.analysed))
        self.large = None
        if self.model.counted == "auto":
            self.large = max(DENSE[0], math.ceil(DENSE[1] * critical(test.tail, None) ** 4))
        self.answers = exact.resolves(Counts(0, n_c, 0, n_t), test.tail)
        back = replace(test, null=exact.turned(test.null, test.scale))
        self.greater = _OneSide(n_c, n_t, test, self.large, from_control=True)
        self.less = _OneSide(n_t, n_c, back, self.large, from_control=False)

    def treated(self, shift: Shift) -> float:
        """Treatment's true rate."""
        return min(1.0, math.exp(math.log(self.model.average) + shift.log_ratio))

    def by_formula(self, rate: float) -> bool:
        """Whether all four counts are almost surely large, with treatment at this rate."""
        if self.large is None:
            return False
        rates = self.model.average, rate
        return (
            sum(_chance_small(n, p, self.large) for n, p in zip(self.sizes, rates, strict=True))
            <= RARE
        )

    def power(self, shift: Shift) -> Power:
        """The power against one shift."""
        average, rate = self.model.average, self.treated(shift)
        if self.by_formula(rate):
            return Power(self.arms.power(shift), "asymptotic")
        if not self.answers:
            raise _Unanswered
        side = self.model.test.side
        found = 0.0 if side == "less" else self.greater.chance(average, rate)
        found += 0.0 if side == "greater" else self.less.chance(rate, average)
        return Power(min(1.0, found), "exact")

    def check(self) -> None:
        """Refuse sizes and levels that the exact test, asked for by name, cannot serve."""
        if self.model.counted == "exact" and not self.answers:
            refuse_level(self)


def _chance_small(n: int, p: float, large: int) -> float:
    """The chance that an arm has too few of either outcome for the usual test."""
    if n < 2 * large:
        return 1.0
    # P(X < large) for the units that convert, and for those that do not.
    return float(
        special.betainc(n - large + 1, large, 1.0 - p) + special.betainc(n - large + 1, large, p)
    )


def _by_estimate(model: PlannedTest) -> str:
    """The route around the exact test: the same rate, planned as a mean."""
    spread = math.sqrt(model.average * (1.0 - model.average))
    return f"incr.Baseline.mean({model.average:g}, {spread:.6g})"


def refuse_level(plan: _CountedPlan) -> NoReturn:
    """Refuse what the exact test has no answer for."""
    units, model = max(plan.sizes), plan.model
    route = f"{_by_estimate(model)}, for metrics=[incr.mean(...)]"
    if units > exact.MOST_UNITS:
        reason = "the exact test serves at most a thousand million units in an arm"
        most = {"most_units": exact.MOST_UNITS}
        refuse("out_of_range", field="units", value=units, route=route, reason=reason, details=most)
    if plan.answers:
        reason = f"with {units} units in an arm too many counts would have to be summed"
        most = {"most_tables": MOST_TABLES}
        refuse("out_of_range", field="units", value=units, route=route, reason=reason, details=most)
    route = f"alpha=<a larger level> or {route}"
    reason = "the exact test cannot resolve a level this strict"
    refuse("out_of_range", field="alpha", value=model.test.level, route=route, reason=reason)


def power(arms: SizedPlan, shift: Shift) -> Power:
    """The power of a conversion's plan against one shift."""
    plan = _CountedPlan(arms)
    plan.check()
    try:
        return plan.power(shift)
    except _Unanswered:
        refuse_level(plan)


# The smallest effect


def smallest_effect(arms: SizedPlan) -> tuple[float, Power]:
    """The lift nearest the null with the power asked for, and that power.

    At fixed sizes a larger effect is found more often, so halving finds it.
    """
    plan, effects = _CountedPlan(arms), Effects(arms)
    plan.check()
    target, uptake = arms.model.target, arms.model.uptake

    def power_at(lift: float) -> Power:
        try:
            return plan.power(arms.model.shift(lift))
        except _Unanswered:
            refuse_level(plan)

    without, farthest = effects.nearest, effects.farthest()
    tries = [farthest]
    with contextlib.suppress(NoEffect):
        near = effects.smallest()[0]  # by formula, which is right where it plans the counts
        if plan.by_formula(plan.treated(arms.model.shift(near))):
            return near, power_at(near)
        beside = (without + part * (near - without) for part in (0.9, 1.1))
        tries = [one for one in beside if abs(one) < abs(farthest)] + tries
    if (found := power_at(without)).power >= target:
        effects.check_null(found.power)
        return without, found
    for lift in tries:
        if (found := power_at(lift)).power >= target:
            break
        without = lift
    else:
        effects.refuse("unattainable", reached=found.power)
    while abs(lift - without) > CLOSE * (1.0 + abs(lift)):
        middle = (math.log1p(without * uptake) + math.log1p(lift * uptake)) / 2.0
        middle = math.expm1(middle) / uptake
        if (tried := power_at(middle)).power >= target:
            lift, found = middle, tried
        else:
            without = middle
    return lift, found


# The sample size


def smallest_size(
    model: PlannedTest, lift: float, shift: Shift
) -> tuple[SizedPlan, Power, str | None] | None:
    """A size with the power that the NEXT sizes have too, its power, and its `set_by`.

    It is the first such size from where halving crossed the power: where the power wavers, a shorter
    one can lie before a size that lacks it. A run may be shorter where the sizes after it have no
    answer; the exact test asked for by name is refused there. None when no arms small enough to find
    have it.
    """

    def arms(n: int) -> SizedPlan:
        return SizedPlan(model, model.control_beside(n), n)

    @cache
    def found(n: int) -> Power | None:
        """The power; None where the exact test has no answer."""
        with contextlib.suppress(_Unanswered):
            return _CountedPlan(arms(n)).power(shift)
        return None

    def enough(n: int) -> bool:
        return found(n) is not None and found(n).power >= model.target

    def answered(n: int) -> bool:
        """Whether the size has a power at all; the exact test by name is refused where not."""
        if found(n) is None and model.counted == "exact":
            refuse_level(_CountedPlan(arms(n)))
        return found(n) is not None

    def crossing(low: int, high: int) -> int | None:
        """A size with the power right after one without, sought from `high` on and above `low`."""
        while True:
            # The last size the exact test serves comes before any beyond it.
            high = min(high, last if low < last else MOST_ASSIGNED)
            if enough(high):
                break
            answered(high)
            if high >= MOST_ASSIGNED:
                return None
            low, high = high, _onward(found(high), model, high)
        halve = False
        while high - low > 1:
            middle = (low + high) // 2
            if low < model.least:
                middle = _onward(found(high), model, high)
            elif not halve and found(low) is not None:
                middle = _between(found(low).power, found(high).power, model.target, low, high)
            halve = not halve
            middle = min(max(middle, low + 1), high - 1)
            low, high = (low, middle) if enough(middle) else (middle, high)
        return high

    _CountedPlan(arms(model.least)).check()
    last = _last_served(model)
    low = crossing(model.least - 1, max(_start(model, lift, shift), model.least))
    # Lattices of counts lift one size and let the next fall: up to the first with a run behind it.
    # No such run ends before the crossing. A run is asked from its end back: one answered without
    # the power moves it past that size, as fewer units have an answer too, up to `last`.
    high = low
    while low is not None and high <= low + NEXT and high <= MOST_ASSIGNED:
        end = min(low + NEXT, MOST_ASSIGNED)
        back = next((n for n in range(end, high, -1) if not enough(n)), high)
        if high < back <= last and found(back) is not None:
            low = high = back + 1
        elif enough(high):
            high += 1
        elif answered(high):
            low = high = high + 1
        elif high > low:
            break
        else:  # no size up to here will do: from where counts are large the formula answers
            low = high = crossing(high, 2 * high)
    if low is None:
        return None
    high = low
    # More units than the test takes give a result only once every count is large.
    if high > model.least and found(high - 1) is None:
        return arms(high), found(high), "counts"
    return arms(high), found(high), None


def _last_served(model: PlannedTest) -> int:
    """The largest size of treatment at which neither arm is too large for the exact test."""
    most = exact.MOST_UNITS / model.eligible
    n = max(model.least, math.floor(most * min(1.0, model.share / (1.0 - model.share))))
    while n > model.least and max(SizedPlan(model, model.control_beside(n), n).analysed) > (
        exact.MOST_UNITS
    ):
        n -= 1
    return n


def _between(below: float, above: float, target: float, low: int, high: int) -> int:
    """The size where the target lies on the line between two powers' scores in the root of it."""
    first, last, goal = (
        float(special.ndtri(min(max(p, 1e-9), 1.0 - 1e-9))) for p in (below, above, target)
    )
    share = (goal - first) / (last - first) if last > first else 0.5
    return round((math.sqrt(low) + share * (math.sqrt(high) - math.sqrt(low))) ** 2)


def _onward(found: Power | None, model: PlannedTest, n: int) -> int:
    """The size where the power would be the target's if its score rose with the root of the size."""
    if found is None:
        return 2 * n
    beyond, goal = critical(model.test.tail, None), float(special.ndtri(model.target))
    now = float(special.ndtri(min(max(found.power, 1e-9), 1.0 - 1e-9))) + beyond
    step = ((goal + beyond) / max(now, 0.1)) ** 2
    return math.ceil(n * min(max(step * (1.02 if step > 1.0 else 0.98), 0.25), 5.0))


def _start(model: PlannedTest, lift: float, shift: Shift) -> int:
    """The closed form's size at the two rates, without the test's smaller refinements."""
    beyond, goal = critical(model.test.tail, None), float(special.ndtri(model.target))
    average = model.average
    treated = min(average * (1.0 + lift * model.uptake), 1.0 - 1e-9)
    share = model.share
    spread = (1.0 - treated) / treated + (1.0 - average) / average * share / (1.0 - share)
    size = max(beyond + goal, 0.5) ** 2 * spread / shift.distance**2 / model.eligible
    return math.ceil(min(size, 2.0 * MOST_ASSIGNED))
