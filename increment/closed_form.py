"""Power by formula: how likely the analysis is to reject, and the smallest size or effect for which
that is likely enough.

A plan compares two arms' means by their logarithms or, for a margin on the difference, by their
difference. The analysis tests a log ratio with Welch's t over units and Student's t over clusters,
and a difference with Welch's t. An increase multiplies the spread of a mean too, and
a decrease leaves it, whichever needs more units; a rate has the variance of its own value. Section
numbers are those of docs/development/methods/planning.md.
"""

import math
import struct
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from typing import NamedTuple, NoReturn

import numpy as np
from scipy import special

from increment.cells import Test
from increment.compare import UNRELIABLE
from increment.metrics import MOST_LIFT
from increment.numerics import LOG_LARGEST, critical, welch_df

MOST_UNITS = 10**12  # in an arm: nothing larger is planned
SMALL_ARM = 30  # below this many units, what an arm's sample variance can be moves Welch's test

# Why no effect is the answer: the words of `NoEffect.reason`.
NO_EFFECT = {
    "at_or_below_null_power": "the test rejects this often when nothing changed",
    "unattainable": "no effect in this direction is found that often by arms this small",
    "unreliable_lift": "the lift would be too noisy for the analysis to report",
}


class NoEffect(Exception):
    """No effect answers the question; `details` holds the numbers behind the reason."""

    def __init__(self, reason: str, **details: object) -> None:
        super().__init__(reason)
        self.reason, self.details = reason, details


class Shift(NamedTuple):
    """Where treatment's mean lies, from control's and from the null."""

    log_ratio: float  # from control's mean
    distance: float  # from the null, on the test's scale over control's mean; its sign is the side


@dataclass(frozen=True, slots=True, kw_only=True)
class PlannedTest:
    """One planned test before its sizes are known, as plain numbers."""

    average: float  # control's mean
    variance: float  # per unit, after the covariate, the absorbed factor and the clusters
    rate: bool  # a share of units, so at most 1
    uptake: float = 1.0  # the share of assigned units the lift acts on
    eligible: float = 1.0  # the share of assigned units that are analysed
    cluster_size: float = 1.0  # assigned units in a cluster; 1: units were assigned
    taking_part: float = 1.0  # the share of clusters with an analysed unit
    guarded: bool = False  # whether the analysis withholds a lift with a large error (§2.4)
    counted: str | None = None
    # How a rate is decided from its counts: "auto" by the count rule, "exact" always by the exact
    # test; None: by the estimate and its error, as everything else
    test: Test  # its null is on its own scale, a lift or a difference; `null_lift` is it as a lift
    target: float = 0.8  # the power asked for
    share: float = 0.5  # treatment's, of the two arms
    fewest: int = 2  # analysed units an arm needs
    chance: Callable[["SizedPlan", Shift], float] | None = None
    # The chance to reject at any of a plan's looks; None: one test at the end. The searches need it
    # to rise with the arms, and as the shift moves away from the null
    rising: bool = False
    # Whether a larger decrease is always easier to find. By the log ratio it is not: past
    # `Effects.peak` its own error grows faster than the effect
    moves: bool = (
        False  # whether an arm's error follows its observed mean, as a mean's and ratio's do
    )
    welch: bool = False  # the analysis is Welch's t over units, which its power counts

    @property
    def null_lift(self) -> float:
        """The null as a lift over all assigned units."""
        if self.test.scale == "diff":
            return lift_of(self.test.null, self.average)
        return self.test.null

    @property
    def least(self) -> int:
        """The fewest units an arm may be assigned."""
        return math.ceil(self.fewest / self.eligible)

    def control_beside(self, n_treatment: int) -> int:
        """Control's units for treatment's, in the planned shares."""
        return max(self.least, _up(n_treatment * (1.0 - self.share) / self.share))

    def treatment_beside(self, n_control: int) -> int:
        """Treatment's units for control's, in the planned shares."""
        return max(self.least, _up(n_control * self.share / (1.0 - self.share)))

    def shift(self, lift: float) -> Shift | None:
        """Where a lift among the units that take up puts treatment; None for a rate above 1."""
        effect = lift * self.uptake
        null = self.null_lift
        if self.test.scale == "diff":
            distance = effect - null
        else:
            # One logarithm: the difference of two loses an effect right beside the null (§2.1).
            beyond = (effect - null) / (1.0 + null)
            if math.isfinite(beyond) and beyond > -1.0:
                distance = math.log1p(beyond)
            else:
                distance = math.log1p(effect) - math.log1p(null)
        return self.bounded(Shift(math.log1p(effect), distance), self.treated_rate(lift))

    def treated_rate(self, lift: float, null: float = 0.0) -> Fraction:
        """Treatment's mean in decimals as written, so that +25% on 0.8 is exactly 1 (§3.2)."""
        average = _written(self.average) * (1 + _written(null))
        return average * (1 + _written(lift) * _written(self.uptake))

    def bounded(self, shift: Shift, mean: Fraction) -> Shift | None:
        """The shift, kept at a rate of 1 where rounding would pass it; None above."""
        if not self.rate:
            return shift
        if mean > 1:
            return None
        highest = -math.log(self.average)
        return shift._replace(log_ratio=highest if mean == 1 else min(shift.log_ratio, highest))


def _up(units: float) -> int:
    """The next whole number, where 400 and a rounding error is 400."""
    return math.ceil(round(units, 6))


def _written(value: float) -> Fraction:
    """A float's shortest decimal as an exact number: 0.1 is 1/10."""
    return Fraction(repr(float(value)))


def lift_of(diff: float, average: float) -> float:
    """A difference from the average as a lift, never above it: +0.4 on a rate of 0.6 is still 1."""
    exact = _written(diff) / _written(average)
    lift = float(exact)
    return lift if _written(lift) <= exact else math.nextafter(lift, -math.inf)


def _log_complement(log_share: float) -> float:
    """ln(1 - e^x) for x at most 0."""
    if log_share == 0.0:
        return -math.inf
    if log_share < -math.log(2.0):
        return math.log1p(-math.exp(log_share))
    return math.log(-math.expm1(log_share))


@dataclass(frozen=True, slots=True)
class SizedPlan:
    """A plan at its sizes."""

    model: PlannedTest
    n_control: int  # assigned units
    n_treatment: int

    @property
    def analysed(self) -> tuple[float, float]:
        """The units analysed in control and in treatment; whole where counts decide."""
        share = self.model.eligible
        found = self.n_control * share, self.n_treatment * share
        if self.model.counted and share != 1.0:
            return round(found[0]), round(found[1])
        return found

    @property
    def clusters(self) -> tuple[int, int] | None:
        """The clusters assigned to control and to treatment."""
        size = self.model.cluster_size
        if size <= 1.0:
            return None
        return math.ceil(self.n_control / size), math.ceil(self.n_treatment / size)

    @property
    def units(self) -> tuple[float, float]:
        """The independent units of control and treatment: analysed clusters, or else units."""
        if self.clusters is None:
            return self.analysed
        control, treatment = (_whole(count, self.model.taking_part) for count in self.clusters)
        return control, treatment

    @property
    def df(self) -> int | None:
        """The degrees of freedom of a lift's test: one less than the smaller arm's clusters."""
        if self.clusters is None:
            return None
        return int(min(self.units)) - 1

    def away(self, shift: Shift) -> float:
        """How many standard errors the effect lies from the null, with its side as the sign."""
        if shift.distance == 0.0:
            return 0.0
        size = math.log(abs(shift.distance)) - self.log_variance(shift.log_ratio) / 2.0
        return math.copysign(math.exp(size) if size < LOG_LARGEST else math.inf, shift.distance)

    def power(self, shift: Shift) -> float:
        """The chance that the test rejects."""
        if self.model.chance is not None:
            return self.model.chance(self, shift)
        away, test = self.away(shift), self.model.test
        if test.scale == "diff":
            return self._welch(shift, away if test.side == "greater" else -away)
        if self.model.moves:
            away = self._at_the_edge(shift, away)
        if not (self.model.welch and away) or math.isinf(away):
            return chance(away, test, self.df) if away else test.level
        sides = {"two-sided": (away, -away), "greater": (away,), "less": (-away,)}[test.side]
        return min(1.0, sum(self._welch(shift, one) for one in sides))

    def _terms(self, shift: Shift) -> tuple[tuple[float, float], tuple[float, float]]:
        """Treatment's and control's parts of the estimate's variance over the larger one, so that
        they stay in float range, with their units. Degrees of freedom and chances depend only on
        their ratio."""
        logs = self.log_variances(shift.log_ratio)
        top = max(logs)
        control, treatment = (math.exp(one - top) for one in logs)
        units_c, units_t = self.units
        return (treatment, control), (units_t, units_c)

    def _welch(self, shift: Shift, away: float) -> float:
        """The chance of Welch's test with the truth `away` standard errors beyond the null, on the
        test's side."""
        terms = self._terms(shift)
        return welch_chance(away * math.sqrt(sum(terms[0])), *terms, self.model.test.tail)

    def _at_the_edge(self, shift: Shift, away: float) -> float:
        """`away` where it is less by the error that the analysis has when it just rejects.

        That error comes from the means observed, and at the edge of rejecting the effect is seen
        smaller than it is: a small treatment arm that falls short has a larger error than planned.
        """
        (treatment, control), units = self._terms(shift)
        df = planned_df((treatment, control), units) if self.model.welch else self.df
        beyond = critical(self.model.test.tail, df)
        if not beyond < abs(away) < math.inf:
            return away
        log_control, log_treatment = self.log_variances(shift.log_ratio)
        log_variance = self.log_variance(shift.log_ratio)
        share_c = math.exp(log_control - log_variance)
        share_t = math.exp(log_treatment - log_variance)
        full, sign = abs(shift.distance), math.copysign(1.0, shift.distance)

        def error(short: float) -> float:  # when the effect is seen this much smaller than it is
            log_sum = np.logaddexp(
                log_treatment + 2.0 * sign * short * share_t,
                log_control - 2.0 * sign * short * share_c,
            )
            half = float(log_sum) / 2.0
            return math.exp(half) if half < LOG_LARGEST else math.inf

        low, high = 0.0, full  # the shortfall at which the effect seen is `beyond` errors
        for _ in range(50):
            middle = (low + high) / 2.0
            low, high = (low, middle) if full - middle < beyond * error(middle) else (middle, high)
        return math.copysign(min(abs(away), beyond + abs(away) * low / full), away)

    def log_variance(self, log_ratio: float) -> float:
        """The logarithm of the variance of the estimate over control's mean (§2.1 step 3)."""
        return float(np.logaddexp(*self.log_variances(log_ratio)))

    def log_variances(self, log_ratio: float) -> tuple[float, float]:
        """The logarithms of what control and treatment add to it."""
        model = self.model
        control, treatment = map(math.log, self.analysed)
        unit = math.log(model.variance) - 2.0 * math.log(model.average)
        if model.rate:
            log_rate = math.log(model.average) + log_ratio
            spread = _log_complement(log_rate) - log_ratio - math.log1p(-model.average)
        else:
            spread = _spread(log_ratio)
        if model.test.scale == "diff":  # treatment's own spread, not that over its own mean
            spread += 2.0 * log_ratio
        return unit - control, unit + spread - treatment

    def reported(self, shift: Shift) -> bool:
        """Whether the analysis would report the lift (§2.4)."""
        return not self.model.guarded or self.error(shift) < UNRELIABLE

    def error(self, shift: Shift) -> float:
        """The standard error of the estimate over control's mean: of the log ratio by logarithms."""
        half = self.log_variance(shift.log_ratio) / 2.0
        return math.exp(half) if half < LOG_LARGEST else math.inf


def _spread(log_ratio: float) -> float:
    """The log variance of treatment's values over their squared mean, less that of control's.

    A lift that multiplies every value leaves it as it is. Were the same amount added to each, it
    would fall; a decrease is planned so, as that needs more units.
    """
    return max(0.0, -2.0 * log_ratio)


def _whole(clusters: int, taking_part: float) -> int:
    """The clusters with an analysed unit; a product within rounding of a whole number is one."""
    exact = clusters * taking_part
    near = round(exact)
    rounding = math.ulp(exact) + clusters * math.ulp(taking_part)
    rounding += taking_part * math.ulp(float(clusters))
    return near if abs(exact - near) <= rounding else math.floor(exact)


def chance(away: float, test: Test, df: float | None) -> float:
    """The chance to reject when the estimate lies `away` standard errors from the null (§2.1)."""
    sides = {"two-sided": (away, -away), "greater": (away,), "less": (-away,)}[test.side]
    if math.isinf(away):
        return 1.0 if max(sides) > 0.0 else 0.0
    beyond = critical(test.tail, df)
    if df is None:
        return min(1.0, sum(float(special.ndtr(one - beyond)) for one in sides))
    return min(1.0, sum(_student_tail(beyond, df, one) for one in sides))


def planned_df(terms: tuple[float, float], units: tuple[float, float]) -> float:
    """Welch's degrees of freedom of the planned terms: treatment's and control's parts of the
    variance, and their units."""
    (a, b), (u_t, u_c) = terms, units
    return welch_df(math.sqrt(a), u_t - 1, math.sqrt(b), u_c - 1)


def welch_chance(
    gap: float, terms: tuple[float, float], units: tuple[float, float], tail: float
) -> float:
    """The chance that Welch's one-sided test rejects with the truth `gap` beyond the null, on its
    side.

    `terms` are treatment's and control's parts of the estimate's variance, in the units of `gap`
    squared, and `units` their independent units. A small arm's sample variance is summed over, as
    the test's error and degrees of freedom move with it.
    """
    (a, b), (u_t, u_c) = terms, units
    error = math.sqrt(a + b)
    if min(units) >= SMALL_ARM:
        df = planned_df(terms, units)
        return chance(gap / error, Test(tail, "greater"), df)
    critical(tail, min(units) - 1)  # refuses a level that no quantile serves
    x, w_x = _variances(u_t)
    y, w_y = _variances(u_c)
    a_x, b_y = a / (a + b) * x[:, None], b / (a + b) * y[None, :]
    df = (a_x + b_y) ** 2 / (a_x**2 / (u_t - 1) + b_y**2 / (u_c - 1))
    reach = gap / error + special.stdtrit(df, tail) * np.sqrt(a_x + b_y)
    return min(1.0, float(w_x @ special.ndtr(reach) @ w_y))


@lru_cache(maxsize=8)
def _variances(units: float) -> tuple[np.ndarray, np.ndarray]:
    """What an arm's sample variance over its truth can be, and the chance of each value."""
    if units >= SMALL_ARM:
        return np.ones(1), np.ones(1)
    nodes, weights = special.roots_genlaguerre(60, (units - 1) / 2 - 1)
    return 2.0 * nodes / (units - 1), weights / weights.sum()


def _student_tail(beyond: float, df: float, away: float) -> float:
    """P(T > beyond) for Student's t with its centre `away` standard errors from 0.

    T is a Normal over an estimated error. The mean over one of the two is taken of the chance the
    other leaves, whichever is smoother. SciPy's own function is far off at one or two degrees of
    freedom and a strict level (§12.1).
    """
    if beyond > math.sqrt(2.0 * df):

        def rejecting(z: np.ndarray) -> np.ndarray:
            least = df * ((z + away) / beyond) ** 2
            return -z * z / 2.0 + np.log(special.chdtr(df, least))

        low = max(-away, -40.0)
        found = _log_integral(rejecting, low, low + 80.0)
        return math.exp(min(found - math.log(2.0 * math.pi) / 2.0, 0.0))

    def spread(u: np.ndarray) -> np.ndarray:  # of the logarithm of the error, but for a constant
        return -(df / 2.0) * (np.expm1(2.0 * u) - 2.0 * u)

    def rejecting_beside(u: np.ndarray) -> np.ndarray:
        return spread(u) + special.log_ndtr(away - beyond * np.exp(u))

    low = min(math.log(1.0 / max(beyond, 1e-300)), 0.0) - 60.0
    found = _log_integral(rejecting_beside, low, 3.0) - _log_integral(spread, low, 3.0)
    return math.exp(min(found, 0.0))


@np.errstate(divide="ignore")
def _log_integral(
    log_density: Callable[[np.ndarray], np.ndarray], low: float, high: float
) -> float:
    """The logarithm of the integral of a density with one peak: narrowed to it, then Gauss's rule."""
    places = np.linspace(0.0, 1.0, 401)
    for _ in range(6):
        at = low + (high - low) * places
        found = log_density(at)
        kept = np.flatnonzero(found >= found.max() - 45.0)
        low, high = at[max(kept[0] - 1, 0)], at[min(kept[-1] + 1, 400)]
        if len(kept) > 200:
            break
    nodes, weights = _gauss()
    found = log_density(low + (high - low) * (nodes + 1.0) / 2.0)
    return float(special.logsumexp(found, b=weights)) + math.log((high - low) / 2.0)


@lru_cache(maxsize=1)
def _gauss() -> tuple[np.ndarray, np.ndarray]:
    return special.roots_legendre(160)


# The smallest size (§2.2)


def smallest_size(model: PlannedTest, shift: Shift) -> SizedPlan | None:
    """The fewest units with the power asked for and a lift the analysis reports; None: none have.

    Both improve as the arms grow, so the first size that passes ends the search.
    """

    def arms(n_treatment: int) -> SizedPlan:
        return SizedPlan(model, model.control_beside(n_treatment), n_treatment)

    def enough(n_treatment: int) -> bool:
        found = arms(n_treatment)
        if found.df is not None and found.df < 1:
            return False
        return found.power(shift) >= model.target and found.reported(shift)

    most = math.floor(MOST_UNITS * min(model.share, 1.0 - model.share))
    reach = abs(critical(model.test.tail, None) + float(special.ndtri(model.target)))
    unit = SizedPlan(model, 1, 1).log_variance(shift.log_ratio) - math.log(max(model.share, 0.5))
    guess = unit + 2.0 * (math.log(max(reach, 1e-3)) - math.log(abs(shift.distance)))
    start = min(max(int(math.exp(min(guess, 50.0))), model.least), most)
    found = first_whole(enough, start, model.least, most)
    return None if found is None else arms(found)


def first_whole(ok: Callable[[int], bool], start: int, least: int, most: int) -> int | None:
    """The first whole number that passes, when all after it do; doubling steps, then halving."""
    fails, passes, step, at = least - 1, None, 1, start
    while passes is None or passes - fails > 1:
        if ok(at):
            passes = at
        else:
            fails = at
        if passes is None:
            if fails >= most:
                return None
            at = min(most, fails + step)
        elif fails < least:
            at = max(least, passes - step)
        else:
            at = (fails + passes) // 2
        step *= 2
    return passes


# The smallest effect (§2.3)


class Effects:
    """The lifts that arms can be asked to find, from the null outwards."""

    def __init__(self, arms: SizedPlan) -> None:
        self.arms, self.model = arms, arms.model
        model = arms.model
        self.sign = -1 if model.test.side == "less" else 1
        # The null as a lift among the units that take up; a decrease of all there is comes nearest
        # to a null below everything that so little uptake can reach.
        self.nearest = max(model.null_lift / model.uptake, math.nextafter(-1.0, 0.0))
        if self.nearest > MOST_LIFT or (self.sign < 0 and model.null_lift <= -model.uptake):
            self.refuse("unattainable")

    def power(self, lift: float) -> float:
        """The power against a lift that treatment can have."""
        return self.arms.power(self.model.shift(lift))

    def smallest(self) -> tuple[float, float]:
        """The first lift found as often as asked and reported by the analysis, and its power."""
        lift = self.nearest
        if (found := self.power(lift)) >= self.model.target:
            self.check_null(found)
        else:
            lift = first_float(lift, self._best(), lambda one: self.power(one) >= self.model.target)
        shift = self.model.shift(lift)
        if not self.arms.reported(shift):  # nor is a larger one: no error falls as the lift grows
            self.refuse("unreliable_lift", error=self.arms.error(shift))
        return lift, self.power(lift)

    def check_null(self, reached: float) -> None:
        """Refuse when the null itself is rejected as often as asked."""
        if self.nearest == self.model.null_lift / self.model.uptake:
            self.refuse("at_or_below_null_power", reached=reached)

    def farthest(self) -> float:
        """The last lift that is tried."""
        if self.sign < 0:
            return math.nextafter(-1.0, 0.0)
        if not self.model.rate:
            return MOST_LIFT
        return first_float(MOST_LIFT, self.nearest, lambda one: self.model.shift(one) is not None)

    def peak(self) -> float:
        """The log distance at which a decrease is easiest to find: beyond, noise grows faster.

        Along a distance d the variance is A e^(rd) + B, and the peak d solves
        e^(rd) (rd - 2) = 2 B / A (§2.3.1), by Lambert's W. Above control's own mean the variance of
        a mean is constant, so the peak is not there.
        """
        if self.model.rising:
            return math.inf
        control, treatment = map(math.log, self.arms.analysed)
        log_null = math.log1p(self.model.null_lift)
        if not self.model.rate:
            log_ratio = treatment - control + 2.0 * log_null
            found = (2.0 + float(special.wrightomega(log_ratio + math.log(2.0) - 2.0))) / 2.0
            return max(found, log_null)
        log_average = math.log(self.model.average)
        gap = math.log1p(-self.model.average) + treatment - log_average - control
        log_rate = log_average + log_null
        if gap > 0.0:
            log_ratio = log_rate + gap + _log_complement(-gap)
            return 2.0 + float(special.wrightomega(log_ratio + math.log(2.0) - 2.0))
        return 2.0 + float(special.lambertw(2.0 * math.exp(log_rate - 2.0) * math.expm1(gap)).real)

    def _best(self) -> float:
        """The lift found most often, refused when that is not often enough (§2.3 step 3)."""
        best = self.farthest()
        model = self.model
        if self.sign < 0 and (peak := self.peak()) < math.inf:
            # past the peak a larger decrease is harder to find
            at_peak = math.expm1(math.log1p(model.null_lift) - peak) / model.uptake
            best = max(best, at_peak)
        elif model.test.scale == "diff" and not model.rate and model.null_lift < -1.0:
            # An increase multiplies treatment's spread: past 1 + L = (b / a) / (-null_lift - 1),
            # with a and b the two terms at no effect, a larger one is harder to find.
            control, treatment = self.arms.analysed
            turn = treatment / control / (-model.null_lift - 1.0) - 1.0
            best = min(best, max(turn, 0.0))
            # A look leaves skewed units out, more as the spread changes: its peak is then not there.
            if model.chance is not None and self.power(best) < model.target:
                best = self._highest()
        if (most := self.power(best)) < self.model.target:
            self.refuse("unattainable", reached=most)
        return best

    def _highest(self) -> float:
        """An increase with the power asked for, else the one found with the most."""
        low, high = 0.0, math.log1p(self.farthest())
        # Whole units left out make small steps in the power: a coarse grid finds its one hump, and
        # finer ones around the best point climb it to within such a step.
        for _ in range(4):
            tried = np.expm1(np.linspace(low, high, 17)).tolist()
            powers = [self.power(lift) for lift in tried]
            passing = (at for at, power in enumerate(powers) if power >= self.model.target)
            at = next(passing, int(np.argmax(powers)))
            if powers[at] >= self.model.target:
                break
            low, high = math.log1p(tried[max(at - 1, 0)]), math.log1p(tried[min(at + 1, 16)])
        return tried[at]

    def refuse(self, reason: str, **details: object) -> NoReturn:
        """Say that no effect is the answer."""
        raise NoEffect(reason, **details)


def first_float(fails: float, passes: float, ok: Callable[[float], bool]) -> float:
    """The float nearest to `fails` that passes, when all from it to `passes` do."""
    low, high = _ordinal(fails), _ordinal(passes)
    while abs(high - low) > 1:
        middle = low + (high - low) // 2
        if ok(_float_at(middle)):
            high = middle
        else:
            low = middle
    return _float_at(high)


def _ordinal(value: float) -> int:
    """The place of a float among all floats, 0 for zero."""
    place = struct.unpack("<q", struct.pack("<d", abs(value)))[0]
    return -place if value < 0.0 else place


def _float_at(place: int) -> float:
    return math.copysign(struct.unpack("<d", struct.pack("<q", abs(place)))[0], place)
