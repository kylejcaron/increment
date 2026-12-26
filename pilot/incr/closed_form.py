"""Power by formula: how likely the analysis is to reject, and the smallest size or effect for which
that is likely enough.

A plan compares the logarithms of two arms' means. The estimate is Normal around the true log ratio,
or Student over clusters. A mean keeps control's variance in treatment; a rate has the variance of
its own value there. Section numbers are those of pilot/features/planning/method.md.
"""

import math
import struct
import sys
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from typing import NamedTuple, NoReturn

import numpy as np
from scipy import special

from incr.cells import Test
from incr.compare import UNRELIABLE
from incr.numerics import LOG_LARGEST, critical

LARGEST = sys.float_info.max

# Why no effect is the answer: the words of `NoEffect.reason`.
NO_EFFECT = {
    "at_or_below_null_power": "the test rejects this often when nothing changed",
    "unattainable": "no effect in this direction is found that often by arms this small",
    "unrepresentable": "the lift that would be found that often has no number",
    "numerical_resolution": "the answer cannot be told from the null in floating point",
    "unreliable_lift": "the lift would be too noisy for the analysis to report",
}


class NoEffect(Exception):
    """No effect answers the question; `details` holds the numbers behind the reason."""

    def __init__(self, reason: str, **details: object) -> None:
        super().__init__(reason)
        self.reason, self.details = reason, details


class Shift(NamedTuple):
    """Where treatment's mean lies, on the log scale."""

    log_ratio: float  # from control's mean
    distance: float  # from the null's; its sign is the side


@dataclass(frozen=True, slots=True, kw_only=True)
class Model:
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
    test: Test  # its null is a lift over all assigned units
    target: float = 0.8  # the power asked for
    share: float = 0.5  # treatment's, of the two arms
    fewest: int = 2  # analysed units an arm needs
    chance: Callable[["Arms", Shift], float] | None = None
    # The chance to reject at any of a plan's looks; None: one test at the end. The searches need it
    # to rise with the arms, and as the shift moves away from the null
    rising: bool = False
    # Whether a larger decrease is always easier to find. By the log ratio it is not: past
    # `Effects.peak` its own error grows faster than the effect

    @property
    def least(self) -> int:
        """The fewest units an arm may be assigned."""
        return math.ceil(self.fewest / self.eligible)

    def control_beside(self, n_treatment: int) -> int:
        """Control's units for treatment's, in the planned shares."""
        return max(self.least, math.ceil(n_treatment * (1.0 - self.share) / self.share))

    def treatment_beside(self, n_control: int) -> int:
        """Treatment's units for control's, in the planned shares."""
        return max(self.least, math.ceil(n_control * self.share / (1.0 - self.share)))

    def shift(self, lift: float) -> Shift | None:
        """Where a lift among the units that take up puts treatment; None for a rate above 1."""
        effect = lift * self.uptake
        # One logarithm, because the difference of two loses an effect right beside the null (§2.1).
        beyond = (effect - self.test.null) / (1.0 + self.test.null)
        if math.isfinite(beyond) and beyond > -1.0:
            distance = math.log1p(beyond)
        else:
            distance = math.log1p(effect) - math.log1p(self.test.null)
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
class Arms:
    """A plan at its sizes."""

    model: Model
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
    def df(self) -> int | None:
        """The degrees of freedom of the test: one less than the smaller arm's clusters."""
        if self.clusters is None:
            return None
        return min(_whole(count, self.model.taking_part) for count in self.clusters) - 1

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
        away = self.away(shift)
        return chance(away, self.model.test, self.df) if away else self.model.test.level

    def log_variance(self, log_ratio: float) -> float:
        """The logarithm of the variance of the log ratio (§2.1 step 3)."""
        model = self.model
        control, treatment = map(math.log, self.analysed)
        unit = math.log(model.variance) - 2.0 * math.log(model.average)
        if model.rate:
            log_rate = math.log(model.average) + log_ratio
            spread = _log_complement(log_rate) - log_ratio - math.log1p(-model.average)
        else:
            spread = -2.0 * log_ratio
        return float(np.logaddexp(unit + spread - treatment, unit - control))

    def reported(self, mean: float) -> bool:
        """Whether the analysis would report the lift when treatment has this mean (§2.4)."""
        return not self.model.guarded or self.error(mean) < UNRELIABLE

    def error(self, mean: float) -> float:
        """The standard error of the log ratio as the analysis reads it from the arms' means."""
        model = self.model
        variance = model.variance
        if model.rate:
            mean = min(mean, 1.0)
            variance *= mean * (1.0 - mean) / (model.average * (1.0 - model.average))
        control, treatment = self.analysed
        return math.hypot(
            _log_error(variance, mean, treatment),
            _log_error(model.variance, model.average, control),
        )


def _whole(clusters: int, taking_part: float) -> int:
    """The clusters with an analysed unit; a product within rounding of a whole number is one."""
    exact = clusters * taking_part
    near = round(exact)
    rounding = math.ulp(exact) + clusters * math.ulp(taking_part)
    rounding += taking_part * math.ulp(float(clusters))
    return near if abs(exact - near) <= rounding else math.floor(exact)


def _log_error(variance: float, mean: float, units: float) -> float:
    if variance == 0.0:
        return 0.0
    if mean <= 0.0:
        return math.inf
    half = (math.log(variance) - math.log(units) - 2.0 * math.log(mean)) / 2.0
    return math.exp(half) if half < LOG_LARGEST else math.inf


def chance(away: float, test: Test, df: float | None) -> float:
    """The chance to reject when the estimate lies `away` standard errors from the null (§2.1)."""
    sides = {"two-sided": (away, -away), "greater": (away,), "less": (-away,)}[test.side]
    if math.isinf(away):
        return 1.0 if max(sides) > 0.0 else 0.0
    beyond = critical(test.tail, df)
    if df is None:
        return min(1.0, sum(float(special.ndtr(one - beyond)) for one in sides))
    return min(1.0, sum(_student_tail(beyond, df, one) for one in sides))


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


def smallest_size(model: Model, lift: float, shift: Shift) -> Arms | None:
    """The fewest units with the power asked for and a lift the analysis reports; None: none have.

    Both improve as the arms grow, so the first size that passes ends the search.
    """
    mean = model.average * (1.0 + lift * model.uptake)

    def arms(n_treatment: int) -> Arms:
        return Arms(model, model.control_beside(n_treatment), n_treatment)

    def enough(n_treatment: int) -> bool:
        found = arms(n_treatment)
        if found.df is not None and found.df < 1:
            return False
        return found.power(shift) >= model.target and found.reported(mean)

    most = math.floor(LARGEST * min(model.share, 1.0 - model.share))
    reach = abs(critical(model.test.tail, None) + float(special.ndtri(model.target)))
    unit = Arms(model, 1, 1).log_variance(shift.log_ratio) - math.log(max(model.share, 0.5))
    guess = unit + 2.0 * (math.log(max(reach, 1e-3)) - math.log(abs(shift.distance)))
    start = min(max(int(math.exp(min(guess, LOG_LARGEST))), model.least), most)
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
    """The effects that arms can be asked to find, from the null outwards.

    An effect here is relative to the null: 0 is the null itself. `lift` gives the lift it is.
    """

    def __init__(self, arms: Arms) -> None:
        self.arms, self.model = arms, arms.model
        model = arms.model
        self.sign = -1 if model.test.side == "less" else 1
        self.log_null = math.log1p(model.test.null)
        # The log ratio when every unit that takes up falls to zero.
        self.log_floor = math.log1p(-model.uptake) if model.uptake < 1.0 else -math.inf

    def lift(self, effect: float) -> float:
        """The lift among the units that take up."""
        null, uptake = self.model.test.null, self.model.uptake
        return effect if null == 0.0 else (null + (1.0 + null) * (effect * uptake)) / uptake

    def shift(self, effect: float) -> Shift | None:
        """Where an effect puts treatment; None for one that no lift expresses (§2.3)."""
        if not math.isfinite(effect) or effect <= -1.0 or effect * self.sign < 0.0:
            return None
        if effect == 0.0 or self.model.test.null == 0.0:
            return self._from_null(effect)
        lift = self.lift(effect)
        if not math.isfinite(lift) or lift <= -1.0:
            return None
        found = self.model.shift(lift)  # as the same lift asked for by itself
        if found is None:
            return self._from_null(0.0) if self.sign < 0 else None
        if found.log_ratio >= LOG_LARGEST:
            return None
        return self._from_null(0.0) if self.sign * found.distance < 0.0 else found

    def _from_null(self, effect: float) -> Shift | None:
        distance = math.log1p(effect * self.model.uptake)
        log_ratio = self.log_null + distance
        if log_ratio >= LOG_LARGEST:
            return None
        lift = math.expm1(log_ratio) / self.model.uptake if effect else self.lift(0.0)
        if not math.isfinite(lift) or lift <= -1.0:
            return None
        mean = self.model.treated_rate(effect, self.model.test.null)
        return self.model.bounded(Shift(log_ratio, distance), mean)

    def power(self, effect: float) -> float:
        """The power against an effect that has a shift."""
        return self.arms.power(self.shift(effect))

    def at_distance(self, distance: float) -> float:
        """The power at a log distance below the null, whether or not a lift expresses it."""
        return self.arms.power(Shift(self.log_null - distance, -distance))

    def smallest(self) -> tuple[float, float]:
        """The first effect found as often as asked and reported by the analysis, and its power."""
        nearest = self.nearest()
        found = self.power(nearest)
        if found >= self.model.target:
            if nearest == 0.0:
                self.refuse("at_or_below_null_power", reached=found)
            return self._reported(nearest)
        farthest = self._best(nearest)
        return self._reported(first_float(nearest, farthest, self._enough))

    def _enough(self, effect: float) -> bool:
        return self.shift(effect) is not None and self.power(effect) >= self.model.target

    def nearest(self) -> float:
        """The admissible effect closest to the null: the null itself wherever a lift says it."""
        if self.shift(0.0) is not None:
            return 0.0
        if self.log_null > self.log_floor:  # the null's own lift among takers is past the floats
            edge = math.nextafter(-1.0, 0.0)
            if self.sign > 0 or self.shift(edge) is None:
                self.refuse("unrepresentable")
            found = first_float(0.0, edge, lambda one: self.shift(one) is not None)
            self.check_skipped(-math.log1p(math.nextafter(found, 0.0) * self.model.uptake))
            return found
        # The null lies below everything that so little uptake can reach.
        low = self.log_floor - self.log_null
        high = math.log1p(self.model.uptake * LARGEST) - self.log_null
        if self.model.rate:
            high = min(high, -math.log(self.model.average) - self.log_null)
        if self.sign < 0 or high <= low:
            self.refuse("unattainable", limit="empty_admissible_direction")
        span = min(1.0, (high - low) / 2.0)
        for _ in range(64):
            inside = math.expm1(low + span) / self.model.uptake
            if self.shift(inside) is not None:
                return first_float(0.0, inside, lambda one: self.shift(one) is not None)
            span /= 2.0
        self.refuse("unrepresentable")

    def check_skipped(self, distance: float) -> None:
        """Refuse when an effect that no lift expresses, up to this distance, is found already."""
        if self.at_distance(min(distance, self.peak())) >= self.model.target:
            self.refuse("unrepresentable")

    def farthest(self, inside: float) -> float:
        """The last effect that a lift expresses."""
        end = math.inf if self.sign > 0 else -1.0
        return first_float(end, inside, lambda one: self.shift(one) is not None)

    def peak(self) -> float:
        """The log distance at which a decrease is easiest to find: beyond, noise grows faster.

        Along a distance d the variance is A e^(rd) + B, and the peak d solves
        e^(rd) (rd - 2) = 2 B / A (§2.3.1), by Lambert's W.
        """
        if self.model.rising:
            return math.inf
        control, treatment = map(math.log, self.arms.analysed)
        if not self.model.rate:
            log_ratio = treatment - control + 2.0 * self.log_null
            return (2.0 + float(special.wrightomega(log_ratio + math.log(2.0) - 2.0))) / 2.0
        log_average = math.log(self.model.average)
        gap = math.log1p(-self.model.average) + treatment - log_average - control
        log_rate = log_average + self.log_null
        if gap > 0.0:
            log_ratio = log_rate + gap + _log_complement(-gap)
            return 2.0 + float(special.wrightomega(log_ratio + math.log(2.0) - 2.0))
        return 2.0 + float(special.lambertw(2.0 * math.exp(log_rate - 2.0) * math.expm1(gap)).real)

    def _best(self, nearest: float) -> float:
        """The effect found most often, refused when that is not often enough (§2.3 step 3)."""
        last = self.farthest(nearest)
        target = self.model.target
        if self.sign > 0:
            most = self.power(last)
            if most >= target:
                return last
            if not self.model.rate:
                self.refuse("unrepresentable")
            highest = -math.log(self.model.average)
            if self.arms.power(Shift(highest, highest - self.log_null)) >= target:
                self.refuse("unrepresentable")
            self.refuse("unattainable", limit="bounded_rate_ceiling", reached=most)
        peak, best = self.peak(), last
        if peak < -self.shift(last).distance:
            at_peak = math.expm1(-peak) / self.model.uptake
            best = at_peak if self.shift(at_peak) is not None else last
        if self.power(best) < target:
            wall = min(-self.log_floor, self.log_null - self.log_floor)
            most = self.at_distance(min(peak, wall))
            if most >= target:
                self.refuse("unrepresentable")
            limit = "noncentrality_peak" if peak < wall else "relative_lift_floor"
            self.refuse("unattainable", limit=limit, reached=most)
        return best

    def _mean(self, effect: float) -> float:
        """Treatment's mean, with the operations in the order that §2.4 gives."""
        average, null, uptake = self.model.average, self.model.test.null, self.model.uptake
        if effect == 0.0 or null == 0.0:
            return average * ((1.0 + null) * (1.0 + effect * uptake))
        return average * (1.0 + self.lift(effect) * uptake)

    def _reported(self, effect: float) -> tuple[float, float]:
        """The effect, or the first one after it whose lift the analysis does not withhold (§2.4)."""

        def fine(one: float) -> bool:
            return self._enough(one) and self.arms.reported(self._mean(one))

        if not self.arms.reported(self._mean(effect)):
            last = self.farthest(effect) if self.sign > 0 else effect
            if self.sign < 0 or not fine(last):
                self.refuse("unreliable_lift", error=self.arms.error(self._mean(last)))
            effect = first_float(effect, last, fine)
        self.check_resolved(effect)
        return effect, self.power(effect)

    def check_resolved(self, effect: float) -> None:
        """Refuse an answer whose lift is the null's own: rounding gave it its power (§2.3)."""
        if self.model.test.null != 0.0 and self.lift(effect) == self.lift(0.0):
            self.refuse("numerical_resolution")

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
