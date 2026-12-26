"""Power by formula: what one unit, block or window adds to an effect, and the searches from it.

Section numbers in this folder's formulas are those of pilot/features/sbplan/method.md.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from typing import NamedTuple

from scipy import special
from scipy.optimize import brentq

from incr.cells import Test
from incr.closed_form import chance, first_whole
from incr.numerics import critical, scaled_root
from incr.switchback.planning.unusable import split_chances, support

ROUNDING = 1e-12  # of the chance to miss an effect that a size may miss it by more
WALK = 256  # sizes tried in turn on a shared schedule, whose power can fall as it grows


class Design(NamedTuple):
    """How much of a schedule is run."""

    units: int | None  # None: a shared schedule, whatever its roster
    cycles: int  # of each unit; the windows of a coin


class Point(NamedTuple):
    """The power of one design against one effect; `reason` says why numbers are missing."""

    power: float | None = None
    unusable: float | None = None  # the chance that the schedule could not be analysed
    se: float | None = None
    df: float | None = None
    lift_bounded: float | None = None  # the chance that the lift has two ends
    windows: float | None = None  # of a coin: expected in a series, of its rarer arm
    reason: str | None = None


class Sizes(NamedTuple):
    """The sizes a search may answer with, and the design that each one is."""

    design: Callable[[int], Design]
    least: int
    most: int


Answer = tuple[float | None, str | None]  # what a search found, or why there is nothing


@dataclass(frozen=True, slots=True, kw_only=True)
class Orders:
    """Paired orders: how the contrast of one unit, or one block of a shared schedule, varies.

    A replicate's contrast is a + (effect - at) g: `a` is what it measured when the effect was `at`,
    and `g` the mean inverse-probability weight of its orders.
    """

    shared: bool
    chance: float  # that a cycle runs control first
    sd: float  # of a
    sd_weight: float  # of g
    correlation: float = 0.0  # of a and g
    at: float = 0.0
    level: float | None = None  # control's average, above 0; None: no lift is planned
    sd_level: float = 0.0  # of a replicate's control level
    effects: tuple[float, float] | None = None  # the range of effects this holds for; None: every

    def at_design(self, design: Design, diff: float, test: Test) -> Point:
        """The power against an effect, which includes that a shared schedule is usable (§2.1.1)."""
        usable, unusable = self._usable(design)
        n, bounded = self._replicates(design), None
        if self.level is not None:
            bounded = usable * _beyond(self.level, self.sd_level, n, test, n - 1)
        if self.effects is not None and not self.effects[0] <= diff <= self.effects[1]:
            return Point(None, unusable, lift_bounded=bounded, reason="no_effect_in_range")
        variance = self._variance(diff)
        if not variance:
            return Point(None, unusable, reason="zero_variance")
        sd = scaled_root(variance)
        found = chance((diff - test.null) / sd * math.sqrt(n), test, n - 1)
        return Point(found * usable, unusable, sd / math.sqrt(n), n - 1, bounded)

    def _replicates(self, design: Design) -> int:
        return design.cycles if self.shared else design.units

    def _usable(self, design: Design) -> tuple[float, float]:
        """The factor on the power, and the chance of a schedule that cannot be analysed.

        Independent units have the second beside a power that leaves it out.
        """
        draws = design.cycles * (1 if self.shared else design.units)
        usable, unusable = split_chances(draws, self.chance, shared=self.shared)
        return (usable if self.shared else 1.0), unusable

    def _variance(self, diff: float) -> Fraction:
        """The variance of a replicate's contrast at an effect, exactly."""
        sd, by = Fraction(self.sd), Fraction(self.sd_weight) * (Fraction(diff) - Fraction(self.at))
        shared = Fraction(self.correlation)
        return (sd + shared * by) ** 2 + by**2 * (1 - shared**2)

    def smallest_effect(self, design: Design, test: Test, power: float, *, down: bool) -> Answer:
        """The effect nearest the null, on the favourable side, with the power (§2.1.3).

        At a distance x from the null the variance is a x² + 2 b x + c, so the noncentrality
        x √(n / variance) has a ceiling, and at a value below it x solves a quadratic.
        """
        usable, _ = self._usable(design)
        if usable <= power:
            return None, "not_reached"
        n, sign = self._replicates(design), -1 if down else 1
        first, last = self._range(test.null, sign)
        if sign * (last - first) < 0.0:
            return None, "no_effect_in_range"
        nearest = self.at_design(design, first, test)
        if nearest.reason is not None:  # without noise there, whatever lies beside it is found
            return None, nearest.reason
        if _reaches(nearest.power, power):
            return first, None
        weight, null = Fraction(self.sd_weight), Fraction(test.null)
        a, c = weight**2, self._variance(test.null)
        shared = Fraction(self.sd) * weight * Fraction(self.correlation)
        b = sign * (shared + (null - Fraction(self.at)) * a)
        if not c:  # without noise at the null every distance is found equally often
            return None, "not_reached"
        ceiling = math.inf
        if b < 0 and a * c > b * b:
            ceiling = float(scaled_root(n * c / (a * c - b * b)))
        elif b >= 0 and a:
            ceiling = float(scaled_root(n / a))

        def short(away: float) -> float:
            return chance(sign * away, test, n - 1) - power / usable

        if short(ceiling) <= 0.0:
            return None, "not_reached"
        high = 1.0
        while high < ceiling and short(high) < 0.0:
            high *= 2.0
        found = brentq(short, 0.0, min(high, ceiling), xtol=1e-300, rtol=1e-15)
        square = Fraction(found) ** 2
        lead, half, rest = n - square * a, square * b, square * c
        if half >= 0 and lead <= 0:  # the ceiling itself, to rounding
            return None, "not_reached"
        turn = Fraction(scaled_root(max(half**2 + lead * rest, Fraction(0))))
        far = float((half + turn) / lead if half > 0 else rest / (turn - half))
        found = test.null + sign * far
        # It lies before `first` only where the power falls from there on.
        within = sign * first <= sign * found <= sign * last
        return (found, None) if within else (None, "not_reached")

    def _range(self, null: float, sign: int) -> tuple[float, float]:
        """The nearest and the farthest effect from the null that `effects` allows on a side."""
        low, high = self.effects or (-math.inf, math.inf)
        return (max(null, low), high) if sign > 0 else (min(null, high), low)

    def smallest_size(self, sizes: Sizes, diff: float, test: Test, power: float) -> Answer:
        """The fewest units, or the fewest blocks of a shared schedule (§2.1.4)."""
        sized, least, most = sizes
        found = self.at_design(sized(least), diff, test)
        if found.reason is not None:
            return None, found.reason
        if not _favourable(diff, test):
            return None, "unfavourable_effect"
        away = (diff - test.null) / scaled_root(self._variance(diff))

        def bound(n: int) -> float:
            """At least the power: it takes every split of the orders for plausible."""
            both = 1.0 - self.chance**n - (1.0 - self.chance) ** n if self.shared else 1.0
            return both * chance(away * math.sqrt(n), test, n - 1)

        n = first_whole(lambda n: _reaches(bound(n), power), least, least, most)
        if n is None or not self.shared:
            return n, "search_limit" if n is None else None
        # Which splits are plausible changes in steps, so one more block can lower the power.
        for blocks in range(n, min(most, n + WALK) + 1):
            if _reaches(self.at_design(sized(blocks), diff, test).power, power):
                return blocks, None
        return None, "search_limit"


@dataclass(frozen=True, slots=True, kw_only=True)
class Windows:
    """A coin per window: how the windows of one series vary under one arm and under control."""

    shared: bool  # one series for every unit; else each unit is one
    chance: float  # that a window has the arm
    control: float  # that it has control
    sd: float  # of a control window
    sd_treated: float
    level: float | None = None  # control's average, above 0; None: no lift is planned

    def at_design(self, design: Design, diff: float, test: Test) -> Point:
        """The power against an effect, with expected window counts for the drawn ones (§2.4)."""
        series, windows = 1 if self.shared else design.units, design.cycles
        usable, unusable, kept = support(series, windows, self.control, self.chance)
        treated, control = self.chance * windows, self.control * windows
        if min(treated, control) < 2.0:
            return Point(unusable=unusable, reason="too_few_windows")
        series *= kept / usable  # how many support the arm, when any does
        largest = max(self.sd, self.sd_treated)
        if not largest:
            return Point(unusable=unusable, reason="zero_variance")
        one, other = (self.sd_treated / largest) ** 2 / treated, (self.sd / largest) ** 2 / control
        se = largest * math.sqrt((one + other) / series)
        df = series * (one + other) ** 2 / (one**2 / (treated - 1) + other**2 / (control - 1))
        gap = diff - test.null
        # As today, a two-sided test counts the tail on the effect's own side alone.
        gap = abs(gap) if test.side == "two-sided" else -gap if test.side == "less" else gap
        power = usable * float(special.ndtr(gap / se - critical(test.tail, df)))
        bounded = None
        if self.level is not None:
            bounded = usable * _beyond(self.level, self.sd, series * control, test, df)
        return Point(power, unusable, se, df, bounded, min(treated, control))

    def smallest_effect(self, design: Design, test: Test, power: float, *, down: bool) -> Answer:
        """The effect nearest the null, on the favourable side, with the power."""
        found = self.at_design(design, test.null, test)
        if found.reason is not None:
            return None, found.reason
        usable = 1.0 - found.unusable
        if usable <= power:
            return None, "not_reached"
        far = critical(test.tail, found.df) + float(special.ndtri(power / usable))
        diff = test.null + (-1 if down else 1) * found.se * max(0.0, far)
        if math.isinf(diff):
            raise OverflowError
        return diff, None

    def smallest_size(self, sizes: Sizes, diff: float, test: Test, power: float) -> Answer:
        """The fewest units, or the fewest windows of each."""
        sized, least, most = sizes
        if not _favourable(diff, test):
            return None, "unfavourable_effect"
        last = self.at_design(sized(most), diff, test)
        if last.reason is not None:
            return None, last.reason

        def enough(n: int) -> bool:
            found = self.at_design(sized(n), diff, test).power
            return found is not None and _reaches(found, power)

        n = first_whole(enough, least, least, most)
        return n, "search_limit" if n is None else None


def _beyond(level: float, sd: float, n: float, test: Test, df: float) -> float:
    """The chance that control's average clears zero, without which a lift has no two ends (§2.3)."""
    if not sd:
        return 0.0
    return chance(level / sd * math.sqrt(n), Test(test.tail, "greater"), df)


def _reaches(found: float, power: float) -> bool:
    """Whether a power is the one asked for, up to rounding: so a size finds its own effect."""
    return 1.0 - found <= (1.0 - power) * (1.0 + ROUNDING)


def _favourable(diff: float, test: Test) -> bool:
    """Whether the test looks for this effect."""
    gap = diff - test.null
    return {"two-sided": gap != 0.0, "greater": gap > 0.0, "less": gap < 0.0}[test.side]
