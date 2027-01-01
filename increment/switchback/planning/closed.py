"""Power by formula: what one unit, cycle or window adds to an effect, and the searches from it.

Section numbers in this folder's formulas are those of docs/development/methods/sbplan.md.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import NamedTuple

from scipy import special
from scipy.optimize import brentq

from increment.cells import Test
from increment.closed_form import chance, first_whole
from increment.numerics import critical, scaled_root
from increment.switchback import redraw
from increment.switchback.planning.unusable import positions_lost, split_chances, support
from increment.switchback.types import Law

ROUNDING = 1e-12  # of the chance to miss an effect that a size may miss it by more
WALK = 256  # sizes tried in turn on a shared schedule, whose power can fall as it grows
STEP = 1.25  # between the effects tried one after the other
DRAWS = 64  # a law that reaches a level within these many draws reaches it with more
FINE = 1e-6  # of a level: p-values in finer steps than this do not move a power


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
    windows: float | None = None  # of a coin: expected in a series, of its rarer arm
    reason: str | None = None


class Sizes(NamedTuple):
    """The sizes a search may answer with, and the design that each one is."""

    design: Callable[[int], Design]
    least: int
    most: int


Answer = tuple[float | None, str | None]  # what a search found, or why there is nothing


class Noise(NamedTuple):
    """The variance of treated less control, a parabola in the effect.

    A cycle is weighted by the inverse chance of its order, and an effect is weighted along.
    """

    still: Fraction  # at the effect it was measured at
    slope: Fraction = Fraction(0)
    curve: Fraction = Fraction(0)

    def at(self, by: Fraction) -> Fraction:
        """The variance `by` further on."""
        return self.still + by * (self.slope + by * self.curve)


@dataclass(frozen=True, slots=True, kw_only=True)
class Orders:
    """Paired orders or a fixed count: how treated less control varies between repeats.

    A repeat is what draws its own order: a unit, or a cycle of a schedule that units share.
    """

    law: Law
    arm: str
    noise: Noise  # between repeats
    at: float = 0.0  # the effect when the noise was measured
    cycles: int | None = None  # of each unit then; None: a shared schedule
    by_cycle: Noise | None = None  # of one cycle about its unit's mean; None: it is not known
    level: float | None = None  # control's average, above 0; None: no lift is planned
    effects: tuple[float, float] = (-math.inf, math.inf)  # that keep a rate between 0 and 1

    @property
    def shared(self) -> bool:
        return self.law.shared

    @property
    def chance(self) -> float | None:
        """That a cycle runs control first; None: a fixed count."""
        return self.law.probability_ct

    @property
    def periods(self) -> tuple[int, int, int] | None:
        """A fixed count's periods of control, the arm and the others; None: paired orders."""
        law = self.law
        if law.paired:
            return None
        count = law.treated_periods[self.arm]
        return law.controls, count, law.periods - law.controls - count

    def level_run(self, design: Design, test: Test) -> float:
        """The level the analysis' test has at this size: 0 where it cannot reject.

        Where every schedule is as likely as any other, p-values are multiples of the smallest, so a
        test rejects at the largest one below its level. Without the floor of the redraws: a level
        at or below it is refused where schedules are drawn, and a row of Student's t has none.
        """
        law = self.law

        def smallest(units: int | None, cycles: int) -> float:
            return redraw.smallest_p(law, self.arm, units, cycles, test.side, 0.0)

        # The smallest p-value only falls with size, and its exact count grows with the draws.
        cycles = min(design.cycles, DRAWS)
        units = None if self.shared else min(design.units, max(1, DRAWS // cycles))
        step = smallest(units, cycles)
        if step >= FINE * test.level and (units, cycles) != (design.units, design.cycles):
            step = smallest(design.units, design.cycles)
        if step >= test.level:
            return 0.0
        uneven = law.paired and law.probability_ct != 0.5
        if uneven or redraw.wide(law, self.arm) or step < FINE * test.level:
            return test.level
        return (math.ceil(test.level / step * (1.0 - ROUNDING)) - 1) * step

    def at_design(self, design: Design, diff: float, test: Test) -> Point:
        """The power against an effect, which includes that a shared schedule is usable (§2.1.1)."""
        usable, unusable = self._usable(design)
        if not self.effects[0] <= diff <= self.effects[1]:
            return Point(None, unusable, reason="no_effect_in_range")
        se = self._se(design, diff)
        if not se:
            return Point(None, unusable, reason="flat_baseline")
        df = self._repeats(design) - 1
        level = self.level_run(design, test)
        if not level:
            return Point(0.0, unusable, se, df)
        found = chance((diff - test.null) / se, replace(test, level=level), df)
        return Point(usable * found, unusable, se, df)

    def _repeats(self, design: Design) -> int:
        return design.cycles if self.shared else design.units

    def _se(self, design: Design, diff: float) -> float:
        """The standard error of an effect: other cycles than the pilot's change a unit's part."""
        by = Fraction(diff) - Fraction(self.at)
        variance = self.noise.at(by)
        if self.by_cycle is not None and design.cycles != self.cycles:
            one = self.by_cycle.at(by)
            variance = max(variance - one / self.cycles, Fraction(0)) + one / design.cycles
        return scaled_root(variance / self._repeats(design)) if variance > 0 else 0.0

    def _usable(self, design: Design) -> tuple[float, float]:
        """The factor on the power, and the chance of a schedule that cannot be analysed.

        Independent units have the second beside a power that leaves it out.
        """
        draws = design.cycles * (1 if self.shared else design.units)
        if self.periods is not None:
            control, arm, others = self.periods
            unusable = positions_lost(control, (arm,), others, draws)
            usable = 1.0 - unusable
        else:
            usable, unusable = split_chances(draws, self.chance, shared=self.shared)
        return (usable if self.shared else 1.0), unusable

    def smallest_effect(self, design: Design, test: Test, power: float, *, down: bool) -> Answer:
        """The effect nearest the null, on the favourable side, with the power (§2.1.3)."""
        if not self.level_run(design, test):
            return None, "too_few_schedules"
        if self._usable(design)[0] <= power:
            return None, "not_reached"
        low, high = self.effects
        start, sign = min(max(test.null, low), high), -1 if down else 1
        room = start - low if down else high - start
        if room <= 0.0:
            return None, "no_effect_in_range"

        def at(away: float) -> Point:
            return self.at_design(design, start + sign * away, test)

        first = at(0.0)
        if first.reason is not None:
            return None, first.reason
        if _reaches(first.power, power):
            return start, None
        # Small steps, because the noise can grow with the effect and the power fall again.
        short, away = 0.0, min(first.se / 16.0, room)
        while at(away).power < power:
            if away >= min(room, 1e6 * first.se):
                return None, "not_reached"
            short, away = away, min(STEP * away, room)
        away = brentq(lambda x: at(x).power - power, short, away, xtol=5e-324, rtol=1e-15)
        return start + sign * away, None

    def smallest_size(self, sizes: Sizes, diff: float, test: Test, power: float) -> Answer:
        """The fewest units, or the fewest cycles (§2.1.4)."""
        sized, least, most = sizes
        found = self.at_design(sized(least), diff, test)
        if found.reason is not None:
            return None, found.reason
        if not _favourable(diff, test):
            return None, "unfavourable_effect"

        def promised(n: int) -> bool:
            """Whether it would have the power at the whole level, when every schedule is usable or
            all but the simplest: no size before the first that does can have it."""
            design = sized(n)
            if not self.level_run(design, test):
                return False
            both = 1.0
            if self.shared and self.chance is not None:
                both -= self.chance**n + (1.0 - self.chance) ** n
            away = (diff - test.null) / self._se(design, diff)
            return _reaches(both * chance(away, test, self._repeats(design) - 1), power)

        def enough(n: int) -> bool:
            return _reaches(self.at_design(sized(n), diff, test).power, power)

        n = first_whole(promised, least, least, most)
        if n is None:
            return None, "search_limit"
        # The level a test can run at, and which splits are plausible, change in steps, so one more
        # draw can lower the power: the sizes are tried in turn.
        end = min(most, n + WALK)
        found = next(filter(enough, range(n, end + 1)), None)
        if found is None and self.shared and self.chance is None:
            found = first_whole(enough, end, end, most)  # usable schedules can take far longer
        return found, "search_limit" if found is None else None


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
            return Point(unusable=unusable, reason="too_few_windows_expected")
        series *= kept / usable  # how many support the arm, when any does
        largest = max(self.sd, self.sd_treated)
        if not largest:
            return Point(unusable=unusable, reason="flat_baseline")
        one, other = (self.sd_treated / largest) ** 2 / treated, (self.sd / largest) ** 2 / control
        se = largest * math.sqrt((one + other) / series)
        df = series * (one + other) ** 2 / (one**2 / (treated - 1) + other**2 / (control - 1))
        gap = diff - test.null
        # A two-sided test counts the tail on the effect's own side alone.
        gap = abs(gap) if test.side == "two-sided" else -gap if test.side == "less" else gap
        power = usable * float(special.ndtr(gap / se - critical(test.tail, df)))
        return Point(power, unusable, se, df, min(treated, control))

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


def _reaches(found: float, power: float) -> bool:
    """Whether a power is the one asked for, up to rounding: so a size finds its own effect."""
    return 1.0 - found <= (1.0 - power) * (1.0 + ROUNDING)


def _favourable(diff: float, test: Test) -> bool:
    """Whether the test looks for this effect."""
    gap = diff - test.null
    return {"two-sided": gap != 0.0, "greater": gap > 0.0, "less": gap < 0.0}[test.side]
