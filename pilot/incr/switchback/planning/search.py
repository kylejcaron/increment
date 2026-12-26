"""The smallest size, or the smallest effect, that simulated studies find often enough (§6).

A few studies place the answer; it is then the first of up to three designs from there on whose
power, over many fresh studies, is shown to reach the target.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace

import numpy as np
from scipy import special

from incr.cells import Test
from incr.switchback.planning.grid import Design, Found, report
from incr.switchback.planning.pilot import Pilot
from incr.switchback.planning.simulate import WINDOWS, Simulation, Simulator, treated_rate

FIRST, SECOND = 256, 1024  # studies at a design while doubling, and while closing in
CLOSE = 1.1  # the search closes in until the two sides are within this factor
ABOVE = 1.05, 1.15  # designs reported beside the one the search ends on, as multiples of it
MOST_UNITS = 1000  # the largest number of units tried
MOST_CYCLES = 8  # and of cycles, as a multiple of the pilot's
STEPS = 16  # the most times an effect is doubled or halved


class _Search:
    """One search: whether a design reaches the target on a few studies, and its final report."""

    def __init__(self, pilot: Pilot, test: Test, target: float, simulation: Simulation) -> None:
        self.simulator, self.target = Simulator(pilot, test), target
        self.studies = simulation.studies
        # The report's studies are fresh: those that placed the answer favour it.
        streams = np.random.SeedSequence(simulation.seed).spawn(2)
        self.placing, self.reporting = map(np.random.default_rng, streams)

    def reaches(self, design: Design, studies: int) -> bool:
        """Whether the hardest arm's effect is found often enough in these few studies."""
        counts = self.simulator.run(*design, studies, self.placing)
        return min(tally.rejected for tally in counts.arms.values()) / studies >= self.target

    def report(self, designs: Sequence[Design]) -> Found:
        """The first design shown to reach the target, else the best with why it is none (§6.3)."""
        found = report(self.simulator, designs, self.studies, self.reporting)
        reached = (one for one in found if one.shortfall(self.target) is None)
        best = next(reached, None) or max(found, key=lambda one: one.power)
        return replace(best, reason=best.shortfall(self.target), checked=tuple(found))


def size(
    pilot: Pilot,
    test: Test,
    diff: Mapping[str, float],
    target: float,
    simulation: Simulation,
    *,
    units: int | None = None,
    cycles: int | None = None,
) -> Found:
    """The fewest cycles for so many units, or the fewest units for so many cycles.

    A schedule that all units share is sized in cycles, for the pilot's units.
    """
    if pilot.law.shared:
        units = pilot.units
    by_cycles = units is not None

    def design(size: int) -> Design:
        return (units, size, diff) if by_cycles else (size, cycles, diff)

    if not all(_favourable(test, effect) for effect in diff.values()):
        held = design(2)[:2]
        return Found(units=held[0], cycles=held[1], diff=diff, reason="unfavourable_effect")
    search = _Search(pilot, test, target, simulation)
    search.simulator.check(*design(2))
    room = WINDOWS // pilot.windows(*design(1)[:2])
    most = max(min(room, MOST_CYCLES * pilot.cycles if by_cycles else MOST_UNITS), 2)
    low, high = None, 2
    while not search.reaches(design(high), FIRST):
        if high >= most:
            held = design(most)[:2]
            return Found(
                units=held[0], cycles=held[1], diff=diff, reason="search_limit", limit=most
            )
        low, high = high, min(2 * high, most)
    while low is not None and high > max(low + 1, math.ceil(CLOSE * low)):
        middle = (low + high) // 2
        if search.reaches(design(middle), SECOND):
            high = middle
        else:
            low = middle
    sizes = [high]
    for factor in ABOVE:
        sizes.append(max(sizes[-1] + 1, math.ceil(factor * high)))
    return search.report([design(one) for one in sizes if one <= most])


def _favourable(test: Test, effect: float) -> bool:
    """Whether the test looks for an effect on this side of its null."""
    if test.side == "two-sided":
        return effect != test.null
    return effect > test.null if test.side == "greater" else effect < test.null


def effect(
    pilot: Pilot,
    test: Test,
    target: float,
    simulation: Simulation,
    *,
    units: int,
    cycles: int,
    down: bool,
) -> Found:
    """The effect nearest the null that a design finds often enough, the same in every arm."""
    sign, most = (-1.0 if down else 1.0), _room(pilot, test.null, down=down)

    def design(step: float) -> Design:
        return units, cycles, dict.fromkeys(pilot.law.treatments, test.null + sign * step)

    search = _Search(pilot, test, target, simulation)
    none = Found(units=units, cycles=cycles, diff=None)
    if most <= 0.0:
        return replace(none, reason="no_effect_in_range")
    first = min(_first_step(pilot, test, target, units, cycles), most)
    low, high = _placed(lambda step: search.reaches(design(step), FIRST), first, most)
    if high is None:
        return replace(none, reason="search_limit", limit=test.null + sign * low)
    while low is not None and high > CLOSE * low:
        middle = (low + high) / 2.0
        if search.reaches(design(middle), SECOND):
            high = middle
        else:
            low = middle
    steps = sorted({min(factor * high, most) for factor in (1.0, *ABOVE)})
    return search.report([design(step) for step in steps])


def _placed(
    reaches: Callable[[float], bool], step: float, most: float
) -> tuple[float | None, float | None]:
    """Halve or double the step until two neighbours lie on both sides of the target (§6.5).

    The larger is None when no step up to `most` reaches it, the smaller when every step does.
    """
    if reaches(step):
        for _ in range(STEPS):
            if not reaches(step / 2.0):
                return step / 2.0, step
            step /= 2.0
        return None, step
    for _ in range(STEPS):
        wider = min(2.0 * step, most)
        if wider == step:
            break
        if reaches(wider):
            return step, wider
        step = wider
    return step, None


def _room(pilot: Pilot, null: float, *, down: bool) -> float:
    """How far from the null an effect can lie before a rate leaves 0 to 1 (§6.4)."""
    if pilot.rate is None:
        return math.inf
    at_null, sign = treated_rate(pilot.rate, null), -1.0 if down else 1.0
    room = float(at_null if down else 1 - at_null)
    while room > 0.0 and not 0 <= treated_rate(pilot.rate, null + sign * room) <= 1:
        room = math.nextafter(room, 0.0)
    return room


def _first_step(pilot: Pilot, test: Test, target: float, units: int, cycles: int) -> float:
    """A first guess from the spread of the pilot's periods, as if they were independent (§6.4)."""
    law, rows = pilot.law, units * cycles
    if pilot.rate is not None:
        sigma = math.sqrt(pilot.rate * (1.0 - pilot.rate)) or 0.5
    else:
        levels = np.array(pilot.totals.floats()).reshape(pilot.totals.values.shape)
        if law.shared:
            levels, rows = levels.mean(axis=0), cycles
        centred = levels - levels.mean(axis=-1, keepdims=True)
        with np.errstate(over="ignore", invalid="ignore"):
            sigma = float(np.sqrt(np.mean(centred**2) * law.periods / (law.periods - 1)))
    fewest = 1 if law.paired else min(law.controls, *law.treated_periods.values())
    z = float(special.ndtri(1.0 - test.tail) + special.ndtri(target))
    step = z * sigma * math.sqrt(2.0 / (rows * fewest))
    return step if math.isfinite(step) and step > 0.0 else 1.0
