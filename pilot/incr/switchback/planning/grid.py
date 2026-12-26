"""The power of given designs by simulation, with limits that hold for all of them at once (§4)."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from scipy import special

from incr.cells import Test
from incr.switchback.planning.pilot import Pilot
from incr.switchback.planning.simulate import Simulation, Simulator

ERROR = 0.05  # the chance that any of the limits given together misses its power

Design = tuple[int, int, Mapping[str, float]]  # units, cycles of each, arm -> effect


class ArmPower(NamedTuple):
    """How often one arm's effect is found, over every simulated study."""

    power: float
    lower: float  # limits for the error of simulating, not for how well the pilot fits
    upper: float
    flat: int  # studies without a test, because every replicate agreed
    failed: int  # studies without one, because a number was past the floats


@dataclass(frozen=True, slots=True, kw_only=True)
class Found:
    """One design as simulated, or the answer of a search."""

    units: int
    cycles: int
    diff: Mapping[str, float] | None  # arm -> effect; None: a search for one reported none
    arms: Mapping[str, ArmPower] | None = None  # None: nothing was simulated here to be reported
    unusable: float | None = None  # the share of studies whose schedule could not be analysed
    reason: str | None = None
    # why a search has no answer: "undecided", "not_reached", "search_limit",
    # "unfavourable_effect" or "no_effect_in_range"; the design is then the best one it reported
    limit: float | None = None  # the largest size or effect tried, of a "search_limit"
    checked: tuple["Found", ...] = ()  # every design a search reported, the smallest first

    @property
    def hardest(self) -> ArmPower | None:
        """The arm whose effect is found least often."""
        return None if self.arms is None else min(self.arms.values(), key=lambda arm: arm.power)

    @property
    def power(self) -> float | None:
        return None if self.arms is None else self.hardest.power

    @property
    def power_lower(self) -> float | None:
        return None if self.arms is None else self.hardest.lower

    @property
    def power_upper(self) -> float | None:
        return None if self.arms is None else self.hardest.upper

    def shortfall(self, target: float) -> str | None:
        """Why the power of every arm is not shown to reach the target; None when it is (§4.3)."""
        if any(arm.upper < target for arm in self.arms.values()):
            return "not_reached"
        return "undecided" if any(arm.lower < target for arm in self.arms.values()) else None


def power(
    pilot: Pilot,
    test: Test,
    diff: Mapping[str, float],
    designs: Sequence[tuple[int, int]],
    simulation: Simulation,
) -> list[Found]:
    """The power of each design, a pair of units and cycles; their limits hold together."""
    simulator = Simulator(pilot, test)
    asked = [(units, cycles, diff) for units, cycles in designs]
    rng = np.random.Generator(np.random.PCG64(simulation.seed))
    return report(simulator, asked, simulation.studies, rng)


def report(
    simulator: Simulator, designs: Sequence[Design], studies: int, rng: np.random.Generator
) -> list[Found]:
    """Simulate the designs in order from one stream, and give their powers limits."""
    for design in designs:
        simulator.check(*design)
    tail = ERROR / (2 * len(designs) * len(simulator.pilot.law.treatments))
    found = []
    for units, cycles, diff in designs:
        counts = simulator.run(units, cycles, diff, studies, rng)
        arms = {
            arm: ArmPower(
                tally.rejected / studies,
                *limits(tally.rejected, studies, tail),
                tally.flat,
                tally.failed,
            )
            for arm, tally in counts.arms.items()
        }
        unusable = counts.unusable / studies
        found.append(Found(units=units, cycles=cycles, diff=diff, arms=arms, unusable=unusable))
    return found


def limits(hits: int, studies: int, tail: float) -> tuple[float, float]:
    """The shares that so many hits do not rule out, by Clopper and Pearson (§4.2)."""
    low = float(special.betaincinv(hits, studies - hits + 1, tail)) if hits else 0.0
    high = 1.0
    if hits < studies:
        high = float(special.betainccinv(hits + 1, studies - hits, tail))
    return low, high
