"""Studies simulated from a pilot, each judged as the analysis would judge it (§2, §9).

A seed decides every number: the draws come from NumPy's PCG64 in the order of §9, so moving one
changes the answers of every seed.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import NamedTuple

import numpy as np

from incr.cells import Test
from incr.errors import check_count
from incr.numerics import nearest, t_quantile
from incr.switchback.numeric import accepted_counts
from incr.switchback.planning.pilot import Pilot
from incr.switchback.schedule import WORD, arrangement, arrangements
from incr.switchback.types import Law, refuse

WINDOWS = 262_144  # the most periods in one study, and in the studies drawn together
BATCH = 512  # the most studies drawn together
REDRAWS = 100  # of a schedule with several treatment arms, as when one is drawn to be run
TABLE = 4096  # orders of a cycle that are listed once; also the words read at a time beyond that
LIMB = 27  # bits of a total held in one 64-bit number, so that the sums of a study fit as well


@dataclass(frozen=True, slots=True)
class Simulation:
    """Sizing by simulated studies: how many are run for each reported design, and their seed."""

    studies: int = 4096
    seed: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "studies", check_count("studies", self.studies))
        object.__setattr__(self, "seed", check_count("seed", self.seed, least=0))


class Tally(NamedTuple):
    """What one arm's test said in the studies whose schedule could be analysed."""

    rejected: int = 0
    flat: int = 0  # every replicate alike, so there is no error and no test
    failed: int = 0  # a number past the floats

    def plus(self, other: "Tally") -> "Tally":
        return Tally(*map(sum, zip(self, other, strict=True)))


class Counts(NamedTuple):
    """The outcome of all studies of one design."""

    unusable: int  # studies whose schedule could not be analysed; they never reject
    arms: dict[str, Tally]


class Simulator:
    """Runs studies of any size from one pilot, under one test."""

    def __init__(self, pilot: Pilot, test: Test) -> None:
        self.pilot, self.test = pilot, test
        self.orders: np.ndarray | None = None  # every order of a cycle, where they are few
        if pilot.rate is None:
            self._split_totals()

    def _split_totals(self) -> None:
        """The pilot's replicates as whole numbers: limb, highest first, replicate, cycle, period."""
        totals = self.pilot.totals
        values, unit = totals.values, totals.unit
        if self.pilot.law.shared:  # a replicate is a block: the mean of its units
            values, unit = values.sum(axis=0)[:, None], unit / len(values)
        bits = max(abs(value) for value in values.flat).bit_length()
        limbs = []
        for _ in range((bits - 1) // LIMB):
            limbs.append(values & (2**LIMB - 1))
            values = values >> LIMB
        self.values = np.stack([values, *reversed(limbs)]).astype(np.int64)
        self.unit = unit * 2 ** (LIMB * len(limbs))  # of the highest limb

    def check(self, units: int, cycles: int, diff: Mapping[str, float]) -> None:
        """Refuse a study too large to draw, or a treated rate that is no share."""
        needed, law = self.pilot.windows(units, cycles), self.pilot.law
        if needed > WINDOWS:
            field = "cycles" if law.shared else "units"
            value, details = {"cycles": cycles, "units": units}[field], {"periods": needed}
            reason = f"one simulated study holds at most {WINDOWS} periods, over its arms"
            route = f"{field}=<a smaller number>"
            refuse(
                "out_of_range",
                field=field,
                value=value,
                route=route,
                reason=reason,
                details=details,
            )
        if self.pilot.rate is None:
            return
        for effect in diff.values():
            if not 0 <= treated_rate(self.pilot.rate, effect) <= 1:
                reason = f"the untreated rate is {self.pilot.rate:g}, and a rate is from 0 to 1"
                route = "diff=<a smaller difference in the rate>"
                refuse("out_of_range", field="diff", value=effect, route=route, reason=reason)

    def run(
        self,
        units: int,
        cycles: int,
        diff: Mapping[str, float],
        studies: int,
        rng: np.random.Generator,
    ) -> Counts:
        """Draw studies of one design and count what their tests say."""
        self.check(units, cycles, diff)
        law = self.pilot.law
        replicates, rows = (cycles, 1) if law.shared else (units, cycles)
        together = min(BATCH, WINDOWS // self.pilot.windows(units, cycles))
        unusable, tallies = 0, dict.fromkeys(law.treatments, Tally())
        for start in range(0, studies, together):
            shape = min(together, studies - start), replicates, rows, law.periods
            arms, usable = self._schedules(rng, shape)
            unusable += len(usable) - int(usable.sum())
            if self.pilot.rate is None:
                outcomes = self._totals(rng, shape)
            else:
                arms, outcomes = self._conversions(rng, arms, diff)
            for code, arm in enumerate(law.treatments, 1):
                shift = diff[arm] if self.pilot.rate is None else 0.0  # the rates hold it
                parts = self._contrasts(arms, outcomes, code)
                found = self._judge(*parts, shift, usable)
                tallies[arm] = tallies[arm].plus(found)
        return Counts(unusable, tallies)

    # Schedules: 0 for control and i for treatment i, by study, replicate, row and period

    def _schedules(
        self, rng: np.random.Generator, shape: tuple[int, ...]
    ) -> tuple[np.ndarray, np.ndarray]:
        """The arms of every study, and which studies the analysis would accept (§2.3)."""
        law = self.pilot.law
        if law.paired:
            first = coins(rng, law.probability_ct, shape[:3])
            draws, count = shape[1] * shape[2], first.sum(axis=(1, 2))
            least, most = accepted_counts(draws, law.probability_ct)
            if law.shared:  # both orders must occur
                least, most = max(least, 1), min(most, draws - 1)
            arms = np.stack((~first, first), axis=-1).astype(np.int8)
            return arms, (least <= count) & (count <= most)
        if len(law.treatments) == 1:
            cycle = np.arange(law.periods) < law.periods - law.controls
            arms = rng.permuted(np.broadcast_to(cycle.astype(np.int8), shape), axis=-1)
            return arms, _supported(arms, 1)
        arms, usable = np.zeros(shape, np.int8), np.zeros(shape[0], bool)
        for _ in range(REDRAWS):
            waiting = np.flatnonzero(~usable)
            if not len(waiting):
                break
            drawn = self._orders(rng, (len(waiting), *shape[1:3]))
            good = _supported(drawn, len(law.treatments))
            arms[waiting[good]], usable[waiting[good]] = drawn[good], True
        return arms, usable

    def _orders(self, rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
        """Orders of a cycle, each equally likely; words past the last whole multiple are skipped."""
        law, needed = self.pilot.law, math.prod(shape)
        ways = arrangements(law)
        few, usable, found = ways <= TABLE, WORD // ways * ways, np.empty(0, np.uint64)
        while len(found) < needed:
            words = rng.bit_generator.random_raw(needed - len(found) + 16 if few else TABLE)
            found = np.append(found, words[words <= np.uint64(usable - 1)])
        ranks = found[:needed] % np.uint64(ways)
        if not few:
            distinct, at = np.unique(ranks, return_inverse=True)
            return _cycles(law, distinct.tolist())[at].reshape(*shape, law.periods)
        if self.orders is None:
            self.orders = _cycles(law, range(ways))
        return self.orders[ranks.astype(np.intp)].reshape(*shape, law.periods)

    # Outcomes: by limb, study, replicate, row and period

    def _totals(self, rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
        """Whole replicates of the pilot, drawn with replacement (§2.1)."""
        _, count, cycles, _ = self.values.shape
        chosen = rng.integers(count, size=shape[:2])
        if shape[2] == cycles:
            return self.values[:, chosen]
        # A study of another length than the pilot takes each cycle from the unit's own.
        return self.values[:, chosen[..., None], rng.integers(cycles, size=shape[:3])]

    def _conversions(
        self, rng: np.random.Generator, arms: np.ndarray, diff: Mapping[str, float]
    ) -> tuple[np.ndarray, np.ndarray]:
        """The arms, for every unit of a block, and an independent 0 or 1 in every period."""
        pilot = self.pilot
        if pilot.law.shared:
            study, block, _, period = arms.shape
            arms = np.broadcast_to(arms, (study, block, pilot.units, period))
        rates = [float(treated_rate(pilot.rate, diff[arm])) for arm in pilot.law.treatments]
        found = np.empty((1, *arms.shape), bool)
        for rate in dict.fromkeys(rates):  # arms with one rate are drawn together
            held = np.isin(arms, [code for code, one in enumerate(rates, 1) if one == rate])
            found[0, held] = coins(rng, rate, int(held.sum()))
        held = arms == 0
        found[0, held] = coins(rng, pilot.rate, int(held.sum()))
        return arms, found

    # Tests

    def _contrasts(
        self, arms: np.ndarray, outcomes: np.ndarray, code: int
    ) -> tuple[np.ndarray, Sequence[float], float]:
        """Treated less control in every replicate, as whole numbers in parts (§2.2).

        The contrast is the sum of the parts, each times its scale, times the unit.
        """
        law, rows = self.pilot.law, arms.shape[2]
        if law.paired:
            return self._weighted(arms, outcomes)[None], [1.0], 1.0
        periods = law.treated_periods[law.treatments[code - 1]]
        weights = np.zeros(len(law.treatments) + 1, np.int64)
        weights[code], weights[0] = law.controls, -periods
        parts = np.einsum("prnck,rnck->prn", outcomes, weights[arms])
        unit = Fraction(1) if self.pilot.rate is not None else self.unit
        scales = [2.0 ** (-LIMB * place) for place in range(len(parts))]
        return parts, scales, float(unit / (rows * periods * law.controls))

    def _weighted(self, arms: np.ndarray, outcomes: np.ndarray) -> np.ndarray:
        """The contrasts under paired orders: each order weighs one over twice its chance (§2.2).

        Each is rounded once, as in the analysis, or units that agree on paper would differ here.
        """
        rows, chance = arms.shape[2], Fraction(self.pilot.law.probability_ct)
        weights = 1 / (2 * rows * chance), 1 / (2 * rows * (1 - chance))
        first = arms[..., 0] == 0
        gain = np.where(first, 1, -1) * (outcomes[0, ..., 1].astype(np.int64) - outcomes[0, ..., 0])
        sums = [(gain * order).sum(axis=-1) + rows for order in (first, ~first)]  # from 0 up
        pairs, at = np.unique(sums[0] * (2 * rows + 1) + sums[1], return_inverse=True)
        gains = (divmod(pair, 2 * rows + 1) for pair in pairs.tolist())
        found = [nearest((a - rows) * weights[0] + (b - rows) * weights[1]) for a, b in gains]
        return np.array(found, float)[at].reshape(first.shape[:2])  # None, past the floats: NaN

    def _judge(
        self,
        parts: np.ndarray,
        scales: Sequence[float],
        unit: float,
        shift: float,
        usable: np.ndarray,
    ) -> Tally:
        """The one-sample t test of each study's replicates (§2.4, §2.5).

        Replicates are compared before they are rounded, so that equal ones give exactly no error.
        """
        test, n = self.test, parts.shape[2]
        critical = t_quantile(test.tail, n - 1)
        start = parts[..., :1]
        with np.errstate(all="ignore"):
            offsets = _combined(scales, parts - start) * unit
            mean = offsets.mean(axis=1)
            squares = ((offsets - mean[:, None]) ** 2).sum(axis=1)
            se = np.sqrt(squares) / math.sqrt(n - 1) / math.sqrt(n)
            centre = _combined(scales, start[..., 0]) * unit + mean
            flat = ~offsets.any(axis=1)
            held = np.isfinite(np.abs(centre + shift) + critical * se) & (flat | (se > 0.0))
            z = (centre + float(Fraction(shift) - Fraction(test.null))) / se
        beyond = np.zeros(len(z), bool)
        if test.side != "less":
            beyond |= z > critical
        if test.side != "greater":
            beyond |= z < -critical
        tested = usable & held
        return Tally(
            int((tested & ~flat & beyond).sum()),
            int((tested & flat).sum()),
            int((usable & ~held).sum()),
        )


def _combined(scales: Sequence[float], parts: np.ndarray) -> np.ndarray:
    """The sum of the parts, each times its scale; from the highest limb down a zero is exact."""
    return sum(scale * part for scale, part in zip(scales, parts, strict=True))


def treated_rate(rate: float, effect: float) -> Fraction:
    """The rate plus an effect, both as the decimals they print as: 0.1 and 0.9 make 1 (§3)."""
    return Fraction(repr(float(rate))) + Fraction(repr(float(effect)))


def coins(rng: np.random.Generator, chance: float, shape: int | tuple[int, ...]) -> np.ndarray:
    """Tosses that come up with this chance; a certain one draws nothing."""
    if chance in (0.0, 1.0):
        return np.full(shape, chance == 1.0)
    return rng.random(shape) < chance


def _supported(arms: np.ndarray, treatments: int) -> np.ndarray:
    """The studies in which control and every arm hold each period of the cycle at least once."""
    good = np.ones(len(arms), bool)
    for code in range(treatments + 1):
        held = arms == code
        good &= (held.any(axis=(1, 2)) & ~held.all(axis=(1, 2))).all(axis=-1)
    return good


def _cycles(law: Law, ranks: Sequence[int]) -> np.ndarray:
    """The orders of a cycle at these ranks, as arm codes."""
    codes = {arm: code for code, arm in enumerate((law.control, *law.treatments))}
    return np.array([[codes[arm] for arm in arrangement(law, rank)] for rank in ranks], np.int8)
