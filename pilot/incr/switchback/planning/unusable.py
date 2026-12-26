"""The chance that a schedule, once drawn, could not be analysed.

Only the design enters, never an outcome. Section numbers are those of pilot/features/sbplan/method.md.
"""

import math
from collections.abc import Sequence
from contextlib import AbstractContextManager
from decimal import Context, Decimal, localcontext
from functools import lru_cache
from itertools import combinations

import numpy as np

from incr.errors import check_count
from incr.switchback.declare import LAWS, Declared, named
from incr.switchback.numeric import accepted_counts
from incr.switchback.types import Law, refuse

MOST = 2**53  # units, cycles and draws: whole numbers that a float still counts
CONTROL = "(control)"  # no law a user writes has a treatment of this name
SCHEDULES = 100_000  # drawn to count those that cannot be analysed: fewer when a schedule is long
DRAWN = 30_000_000  # periods of all of them together
BATCH = 2_000_000  # periods drawn at a time


def unusable_chance(
    law: Declared,
    *,
    cycles: int,
    units: int | None = None,
    arm: str | None = None,
) -> float:
    """The chance that a schedule drawn once under a law could not be analysed.

    With several treatment arms it is the chance that any of them could not be compared with
    control, or with `arm` that this one could not. Units that share a schedule need no `units`.
    """
    if type(law) not in LAWS.values():
        route = "law=incr.switchback.FixedCount(...), Paired(...) or Coin(...)"
        refuse("invalid_option", field="law", value=law, route=route)
    law = named(law, CONTROL)
    if arm is not None and arm not in law.treatments:
        route = f"arm=<one of {', '.join(map(repr, law.treatments))}> or without arm="
        refuse("invalid_option", field="arm", value=arm, route=route)
    units, cycles = check_design(law, units, cycles)
    if law.coin:
        return _coin(law, 1 if law.shared else units, cycles, arm)
    draws = cycles if law.shared else units * cycles
    if law.paired:
        return split_chances(draws, law.probability_ct, shared=law.shared)[1]
    treated = law.treated_periods
    arms = (treated[arm],) if arm else tuple(treated.values())
    return positions_lost(law.controls, arms, law.periods - law.controls - sum(arms), draws)


def check_design(law: Law, units: object, cycles: object) -> tuple[int | None, int]:
    """Whole numbers of units and cycles a schedule can have; `units` may be None if it is shared."""
    if units is not None or not law.shared:
        units = check_size(law, "units", units)
    cycles = check_size(law, "cycles", cycles)
    if units is not None and units * cycles > MOST:
        route, reason = "units= and cycles= with a smaller product", "that many cycles are drawn"
        refuse("out_of_range", field="units", value=units, route=route, reason=reason)
    return units, cycles


def least_size(law: Law, name: str) -> int:
    """The fewest units, or cycles of a unit, that a schedule can be analysed with."""
    if name == "units":
        return 1 if law.shared or law.coin else 2
    return 4 if law.coin else 2 if law.shared else 1


def check_size(law: Law, name: str, value: object) -> int:
    """The whole number given as `units` or as `cycles`."""
    if value is None:
        what = "<how many units>" if name == "units" else "<how many each unit runs>"
        refuse("missing_option", field=name, value=None, route=f"{name}={what}")
    if check_count(name, value, least_size(law, name)) > MOST:
        refuse("out_of_range", field=name, value=value, route=f"{name}=<a smaller number>")
    return int(value)


# Paired orders (§2.2)


@lru_cache(maxsize=1024)  # a search asks for the same few designs again and again
def split_chances(draws: int, chance: float, *, shared: bool) -> tuple[float, float]:
    """The chances that a paired schedule can be analysed, and that it cannot.

    The split of its orders must be plausible, and a shared schedule must hold both orders.
    """
    from scipy.stats import binom  # slow to load

    least, most = accepted_counts(draws, chance)
    if shared:
        least, most = max(least, 1), min(most, draws - 1)
    if least > most:
        return 0.0, 1.0
    lost = float(binom.cdf(least - 1, draws, chance) + binom.sf(most, draws, chance))
    if draws * min(chance, 1.0 - chance) >= 5.0:
        return 1.0 - lost, lost
    # A rare order: what is left is the small number, and a difference from 1 would lose it.
    return math.fsum(binom.pmf(range(least, most + 1), draws, chance)), lost


# A coin per window (§2.4)


def support(series: int, windows: int, control: float, arm: float) -> tuple[float, float, float]:
    """The chances that some series supports an arm against control, that none does, and of one.

    A series supports an arm with two windows of its own and two of control.
    """
    with _digits(control, arm):
        lost = _lost(windows, control, [arm])
        unusable = lost**series
        return float(1 - unusable), float(unusable), float(1 - lost)


def _digits(*chances: float) -> AbstractContextManager:
    """Decimals enough for the difference from 1 of a chance built from fourth powers of these."""
    return localcontext(Context(prec=60 + 4 * max(0, math.ceil(-math.log10(min(chances))))))


def _lost(windows: int, control: float, arms: Sequence[float]) -> Decimal:
    """The chance that one series supports none of these arms."""
    every = (control, *arms)
    return _few(windows, (control,)) + _few(windows, arms) - _few(windows, every)


def _few(windows: int, chances: Sequence[float]) -> Decimal:
    """The chance that every one of these arms gets at most one window."""
    chances = list(map(Decimal, chances))
    rest = max(Decimal(0), 1 - sum(chances))
    ways = [Decimal(1)] + [Decimal(0)] * len(chances)  # by how many of the arms get their one
    for chance in chances:
        for k in range(len(chances), 0, -1):
            ways[k] += ways[k - 1] * chance
    return sum(
        math.perm(windows, k) * way * (rest ** (windows - k) if windows > k else 1)
        for k, way in enumerate(ways[: windows + 1])
    )


def _coin(law: Law, series: int, windows: int, arm: str | None) -> float:
    """The chance that some arm is supported by no series, by inclusion and exclusion."""
    shares = law.probability_treated
    arms, control = [shares[arm]] if arm else list(shares.values()), law.control_chance
    with _digits(control, *arms):
        total = sum(
            (-1) ** (size + 1) * _lost(windows, control, some) ** series
            for size in range(1, len(arms) + 1)
            for some in combinations(arms, size)
        )
        return min(1.0, max(0.0, float(total)))


# A fixed count


@lru_cache(maxsize=1024)
def positions_lost(control: int, arms: tuple[int, ...], others: int, draws: int) -> float:
    """The chance that a position of the cycle never holds control, or never one of these arms.

    Each is given by its periods in a cycle. A position that never held any of them, because
    `others` filled it, is no part of the comparison. A chance of 0.01 or more is counted in drawn
    schedules, to about 0.002 when they are short; below it two such positions at once hardly happen.
    """
    needed, periods = (control, *arms), control + sum(arms) + others
    likely = periods * math.fsum((1.0 - one / periods) ** draws for one in needed)
    if likely < 0.01:
        return likely
    codes = np.repeat(np.arange(len(needed) + 1), (*needed, others)).astype(np.int8)
    schedules = min(SCHEDULES, max(200, DRAWN // (draws * periods)))
    together = max(1, BATCH // (draws * periods))
    rng, lost = np.random.default_rng(0), 0
    for start in range(0, schedules, together):
        shape = min(together, schedules - start), draws, periods
        drawn = rng.permuted(np.broadcast_to(codes, shape), axis=-1)
        held = np.stack([(drawn == code).any(axis=1) for code in range(len(needed))])
        lost += int((held.any(axis=0) & ~held.all(axis=0)).any(axis=1).sum())
    return lost / schedules
