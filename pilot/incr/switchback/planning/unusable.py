"""The chance that a schedule, once drawn, could not be analysed.

Only the design enters, never an outcome. Every sum here is over outcomes that cancel, so it is taken
in whole numbers and decimals. Section numbers are those of pilot/features/sbplan/method.md.
"""

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from decimal import Context, Decimal, localcontext
from functools import lru_cache
from itertools import combinations

from incr.errors import check_count
from incr.switchback.declare import LAWS, Declared, named
from incr.switchback.numeric import accepted_counts
from incr.switchback.types import Law, refuse

MOST = 2**53  # units, cycles and draws: whole numbers that a float still counts
CONTROL = "(control)"  # no law a user writes has a treatment of this name
MOST_ARMS = 10  # of a coin whose whole design is asked about: every set of them is a term
MOST_WORK = 50_000_000  # steps of a sum over the orders of a cycle, about ten seconds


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
    return _fixed_count(law, draws, arm)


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
        if len(arms) > MOST_ARMS:
            each = [float(_lost(windows, control, [one]) ** series) for one in arms]
            details = {"at_least": max(each), "at_most": min(1.0, math.fsum(each))}
            _too_many_terms("arm", len(arms), details)
        total = sum(
            (-1) ** (size + 1) * _lost(windows, control, some) ** series
            for size in range(1, len(arms) + 1)
            for some in combinations(arms, size)
        )
        return min(1.0, max(0.0, float(total)))


# A fixed count (§2.5)

Pattern = tuple[tuple[int, ...], int]  # the arms a position may hold, and the pattern's weight


def _fixed_count(law: Law, draws: int, arm: str | None) -> float:
    """The chance that some position of the cycle never holds an arm it is needed for."""
    treated = law.treated_periods
    if arm is None or len(treated) == 1:
        sizes = (law.controls, *treated.values())
        patterns = _any_missing(len(sizes))
        if _work(sizes, patterns) > MOST_WORK:
            details = _bounds(law, draws, sizes)
            _too_many_terms("periods", law.periods, details)
        return _missing(sizes, patterns, draws)
    sizes = _pair(law, arm)
    if _work(sizes, ONE_OF_PAIR) > MOST_WORK:
        _too_many_terms("periods", law.periods, None)
    return _missing(sizes, ONE_OF_PAIR, draws)


# One arm against control among others: a position that never held either is no part of the
# comparison, so only one of the two missing spoils it. Arms: control, the treatment, all others.
ONE_OF_PAIR: list[Pattern] = [((2,), 2), ((0, 2), -1), ((1, 2), -1), ((0, 1, 2), 1)]


def _pair(law: Law, arm: str) -> tuple[int, int, int]:
    count = law.treated_periods[arm]
    return law.controls, count, law.periods - law.controls - count


def _any_missing(arms: int) -> list[Pattern]:
    """The patterns for "no position lacks any arm": every set of arms a position may still hold."""
    return [
        (some, (-1) ** (arms - size))
        for size in range(1, arms + 1)
        for some in combinations(range(arms), size)
    ]


def _missing(sizes: tuple[int, ...], patterns: Sequence[Pattern], draws: int) -> float:
    """The chance of a missing arm, by inclusion and exclusion over a pattern for every position.

    `sizes` holds the periods of each arm in a cycle, and the last pattern allows every arm. A
    pattern given to every position leaves some orders of a cycle, which all draws must have.
    """
    periods, terms = sum(sizes), Counter()  # orders left -> the summed weights of what leaves them

    def place(at: int, left: int, orders: Mapping[tuple[int, ...], int], weight: int) -> None:
        """Give pattern `at` and those after it to `left` positions.

        `orders` counts the ways the others were filled, by the periods each arm has left.
        """
        allowed, sign = patterns[at]
        if at == len(patterns) - 1:
            terms[sum(ways * _orders(rest) for rest, ways in orders.items())] += weight
            return
        for taken in range(left + 1):
            place(at + 1, left - taken, orders, weight * math.comb(left, taken) * sign**taken)
            orders = _one_more(orders, allowed)
            if not orders:
                return

    place(0, periods, {sizes: 1}, 1)
    every = _orders(sizes)
    del terms[every]  # the pattern without a restriction, whose term is 1
    digits = math.ceil(periods * math.log10(sum(abs(sign) for _, sign in patterns))) + 30
    with localcontext(Context(prec=digits)):
        chances = (weight * (Decimal(ways) / every) ** draws for ways, weight in terms.items())
        return min(1.0, max(0.0, float(-sum(chances))))


def _one_more(
    orders: Mapping[tuple[int, ...], int], allowed: Sequence[int]
) -> dict[tuple[int, ...], int]:
    """The ways after one more position is filled with one of the arms allowed there."""
    found = Counter()
    for rest, ways in orders.items():
        for arm in allowed:
            if rest[arm]:
                found[(*rest[:arm], rest[arm] - 1, *rest[arm + 1 :])] += ways
    return found


def _orders(sizes: Sequence[int]) -> int:
    """The orders of a cycle with these periods per arm."""
    return math.factorial(sum(sizes)) // math.prod(map(math.factorial, sizes))


def _work(sizes: Sequence[int], patterns: Sequence[Pattern]) -> int:
    """About how many steps `_missing` takes: patterns over positions, times ways to fill them."""
    placed = len(patterns) - 1
    return math.comb(sum(sizes) + placed, placed) * math.prod(
        size + 1 for size in sorted(sizes)[:-1]
    )


def _bounds(law: Law, draws: int, sizes: Sequence[int]) -> dict[str, float]:
    """Between what the chance lies when the sum over the whole design is too long."""
    pairs = [_pair(law, arm) for arm in law.treatments]
    known = [
        _missing(pair, ONE_OF_PAIR, draws)
        for pair in pairs
        if _work(pair, ONE_OF_PAIR) <= MOST_WORK
    ]
    most = law.periods * sum((1.0 - size / law.periods) ** draws for size in sizes)
    return {"at_least": max(known, default=0.0), "at_most": min(1.0, most)}


def _too_many_terms(field: str, value: object, details: Mapping[str, float] | None) -> None:
    route = "arm=<one treatment arm>, or fewer periods or arms"
    reason = "the exact sum over this design has too many terms"
    refuse("out_of_range", field=field, value=value, route=route, reason=reason, details=details)
