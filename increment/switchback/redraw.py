"""The schedules an arm's law could have drawn over the observed draws, with their chances, and the
p-values, limits and ends they give to an estimate's statistic (§5). Section numbers are those of
docs/development/methods/switchback.md.
"""

import itertools
import math
from collections.abc import Callable, Mapping
from fractions import Fraction
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from increment.switchback import schedule
from increment.switchback.levels import code, levels, spreadless
from increment.switchback.numeric import Exact, accepted_counts
from increment.switchback.types import Law, Panel, PeriodValues, Pieces

ENUMERATED = 4096  # schedules enumerated when there are at most this many
DRAWN = 9999  # admitted schedules drawn, when there are more
START = 20261231  # the seed's first word, so that a draw is the same wherever it is made
BATCHES = 50  # batches of DRAWN candidates, at most
CHUNK = 2000  # schedules whose summaries are read at once
CELLS = 2**21  # random keys drawn at once for the subsets of a fixed count
EPS = 2.0**-40  # a spread below this share of the mean square is none (§5)
TOL = 1e-9  # the tolerance of which side of an observed statistic a schedule falls
FLOOR = 1e-4  # the least level that drawn schedules are read at
FAR = 1e100  # past it a null's p-value is its limit to float precision, and squares would overflow
SIDES = ("two-sided", "greater", "less")


class Redraws(NamedTuple):
    """The admitted schedules an arm's law could have drawn, over the observed draws (§5).

    Paired orders pick one of two orders in each draw. A fixed count picks which of the pair's
    positions in each draw the arm takes, as a bit mask over them, so that no table of every
    arrangement is ever made.
    """

    rows: np.ndarray  # (draws, periods): the observed codes of each draw
    pairs: np.ndarray  # (draws, positions): the pair's positions in each draw
    keys: tuple[int, ...]  # a draw's picks, where there are at most ENUMERATED; else none
    picks: np.ndarray  # (schedules, draws): the order (paired) or the arm's mask (a fixed count)
    classes: np.ndarray | None  # per schedule: its class of equal chance; None when drawn
    chances: tuple[Fraction, ...]  # the exact chance of one schedule of each class
    least: Mapping[str, float]  # the smallest p-value by side
    rise: np.ndarray  # (schedules, replicates): the treated level of ones, less 1, of every metric
    q: np.ndarray  # (schedules, replicates): Q of every metric (§5)


def draw(panel: Panel, arm: str) -> Redraws:
    """The schedules an arm's law could have drawn, enumerated when there are few, else drawn."""
    law, rows = panel.law, schedule.draws(panel)
    pairs, keys = _pairs(law, arm, rows), _keys(law, arm)
    listed = _enumerated(law, arm, rows, pairs)
    if listed is not None:
        picks, classes, chances = listed
    else:
        rng = np.random.default_rng([START, law.treatments.index(arm) + 1])
        kept, count = [], 0
        for _ in range(BATCHES):
            candidates = _candidates(law, arm, rng, len(rows), pairs.shape[1], keys)
            ok = _admit(law, arm, rows, pairs, candidates)
            kept.append(candidates[ok])
            count += int(ok.sum())
            if count >= DRAWN:
                break
        picks, classes, chances = np.concatenate(kept)[:DRAWN], None, ()
    least = _least(panel, arm, None if classes is None else len(picks))
    rise, q = _q(panel, arm, rows, pairs, keys, picks)
    return Redraws(rows, pairs, keys, picks, classes, chances, least, rise, q)


def wide(law: Law, arm: str) -> bool:
    """Whether a fixed count holds more than 64 periods for control and the arm in a cycle: no
    mask holds its positions, so its schedules are not drawn and its row keeps Student's t."""
    return not law.paired and not law.coin and law.controls + law.treated_periods[arm] > 64


def least(panel: Panel, arm: str) -> Mapping[str, float]:
    """The smallest p-value by side, without drawing: for rows that keep Student's t, which no
    number of drawn schedules bounds."""
    law, rows = panel.law, schedule.draws(panel)
    listed = None
    if len(law.treatments) > 1 and not law.paired:
        listed = _enumerated(law, arm, rows, _pairs(law, arm, rows))
    return _least(panel, arm, None if listed is None else len(listed[0]), floor=0.0)


def _least(panel: Panel, arm: str, listed: int | None, floor: float = FLOOR) -> Mapping[str, float]:
    """A pair of several arms under a fixed count counts its own schedules where they are listed,
    as its positions move from draw to draw; every other law has its closed form."""
    law = panel.law
    if listed is not None and len(law.treatments) > 1 and not law.paired:
        m0, ma = law.controls, law.treated_periods[arm]
        return {side: max(floor, float(Fraction(_tied(m0, ma, side), listed))) for side in SIDES}
    size = len(panel.units), panel.cycles
    return {side: smallest_p(law, arm, *size, side, floor) for side in SIDES}


def _pairs(law: Law, arm: str, rows: np.ndarray) -> np.ndarray:
    """The positions that control and the arm hold in each draw, (draws, positions)."""
    at = code(law, arm)
    return np.nonzero((rows == 0) | (rows == at))[1].reshape(len(rows), -1)


def _keys(law: Law, arm: str) -> tuple[int, ...]:
    """A draw's picks: the two orders, or which of the pair's positions the arm takes, as masks;
    none where a draw has more than ENUMERATED, which are drawn one subset at a time."""
    if law.paired:
        return (0, 1)
    size, held = law.controls + law.treated_periods[arm], law.treated_periods[arm]
    if math.comb(size, held) > ENUMERATED:
        return ()
    return tuple(sum(1 << j for j in one) for one in itertools.combinations(range(size), held))


def _kind(law: Law, positions: int) -> np.dtype:
    """The smallest type that holds a draw's pick."""
    return np.min_scalar_type(1 if law.paired else 2**positions - 1)


def _enumerated(law: Law, arm: str, rows: np.ndarray, pairs: np.ndarray):
    """Every admitted schedule with its class and the chance of one of each class, or None when
    there are more than ENUMERATED. Chances are exact: a p-value at the level must read as it."""
    draws, size = len(rows), pairs.shape[1]
    count = 2 if law.paired else math.comb(size, law.treated_periods[arm])
    if count**draws > ENUMERATED:
        return None
    picks = np.array(list(itertools.product(_keys(law, arm), repeat=draws)), _kind(law, size))
    picks = picks[_admit(law, arm, rows, pairs, picks)]
    if not law.paired:  # every arrangement is equally likely
        return picks, np.zeros(len(picks), int), (Fraction(1, len(picks)),)
    first = (picks == 0).sum(axis=1)  # a schedule's chance depends on its control-first count
    p = law.chance
    each = [p**k * (1 - p) ** (draws - k) for k in range(draws + 1)]
    total = sum(int(n) * each[k] for k, n in enumerate(np.bincount(first, minlength=draws + 1)))
    return picks, first, tuple(one / total for one in each)


def _candidates(
    law: Law, arm: str, rng: np.random.Generator, draws: int, positions: int, keys: tuple
) -> np.ndarray:
    """DRAWN candidate schedules from the law: each draw's order by its chance, or a uniform subset
    of the pair's positions for the arm: one of its listed keys, or, where a draw has too many to
    list, drawn directly."""
    if law.paired:
        return (rng.random((DRAWN, draws), dtype=np.float32) >= law.probability_ct).astype(np.uint8)
    kind = _kind(law, positions)
    if keys:
        index = np.min_scalar_type(len(keys) - 1)
        return np.array(keys, kind)[rng.integers(0, len(keys), size=(DRAWN, draws), dtype=index)]
    return _subsets(rng, draws, positions, law.treated_periods[arm], kind)


def _subsets(rng, draws: int, positions: int, held: int, kind) -> np.ndarray:
    """Uniform subsets of `held` of `positions`, as masks: the smallest keys of uniform ones."""
    out = np.empty((DRAWN, draws), kind)
    step = max(1, CELLS // (draws * positions))
    for start in range(0, DRAWN, step):
        count = min(step, DRAWN - start)
        keys = rng.random((count, draws, positions), dtype=np.float32)
        chosen = np.argpartition(keys, held - 1, axis=-1)[..., :held].astype(np.uint64)
        out[start : start + count] = np.bitwise_or.reduce(np.uint64(1) << chosen, axis=-1)
    return out


def _admit(law: Law, arm: str, rows: np.ndarray, pairs: np.ndarray, picks: np.ndarray):
    """Whether each schedule passes the checks its law applies, from its summaries (§2.2)."""
    draws = len(rows)
    keep = np.empty(len(picks), bool)
    for start in range(0, len(picks), CHUNK):
        part = picks[start : start + CHUNK]
        if law.paired:  # pick 0 runs control first
            ok = schedule.admitted(law, (part == 0).sum(axis=1), None, None, draws)
        else:
            treated, control = _position_counts(pairs, rows.shape[1], part)
            ok = schedule.admitted(law, None, treated, control, draws)
        keep[start : start + len(part)] = ok
    return keep


def _position_counts(pairs: np.ndarray, periods: int, part: np.ndarray):
    """How many draws give each position of the cycle to the arm, and how many to control."""
    draws = len(pairs)
    held = np.zeros(periods)
    np.add.at(held, pairs.ravel(), 1)
    treated = np.zeros((len(part), periods), np.float32)
    for j in range(pairs.shape[1]):
        where = np.zeros((draws, periods), np.float32)
        where[np.arange(draws), pairs[:, j]] = 1
        treated += ((part >> j) & 1).astype(np.float32) @ where
    return treated, held - treated


def _tied(m0: int, ma: int, side: str) -> int:
    """How many schedules tie at the smallest p-value of a fixed count: a schedule and its mirror when
    the two arms have the same periods, on a two-sided test."""
    return 2 if side == "two-sided" and m0 == ma else 1


def smallest_p(
    law: Law, arm: str, units: int | None, cycles: int, side: str, floor: float = FLOOR
) -> float:
    """The smallest p-value any data could give on one side, over the admitted schedules (§5).

    It is the chance of the rarest group of schedules whose statistics tie, over the chance of the
    admitted ones, and never below `floor`. `units` is None for a shared schedule.
    """
    draws = _draws(law, units, cycles)
    if law.paired:
        return max(floor, _paired_least(law.probability_ct, draws, side, shared=law.shared))
    return max(floor, _fixed_least(law.controls, law.treated_periods[arm], draws, side))


def _draws(law: Law, units: int | None, cycles: int) -> int:
    """The schedules' draws: one per cycle for a shared schedule, one per unit cycle otherwise."""
    return cycles if law.shared else units * cycles


def _fewest(reaches: Callable[[int], bool], cycles: int) -> int:
    """The fewest cycles above `cycles` at which `reaches` holds; the smallest p-value falls as they grow."""
    more = cycles + 1
    while not reaches(more):
        more += 1
    return more


def advice(
    law: Law,
    arm: str,
    units: int | None,
    cycles: int,
    side: str,
    level: float,
    floor: float = FLOOR,
) -> dict[str, float | int | None]:
    """What the next experiment needs for an interval with an end (§5), by the first rule that applies.

    Own orders with fewer than three units get three. An uneven paired order gets probability 0.5,
    and the cycles that let the even law reach the level when it cannot at this size. A law that
    cannot reach the level gets the cycles that let it. Otherwise the draws were too few: one more
    cycle, or one more unit for an own order. Unset parts are None. `floor` is that of
    `smallest_p`: 0 for a row of Student's t, whose level may lie below any a redraw is read at.
    """
    plan: dict[str, float | int | None] = {"probability": None, "units": None, "cycles": None}
    if not law.shared and units is not None and units < 3:
        reached = smallest_p(law, arm, 3, cycles, side, floor) < level
        fewest = (
            None
            if reached
            else _fewest(lambda c: smallest_p(law, arm, 3, c, side, floor) < level, cycles)
        )
        return plan | {"units": 3, "cycles": fewest}
    if law.paired and law.probability_ct != 0.5:

        def even(c: int) -> float:
            return max(floor, _paired_least(0.5, _draws(law, units, c), side, shared=law.shared))

        if even(cycles) < level:
            return plan | {"probability": 0.5}
        fewest = _fewest(lambda c: even(c) < level, cycles)
        return plan | {"probability": 0.5, "cycles": fewest}
    if smallest_p(law, arm, units, cycles, side, floor) >= level:
        fewest = _fewest(lambda c: smallest_p(law, arm, units, c, side, floor) < level, cycles)
        return plan | {"cycles": fewest}
    if law.shared or units is None:  # a shared schedule has no units
        return plan | {"cycles": cycles + 1}
    return plan | {"units": units + 1}


def _paired_least(p: float, draws: int, side: str, *, shared: bool) -> float:
    """Paired orders: the chance of a schedule with k control-first cycles is p^k (1 - p)^(D - k)."""
    least, greatest = accepted_counts(draws, p)
    if shared:
        least, greatest = max(least, 1), min(greatest, draws - 1)
    counts = range(least, greatest + 1)
    log_chance = {k: k * math.log(p) + (draws - k) * math.log(1 - p) for k in counts}
    log_number = {
        k: math.lgamma(draws + 1) - math.lgamma(k + 1) - math.lgamma(draws - k + 1) for k in counts
    }
    admitted = _logsumexp([log_number[k] + log_chance[k] for k in counts])
    if side != "two-sided":
        rarest = min(log_chance[least], log_chance[greatest])
    elif p == 0.5:
        rarest = math.log(2) + draws * math.log(0.5)
    else:
        candidates = [
            log_chance[k] for k in {max(least, 1), min(greatest, draws - 1)} if k in counts
        ]
        ends = [log_chance[k] for k in (0, draws) if k in counts and (k == least or k == greatest)]
        if ends:
            candidates.append(_logsumexp(ends))
        rarest = min(candidates)
    return math.exp(rarest - admitted)


def _logsumexp(values: list[float]) -> float:
    top = max(values)
    return top + math.log(sum(math.exp(value - top) for value in values))


@lru_cache(maxsize=256)  # a search asks the same sizes again and again, in exact counts
def _fixed_least(controls: int, held: int, draws: int, side: str) -> float:
    """A fixed count: every admitted schedule is equally likely. Their number N counts the draws
    with no position always control and none always treated, by inclusion and exclusion."""
    size = controls + held
    number = 0
    for never in range(size + 1):
        for always in range(size - never + 1):
            if held - always < 0:
                continue
            ways = math.factorial(size)
            ways //= (
                math.factorial(never)
                * math.factorial(always)
                * math.factorial(size - never - always)
            )
            number += (
                (-1) ** (never + always)
                * ways
                * math.comb(size - never - always, held - always) ** draws
            )
    if not number:  # no draw of this size passes the checks
        return 1.0
    return float(Fraction(_tied(controls, held, side), number))


def pieces(
    panel: Panel, measure: PeriodValues, arm: str, draws: Redraws, centre: Fraction
) -> Pieces:
    """The per-schedule pieces of the adjusted statistic at the estimate `centre` (§5).

    The outcome less `centre` times the observed treated indicator, less each unit-cycle's period-0
    value (which cancels from every contrast), is taken exactly in whole numbers, divided by its
    largest term, and only then made floats: no float holds every metric's own unit.
    """
    law, outcome = panel.law, measure.outcome
    exact_held = panel.holds(arm).astype(object)
    raw = outcome.values.astype(object)
    step = centre / outcome.unit
    shifted = raw * step.denominator - step.numerator * exact_held
    shifted = shifted - shifted[:, :, :1]
    terms, constant = _terms(law, arm, draws, _per_draw(law, shifted))
    largest = max(1, max(abs(int(v)) for v in (*terms.flat, *constant.flat)))
    scale = outcome.unit / step.denominator * _unit(panel, arm) * largest
    contrast = _summed(law, _floats(terms, largest), _floats(constant, largest), draws)
    stat_p = contrast + float(centre / scale) * draws.rise
    p, q = stat_p.mean(axis=1), draws.q.mean(axis=1)
    dp, dq = stat_p - p[:, None], draws.q - q[:, None]
    replicates = stat_p.shape[1]

    def recheck(i: int, tau: Fraction) -> bool:
        """Whether schedule i leaves its replicates' contrasts at the effect tau no more apart than
        rounding the data leaves, decided in whole numbers as the estimate decides it."""
        one = _schedule(law, arm, draws, i).reshape(-1, panel.cycles, law.periods)
        step = tau / outcome.unit
        whole = raw * step.denominator - step.numerator * (exact_held - (one == code(law, arm)))
        top, bottom, unit = levels(law, one, arm, Exact(whole, outcome.unit / step.denominator))
        return spreadless(top, bottom, unit, outcome)

    return Pieces(
        p=p,
        q=q,
        pp=(dp * dp).sum(axis=1),
        pq=(dp * dq).sum(axis=1),
        qq=(dq * dq).sum(axis=1),
        classes=draws.classes,
        chances=draws.chances,
        scale=scale,
        n=replicates,
        recheck=recheck,
        ends={},
        uneven=law.paired and law.probability_ct != 0.5,
        few_units=not law.shared and len(panel.units) < 3,
        centre=centre,
    )


def _floats(values: np.ndarray, largest: int) -> np.ndarray:
    """Whole numbers over their largest, each rounded once."""
    return np.array([int(v) / largest for v in values.flat], float).reshape(values.shape)


def _per_draw(law: Law, values: np.ndarray) -> np.ndarray:
    """The values of each independent draw, (draws, periods): a unit-cycle's own, or a shared
    cycle's summed over its units, as `levels` sums them."""
    return values.sum(axis=0) if law.shared else values.reshape(-1, values.shape[-1])


def _terms(law: Law, arm: str, draws: Redraws, values: np.ndarray):
    """What `levels` adds up, per draw, into the contrast of a replicate, in its whole-number
    weights. Paired orders: the contrast under each order, (draws, 2), and no constant. A fixed
    count: controls + treated times each pair position's value, (draws, positions), which counts
    where the arm's mask has that position, less treated times the pair's total, (draws,)."""
    at = code(law, arm)
    if law.paired:
        orders = np.array([[0, at], [at, 0]])
        chance = law.chance
        first, second = chance.numerator, chance.denominator - chance.numerator
        weight = np.array([second, first], object)
        contrast = [(values * np.where(one == at, 1, -1)).sum(axis=1) for one in orders]
        return np.stack(contrast, axis=1) * weight, np.zeros(len(values), object)
    held = law.treated_periods[arm]
    pair = np.take_along_axis(values, draws.pairs, axis=1)
    return pair * (law.controls + held), -held * pair.sum(axis=1)


def _unit(panel: Panel, arm: str) -> Fraction:
    """The unit of the levels' whole-number weights, as `levels` gives it."""
    return levels(panel.law, panel.arms, arm, Exact(np.ones(panel.arms.shape, object)))[2]


def _summed(law: Law, terms: np.ndarray, constant: np.ndarray, draws: Redraws) -> np.ndarray:
    """Each schedule's replicate sums of its per-draw terms, (schedules, replicates), a chunk at a
    time: the draws of a replicate are consecutive (a unit's cycles, or one shared cycle).

    Each draw's value under its first key is summed once, and each other key adds its difference
    where it is picked: one pass for paired orders, or for a fixed count with few keys. A fixed
    count with more keys than positions adds each position where its bit is set.
    """
    picks, keys, replicates = draws.picks, draws.keys, draws.rise.shape[1]
    per = len(terms) // replicates
    if law.paired:
        values = terms
    elif keys and len(keys) - 1 <= terms.shape[1]:
        bits = np.array([[(key >> j) & 1 for j in range(terms.shape[1])] for key in keys])
        values = constant[:, None] + terms @ bits.T
    else:
        values = None
    if values is not None:
        base = values[:, 0].reshape(replicates, per).sum(axis=1)
        moves = [
            (values[:, k] - values[:, 0]).reshape(replicates, per) for k in range(1, len(keys))
        ]
    else:
        base = constant.reshape(replicates, per).sum(axis=1)
    out = np.empty((len(picks), replicates))
    for start in range(0, len(picks), CHUNK):
        part = picks[start : start + CHUNK].reshape(-1, replicates, per)
        total = np.broadcast_to(base, (len(part), replicates)).copy()
        if values is not None:
            for key, move in zip(keys[1:], moves, strict=True):
                total += np.where(part == key, move, 0.0).sum(axis=-1)
        else:
            for j in range(terms.shape[1]):
                bit = ((part >> j) & 1).astype(bool)
                total += np.where(bit, terms[:, j].reshape(replicates, per), 0.0).sum(axis=-1)
        out[start : start + len(part)] = total
    return out


def _schedule(law: Law, arm: str, draws: Redraws, i: int) -> np.ndarray:
    """Schedule i's codes, (draws, periods)."""
    at, pick = code(law, arm), draws.picks[i]
    if law.paired:
        return np.where(pick[:, None] == 0, np.array([0, at]), np.array([at, 0]))
    rows = draws.rows.copy()
    positions = np.arange(draws.pairs.shape[1])
    treated = ((pick[:, None].astype(np.uint64) >> positions.astype(np.uint64)) & 1).astype(bool)
    np.put_along_axis(rows, draws.pairs, np.where(treated, at, 0), axis=1)
    return rows


def _q(panel: Panel, arm: str, rows: np.ndarray, pairs: np.ndarray, keys: tuple, picks):
    """Of every metric alike, (schedules, replicates): the treated level of ones less 1, and Q, that
    less the contrast of the observed treated periods (§5)."""
    law, unit = panel.law, float(_unit(panel, arm))
    replicates = panel.cycles if law.shared else len(panel.units)
    shape = (len(pairs), replicates)
    stub = Redraws(rows, pairs, keys, picks, None, (), {}, np.empty(shape), np.empty(shape))
    ones = _per_draw(law, np.ones(panel.arms.shape, object))
    held = _per_draw(law, panel.holds(arm).astype(object))
    if law.paired:  # each order weighs a draw's treated period by its own weight
        chance = law.chance
        weight = np.array([chance.denominator - chance.numerator, chance.numerator], object)
        top = ones[:, :1] * weight  # one period of each draw is treated, under either order
        rise = unit * _summed(law, top.astype(float), np.zeros(len(top)), stub) - 1
    else:  # the treated level of ones is 1 under every arrangement
        rise = np.zeros((len(picks), replicates))
    terms, constant = _terms(law, arm, stub, held)
    observed = unit * _summed(law, terms.astype(float), constant.astype(float), stub)
    return rise, rise - observed


def _mass(pieces: Pieces, hit: np.ndarray) -> float:
    """The exact chance of the schedules that hit, or (1 + count)/(M + 1) for drawn schedules,
    rounded once: a sum of float chances can pass 1, or fall short of the level it equals."""
    if pieces.classes is None:
        return float(Fraction(1 + int(hit.sum()), len(hit) + 1))
    counts = np.bincount(pieces.classes[hit], minlength=len(pieces.chances))
    exact = sum(int(n) * one for n, one in zip(counts, pieces.chances, strict=True))
    return min(1.0, float(exact))


def p_value(pieces: Pieces, se: float, off: Fraction, side: str) -> float:
    """The p-value on one side of an estimate's null, `off` being the estimate less the null (§5)."""
    delta = -float(off / pieces.scale)
    if abs(delta) > FAR:
        return limit_p(pieces, se, side, 1 if delta > 0 else -1)
    mean = pieces.p + delta * pieces.q
    spread = np.maximum(pieces.pp + 2 * delta * pieces.pq + delta * delta * pieces.qq, 0.0)
    n = pieces.n
    mean_square = mean * mean + spread / n
    with np.errstate(divide="ignore", invalid="ignore"):
        t = mean / np.sqrt(spread / (n * (n - 1)))
    tau = pieces.centre - off
    # Rounding leaves spread in proportion to the replicates' own size, not to the mean the null
    # adds: a constant Q, however far the null, adds none. Terms are at most 1, which floors it.
    own = pieces.p * pieces.p + (pieces.pp + delta * delta * pieces.qq) / n
    for i in np.flatnonzero(spread / (n - 1) <= EPS * np.maximum(own, 1.0)):
        if pieces.recheck(i, tau):
            # The rounding in the mean scales with the pieces it is summed from, not with itself.
            size = math.sqrt(max(mean_square[i], own[i], 1.0))
            t[i] = 0.0 if abs(mean[i]) <= TOL * size else math.copysign(math.inf, mean[i])
    observed = float(off / Fraction(se))
    # Ties within TOL of t, and within TOL of 0 however small t is: rounding leaves a t of 1e-16.
    slack = TOL * max(1.0, abs(observed))
    if side == "two-sided":
        hit = np.abs(t) >= abs(observed) - slack
    elif side == "greater":
        hit = t >= observed - slack
    else:
        hit = t <= observed + slack
    return _mass(pieces, hit)


def _se(pieces: Pieces, se: float) -> float:
    """The standard error in the pieces' unit."""
    return float(Fraction(se) / pieces.scale)


def limit_p(pieces: Pieces, se: float, side: str, toward: int) -> float:
    """The p-value on one side as the null goes to -inf (toward -1) or +inf (toward +1) (§5)."""
    n, q, se = pieces.n, pieces.q, _se(pieces, se)
    flat = pieces.qq <= EPS * n * (q * q + 1)
    if side == "two-sided":
        signed = np.abs(q) > EPS
    else:
        signed = q * (toward if side == "greater" else -toward) > 0
    spreadless = pieces.pp / (n - 1) <= EPS * (pieces.p * pieces.p + q * q + pieces.pp / n)
    faster = (
        np.abs(q) * se * math.sqrt(n) >= np.sqrt(pieces.pp / (n - 1)) * (1 - TOL)
    ) | spreadless
    return _mass(pieces, flat & signed & faster)


def ends(pieces: Pieces, se: float, side: str, level: float) -> tuple[float | None, float | None]:
    """The lower and the upper end of the effects not ruled out at `level` (§5). An end is None when
    the limit of its side's p-value is at least the level: the effects do not stop there."""
    key = side, level, se
    if key not in pieces.ends:
        lower_side = "two-sided" if side == "two-sided" else "greater"
        upper_side = "two-sided" if side == "two-sided" else "less"
        found = _end(pieces, se, lower_side, level, -1), _end(pieces, se, upper_side, level, +1)
        pieces.ends[key] = found
    return pieces.ends[key]


def _end(pieces: Pieces, se: float, side: str, level: float, toward: int) -> float | None:
    """The farthest effect on one side whose p-value is at least the level. The p-value of a
    randomization test need not fall steadily away from the estimate, so the ends hold every effect
    not ruled out: the null of a row that is not rejected is always inside its interval."""
    if limit_p(pieces, se, side, toward) >= level:
        return None
    n, p, q, pp = pieces.n, pieces.p, pieces.q, pieces.pp
    flat = pieces.qq <= EPS * n * (q * q + 1)
    pq, qq = np.where(flat, 0.0, pieces.pq), np.where(flat, 0.0, pieces.qq)
    a = n * (n - 1) * _se(pieces, se) ** 2

    def member(rows: np.ndarray, delta: np.ndarray) -> np.ndarray:
        """Whether a schedule's statistic is as far out as the observed one at delta = null - estimate:
        a (p + δq)² ≥ δ² (pp + 2δ pq + δ² qq), with the tolerance of `p_value`, and on its side."""
        mean = p[rows] + delta * q[rows]
        spread = np.maximum(pp[rows] + 2 * delta * pq[rows] + delta * delta * qq[rows], 0.0)
        far = a * mean * mean >= delta * delta * spread * (1 - 2 * TOL)
        if side == "greater":
            far &= mean > 0
        elif side == "less":
            far &= mean < 0
        return far

    # Where a schedule's membership can change: the roots of that quartic, with the tolerance in
    # it so that they are exactly where `member` turns, and where its mean changes sign.
    c = 1 - 2 * TOL
    coef = np.stack([-c * qq, -2 * c * pq, a * q * q - c * pp, 2 * a * p * q, a * p * p], axis=1)
    owners, at = _real_roots(coef)
    if side != "two-sided":
        moving = np.flatnonzero(q != 0)
        owners, at = np.concatenate([owners, moving]), np.concatenate([at, -p[moving] / q[moving]])
    outward = at * toward > 0
    owners, at = owners[outward], at[outward]
    if pieces.classes is None:
        weight = np.full(len(p), 1 / (len(p) + 1))
        total = 1 / (len(p) + 1)  # the observed schedule, which is not among those drawn
    else:
        weight = np.array([float(one) for one in pieces.chances])[pieces.classes]
        total = 0.0
    far = toward * 2 * max(float(np.abs(at).max()) if len(at) else 0.0, 1.0)
    total += weight[member(np.arange(len(p)), np.full(len(p), far))].sum()
    order = np.argsort(-np.abs(at), kind="stable")
    owners, at = owners[order], at[order]
    outside = member(owners, at * (1 + 1e-7))
    inside = member(owners, at * (1 - 1e-7))
    there = member(owners, at)
    # Roots within a relative 1e-12 of each other are one point: a schedule and its mirror tie.
    starts = np.flatnonzero(np.r_[True, np.abs(np.diff(at)) > 1e-12 * np.abs(at[1:])])
    gained = (
        np.add.reduceat(weight[owners] * (there & ~outside), starts) if len(at) else np.empty(0)
    )
    changed = (
        np.add.reduceat(weight[owners] * (inside.astype(float) - outside), starts)
        if len(at)
        else np.empty(0)
    )
    after = total + np.cumsum(changed)
    before = np.r_[total, after[:-1]]
    # The end is the outermost point at which, or just inside which, the p-value reaches the level.
    # Sums of float chances fall short of an exact p-value by far less than 1e-12 of the level, and
    # two exact p-values differ by far more.
    reached = np.flatnonzero(np.maximum(before + gained, after) >= level * (1 - 1e-12))
    delta = at[starts[reached[0]]] if len(reached) else 0.0
    return float(pieces.centre + Fraction(float(delta)) * pieces.scale)


def _real_roots(coef: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where each row's polynomial (highest power first) can change sign, as (row, point) pairs: the
    real part of every root. A near-double root comes back with a small imaginary part, and a point
    where nothing changes costs nothing, as membership is read on both sides of it. A row whose
    coefficients are all 0 has none."""
    rows, roots = [], []
    nonzero = coef != 0
    lead = np.where(nonzero.any(axis=1), nonzero.argmax(axis=1), coef.shape[1] - 1)
    for first in range(coef.shape[1] - 1):
        which = np.flatnonzero(lead == first)
        degree = coef.shape[1] - 1 - first
        if not len(which):
            continue
        monic = coef[which, first + 1 :] / coef[which, first : first + 1]
        companion = np.zeros((len(which), degree, degree))
        companion[:, 0, :] = -monic
        companion[:, np.arange(1, degree), np.arange(degree - 1)] = 1.0
        values = np.linalg.eigvals(companion)
        rows.append(np.repeat(which, degree))
        roots.append(values.real.ravel())
    if not rows:
        return np.empty(0, int), np.empty(0)
    return np.concatenate(rows), np.concatenate(roots)
