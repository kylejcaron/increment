"""The schedules an arm's law could have drawn over the observed draws, with their chances, and the
p-values, limits and ends they give to an estimate's statistic (§5). Section numbers are those of
docs/development/methods/switchback.md.
"""

import itertools
import math
from collections.abc import Mapping
from dataclasses import replace
from fractions import Fraction
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from increment.switchback import schedule
from increment.switchback.levels import code, levels, variance
from increment.switchback.numeric import Exact, accepted_counts
from increment.switchback.types import Law, Panel, PeriodValues, Pieces

ENUMERATED = 4096  # schedules enumerated when there are at most this many
DRAWN = 9999  # admitted schedules drawn, when there are more
START = 20261231  # the seed's first word, so that a draw is the same wherever it is made
BATCHES = 50  # batches of DRAWN candidates, at most
CHUNK = 2000  # schedules whose summaries are read at once
CELLS = 2**21  # draws of schedules, or bits of picks, handled at once
LISTED = 24  # positions up to which every subset of a draw is listed, from 2**24 masks at most
HEAD = 64  # draws read first to admit a schedule: most have each position both ways by then
EPS = 2.0**-40  # a spread below this share of the mean square is none (§5)
TOL = 1e-9  # the tolerance of which side of an observed statistic a schedule falls
FLOOR = 1e-4  # the least p-value of drawn schedules: a level at or below it is refused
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
    picks: np.ndarray  # (schedules, draws): the order (paired) or the arm's mask (a fixed count)
    classes: np.ndarray | None  # per schedule: its class of equal chance; None when drawn
    chances: tuple[Fraction, ...]  # the exact chance of one schedule of each class
    least: Mapping[str, float]  # the smallest p-value by side
    # Summed with the first metric: by metric, its centre, its replicate sums under every schedule
    # and their scale; under None, of every metric alike, (schedules, replicates), the treated level
    # of ones less 1 and Q (§5).
    sums: dict


def draw(panel: Panel, arm: str) -> Redraws:
    """The schedules an arm's law could have drawn, enumerated when there are few, else drawn."""
    law, rows = panel.law, schedule.draws(panel)
    pairs, keys = _pairs(law, arm, rows), _keys(law, arm)
    listed = _enumerated(law, arm, rows, pairs, keys)
    if listed is not None:
        picks, classes, chances = listed
    else:
        rng = np.random.default_rng([START, law.treatments.index(arm) + 1])
        kept = []
        for _ in range(BATCHES):
            candidates = _candidates(law, arm, rng, len(rows), pairs.shape[1], keys)
            admitted = _admit(law, rows, pairs, candidates)
            kept.append(candidates if admitted.all() else candidates[admitted])
            if sum(map(len, kept)) >= DRAWN:
                break
        picks = kept[0] if len(kept) == 1 else np.concatenate(kept)[:DRAWN]
        classes, chances = None, ()
    return Redraws(rows, pairs, picks, classes, chances, least(panel, arm, listed), {})


def wide(law: Law, arm: str) -> bool:
    """Whether a fixed count holds more than 64 periods for control and the arm in a cycle: no
    mask holds its positions, so its schedules are not drawn and its row keeps Student's t."""
    return not law.paired and not law.coin and law.controls + law.treated_periods[arm] > 64


def least(panel: Panel, arm: str, listed: tuple | None = None) -> Mapping[str, float]:
    """The smallest p-value by side. A pair of several arms under a fixed count counts its own
    schedules where they are few enough to list, as its positions move from draw to draw; every
    other law has its closed form. `listed` is that list where it is made already."""
    law = panel.law
    if len(law.treatments) > 1:
        rows = schedule.draws(panel)
        listed = listed or _enumerated(law, arm, rows, _pairs(law, arm, rows), _keys(law, arm))
        if listed is not None:
            m0, ma = law.controls, law.treated_periods[arm]
            return {side: float(Fraction(_tied(m0, ma, side), len(listed[0]))) for side in SIDES}
    return {side: smallest_p(law, arm, len(panel.units), panel.cycles, side) for side in SIDES}


def _pairs(law: Law, arm: str, rows: np.ndarray) -> np.ndarray:
    """The positions that control and the arm hold in each draw, (draws, positions)."""
    at = code(law, arm)
    return np.nonzero((rows == 0) | (rows == at))[1].reshape(len(rows), -1)


def _keys(law: Law, arm: str) -> tuple[int, ...] | np.ndarray:
    """A draw's picks: the two orders, or which of the pair's positions the arm takes, as masks.
    Past LISTED positions there are none: subsets are drawn one position at a time."""
    if law.paired:
        return (0, 1)
    size, held = law.controls + law.treated_periods[arm], law.treated_periods[arm]
    if math.comb(size, held) <= ENUMERATED:
        return tuple(sum(1 << j for j in one) for one in itertools.combinations(range(size), held))
    if size > LISTED:
        return ()
    every = np.arange(2**size, dtype=np.uint32)
    return every[np.bitwise_count(every) == held].astype(_kind(size))


def _kind(positions: int) -> np.dtype:
    """The smallest type that holds a draw's pick."""
    return np.min_scalar_type(2**positions - 1)


def _enumerated(law: Law, arm: str, rows: np.ndarray, pairs: np.ndarray, keys: tuple):
    """Every admitted schedule with its class and the chance of one of each class, or None when
    there are more than ENUMERATED. Chances are exact: a p-value at the level must read as it."""
    draws, size = len(rows), pairs.shape[1]
    count = 2 if law.paired else math.comb(size, law.treated_periods[arm])
    if count**draws > ENUMERATED:
        return None
    picks = np.array(list(itertools.product(keys, repeat=draws)), _kind(size))
    picks = picks[_admit(law, rows, pairs, picks)]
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
    kind = _kind(positions)
    if len(keys):
        index = np.min_scalar_type(len(keys) - 1)
        return np.asarray(keys, kind)[rng.integers(0, len(keys), size=(DRAWN, draws), dtype=index)]
    return _subsets(rng, draws, positions, law.treated_periods[arm], kind)


def _subsets(rng, draws: int, positions: int, held: int, kind) -> np.ndarray:
    """Uniform subsets of `held` of `positions`, as masks: each position in turn is taken with the
    chance that the places still to fill have among the positions left, in whole numbers."""
    out = np.empty((DRAWN, draws), kind)
    step = max(1, CELLS // draws)
    for start in range(0, DRAWN, step):
        count = min(step, DRAWN - start)
        need = np.full((count, draws), held, np.uint8)
        mask = np.zeros((count, draws), np.uint64)
        for j in range(positions):
            take = rng.integers(0, positions - j, size=(count, draws), dtype=np.uint8) < need
            need -= take
            mask |= take.astype(np.uint64) << np.uint64(j)
        out[start : start + count] = mask
    return out


def _admit(law: Law, rows: np.ndarray, pairs: np.ndarray, picks: np.ndarray) -> np.ndarray:
    """Whether each schedule passes the checks its law applies, from its summaries (§2.2)."""
    draws = len(rows)
    if law.paired:  # pick 0 runs control first
        first = (picks == 0).sum(axis=1)
        fits = schedule.split_fits(law, first, draws)
        return fits & schedule.both_orders(first, draws) if law.shared else fits
    periods, head = rows.shape[1], min(draws, HEAD)
    held = np.bincount(pairs.ravel(), minlength=periods) > 0
    # A position the arm and control each hold in one of the first draws is supported: only the
    # schedules with a position not yet settled there are counted over every draw.
    treated, control = _position_counts(pairs[:head], periods, picks[:, :head])
    keep = ((treated > 0) & (control > 0) | ~held).all(axis=-1)
    for start in range(0, len(picks), CHUNK):
        rest = start + np.flatnonzero(~keep[start : start + CHUNK])
        if len(rest):
            treated, control = _position_counts(pairs, periods, picks[rest])
            keep[rest] = ~schedule.unsupported(treated, control, draws).any(-1)
    return keep


def _position_counts(pairs: np.ndarray, periods: int, part: np.ndarray):
    """How many draws give each position of the cycle to the arm, and how many to control: the set
    bits of each position, counted where it lies in each draw."""
    draws, size = pairs.shape
    held = np.bincount(pairs.ravel(), minlength=periods)
    where = np.zeros((draws * size, periods), np.float32)
    where[np.arange(draws * size), pairs.ravel()] = 1
    treated = np.empty((len(part), periods), np.float32)
    step = max(1, CELLS // (draws * size))
    for start in range(0, len(part), step):
        bits = _bits(part[start : start + step], size).reshape(-1, draws * size)
        treated[start : start + step] = bits.astype(np.float32) @ where
    return treated, held - treated


def _bits(picks: np.ndarray, size: int) -> np.ndarray:
    """Each pick's lowest `size` bits, (..., size), as 0 or 1."""
    little = picks.astype(picks.dtype.newbyteorder("<"))
    return np.unpackbits(little[..., None].view(np.uint8), axis=-1, count=size, bitorder="little")


def _tied(m0: int, ma: int, side: str) -> int:
    """How many schedules tie at the smallest p-value of a fixed count: a schedule and its mirror when
    the two arms have the same periods, on a two-sided test."""
    return 2 if side == "two-sided" and m0 == ma else 1


def smallest_p(law: Law, arm: str, units: int | None, cycles: int, side: str) -> float:
    """The smallest p-value any data could give on one side, over the admitted schedules (§5).

    It is the chance of the rarest group of schedules whose statistics tie, over the chance of the
    admitted ones. `units` is not read of a shared schedule, which draws once a cycle.
    """
    draws = cycles if law.shared else units * cycles
    if law.paired:
        return _paired_least(law.probability_ct, draws, side, shared=law.shared)
    return _fixed_least(law.controls, law.treated_periods[arm], draws, side)


TYPICAL = 21  # schedules whose own smallest p a plan of several arms of a fixed count reads
TRIED = 400  # candidates, of which the first TYPICAL that can be analysed are read


def planned_p(law: Law, arm: str, units: int | None, cycles: int, side: str) -> float:
    """The smallest p-value to expect of a size before its schedule is drawn: `smallest_p`, or
    for several arms of a fixed count the median over `_drawn_p`, so that most schedules reach a
    level above it."""
    drawn = _drawn_p(law, arm, units, cycles, side)
    return smallest_p(law, arm, units, cycles, side) if drawn is None else float(np.median(drawn))


def reaching(law: Law, arm: str, units: int | None, cycles: int, side: str, level: float) -> float:
    """The share of the schedules of a size whose test can reject at this level, where a size has
    been found reachable: 1 where every schedule has the same smallest p-value."""
    drawn = _drawn_p(law, arm, units, cycles, side)
    return 1.0 if drawn is None else float(np.mean(np.asarray(drawn) < level))


def _drawn_p(
    law: Law, arm: str, units: int | None, cycles: int, side: str
) -> tuple[float, ...] | None:
    """Of several arms of a fixed count the analysis holds the other arms' places and counts the
    schedules left, which depend on the schedule that ran: where they are listed, the analysis' own
    smallest p-value of a few schedules drawn from the law. None where one number holds for all."""
    draws = cycles if law.shared else units * cycles
    if len(law.treatments) == 1 or law.paired:
        return None
    if draws >= ENUMERATED.bit_length():  # two orders a draw are too many; the power would be huge
        return None
    if math.comb(law.controls + law.treated_periods[arm], law.controls) ** draws > ENUMERATED:
        return None
    counts = tuple(law.treated_periods[one] for one in law.treatments)
    return _typical(law.controls, counts, law.treatments.index(arm), draws)[side]


@lru_cache(maxsize=256)  # a search asks the same sizes again and again
def _typical(
    controls: int, counts: tuple[int, ...], at: int, draws: int
) -> Mapping[str, tuple[float, ...]]:
    """The smallest p of drawn schedules, by side. It depends on the draws alone, whether they are
    units' or shared cycles."""
    arms = tuple(str(i) for i in range(len(counts)))
    law = Law(
        scheme="fixed_count",
        shared=False,
        periods=controls + sum(counts),
        control="",
        treatments=arms,
        treated_periods=dict(zip(arms, counts, strict=True)),
    )
    row = np.repeat(np.arange(len(arms) + 1, dtype=np.int8), (controls, *counts))
    tried = np.random.default_rng(START).permuted(np.tile(row, (TRIED, draws, 1)), axis=2)
    control = (tried == 0).sum(axis=1)
    ran = np.ones(TRIED, bool)
    for code_ in range(1, len(arms) + 1):
        treated = (tried == code_).sum(axis=1)
        ran &= ~schedule.unsupported(treated, control, draws).any(axis=-1)
    units = tuple(str(i) for i in range(draws))
    found = [least(Panel(law, units, 1, one[:, None, :]), arms[at]) for one in tried[ran][:TYPICAL]]
    # Where no schedule can be analysed, no test can reject.
    return {side: tuple(p[side] for p in found) or (1.0,) for side in SIDES}


def advice(
    law: Law, arm: str, units: int | None, cycles: int, side: str, level: float
) -> dict[str, float | int | None]:
    """What the next experiment needs for an interval with an end (§5), by the first rule that applies.

    Own orders with fewer than three units get three, and an uneven paired order probability 0.5;
    then the cycles that let the law reach the level, where it cannot at this size. If nothing of
    that is needed the draws were too few: one more cycle, or one more unit for an own order.
    """
    plan: dict[str, float | int | None] = {"probability": None, "units": None, "cycles": None}
    enough = False
    if not law.shared and units < 3:
        enough, units = True, 3
        plan["units"] = units
    elif law.uneven:
        enough, law = True, replace(law, probability_ct=0.5)
        plan["probability"] = 0.5
    more = cycles
    while planned_p(law, arm, units, more, side) >= level:  # it falls as the cycles grow
        more += 1
    if more > cycles:
        return plan | {"cycles": more}
    if enough:
        return plan
    return plan | ({"cycles": cycles + 1} if law.shared else {"units": units + 1})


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
    number = sum(
        (-1) ** (never + always)
        * math.comb(size, never)
        * math.comb(size - never, always)
        * math.comb(size - never - always, held - always) ** draws
        for never in range(size + 1)
        for always in range(min(size - never, held) + 1)
    )
    # No draw of a size too small passes the checks.
    return float(Fraction(_tied(controls, held, side), number)) if number else 1.0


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
    if draws.sums.get(measure.name, (None,))[0] != centre:
        # The first metric sums every metric the schedules test, in one pass over the schedules.
        others = {} if draws.sums else _centres(panel, arm)
        forecast = {(measure.name, "forecast"): Fraction(0)} if measure.covariate else {}
        _sum(panel, arm, draws, others | {measure.name: centre} | forecast)
    (_, contrast, scale), (rise, big_q) = draws.sums[measure.name], draws.sums[None]
    stat_p = contrast + float(centre / scale) * rise
    replicates = stat_p.shape[1]
    far = None
    if measure.covariate:  # the intercept on forecast contrasts, which the schedule does not move
        p, q, pp, pq, qq, far = _fitted(stat_p, big_q, draws.sums[measure.name, "forecast"][1])
    else:
        p, q = stat_p.mean(axis=1), big_q.mean(axis=1)
        dp, dq = stat_p - p[:, None], big_q - q[:, None]
        pp, pq, qq = (dp * dp).sum(axis=1), (dp * dq).sum(axis=1), (dq * dq).sum(axis=1)

    def recheck(i: int, tau: Fraction) -> bool:
        """Whether schedule i leaves its replicates' contrasts at the effect tau no more apart than
        rounding the data leaves, decided in whole numbers as the estimate decides it. A forecast
        fit without spread has none to decide."""
        if measure.covariate:
            return True
        one = _schedule(law, arm, draws, i).reshape(-1, panel.cycles, law.periods)
        step = tau / outcome.unit
        whole = raw * step.denominator - step.numerator * (exact_held - (one == code(law, arm)))
        top, bottom, unit = levels(law, one, arm, Exact(whole, outcome.unit / step.denominator))
        return not variance(top, bottom, unit, outcome)

    return Pieces(
        p=p,
        q=q,
        pp=pp,
        pq=pq,
        qq=qq,
        classes=draws.classes,
        chances=draws.chances,
        scale=scale,
        n=replicates,
        recheck=recheck,
        ends={},
        centre=centre,
        far=far,
    )


def _fitted(outcome: np.ndarray, moving: np.ndarray, forecast: np.ndarray) -> tuple:
    """Of each schedule, the intercept of the replicates' outcome contrasts `outcome + δ moving` on
    their forecast contrasts, as p + δq, and its jackknife variance (§3.2) as
    (pp + 2δ pq + δ² qq)/(n(n − 1)): the statistic of a mean, with the fit in place of the mean.
    A fit whose forecasts are all alike, with or without one replicate, has no intercept; it counts
    as far out as any, as the observed one would be refused."""
    n = outcome.shape[1]
    sf, sff = forecast.sum(1, keepdims=True), (forecast * forecast).sum(1, keepdims=True)
    left_f, left_ff = sf - forecast, sff - forecast * forecast
    # Alike up to rounding: a determinant within EPS of the forecasts' own squares.
    alike = ((n * sff - sf * sf) <= EPS * n * sff)[:, 0]
    alike |= ((n - 1) * left_ff - left_f * left_f <= EPS * (n - 1) * left_ff).any(axis=1)

    def intercepts(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sx, sfx = x.sum(1, keepdims=True), (forecast * x).sum(1, keepdims=True)
        whole = (sff * sx - sf * sfx)[:, 0] / (n * sff - sf * sf)[:, 0]
        left = (left_ff * (sx - x) - left_f * (sfx - forecast * x)) / (
            (n - 1) * left_ff - left_f * left_f
        )
        return whole, left - left.mean(axis=1, keepdims=True)

    with np.errstate(divide="ignore", invalid="ignore"):
        (p, dp), (q, dq) = intercepts(outcome), intercepts(moving)
        k = (n - 1) ** 2  # n(n − 1) times the jackknife's (n − 1)/n
        parts = p, q, k * (dp * dp).sum(1), k * (dp * dq).sum(1), k * (dq * dq).sum(1)
    far = alike | ~np.isfinite(sum(parts))
    return (*(np.where(far, 0.0, one) for one in parts), far)


def _centres(panel: Panel, arm: str) -> dict[str, Fraction]:
    """The estimate of every metric that the schedules test, as `estimate` makes it."""
    law, found = panel.law, {}
    for measure in panel.measures:
        if measure.kind == "ratio" or measure.covariate or not measure.reads(arm, law.control):
            continue
        try:
            top, bottom, unit = levels(law, panel.arms, arm, measure.outcome)
        except OverflowError:  # refused when its own row is made
            continue
        found[measure.name] = unit * Fraction(int((top - bottom).sum()), len(top))
    return found


def _sum(panel: Panel, arm: str, draws: Redraws, centres: Mapping[str, Fraction]) -> None:
    """Each metric's replicate contrasts under every schedule at its centre, and the first time Q
    and the rise (§5), in one pass. The outcome less the centre times the observed treated
    indicator, less each unit-cycle's period-0 value (which cancels from every contrast), is taken
    exactly in whole numbers, divided by its largest term, and only then made floats: no float
    holds every metric's own unit."""
    law, unit = panel.law, _unit(panel, arm)
    replicates = panel.cycles if law.shared else len(panel.units)
    exact_held = panel.holds(arm).astype(object)
    outcomes = {measure.name: measure.outcome for measure in panel.measures}
    outcomes |= {(m.name, "forecast"): m.forecast for m in panel.measures if m.covariate}
    terms, constants, scales = [], [], []
    for name, centre in centres.items():
        outcome = outcomes[name]
        step = centre / outcome.unit
        shifted = outcome.values.astype(object) * step.denominator - step.numerator * exact_held
        shifted = shifted - shifted[:, :, :1]
        whole, constant = _terms(law, arm, draws.pairs, _per_draw(law, shifted))
        largest = max(1, max(abs(int(v)) for v in (*whole.flat, *constant.flat)))
        scales.append(outcome.unit / step.denominator * unit * largest)
        terms.append(_floats(whole, largest)[..., None])
        constants.append(_floats(constant, largest)[:, None])
    first = None not in draws.sums
    if first:
        held_terms, held_constant = _held(panel, arm, draws.pairs)
        terms.append(held_terms)
        constants.append(held_constant)
    sums = _summed(law, np.concatenate(terms, -1), np.concatenate(constants, -1), draws, replicates)
    for (name, centre), one, scale in zip(centres.items(), sums, scales, strict=False):
        draws.sums[name] = centre, one, scale
    if first:
        observed = float(unit) * sums[-1]
        rise = float(unit) * sums[-2] - 1 if law.paired else np.zeros_like(observed)
        draws.sums[None] = rise, rise - observed


def _held(panel: Panel, arm: str, pairs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The terms and constant, as floats, of the treated level of ones (paired orders, where each
    order weighs a draw's treated period by its own weight; a fixed count's is 1 under every
    arrangement) and of the observed treated periods, in the levels' whole-number weights."""
    law = panel.law
    terms, constant = _terms(law, arm, pairs, _per_draw(law, panel.holds(arm).astype(object)))
    terms, constant = terms.astype(float)[..., None], constant.astype(float)[:, None]
    if not law.paired:
        return terms, constant
    ones = _per_draw(law, np.ones(panel.arms.shape, object))
    weight = np.array([law.chance.denominator - law.chance.numerator, law.chance.numerator], object)
    top = (ones[:, :1] * weight).astype(float)[..., None]  # one period is treated, either order
    return np.concatenate([top, terms], -1), np.zeros((len(top), 2))


def _floats(values: np.ndarray, largest: int) -> np.ndarray:
    """Whole numbers over their largest, each rounded once."""
    return np.array([int(v) / largest for v in values.flat], float).reshape(values.shape)


def _per_draw(law: Law, values: np.ndarray) -> np.ndarray:
    """The values of each independent draw, (draws, periods): a unit-cycle's own, or a shared
    cycle's summed over its units, as `levels` sums them."""
    return values.sum(axis=0) if law.shared else values.reshape(-1, values.shape[-1])


def _terms(law: Law, arm: str, pairs: np.ndarray, values: np.ndarray):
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
    pair = np.take_along_axis(values, pairs, axis=1)
    return pair * (law.controls + held), -held * pair.sum(axis=1)


def _unit(panel: Panel, arm: str) -> Fraction:
    """The unit of the levels' whole-number weights, as `levels` gives it."""
    return levels(panel.law, panel.arms, arm, Exact(np.ones(panel.arms.shape, object)))[2]


def _summed(
    law: Law, terms: np.ndarray, constant: np.ndarray, draws: Redraws, replicates: int
) -> np.ndarray:
    """Each column's replicate sums under every schedule, (columns, schedules, replicates); `terms`
    is (draws, 2 orders or positions, columns) and `constant` (draws, columns).

    A draw adds its constant and the terms of the bits its pick sets; paired orders add the first
    order's contrast and, where the second is picked, the difference. So every column is summed by
    one matrix product over the picks' bits, a block of replicates and a chunk of schedules at a
    time: the draws of a replicate are consecutive (a unit's cycles, or one shared cycle).
    """
    if law.paired:
        constant, terms = terms[:, 0], terms[:, 1:] - terms[:, :1]
    picks, (count, size, columns) = draws.picks, terms.shape
    per = count // replicates
    width = per * size
    block = max(1, min(replicates, CELLS // (width * 256)))
    chunk = max(1, CELLS // (block * width))
    base = constant.reshape(replicates, per, columns).sum(axis=1)
    out = np.empty((columns, len(picks), replicates))
    for first in range(0, replicates, block):
        last = min(replicates, first + block)
        weights = terms[first * per : last * per].reshape(last - first, width, columns)
        for start in range(0, len(picks), chunk):
            part = picks[start : start + chunk, first * per : last * per]
            bits = part[..., None] if law.paired else _bits(part, size)  # an order is its one bit
            bits = bits.reshape(len(part), last - first, width)
            sums = np.matmul(bits.transpose(1, 0, 2).astype(float), weights)
            out[:, start : start + len(part), first:last] = (sums + base[first:last, None]).T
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
    if abs(off / pieces.scale) > FAR:
        return limit_p(pieces, se, side, -1 if off > 0 else 1)
    delta = -float(off / pieces.scale)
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
    return _mass(pieces, hit if pieces.far is None else hit | pieces.far)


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
    hit = flat & signed & faster
    return _mass(pieces, hit if pieces.far is None else hit | pieces.far)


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
        return far if pieces.far is None else far | pieces.far[rows]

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
    if not len(at):
        return float(pieces.centre)
    if pieces.classes is None:
        weight = np.full(len(p), 1 / (len(p) + 1))
        total = 1 / (len(p) + 1)  # the observed schedule, which is not among those drawn
    else:
        weight = np.array([float(one) for one in pieces.chances])[pieces.classes]
        total = 0.0
    far = toward * 2 * max(float(np.abs(at).max()), 1.0)
    total += weight[member(np.arange(len(p)), np.full(len(p), far))].sum()
    order = np.argsort(-np.abs(at), kind="stable")
    owners, at = owners[order], at[order]
    # Roots within a relative 1e-12 of each other are one point: a schedule and its mirror tie.
    # A schedule with two of its roots on one point counts there once.
    point = np.cumsum(np.r_[True, np.abs(np.diff(at)) > 1e-12 * np.abs(at[1:])])
    once = np.sort(np.unique(point * len(p) + owners, return_index=True)[1])
    owners, at, point = owners[once], at[once], point[once]
    starts = np.flatnonzero(np.r_[True, np.diff(point) > 0])
    outside = member(owners, at * (1 + 1e-7))
    inside = member(owners, at * (1 - 1e-7))
    there = member(owners, at)
    gained = np.add.reduceat(weight[owners] * (there & ~outside), starts)
    changed = np.add.reduceat(weight[owners] * (inside.astype(float) - outside), starts)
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
