"""The schedules an arm's law could have drawn over the observed draws, with their chances, and the
p-values, limits and ends they give to an estimate's statistic (§5). Section numbers are those of
docs/development/methods/switchback.md.
"""

import itertools
import math
from collections.abc import Mapping
from fractions import Fraction
from typing import NamedTuple

import numpy as np

from increment.switchback import schedule
from increment.switchback.levels import code, levels, spreadless
from increment.switchback.numeric import Exact, accepted_counts
from increment.switchback.types import Law, Panel, PeriodValues, Pieces

ENUMERATED = 4096  # schedules enumerated when there are at most this many
DRAWN = 9999  # admitted schedules drawn, when there are more
START = 20261231  # the seed's first word, so that a draw is the same wherever it is made
BATCHES = 50  # batches of 2 × DRAWN candidates, at most
CHUNK = 2000  # schedules whose summaries are read at once
EPS = 2.0**-40  # a spread below this share of the mean square is none (§5)
TOL = 1e-9  # the relative tolerance of which side of an observed statistic a schedule falls
FLOOR = 1e-4  # the least p-value a smallest-p table gives
SIDES = ("two-sided", "greater", "less")


class Redraws(NamedTuple):
    """The admitted schedules an arm's law could have drawn, over the observed draws (§5)."""

    options: np.ndarray  # (draws, choices, periods): the codes each draw's choices give
    picks: np.ndarray  # (schedules, draws): each draw's choice, in the smallest type that holds it
    chances: np.ndarray | None  # of each schedule, renormalised over the admitted; None when drawn
    least: Mapping[str, float]  # the smallest p-value by side (smallest_p)
    rise: np.ndarray  # (schedules, replicates): the treated level of ones, less 1, of every metric
    q: np.ndarray  # (schedules, replicates): Q of every metric (§5)


def draw(panel: Panel, arm: str) -> Redraws:
    """The schedules an arm's law could have drawn, enumerated when there are few, else drawn."""
    law, rows = panel.law, schedule.draws(panel)
    options, probs = _choices(law, arm, rows)
    draws, choices = options.shape[0], options.shape[1]
    kind = np.min_scalar_type(choices - 1)
    if choices**draws <= ENUMERATED:
        picks = np.array(list(itertools.product(range(choices), repeat=draws)), dtype=kind)
        chance = probs[np.arange(draws), picks].prod(axis=1)
        keep = _admit(law, options, picks, arm)
        chance = chance[keep]
        picks, chances = picks[keep], chance / chance.sum()
    else:
        rng = np.random.default_rng([START, law.treatments.index(arm) + 1])
        kept, count = [], 0
        for _ in range(BATCHES):
            candidates = _candidates(law, rng, (DRAWN, draws), choices, kind)
            ok = _admit(law, options, candidates, arm)
            kept.append(candidates[ok])
            count += int(ok.sum())
            if count >= DRAWN:
                break
        picks, chances = np.concatenate(kept)[:DRAWN], None
    several = len(law.treatments) > 1
    if several and not law.paired and chances is not None:
        m0, ma = law.controls, law.treated_periods[arm]
        least = {
            side: max(FLOOR, float(Fraction(_tied(m0, ma, side), len(picks)))) for side in SIDES
        }
    else:
        least = {side: smallest_p(law, arm, len(panel.units), panel.cycles, side) for side in SIDES}
    return Redraws(options, picks, chances, least, *_q(panel, arm, options, picks))


def _choices(law: Law, arm: str, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each draw's choices as codes, and the chance of each: a cycle's order, or the arm's periods
    among the pair's positions of a fixed count (the other arms stay as observed)."""
    at, draws = code(law, arm), len(rows)
    if law.paired:
        base = np.array([[0, at], [at, 0]], np.int8)
        chance = np.array([law.probability_ct, 1 - law.probability_ct])
        return np.broadcast_to(base, (draws, 2, 2)), np.broadcast_to(chance, (draws, 2))
    size, held = law.controls + law.treated_periods[arm], law.treated_periods[arm]
    choices = math.comb(size, held)
    pattern = np.zeros((choices, size), np.int8)
    for rank in range(choices):
        pattern[rank, schedule._subset(rank, size, held)] = at
    pair = (rows == 0) | (rows == at)
    options = np.repeat(rows[:, None, :].astype(np.int8), choices, axis=1)
    for d in range(draws):
        options[d][:, pair[d]] = pattern
    return options, np.full((draws, choices), 1 / choices)


def _candidates(law: Law, rng: np.random.Generator, shape: tuple, choices: int, kind) -> np.ndarray:
    """Candidate schedules drawn from the law: a control-first chance per cycle, or a uniform choice."""
    if law.paired:
        return (rng.random(shape, dtype=np.float32) >= law.probability_ct).astype(kind)
    return rng.integers(0, choices, size=shape, dtype=kind)


def _admit(law: Law, options: np.ndarray, picks: np.ndarray, arm: str) -> np.ndarray:
    """Whether each schedule passes the checks its law applies, from its summaries (§2.2)."""
    draws, at = options.shape[0], code(law, arm)
    keep = np.empty(len(picks), bool)
    for start in range(0, len(picks), CHUNK):
        part = picks[start : start + CHUNK]
        if law.paired:  # the first choice runs control first
            ok = schedule.admitted(law, (part == 0).sum(axis=1), None, None, draws)
        else:
            treated = _counted(part, (options == at).astype(np.float32))
            control = _counted(part, (options == 0).astype(np.float32))
            ok = schedule.admitted(law, None, treated, control, draws)
        keep[start : start + len(part)] = ok
    return keep


def _tied(m0: int, ma: int, side: str) -> int:
    """How many schedules tie at the smallest p-value of a fixed count: a schedule and its mirror when
    the two arms have the same periods, on a two-sided test."""
    return 2 if side == "two-sided" and m0 == ma else 1


def smallest_p(law: Law, arm: str, units: int | None, cycles: int, side: str) -> float:
    """The smallest p-value any data could give on one side, over the admitted schedules (§5).

    It is the chance of the rarest group of schedules whose statistics tie, over the chance of the
    admitted ones, and never below FLOOR. `units` is None for a shared schedule.
    """
    draws = cycles if law.shared else units * cycles
    if law.paired:
        return _paired_least(law.probability_ct, draws, side, shared=law.shared)
    return _fixed_least(law.controls, law.treated_periods[arm], draws, side)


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
    return max(FLOOR, math.exp(rarest - admitted))


def _logsumexp(values: list[float]) -> float:
    top = max(values)
    return top + math.log(sum(math.exp(value - top) for value in values))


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
    return max(FLOOR, float(Fraction(_tied(controls, held, side), number)))


def pieces(
    panel: Panel, measure: PeriodValues, arm: str, draws: Redraws, centre: Fraction
) -> Pieces:
    """The per-schedule pieces of the adjusted statistic at the estimate `centre` (§5).

    The outcome less `centre` times the observed treated indicator, less each unit-cycle's period-0
    value (which cancels from every contrast), is taken exactly and then as floats.
    """
    law, outcome = panel.law, measure.outcome
    exact_held = panel.holds(arm).astype(object)
    raw = outcome.values.astype(object)
    # In whole numbers of the outcome's unit over the centre's denominator: Fractions are slow.
    step = centre / outcome.unit
    shifted = raw * step.denominator - step.numerator * exact_held
    shifted = shifted - shifted[:, :, :1]
    top, bottom = _tables(law, arm, draws.options, _per_draw(law, shifted))
    unit = float(outcome.unit / step.denominator) * _scale(panel, arm)
    contrast = unit * _summed((top - bottom).astype(float), draws.picks, draws.rise.shape[1])
    stat_p = contrast + float(centre) * draws.rise
    p, q = stat_p.mean(axis=1), draws.q.mean(axis=1)
    dp, dq = stat_p - p[:, None], draws.q - q[:, None]
    replicates = stat_p.shape[1]

    def recheck(i: int, tau: Fraction) -> bool:
        """Whether schedule i leaves its replicates' contrasts at the effect tau no more apart than
        rounding the data leaves, decided in whole numbers as the estimate decides it."""
        drawn = draws.options[np.arange(draws.options.shape[0]), draws.picks[i]]
        one = drawn.reshape(-1, panel.cycles, law.periods)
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
        chances=draws.chances,
        n=replicates,
        recheck=recheck,
        ends={},
        uneven=law.paired and law.probability_ct != 0.5,
        few_units=not law.shared and len(panel.units) < 3,
        centre=centre,
    )


def _per_draw(law: Law, values: np.ndarray) -> np.ndarray:
    """The values of each independent draw, (draws, periods): a unit-cycle's own, or a shared
    cycle's summed over its units, as `levels` sums them."""
    return values.sum(axis=0) if law.shared else values.reshape(-1, values.shape[-1])


def _tables(law: Law, arm: str, options: np.ndarray, values: np.ndarray):
    """Each draw's treated and control term under each of its choices, (draws, choices): what
    `levels` adds up into a replicate's levels, with its weights."""
    at, each = code(law, arm), values[:, None, :]
    top = np.where(options == at, each, 0).sum(axis=-1)
    bottom = np.where(options == 0, each, 0).sum(axis=-1)
    if not law.paired:
        return top * law.controls, bottom * law.treated_periods[arm]
    chance = Fraction(law.probability_ct)
    first, second = chance.numerator, chance.denominator - chance.numerator
    weights = np.array([second, first], object)[options[:, :, 0]]
    return top * weights, bottom * weights


def _scale(panel: Panel, arm: str) -> float:
    """The unit of the levels' whole-number weights, as `levels` gives it."""
    ones = Exact(np.ones(panel.arms.shape, object))
    return float(levels(panel.law, panel.arms, arm, ones)[2])


def _counted(part: np.ndarray, table: np.ndarray) -> np.ndarray:
    """Each schedule's sum over draws of a (draws, choices, k) table at its choices, (schedules, k)."""
    return sum((part == o).astype(np.float32) @ table[:, o] for o in range(table.shape[1]))


def _summed(table: np.ndarray, picks: np.ndarray, replicates: int) -> np.ndarray:
    """Each schedule's replicate sums of a per-draw table, (schedules, replicates), a chunk at a
    time: the draws of a replicate are consecutive (a unit's cycles, or one shared cycle). The first
    choice's terms are summed once, and each other choice adds its difference where it is picked."""
    out = np.empty((len(picks), replicates))
    base = table[:, 0].reshape(replicates, -1).sum(-1)
    base_size = table.shape[0] // replicates
    moves = [(table[:, o] - table[:, 0]).reshape(replicates, -1) for o in range(1, table.shape[1])]
    for start in range(0, len(picks), CHUNK):
        part = picks[start : start + CHUNK].reshape(-1, replicates, base_size)
        total = np.broadcast_to(base, (len(part), replicates)).copy()
        for o, move in enumerate(moves, start=1):
            total += np.where(part == o, move, 0.0).sum(-1)
        out[start : start + len(part)] = total
    return out


def _q(panel: Panel, arm: str, options: np.ndarray, picks: np.ndarray):
    """Of every metric alike, (schedules, replicates): the treated level of ones less 1, and Q, that
    less the contrast of the observed treated periods (§5)."""
    law, scale = panel.law, _scale(panel, arm)
    replicates = panel.cycles if law.shared else len(panel.units)
    top, _ = _tables(law, arm, options, _per_draw(law, np.ones(panel.arms.shape, object)))
    rise = scale * _summed(top.astype(float), picks, replicates) - 1
    held = _per_draw(law, panel.holds(arm).astype(object))
    treated, control = _tables(law, arm, options, held)
    return rise, rise - scale * _summed((treated - control).astype(float), picks, replicates)


def _mass(pieces: Pieces, hit: np.ndarray) -> float:
    """The chance of the schedules that hit, or (1 + count)/(M + 1) for drawn schedules."""
    if pieces.chances is not None:
        return float(pieces.chances[hit].sum())
    return (1 + int(hit.sum())) / (len(hit) + 1)


def p_value(pieces: Pieces, se: float, off: Fraction, side: str) -> float:
    """The p-value on one side of an estimate's null, `off` being the estimate less the null (§5)."""
    delta = -float(off)
    mean = pieces.p + delta * pieces.q
    spread = np.maximum(pieces.pp + 2 * delta * pieces.pq + delta * delta * pieces.qq, 0.0)
    n = pieces.n
    mean_square = mean * mean + spread / n
    with np.errstate(divide="ignore", invalid="ignore"):
        t = mean / np.sqrt(spread / (n * (n - 1)))
    tau = pieces.centre - off
    # Rounding leaves spread in proportion to the replicates' own size, not to the mean the null
    # adds: a constant Q, however far the null, adds none.
    own = pieces.p * pieces.p + (pieces.pp + delta * delta * pieces.qq) / n
    for i in np.flatnonzero(spread / (n - 1) <= EPS * own):
        if pieces.recheck(i, tau):
            t[i] = (
                0.0
                if abs(mean[i]) <= TOL * math.sqrt(mean_square[i])
                else math.copysign(math.inf, mean[i])
            )
    if se == 0:
        observed = math.copysign(math.inf, float(off)) if off else 0.0
    else:
        observed = float(off / Fraction(se))
    finite = math.isfinite(observed)
    if side == "two-sided":
        hit = np.abs(t) >= (abs(observed) * (1 - TOL) if finite else abs(observed))
    elif side == "greater":
        hit = t >= (observed - TOL * abs(observed) if finite else observed)
    else:
        hit = t <= (observed + TOL * abs(observed) if finite else observed)
    return _mass(pieces, hit)


def limit_p(pieces: Pieces, se: float, side: str, toward: int) -> float:
    """The p-value on one side as the null goes to -inf (toward -1) or +inf (toward +1) (§5)."""
    n, q = pieces.n, pieces.q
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
    if se == 0:
        return float(pieces.centre)
    n, p, q, pp = pieces.n, pieces.p, pieces.q, pieces.pp
    flat = pieces.qq <= EPS * n * (q * q + 1)
    pq, qq = np.where(flat, 0.0, pieces.pq), np.where(flat, 0.0, pieces.qq)
    a = n * (n - 1) * se * se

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
    if pieces.chances is None:
        weight, base = np.full(len(p), 1 / (len(p) + 1)), 1 / (len(p) + 1)
    else:
        weight, base = pieces.chances, 0.0
    far = toward * 2 * max(float(np.abs(at).max()) if len(at) else 0.0, se)
    total = base + weight[member(np.arange(len(p)), np.full(len(p), far))].sum()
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
    reached = np.flatnonzero(np.maximum(before + gained, after) >= level * (1 - 1e-12))
    delta = at[starts[reached[0]]] if len(reached) else 0.0
    return float(pieces.centre) + float(delta)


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
