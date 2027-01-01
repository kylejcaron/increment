"""The test of a switchback over the schedules its law could have drawn (§2.6).

Take an effect d out of the windows that were treated, redraw the schedule, put d back where the
redraw treats, and estimate again: the effect d is ruled out when few redraws lie as far from it as
the schedule that ran.
"""

import itertools
import math
from dataclasses import dataclass

import numpy as np

from increment.switchback import schedule
from increment.switchback.numeric import Exact, accepted_counts
from increment.switchback.types import Law, Panel

LISTED = 4096  # schedules listed one by one when there are at most this many
DRAWN = 9999  # schedules drawn when there are more
TRIED = 50 * DRAWN  # and no more than this, where the analysis reads few of them
SEED = 20261231
CELLS = 2**20  # periods of redrawn schedules held at once
TIE = 1e-9  # two statistics this close, relative to their size, are as far out as each other
# A design with more draws than this is tested by Student's t alone: redrawing it costs more than
# the rest of the analysis (§2.6).
LARGE = 1000
LIKELY = 50  # schedules that can keep a narrow stretch of effects by themselves


@dataclass(frozen=True, slots=True, eq=False)
class Redraws:
    """Each redrawn schedule's contrasts at the effect `centre + x`: their mean is `p + q x` and the
    sum of their squares about it `pp + 2 pq x + qq x²`."""

    centre: float
    se: float
    n: int  # units, or blocks of a shared schedule
    share: float  # the arm's part of each pair's windows: its share of the effect
    p: np.ndarray
    q: np.ndarray
    pp: np.ndarray
    pq: np.ndarray
    qq: np.ndarray
    chance: np.ndarray | None  # of each listed schedule; None when drawn

    def p_value(self, effect: float, side: str) -> float:
        """The chance of a schedule at least as far from this effect as the one that ran."""
        x = effect - self.centre
        mean = self.p + self.q * x
        spread = self.pp + 2 * self.pq * x + self.qq * x * x
        size = mean * mean + np.abs(self.pp) + np.abs(self.qq) * x * x
        spread = np.where(spread <= 1e-12 * size, 0.0, spread)
        mean = np.where(mean * mean <= 1e-18 * size, 0.0, mean)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.nan_to_num(mean / np.sqrt(spread / (self.n * (self.n - 1))), posinf=np.inf)
        observed = -x / self.se
        slack = TIE * max(1.0, abs(observed))
        if side == "two-sided":
            hit = np.abs(t) >= abs(observed) - slack
        else:
            hit = t >= observed - slack if side == "greater" else t <= observed + slack
        if self.chance is None:
            return (1 + int(hit.sum())) / (len(hit) + 1)
        return min(1.0, float(self.chance[hit].sum()))

    def end(self, start: float, side: str, level: float) -> float | None:
        """The farthest effect from `start` outward that the schedules do not rule out, or `start`;
        None if they rule out none. A p-value need not fall steadily, so it is read all the way."""
        level *= 1 - TIE  # a p-value at the level is not below it
        away = math.copysign(self.se, start - self.centre)
        effects = [start, *(start + away * np.geomspace(0.01, 1e6, 150))]
        if self.chance is not None:
            likely = np.argsort(self.chance)[-LIKELY:]
            ties = [one for i in likely for one in self._ties(i) if (one - start) * away > 0]
            effects = sorted([*effects, *ties], key=lambda one: abs(one - start))
        kept = [i for i, one in enumerate(effects) if self.p_value(one, side) >= level]
        if not kept:
            return start
        if kept[-1] == len(effects) - 1:
            return None
        inside, outside = effects[kept[-1]], effects[kept[-1] + 1]
        while abs(outside - inside) > 1e-9 * self.se:
            middle = (inside + outside) / 2
            # Adjacent floats: near 2**60 the tolerance is below them, so the search stops here.
            if middle in (inside, outside):
                break
            if self.p_value(middle, side) < level:
                outside = middle
            else:
                inside = middle
        return float(outside)

    def _ties(self, i: int) -> list[float]:
        """The effects at which one schedule is as far out as the one that ran: a likely one can
        keep a stretch of effects between them that is narrower than the steps of `end`."""
        k = self.n * (self.n - 1) * self.se**2
        p, q = self.p[i], self.q[i]
        quartic = [self.qq[i], 2 * self.pq[i], self.pp[i] - k * q * q, -2 * k * p * q, -k * p * p]
        return [self.centre + float(one.real) for one in np.roots(quartic) if not one.imag]


def redraws(panel: Panel, outcome: Exact, arm: str, centre: float, se: float) -> Redraws:
    """The redrawn contrasts of an arm with control; the places of other arms stay as they ran."""
    law, rows = panel.law, schedule.draws(panel)
    at = law.treatments.index(arm) + 1
    pairs = np.nonzero((rows == 0) | (rows == at))[1].reshape(len(rows), -1)
    # Shifted by an integer first: a float cannot hold a whole count near 2**60 and its differences.
    values = (outcome.values - outcome.values.min()).astype(float) * float(outcome.unit)
    values -= values.mean()  # cancels from every contrast
    treated = panel.holds(arm).astype(float)
    values -= centre * treated
    if law.shared:
        values, treated = values.mean(axis=0), treated.mean(axis=0)
    y, held = (
        np.take_along_axis(one.reshape(len(rows), -1), pairs, 1) for one in (values, treated)
    )
    n = panel.cycles if law.shared else len(panel.units)
    both = np.stack([y, held], -1).reshape(n, -1, 2)
    parts, chances, found = [], [], 0
    for weights, chance in _schedules(law, arm, pairs):
        by_unit = weights.reshape(len(weights), n, -1).transpose(1, 0, 2)
        base, back = (np.matmul(by_unit, both) / (len(rows) / n)).transpose(2, 1, 0)
        ones = np.abs(weights[..., 0]).reshape(len(weights), n, -1).mean(-1) if law.paired else 1.0
        # An uneven order weighs its treated windows unevenly: the effect put back is not itself.
        base, rise = base + centre * (ones - 1), ones - 1 - back
        p, q = base.mean(1), rise.mean(1)
        base, rise = base - p[:, None], rise - q[:, None]
        parts.append((p, q, (base * base).sum(1), (base * rise).sum(1), (rise * rise).sum(1)))
        chances.append(chance)
        found += len(weights)
        if chance is None and found >= DRAWN:
            break
    columns = [np.concatenate(one)[:DRAWN] for one in zip(*parts, strict=True)]
    chance = None if chances[0] is None else np.concatenate(chances)
    share = float(held.mean())
    return Redraws(
        centre, se, n, share, *columns, None if chance is None else chance / chance.sum()
    )


def _schedules(law: Law, arm: str, pairs: np.ndarray):
    """Chunks of schedules the analysis accepts, as each draw's weights on its positions, with each
    one's chance where they are listed."""
    draws, size = pairs.shape
    if law.paired:
        p = law.probability_ct
        kinds = np.array([[-1, 1], [1, -1]]) / (2 * np.array([[p], [1 - p]]))
        chance = np.array([p, 1 - p])
    else:
        on = law.treated_periods[arm]
        base = np.repeat([1 / on, -1 / (size - on)], [on, size - on])
        chance = None
    count = 2 if law.paired else math.comb(size, on)
    chunk = max(1, CELLS // (draws * size))
    if draws * math.log(count) <= math.log(LISTED) + TIE:
        if not law.paired:
            kinds = np.array(
                [_subset(one, size, on) for one in itertools.combinations(range(size), on)]
            )
            chance = np.full(count, 1 / count)
        picks = np.array(list(itertools.product(range(count), repeat=draws)))
        for first in range(0, len(picks), chunk):
            part = picks[first : first + chunk]
            ok = _accepted(law, kinds[part], pairs)
            yield kinds[part][ok], chance[part].prod(1)[ok]
        return
    rng = np.random.default_rng([SEED, law.treatments.index(arm)])
    for _ in range(0, TRIED, chunk):
        if law.paired:
            weights = kinds[(rng.random((chunk, draws)) >= p).astype(int)]
        else:
            weights = rng.permuted(np.broadcast_to(base, (chunk, draws, size)), axis=-1)
        yield weights[_accepted(law, weights, pairs)], None


def _subset(places: tuple[int, ...], size: int, on: int) -> np.ndarray:
    row = np.full(size, -1 / (size - on))
    row[list(places)] = 1 / on
    return row


def _accepted(law: Law, weights: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """Which schedules the analysis would read (§2.2)."""
    draws = len(pairs)
    if law.paired:
        first = (weights[:, :, 1] > 0).sum(1)
        least, most = accepted_counts(draws, law.probability_ct)
        if law.shared:
            least, most = max(least, 1), min(most, draws - 1)
        return (first >= least) & (first <= most)
    ok = np.ones(len(weights), bool)
    for position in range(law.periods):  # each arm holds each position in some draw
        here = pairs == position
        if here.any():
            ok &= (weights[:, here] > 0).any(1) & (weights[:, here] < 0).any(1)
    return ok
