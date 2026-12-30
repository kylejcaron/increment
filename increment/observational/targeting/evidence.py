"""What units kept from a model say of it: an effect with its interval, and whether a ranking holds.

A unit that no cluster holds is a cluster of its own, so one arithmetic serves both. Section numbers
are those of docs/development/methods/cate_targeting.md.
"""

import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from increment.design import Observational
from increment.errors import refuse
from increment.least_squares import ROUNDING
from increment.numerics import interval, welch_df
from increment.observational.models import FittedLearner, Logistic, Ridge
from increment.observational.targeting.model import EffectModel, Recipe, fit_model
from increment.observational.targeting.sample import Sample, too_few

FOLDS = 5  # of the models of the choice and of the outcome
DRAWS = 4999  # of the arms, which the smallest p-value rests on
CELLS = 1000  # units are drawn in so many random handfuls when there are more of them
SEED = 0  # the same call gives the same answer


@dataclass(frozen=True, slots=True, kw_only=True)
class HeldGroup:
    """Some of the units held out, and the effect measured among them."""

    group: str
    n: int
    clusters: int | None  # None when units were assigned one by one
    share: float | None  # of all units held out
    predicted: float | None  # the mean prediction
    effect: float | None
    effect_lower: float | None = None
    effect_upper: float | None = None
    confidence: float | None = None
    reason: str | None = None  # why it lacks an effect or an interval


class ArmChances(NamedTuple):
    """What models from other units say of units that chose their arm (§4)."""

    treated: np.ndarray  # the chance of the treatment
    if_treated: np.ndarray  # the outcome each arm would give
    if_not: np.ndarray

    def rows(self, kept: np.ndarray) -> "ArmChances":
        """Those of some of the units."""
        return ArmChances(*(one[kept] for one in self))

    def says(self, y: np.ndarray, treated: np.ndarray) -> np.ndarray:
        """What each unit says of the effect: on average its own, if the models hold."""
        e, one, other = self
        return one - other + np.where(treated, (y - one) / e, -(y - other) / (1.0 - e))


@dataclass(frozen=True, slots=True, eq=False)
class HeldOut:
    """Units that a model never saw, with its predictions; `chances` where they chose their arm."""

    sample: Sample
    predicted: np.ndarray
    chances: ArmChances | None
    unseen: int = 0  # units with a level that a model never saw
    left_out: int = 0  # units without a chance of both arms

    def says(self) -> np.ndarray:
        """The values whose means are compared between the arms, or are the effect themselves."""
        sample = self.sample
        if self.chances is None:
            return sample.y - sample.y[0]
        return self.chances.says(sample.y, sample.treated)

    def effect(self, name: str, inside: np.ndarray, alpha: float) -> HeldGroup:
        """The effect among some of the units, with Student's t over clusters (§5.1)."""
        sample, n = self.sample, int(inside.sum())
        own = sample.cluster[inside]
        clusters = len(np.unique(own)) if sample.clustered else None
        predicted = float(self.predicted[inside].mean()) if n else None
        about = {"group": name, "n": n, "clusters": clusters, "predicted": predicted}
        about["share"] = n / len(inside)
        if not n:
            return HeldGroup(**about, effect=None, reason="empty_group")
        values, treated = self.says()[inside], sample.treated[inside]
        size = float(np.abs(values).max()) or 1.0  # so that no square leaves the range of numbers
        sides = [slice(None)] if self.chances is not None else [treated, ~treated]
        means = [_mean(values[side] / size, own[side]) for side in sides]
        if not all(one.k for one in means):
            return HeldGroup(**about, effect=None, reason="empty_arm")
        value = (means[0].value - (means[1].value if len(means) > 1 else 0.0)) * size
        if min(one.k for one in means) < 2:
            reason = "too_few_clusters" if sample.clustered else "too_few_units"
            return HeldGroup(**about, effect=value, reason=reason)
        errors = [one.se for one in means]
        se = math.hypot(*errors)
        if se <= ROUNDING:
            return HeldGroup(**about, effect=value, reason="no_variation")
        df = means[0].k - 1.0
        if len(means) > 1:
            df = welch_df(errors[0], df, errors[1], means[1].k - 1.0)
        lower, upper = interval(value / size, se, df, alpha / 2.0)
        ends = {"effect_lower": lower * size, "effect_upper": upper * size}
        if not all(map(math.isfinite, (value, *ends.values()))):
            return HeldGroup(**about, effect=None, reason="not_representable")
        return HeldGroup(**about, effect=value, **ends, confidence=1.0 - alpha)

    def ranking(self) -> tuple[float | None, str | None]:
        """How often arms drawn anew make the ranking look as good as it does, and why there is no
        such number (§5.2).
        """
        sample, weight = self.sample, rank_weights(self.predicted)
        if not weight.any():
            return None, "tied_predictions"
        if sample.fewest() < 2:
            return None, "too_few_clusters" if sample.clustered else "too_few_units"
        rng = np.random.default_rng(SEED)
        drawn = self._chosen_anew if self.chances is not None else self._drawn_anew
        seen, draws = drawn(weight, rng)
        if not math.isfinite(seen):
            return None, "no_variation"
        least = seen - ROUNDING * abs(seen)
        return float((1 + np.count_nonzero(draws >= least)) / (len(draws) + 1)), None

    def _drawn_anew(self, weight: np.ndarray, rng: np.random.Generator) -> tuple:
        """The statistic, and what it is with the arms drawn again among the same clusters, as if
        everybody had the average effect. A draw needs sums alone.
        """
        sample, y = self.sample, self.says()
        d, code = sample.treated, sample.cluster
        y = y - np.where(d, y[d].mean(), y[~d].mean())
        y = y / (float(np.abs(y).max()) or 1.0)
        sums = np.column_stack([np.bincount(code, weight * y), np.bincount(code)])
        v, n = sums.T
        parts = np.column_stack([sums, v * v, v * n, n * n])
        treated = np.bincount(code, d) > 0
        count, k = len(parts), int(treated.sum())
        ks = (k, count - k)
        seen = _apart(parts[treated].sum(axis=0), parts[~treated].sum(axis=0), ks)
        if count > CELLS:
            cell = rng.permutation(count) % CELLS
            parts = np.column_stack([np.bincount(cell, column) for column in parts.T])
            count, k = CELLS, min(max(round(k * CELLS / count), 1), CELLS - 1)
        picked = np.argpartition(rng.random((DRAWS, count)), k - 1, axis=1)[:, :k]
        given = np.zeros((DRAWS, count))
        np.put_along_axis(given, picked, 1.0, axis=1)
        one = given @ parts
        return float(seen), _apart(one, parts.sum(axis=0) - one, ks)

    def _chosen_anew(self, weight: np.ndarray, rng: np.random.Generator) -> tuple:
        """The same for units that chose: each chooses again by its fitted chance, a cluster whole
        where all of its units chose alike.
        """
        sample, chances, code = self.sample, self.chances, self.sample.cluster
        d, says = sample.treated, self.says()
        effect = says.mean()
        ways = [
            chances.says(sample.y + effect * (arm - d.astype(float)), np.full(len(d), arm == 1))
            for arm in (1, 0)
        ]
        size = max(float(np.abs(one - effect).max()) for one in ways) or 1.0
        ways = [weight * (one - effect) / size for one in ways]
        n = np.bincount(code)
        alike = np.isin(np.bincount(code, d) / n, (0.0, 1.0)).all()
        who = code if alike else np.arange(len(d))
        chance = np.bincount(who, chances.treated) / np.bincount(who)

        def statistic(now: np.ndarray) -> float:
            v = np.bincount(code, np.where(now, *ways))
            return float(_studentized(v.sum(), n.sum(), v @ v, v @ n, n @ n, len(n)))

        # Fewer draws of many units, whose p-value moves little.
        draws = min(DRAWS, max(DRAWS // 10, 50_000_000 // len(d)))
        found = [statistic((rng.random(len(chance)) < chance)[who]) for _ in range(draws)]
        return statistic(d), np.array(found)


class _Mean(NamedTuple):
    value: float
    se: float
    k: int  # clusters it rests on


def _mean(v: np.ndarray, cluster: np.ndarray) -> _Mean:
    """A mean of units, with its error by how much each cluster moves it."""
    if not len(v):
        return _Mean(math.nan, math.nan, 0)
    n = np.bincount(cluster)
    k, value = int(np.count_nonzero(n)), float(v.mean())
    moves = np.bincount(cluster, v - value)
    return _Mean(value, math.sqrt(k / max(k - 1, 1) * float(moves @ moves)) / len(v), k)


def difference(v: np.ndarray, treated: np.ndarray, cluster: np.ndarray) -> tuple[float, float, int]:
    """How far the arms' means of a covariate lie apart, with the error it has if the arms are
    alike, and its degrees of freedom (§6.1).
    """
    v = v - v.mean()
    moves = np.bincount(cluster, v)
    k = len(moves)
    each = float(moves @ moves) / (k - 1)
    among = [len(np.unique(cluster[own])) / own.sum() ** 2 for own in (treated, ~treated)]
    gap = float(v[treated].mean() - v[~treated].mean())
    return gap, math.sqrt(each * sum(among)), k - 2


def _studentized(v: object, n: object, vv: object, vn: object, nn: object, k: int) -> object:
    value, var = _spread(v, n, vv, vn, nn, k)
    return _over(value, var)


def _apart(one: np.ndarray, other: np.ndarray, ks: tuple[int, int]) -> np.ndarray:
    """The difference of two means over its error, from sums over clusters."""
    (a, var_a), (b, var_b) = (
        _spread(*np.moveaxis(sums, -1, 0), k) for sums, k in zip((one, other), ks, strict=True)
    )
    return _over(a - b, var_a + var_b)


def _spread(v: object, n: object, vv: object, vn: object, nn: object, k: int) -> tuple:
    """A mean and its variance, from sums over clusters of their totals and sizes."""
    m = v / n
    return m, k / (k - 1) * np.maximum(vv - 2.0 * m * vn + m * m * nn, 0.0) / (n * n)


def _over(value: object, var: object) -> object:
    """Without any error a draw is as extreme as can be, on its side."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(var > ROUNDING**2, value / np.sqrt(var), np.inf * np.sign(value))


def blocks(predicted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The units from the highest prediction down, and the block of equal ones that each is in:
    predictions that differ by no more than rounding are equal.
    """
    order = np.argsort(-predicted, kind="stable")
    falls = -np.diff(predicted[order], prepend=predicted[order[:1]])
    return order, np.cumsum(falls > ROUNDING * np.abs(predicted).max())


def rank_weights(predicted: np.ndarray) -> np.ndarray:
    """What a unit counts for by its place in the ranking, the mean of its block: high at the top,
    0 on average, so that the mean of weight times effect is how much more the top gains, over all
    cuts (AUTOC, §5.2). All 0 when every prediction is the same.
    """
    order, block = blocks(predicted)
    mass = np.bincount(block) / len(block)
    upto = np.cumsum(mass)
    before = np.concatenate([[0.0], upto[:-1]])
    bent = np.zeros(len(mass))
    bent[1:] = before[1:] / mass[1:] * np.log1p(mass[1:] / before[1:])
    weight = np.empty(len(block))
    weight[order] = (-np.log(np.minimum(upto, 1.0)) - bent)[block]
    return weight - weight.mean() if block[-1] else np.zeros(len(block))


# The models behind it


def fit_on(sample: Sample, recipe: Recipe) -> EffectModel:
    """The model of the effect on all of these units."""
    if min(sample.treated.sum(), (~sample.treated).sum()) < 2:
        too_few("to fit a model on")
    cluster = sample.cluster if sample.clustered else None
    if cluster is not None and not cluster.any():
        too_few("to fit a model on: they are all in one cluster", "more clusters")
    return fit_model(sample.y, sample.treated, sample.known, recipe, cluster)


def apart(sample: Sample, k: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Each of `k` parts of the units, and the others."""
    fold = sample.dealt(k)
    for f in range(k):
        yield fold == f, fold != f


def judged(sample: Sample, predicted: np.ndarray, design: object, unseen: np.ndarray) -> HeldOut:
    """The units with what is needed to read an effect off them: for those that chose their arm,
    models of the choice and the outcome from the other folds, without the units that had no chance
    of one of the arms (§4). `unseen`: which have a level that the model of the effect never saw.
    """
    if design.kind == "randomized":
        return HeldOut(sample, predicted, None, int(unseen.sum()))
    chances, new = _chances(sample, design, min(design.folds or FOLDS, sample.fewest()))
    inside = (chances.treated >= design.min_overlap) & (chances.treated <= 1.0 - design.min_overlap)
    if not inside.all() and not design.trim:
        details = {"outside": int((~inside).sum()), "units": len(inside)}
        route = "trim=True, for an answer about the other units"
        reason = "some units had almost no chance of one of the arms, so it has nobody like them"
        given = {"field": "min_overlap", "value": design.min_overlap}
        refuse("no_overlap", **given, route=route, reason=reason, details=details)
    left = sample.rows(inside)
    if not 0 < np.count_nonzero(left.treated) < len(left.y):
        part = "once those without a chance of both arms are left out"
        too_few(part, "data=<the units among whom both arms were common choices>")
    counts = int((unseen | new).sum()), int((~inside).sum())
    return HeldOut(left, predicted[inside], chances.rows(inside), *counts)


def _chances(sample: Sample, design: Observational, k: int) -> tuple[ArmChances, np.ndarray]:
    """Every unit by models from the other folds; and which have a level a model never saw."""
    if k < 2:
        too_few("to keep units from the models they are judged by")
    y, held, treated = sample.y, sample.held, sample.treated
    found, unseen = ArmChances(*np.empty((3, len(y)))), np.zeros(len(y), dtype=bool)
    choice, outcome = design.propensity or Logistic, design.outcome or Ridge
    for here, others in apart(sample, k):
        ways = [("propensity", choice, treated * 1.0, others)]
        ways += [("outcome", outcome, y, others & arm) for arm in (treated, ~treated)]
        for into, (role, make, target, learn) in zip(found, ways, strict=True):
            model = FittedLearner(role, make, held.rows(learn), target[learn])
            into[here] = model.predict(held.x[here])
            unseen[here] |= model.encoding.unseen(held.x[here])
    return found, unseen
