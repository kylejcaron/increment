"""How sure an answer over clusters is: everything is worked out again on clusters drawn anew.

A draw is how often each cluster was drawn. The data as they are is the draw of one each, and one
cluster deleted the draw that lacks it, so one function serves all three. Section numbers are those
of pilot/features/cate_targeting/method.md.
"""

import math
from collections.abc import Iterator
from fractions import Fraction
from typing import NamedTuple

import numpy as np

from incr.numerics import critical, p_value, welch_df
from incr.observational.targeting.scores import Judged, of_drawn

EPS = float(np.finfo(float).eps)
MOST = 1000  # clusters that are left out one by one: with more the draws alone are as sure


class Reading(NamedTuple):
    """One number worked out on a draw of clusters."""

    value: float  # NaN when it has none
    se: float = math.nan  # NaN when it has none
    df: float = math.nan
    clusters: int = 0  # it rests on, one drawn twice being two
    reason: str | None = None  # why it lacks a value or an error


class Sure(NamedTuple):
    """How sure a number is."""

    se: float | None = None
    lower: float | None = None
    upper: float | None = None
    p: float | None = None
    reason: str | None = None


class _Means(NamedTuple):
    """Means of several cells, and what each cluster moves them by."""

    value: np.ndarray  # by cell; NaN for an empty one
    moves: np.ndarray  # by cluster and cell
    here: np.ndarray  # whether the cluster has a unit in the cell


def means(
    v: np.ndarray, w: np.ndarray, place: np.ndarray, cell: np.ndarray, cells: int, drawn: np.ndarray
) -> _Means:
    """The weighted mean of `v` in each cell (§6.1)."""
    at, shape = place * cells + cell, (len(drawn), cells)
    value, total = _values(v, w, cell, cells)
    with np.errstate(divide="ignore", invalid="ignore"):
        moves = np.bincount(at, w * (v - value[cell]), shape[0] * cells).reshape(shape) / total
    here = np.bincount(at, minlength=shape[0] * cells).reshape(shape) > 0
    return _Means(value, moves, here & (drawn > 0)[:, None])


def _values(
    v: np.ndarray, w: np.ndarray, cell: np.ndarray, cells: int
) -> tuple[np.ndarray, np.ndarray]:
    """The weighted mean of each cell, NaN for an empty one, and its weight."""
    total = np.bincount(cell, w, cells)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.bincount(cell, w * v, cells) / total, total


def _spread(moves: np.ndarray, drawn: np.ndarray, k: int) -> float:
    """The error of a number that `k` clusters move so; one drawn c times is c alike."""
    return math.sqrt(k / (k - 1) * float((moves * moves / np.maximum(drawn, 1)).sum()))


def mean_of(one: _Means, cell: int, drawn: np.ndarray, size: float) -> Reading:
    """The mean of a cell."""
    here = one.here[:, cell]
    k = int(drawn[here].sum())
    if not k:
        return Reading(math.nan, reason="empty_group")
    if k < 2:
        return Reading(float(one.value[cell]), clusters=k, reason="too_few_clusters")
    se = _spread(one.moves[:, cell], drawn, k)
    return _read(float(one.value[cell]), se, k - 1.0, k, size, int(here.sum()))


def difference(one: _Means, a: int, b: int, drawn: np.ndarray, size: float) -> Reading:
    """The mean of cell `a` less that of `b` (§6.1)."""
    in_a, in_b = one.here[:, a], one.here[:, b]
    value, k = float(one.value[a] - one.value[b]), int(drawn[in_a | in_b].sum())
    counts = int(drawn[in_a].sum()), int(drawn[in_b].sum())
    if not min(counts):
        return Reading(
            math.nan, clusters=k, reason="empty_group" if not any(counts) else "empty_arm"
        )
    if min(counts) < 2:
        return Reading(value, clusters=k, reason="too_few_clusters")
    if (in_a & in_b).any():
        se, df = _spread(one.moves[:, a] - one.moves[:, b], drawn, k), k - 1.0
    else:
        errors = [_spread(one.moves[:, c], drawn, n) for c, n in zip((a, b), counts, strict=True)]
        se = math.hypot(*errors)
        df = welch_df(errors[0], counts[0] - 1, errors[1], counts[1] - 1) if se else math.nan
    return _read(value, se, df, k, size, len(in_a))


def _read(value: float, se: float, df: float, k: int, size: float, terms: int) -> Reading:
    if not (math.isfinite(value) and math.isfinite(se)):
        return Reading(math.nan, clusters=k, reason="not_representable")
    if se <= 8 * terms * EPS * size:  # zero, but for rounding
        return Reading(value, clusters=k, reason="no_variation")
    return Reading(value, se, df, k)


class Held:
    """The units held out, from the lowest prediction to the highest, and every number read off
    them: AUTOC, Qini, then a row for each group and for each covariate of the profile.
    """

    def __init__(self, judged: Judged, groups: int, profile: list[np.ndarray], *, drawn: bool):
        sample, order = judged.sample, np.argsort(judged.predicted, kind="stable")
        self.labels, place = sample.groups()
        self.groups, self.count, self.place = groups, len(self.labels), place[order]
        self.y, self.treated = sample.y[order], sample.treated[order]
        self.y = self.y - self.y[0]
        self.says, self.w = judged.says[order], sample.weights()[order]
        self.profile, self.drawn = [column[order] for column in profile], drawn
        self.predicted = judged.predicted[order]
        self.block = np.cumsum(np.diff(self.predicted, prepend=self.predicted[0]) > 0)
        self.last = np.flatnonzero(np.diff(self.block, append=-1))  # row of each block
        arms = np.bincount(self.place * 2 + self.treated, minlength=2 * self.count).reshape(-1, 2)
        kinds = [np.arange(self.count)]
        if drawn and not arms.all(axis=1).any():  # arms in the order of their first cluster
            kinds = sorted((np.flatnonzero(held) for held in arms.T), key=lambda own: own[0])
        self.strata = kinds

    def cut(self, w: np.ndarray) -> np.ndarray:
        """The group of each unit, equal predictions together (§6.1)."""
        mass = np.cumsum(w)[self.last]
        share = mass / mass[-1] * (1.0 + (4 * len(w) + 8) * EPS)
        wanted = np.arange(1, self.groups) / self.groups
        ends = np.minimum(np.searchsorted(share, wanted), len(share) - 1)
        return np.searchsorted(self.last[ends], np.arange(len(w)))

    def _weighed(self, drawn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """What each unit counts for on a draw, and what it then says of the effect."""
        w = self.w * drawn[self.place]
        if not self.drawn:
            return w, self.says
        if not np.bincount(self.treated, w, 2).all():
            return w, np.full(len(w), math.nan)
        return w, of_drawn(self.y, self.treated, w)

    def _products(self, says: np.ndarray, p: np.ndarray) -> Iterator[np.ndarray]:
        """For AUTOC, then Qini: each unit's rank weight times what it says, both about their means;
        its mean is the number (§6.1).
        """
        mass = np.bincount(self.block, p)[::-1]  # from the highest prediction
        upto = np.cumsum(mass)
        before = np.concatenate([[0.0], upto[:-1]])
        bent, some = np.zeros(len(mass)), (before > 0) & (mass > 0)
        bent[some] = before[some] / mass[some] * np.log1p(mass[some] / before[some])
        log, centred = np.log(np.where(upto > 0, upto, 1.0)), says - p @ says
        for weight in (-log - bent, (1.0 - upto - before) / 2.0):
            yield (weight - mass @ weight)[::-1][self.block] * centred

    def average(self) -> Reading:
        """The average effect among all of them."""
        once = np.ones(self.count, dtype=np.int64)
        v, cells = (self.y, 2) if self.drawn else (self.says, 1)
        one = means(v, self.w, self.place, self.treated * (cells - 1), cells, once)
        size = float(np.abs(v).max())
        return difference(one, 1, 0, once, size) if self.drawn else mean_of(one, 0, once, size)

    def read(self, drawn: np.ndarray) -> list[Reading]:
        """Every number on a draw, with its error."""
        w, says = self._weighed(drawn)
        if math.isnan(says[0]):
            return [Reading(math.nan, reason="empty_arm")] * self.width
        p, k, found = w / w.sum(), int(drawn.sum()), []
        for products in self._products(says, p):
            value, size = float(p @ products), float(np.abs(products).max())
            moves = np.bincount(self.place, p * (products - value), self.count)
            if k < 2:
                found.append(Reading(value, clusters=k, reason="too_few_clusters"))
                continue
            found.append(_read(value, _spread(moves, drawn, k), k - 1.0, k, size, self.count))
        group, g = self.cut(w), self.groups
        if self.drawn:
            cell, size = group * 2 + self.treated, float(np.abs(self.y).max())
            cells = means(self.y, w, self.place, cell, 2 * g, drawn)
            found += [difference(cells, 2 * at + 1, 2 * at, drawn, size) for at in range(g)]
        else:
            cells, size = means(says, w, self.place, group, g, drawn), float(np.abs(says).max())
            found += [mean_of(cells, at, drawn, size) for at in range(g)]
        ends = (group == 0) | (group == g - 1)
        top, place, own = (group[ends] > 0) * 1, self.place[ends], w[ends]
        for column in self.profile:
            one = means(column[ends], own, place, top, 2, drawn)
            here = difference(one, 1, 0, drawn, float(np.abs(column).max()))
            found.append(
                here._replace(reason="empty_group") if here.reason == "empty_arm" else here
            )
        return found

    def values(self, drawn: np.ndarray) -> list[float]:
        """The numbers of `read` alone, NaN where one has no value."""
        w, says = self._weighed(drawn)
        if math.isnan(says[0]):
            return [math.nan] * self.width
        p, group, g = w / w.sum(), self.cut(w), self.groups
        found = [float(p @ products) for products in self._products(says, p)]
        if self.drawn:
            cells, _ = _values(self.y, w, group * 2 + self.treated, 2 * g)
            found += (cells[1::2] - cells[::2]).tolist()
        else:
            found += _values(says, w, group, g)[0].tolist()
        ends = (group == 0) | (group == g - 1)
        for column in self.profile:
            low, top = _values(column[ends], w[ends], (group[ends] > 0) * 1, 2)[0]
            found.append(float(top - low))
        return found

    @property
    def width(self) -> int:
        """How many numbers `read` gives."""
        return 2 + self.groups + len(self.profile)


def resampled(held: Held, alpha: float, draws: int, seed: int) -> list[Sure]:
    """An interval for every number, the wider of two ways (§6.2)."""
    once = np.ones(held.count, dtype=np.int64)
    known, rng = held.read(once), np.random.default_rng(seed)
    if held.block[-1] == 0:
        known[:2] = [one._replace(se=math.nan, reason="tied_predictions") for one in known[:2]]
    if held.count < 2:
        return [Sure(reason=one.reason or "too_few_clusters") for one in known]
    values, errors = np.empty((draws, held.width)), np.empty((draws, held.width))
    for at in range(draws):
        picked = [rng.choice(own, size=len(own), replace=True) for own in held.strata]
        found = held.read(np.bincount(np.concatenate(picked), minlength=held.count))
        values[at], errors[at] = [one.value for one in found], [one.se for one in found]
    without = None
    if held.count <= MOST:
        without = np.empty((held.count, held.width))
        for gone in range(held.count):
            left = once.copy()
            left[gone] = 0
            without[gone] = held.values(left)
    families = [1, 1, *[held.groups] * held.groups, *[len(held.profile)] * len(held.profile)]
    least = min(map(len, held.strata))
    return [
        _sure(
            known[j],
            values[:, j],
            errors[:, j],
            None if without is None else without[:, j],
            alpha,
            families[j],
            least,
        )
        for j in range(held.width)
    ]


def _sure(
    known: Reading,
    values: np.ndarray,
    errors: np.ndarray,
    without: np.ndarray | None,
    alpha: float,
    family: int,
    least: int,
) -> Sure:
    """Both ways for one number; a draw without a value takes the interval away (§6.2, §6.3)."""
    if known.reason:
        return Sure(reason=known.reason)
    if not np.isfinite(values).all():
        return Sure(reason="uneven_draws")
    if least < 2 or (without is not None and not np.isfinite(without).all()):
        return Sure(reason="too_few_clusters")
    drawn = float(values.std(ddof=1))
    deleted = drawn if without is None else _deleted(known.value, without)
    if min(drawn, deleted) <= 8 * len(values) * EPS * np.abs(values).max():
        return Sure(reason="no_variation")
    # A draw without an error of its own, such as one cluster drawn throughout, takes the data's.
    scale = np.where(np.isnan(errors), known.se, errors)
    roots = np.sort((values - known.value) / scale)
    p = (1 + np.count_nonzero(roots >= known.value / known.se)) / (len(roots) + 1)
    # Counted exactly: the level times the draws often lies on a whole number.
    tail = math.floor((len(roots) + 1) * Fraction(alpha) / (2 * family))
    if without is not None:
        p = max(p, p_value(known.value / deleted, least - 1.0, "greater"))
    if tail < 1:
        return Sure(drawn, p=p, reason="too_few_draws")
    lower = known.value - known.se * float(roots[-tail])
    upper = known.value - known.se * float(roots[tail - 1])
    if without is not None:
        half = critical(alpha / (2 * family), least - 1.0) * deleted
        lower, upper = min(lower, known.value - half), max(upper, known.value + half)
    return Sure(drawn, lower, upper, p)


def _deleted(value: float, without: np.ndarray) -> float:
    """The error by how a number moves when each cluster is left out in turn (§6.2)."""
    k = len(without)
    return math.sqrt((k - 1) / k * float(((value - without) ** 2).sum()))
