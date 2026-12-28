"""How the effect of a treatment varies with what is known of a unit: one regression.

The outcome on the arm, the covariates and their products with the arm. Section numbers are those of
docs/development/methods/cate_targeting.md.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple, NoReturn

import numpy as np
from scipy import special

from increment.cells import Effect
from increment.errors import refuse
from increment.numerics import interval

MOST_COLUMNS = 0.1  # of the units: a wider model fits noise
DEPENDENT = 1e-8  # share of a column's own spread below which the others already say it
EXACT = 1.0 - 1e-8  # the leverage at which a direction rests on one unit, or cluster, alone
ROUNDING = 1e-12  # of the largest value: what is smaller is no difference


@dataclass(frozen=True, slots=True, eq=False)
class Known:
    """What is known of each unit by covariate: a number, or a category as its level's place."""

    x: Mapping[str, np.ndarray]
    levels: Mapping[str, tuple[str, ...]]  # of each category, in order

    def rows(self, kept: np.ndarray) -> "Known":
        """That of some of the units."""
        return Known({name: column[kept] for name, column in self.x.items()}, self.levels)

    def columns(self, names: Sequence[str]) -> list[tuple[str, np.ndarray]]:
        """Numbers as they are, and a 0/1 column for every level that is there."""
        found = []
        for name in names:
            x, levels = self.x[name], self.levels.get(name)
            if levels is None:
                found.append((name, x))
            else:
                found += [(_level(name, levels[at]), (x == at) * 1.0) for at in np.unique(x)]
        return found


def _level(name: str, level: str) -> str:
    return f"{name}={' '.join(level.split())}"  # on one line, for a table


@dataclass(frozen=True, slots=True, kw_only=True)
class Term:
    """The columns one covariate has in the model, as learned from the units it was fitted on."""

    covariate: str
    mean: float = 0.0  # of a number
    spread: float = 1.0
    levels: tuple[str, ...] = ()  # of a category, the commonest first: the others have a column

    @property
    def names(self) -> list[str]:
        """What its columns are called."""
        return [_level(self.covariate, one) for one in self.levels[1:]] or [self.covariate]

    def columns(self, known: Known) -> np.ndarray:
        """Its columns; a level it never saw reads as the commonest one, which `unseen` tells."""
        x = known.x[self.covariate]
        if not self.levels:
            return ((x - self.mean) / self.spread)[:, None]
        place = {level: at for at, level in enumerate(known.levels[self.covariate])}
        return np.column_stack([x == place.get(level, -1) for level in self.levels[1:]]) * 1.0

    def unseen(self, known: Known) -> np.ndarray:
        """The units with a level that no unit of the fit had."""
        name = self.covariate
        if not self.levels:
            return np.zeros(len(known.x[name]), dtype=bool)
        return np.array([one not in self.levels for one in known.levels[name]])[known.x[name]]


def learn(known: Known, name: str) -> Term:
    """A covariate's columns from the units that a model is fitted on (§2)."""
    x = known.x[name]
    same = f"every unit that the model is fitted on has the same {name!r}"
    if name in known.levels:
        sizes = np.bincount(x, minlength=len(known.levels[name]))
        seen = sorted(np.flatnonzero(sizes), key=lambda level: -sizes[level])
        if len(seen) < 2:
            _refuse(name, same)
        return Term(covariate=name, levels=tuple(known.levels[name][level] for level in seen))
    spread = float(x.std(ddof=1))
    if not spread > 0.0:
        _refuse(name, same)
    return Term(covariate=name, mean=float(x.mean()), spread=spread)


class Recipe(NamedTuple):
    """The model asked for."""

    vary_by: tuple[str, ...]  # the effect varies with these
    adjust: tuple[str, ...]  # these only narrow the error; none is in `vary_by`

    @property
    def every(self) -> tuple[str, ...]:
        """Every covariate, in the order of the model's columns."""
        return (*self.adjust, *self.vary_by)


@dataclass(frozen=True, slots=True, kw_only=True)
class Predictor:
    """All it takes to predict a unit's effect; a saved rule keeps it."""

    average: float
    terms: tuple[Term, ...]
    centre: tuple[float, ...]  # of each column, among the units of the fit
    slopes: tuple[float, ...]  # how the effect changes with it; 0 for one left out

    def predict(self, known: Known) -> np.ndarray:
        """The predicted effect of each unit."""
        with np.errstate(over="ignore", invalid="ignore"):  # refused below; not every machine warns
            found = self.average + self.away(known) @ np.array(self.slopes)
        if not np.isfinite(found).all():
            reason = "a unit lies too far from those the model was fitted on"
            route = "data=<the table with values like those of the experiment>"
            refuse("not_representable", field="data", value=None, route=route, reason=reason)
        return found

    def unseen(self, known: Known) -> np.ndarray:
        """The units it can only take for the commonest kind, in one covariate or more."""
        return np.any([term.unseen(known) for term in self.terms], axis=0)

    def away(self, known: Known) -> np.ndarray:
        """How far each unit is from the centre, by column."""
        return np.hstack([term.columns(known) for term in self.terms]) - np.array(self.centre)


@dataclass(frozen=True, slots=True, eq=False)
class EffectModel:
    """The fitted effect: its average, how it varies and how sure both are."""

    predictor: Predictor
    names: tuple[str, ...]  # of the predictor's columns
    kept: np.ndarray  # which of them the model could tell from the others
    b: np.ndarray  # the average effect, then the slope of each column kept
    v: np.ndarray  # their covariance
    alone: np.ndarray  # directions of `b` that one unit, or cluster, alone informs, a row each
    df: int

    def effect(self, loading: np.ndarray, alpha: float, of: str = "") -> Effect:
        """A combination of `b` with its interval (§2.3); `of` names it in a refusal."""
        if not loading.any():
            return Effect(0.0, 0.0, self.df, 0.0, 0.0, 1.0 - alpha)
        if (np.abs(self.alone @ loading) > 1e-9 * np.linalg.norm(loading)).any():
            reason = f"one unit, or cluster, alone decides it{of and f': {of}'}"
            _refuse("vary_by", reason, "covariates whose every value several of them share")
        point, variance = float(loading @ self.b), float(loading @ self.v @ loading)
        if not 0.0 < variance < math.inf:
            route = "metric=<its column divided or multiplied by a power of ten>"
            refuse("not_representable", field="metric", value=None, route=route)
        lower, upper = interval(point, math.sqrt(variance), self.df, alpha / 2.0)
        return Effect(point, math.sqrt(variance), self.df, lower, upper, 1.0 - alpha)

    def varies(self) -> float:
        """The joint test that the effect is the same for all: Hotelling's, as few clusters tell
        little of `v` (§2.4).
        """
        slopes, v, q, df = self.b[1:], self.v[1:, 1:], len(self.b) - 1, self.df
        if df < max(q, 1):
            reason = f"an arm has too few units, or clusters, to test {q} columns together"
            _refuse("vary_by", reason, "fewer covariates or levels, or more of them")
        if not q:
            return 1.0
        size = np.sqrt(np.diag(v))  # so that a metric in tiny units does as well
        slopes, v = slopes / size, v / np.outer(size, size)
        if not np.isfinite(v).all() or np.linalg.matrix_rank(v, hermitian=True) < q:
            _refuse("vary_by", "too few clusters tell its columns apart", "fewer of them")
        statistic = float(slopes @ np.linalg.solve(v, slopes))
        return float(special.fdtrc(q, df + 1 - q, statistic * (df + 1 - q) / (q * df)))

    def loading(self, known: Known) -> np.ndarray:
        """What the effect of the first unit is made of."""
        return np.concatenate([[1.0], self.predictor.away(known)[0][self.kept]])


def fit_model(
    y: np.ndarray, treated: np.ndarray, known: Known, recipe: Recipe, cluster: np.ndarray | None
) -> EffectModel:
    """The regression of §2 on these units; `cluster` numbers theirs from 0 without a gap, None
    where each was assigned by itself.
    """
    terms = {name: learn(known, name) for name in recipe.every}
    blocks = {name: term.columns(known) for name, term in terms.items()}
    main = np.hstack(list(blocks.values()))
    varying = np.hstack([blocks[name] for name in recipe.vary_by])
    n, width = len(y), main.shape[1] + varying.shape[1]
    if width > MOST_COLUMNS * n:
        reason = f"{width} columns (each level and each product counts) for {n} units"
        _refuse("vary_by", reason, "fewer covariates or levels")
    centre = varying.mean(axis=0)
    d = treated.astype(float)
    z = np.column_stack([np.ones(n), d, main, d[:, None] * (varying - centre)])
    first = 2 + main.shape[1]
    kept = _independent(z.T @ z)
    centred = y - y[0]
    size = float(np.abs(centred).max()) or 1.0  # so that no square leaves the range of numbers
    b, v, alone = _least_squares(z[:, kept], centred / size, cluster)
    df = n - len(b)
    if cluster is not None:  # the arm with fewer clusters decides how well the error is known
        df = 2 * min(len(np.unique(cluster[own])) for own in (treated, ~treated)) - 2
    at = np.flatnonzero(np.flatnonzero(kept) >= first)
    ours, slopes = np.array([1, *at]), np.zeros(varying.shape[1])
    slopes[kept[first:]] = b[at] * size
    predictor = Predictor(
        average=float(b[1]) * size,
        terms=tuple(terms[name] for name in recipe.vary_by),
        centre=tuple(centre.tolist()),
        slopes=tuple(slopes.tolist()),
    )
    with np.errstate(over="ignore", invalid="ignore"):  # `effect` refuses what is left of it
        shown = b[ours] * size, v[np.ix_(ours, ours)] * size * size, alone[:, ours]
    names = [name for one in recipe.vary_by for name in terms[one].names]
    return EffectModel(predictor, tuple(names), kept[first:], *shown, df)


def _independent(gram: np.ndarray) -> np.ndarray:
    """Which columns the ones before them do not already say, by a Cholesky factor grown one column
    at a time; the first two are always among them (§2.1).
    """
    kept, factor = [], np.zeros(gram.shape)
    for j, own in enumerate(np.diag(gram)):
        k = len(kept)
        row = np.linalg.solve(factor[:k, :k], gram[kept, j]) if k else np.empty(0)
        left = own - row @ row
        if own > 0.0 and left > DEPENDENT * own:
            factor[k, :k], factor[k, k] = row, math.sqrt(left)
            kept.append(j)
    found = np.zeros(len(gram), dtype=bool)
    found[kept] = True
    return found


def _least_squares(
    z: np.ndarray, y: np.ndarray, cluster: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The coefficients, their covariance by sums over clusters, each made as large as it would be
    had its cluster not drawn the fit towards itself (HC2, CR2), and the directions that one cluster
    alone informs. A unit without a cluster is one of its own (§2.2).
    """
    p = z.shape[1]
    back = np.linalg.inv(np.linalg.cholesky(z.T @ z).T)
    white = z @ back  # columns of length 1 at right angles
    b = back @ (white.T @ y)
    error = y - z @ b
    if np.abs(error).max() <= ROUNDING * max(1.0, float((np.abs(z) @ np.abs(b)).max())):
        reason = "the covariates and the arm explain every value of the metric"
        _refuse("metric", reason, "covariates that are no copy of the metric, or another metric")
    if cluster is None:
        pull = np.einsum("ij,ij->i", white, white)  # the leverage of each unit
        alone = white[pull >= EXACT]
        scores = white * (error / np.sqrt(np.maximum(1.0 - pull, 1.0 - EXACT)))[:, None]
    else:
        count = int(cluster.max()) + 1
        own = [white * white[:, [j]] for j in range(p)]
        inner = np.stack([_sums(cluster, one, count) for one in own], axis=2)
        pull, turn = np.linalg.eigh(inner)
        alone = np.swapaxes(turn, 1, 2)[pull >= EXACT]
        less = np.sqrt(np.maximum(1.0 - pull, 1.0 - EXACT))
        turned = np.einsum("gij,gi->gj", turn, _sums(cluster, white * error[:, None], count))
        scores = np.einsum("gij,gj->gi", turn, turned / less)
    pushed = scores @ back.T
    v = pushed.T @ pushed
    return b, v, alone @ back.T


def _sums(cluster: np.ndarray, columns: np.ndarray, count: int) -> np.ndarray:
    """The sum of each column by cluster."""
    return np.column_stack([np.bincount(cluster, column, count) for column in columns.T])


def _refuse(about: str, reason: str, route: str = "without that covariate") -> NoReturn:
    """`about` is an option, or the covariate at fault."""
    option = about in ("vary_by", "metric")
    field, value = (about, None) if option else ("vary_by", about)
    refuse("unusable_model", field=field, value=value, route=route, reason=reason)
