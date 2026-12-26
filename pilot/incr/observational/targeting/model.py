"""How the effect of a treatment varies with what is known of a unit: one regression.

The outcome on the arm, the covariates and their products with the arm. Section numbers are those of
pilot/features/cate_targeting/method.md.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import NamedTuple, NoReturn

import numpy as np
from scipy import linalg, special

from incr.cells import Effect
from incr.errors import refuse
from incr.numerics import interval

MOST_COLUMNS = 0.1  # of the units: a wider model fits noise
DEPENDENT = 1e-8  # share of a column's own spread below which the others already say it
EXACT = 1.0 - 1e-8  # the leverage of a unit that the model fits exactly
EPS = float(np.finfo(float).eps)


@dataclass(frozen=True, slots=True, eq=False)
class Known:
    """What is known of each unit by covariate: a number, or a category as its level's place."""

    x: Mapping[str, np.ndarray]
    levels: Mapping[str, tuple[str, ...]]  # of each category, in order

    def rows(self, kept: np.ndarray) -> "Known":
        """That of some of the units."""
        return Known({name: column[kept] for name, column in self.x.items()}, self.levels)


@dataclass(frozen=True, slots=True, kw_only=True)
class Term:
    """The columns one covariate has in the model, as learned from the units it was fitted on."""

    covariate: str
    mean: float = 0.0  # of a number
    spread: float = 1.0
    knots: tuple[float, ...] = ()  # where its slope may bend, in its own units
    levels: tuple[str, ...] = ()  # of a category, the commonest first: the others have a column

    @property
    def names(self) -> list[str]:
        """What its columns are called."""
        if self.levels:
            return [f"{self.covariate}={level}" for level in self.levels[1:]]
        return [self.covariate, *(f"{self.covariate} above {knot:.6g}" for knot in self.knots)]

    def columns(self, known: Known) -> np.ndarray:
        """Its columns; a level it never saw reads as the commonest one."""
        x = known.x[self.covariate]
        if self.levels:
            place = {level: at for at, level in enumerate(known.levels[self.covariate])}
            return np.column_stack([x == place.get(level, -1) for level in self.levels[1:]]) * 1.0
        z = (x - self.mean) / self.spread
        bends = (np.maximum(z - (knot - self.mean) / self.spread, 0.0) for knot in self.knots)
        return np.column_stack([z, *bends])


def learn(known: Known, name: str, knots: int | tuple[float, ...]) -> Term:
    """A covariate's columns from the units that a model is fitted on (§2)."""
    x = known.x[name]
    if name in known.levels:
        sizes = np.bincount(x, minlength=len(known.levels[name]))
        seen = sorted(np.flatnonzero(sizes), key=lambda level: -sizes[level])
        if len(seen) < 2:
            _refuse(name, f"every unit that the model is fitted on has the same {name!r}")
        return Term(covariate=name, levels=tuple(known.levels[name][level] for level in seen))
    spread = float(x.std(ddof=1))
    if not spread > 0.0:
        _refuse(name, f"every unit that the model is fitted on has the same {name!r}")
    if isinstance(knots, int):
        knots = tuple(np.quantile(x, np.arange(1, knots + 1) / (knots + 1)).tolist())
    return Term(covariate=name, mean=float(x.mean()), spread=spread, knots=knots)


class Recipe(NamedTuple):
    """The model asked for."""

    vary_by: tuple[str, ...]  # the effect varies with these
    adjust: tuple[str, ...]  # these only narrow the error; none is in `vary_by`
    knots: Mapping[str, int | tuple[float, ...]]  # by number that may bend


@dataclass(frozen=True, slots=True, kw_only=True)
class Predictor:
    """All it takes to predict a unit's effect; a saved rule keeps it."""

    average: float
    terms: tuple[Term, ...]
    centre: tuple[float, ...]  # of each column, among the units of the fit
    slopes: tuple[float, ...]  # how the effect changes with it; 0 for one left out

    def predict(self, known: Known) -> np.ndarray:
        """The predicted effect of each unit."""
        found = self.average + self.away(known) @ np.array(self.slopes)
        if not np.isfinite(found).all():
            reason = "a unit lies too far from those the model was fitted on"
            route = "data=<the table with values like those of the experiment>"
            refuse("not_representable", field="data", value=None, route=route, reason=reason)
        return found

    def away(self, known: Known) -> np.ndarray:
        """How far each unit is from the centre, by column."""
        return np.hstack([term.columns(known) for term in self.terms]) - np.array(self.centre)


@dataclass(frozen=True, slots=True, eq=False)
class Model:
    """The fitted effect: its average, how it varies and how sure both are."""

    predictor: Predictor
    names: tuple[str, ...]  # of the predictor's columns
    kept: np.ndarray  # which of them the model could tell from the others
    b: np.ndarray  # the average effect, then the slope of each column kept
    v: np.ndarray  # their covariance
    alone: np.ndarray  # directions of `b` that one cluster alone informs, a row each
    df: int
    se_plain: float  # the average effect's error without any covariate
    varies: tuple[float, int, float]  # the test that no slope differs from 0: statistic, df, p

    def effect(self, loading: np.ndarray, alpha: float) -> Effect:
        """A combination of `b` with its interval (§2.3)."""
        if not loading.any():
            return Effect(0.0, 0.0, self.df, 0.0, 0.0, 1.0 - alpha)
        point, se = float(loading @ self.b), _error(loading, self.v, self.alone)
        lower, upper = interval(point, se, self.df, alpha / 2.0)
        return Effect(point, se, self.df, lower, upper, 1.0 - alpha)

    def loading(self, known: Known) -> np.ndarray:
        """What the effect of the first unit is made of."""
        return np.concatenate([[1.0], self.predictor.away(known)[0][self.kept]])


def fit_model(
    y: np.ndarray,
    treated: np.ndarray,
    known: Known,
    recipe: Recipe,
    w: np.ndarray,
    cluster: np.ndarray | None,
) -> Model:
    """The regression of §2 on these units; `cluster` numbers theirs from 0 without a gap."""
    terms = {name: learn(known, name, recipe.knots.get(name, ())) for name in _all(recipe)}
    blocks = {name: term.columns(known) for name, term in terms.items()}
    main = np.hstack([blocks[name] for name in _all(recipe)])
    varying = np.hstack([blocks[name] for name in recipe.vary_by])
    names = [name for one in recipe.vary_by for name in terms[one].names]
    n, width = len(y), main.shape[1] + varying.shape[1]
    if width > MOST_COLUMNS * n:
        reason = f"{width} columns (each level and each product counts) for {n} units"
        _refuse("vary_by", reason, "fewer covariates, knots or levels")
    centre = np.average(varying, axis=0, weights=w)
    d = treated.astype(float)
    products = d[:, None] * (varying - centre)
    base = np.column_stack([np.ones(n), d, main])
    z, first = np.column_stack([base, products]), base.shape[1]
    centred, kept = y - y[0], np.ones(z.shape[1], dtype=bool)
    if cluster is None:
        se_plain = welch(centred[treated], centred[~treated])[1]
        if not se_plain > 0.0:
            _refuse(
                "metric", "the outcome is the same for every unit of each arm", "another metric"
            )
        kept = _independent(z.T @ z)
        _check_levels(terms, recipe, known, treated, kept[2:])
        b, v = _by_unit(z[:, kept], centred)
        alone, df = np.empty((0, len(b))), n - len(b)
    else:
        se_plain = _error(np.array([0.0, 1.0]), *_by_cluster(z[:, :2], centred, w, cluster)[1:])
        b, v, alone = _by_cluster(z, centred, w, cluster)
        df = int(cluster.max())
        for loading in np.eye(len(b))[[1, *range(first, len(b))]]:
            _error(loading, v, alone)  # each number shown rests on more than one cluster
    at = np.flatnonzero(np.flatnonzero(kept) >= first)
    ours = np.array([1, *at])
    slopes = np.zeros(varying.shape[1])
    slopes[kept[first:]] = b[at]
    predictor = Predictor(
        average=float(b[1]),
        terms=tuple(terms[name] for name in recipe.vary_by),
        centre=tuple(centre.tolist()),
        slopes=tuple(slopes.tolist()),
    )
    varies = _varies(b[at], v[np.ix_(at, at)], None if cluster is None else df)
    ours_only = b[ours], v[np.ix_(ours, ours)], alone[:, ours]
    return Model(predictor, tuple(names), kept[first:], *ours_only, df, se_plain, varies)


def _all(recipe: Recipe) -> tuple[str, ...]:
    return (*recipe.adjust, *recipe.vary_by)


def welch(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """The difference of two means and its error; NaN with fewer than two values on a side."""
    if min(len(a), len(b)) < 2:
        return math.nan, math.nan
    se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return float(a.mean() - b.mean()), se


def _left(
    z: np.ndarray, y: np.ndarray, w: np.ndarray, b: np.ndarray, inverse: np.ndarray
) -> np.ndarray:
    """What the model leaves of the outcome, refused when that is no more than rounding (§2.2.6)."""
    error, size = y - z @ b, np.abs(y) + np.abs(z) @ np.abs(b)
    size += np.abs(z) @ (np.abs(inverse) @ (np.abs(z).T @ (w * size)))
    if (np.abs(error) <= 8 * max(z.shape) * EPS * size).all():
        reason = "the covariates and the arm explain every value of the metric"
        _refuse("metric", reason, "covariates that are no copy of the metric")
    return error


# Units assigned one by one (§2.1)


def _independent(gram: np.ndarray) -> np.ndarray:
    """Which columns the ones before them do not already say, by a Cholesky factor grown one column
    at a time; the first two must be among them.
    """
    kept, factor = [], np.zeros(gram.shape)
    for j, own in enumerate(np.diag(gram)):
        k = len(kept)
        row = linalg.solve_triangular(factor[:k, :k], gram[kept, j], lower=True) if k else kept
        left = own - np.dot(row, row)
        if own > 0.0 and left > DEPENDENT * own:
            factor[k, :k], factor[k, k] = row, math.sqrt(left)
            kept.append(j)
    found = np.zeros(len(gram), dtype=bool)
    found[kept] = True
    return found


def _check_levels(
    terms: Mapping[str, Term], recipe: Recipe, known: Known, treated: np.ndarray, kept: np.ndarray
) -> None:
    """A level with one unit is fitted exactly, and its error comes out far too small."""
    ways = [(name, False) for name in _all(recipe)] + [(name, True) for name in recipe.vary_by]
    at = 0
    for name, varies in ways:
        term = terms[name]
        for column, level in enumerate(term.names):
            if term.levels and kept[at]:
                place = known.levels[name].index(term.levels[column + 1])
                here = known.x[name] == place
                arms = (here & treated).sum(), (here & ~treated).sum()
                if (min(arms) if varies else sum(arms)) < 2:
                    held = f"{arms[0]} treated and {arms[1]} control units"
                    route = "that level merged into another, or without the covariate"
                    _refuse(name, f"{level!r} has {held}", route)
            at += 1


def _by_unit(z: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least squares with the HC2 covariance."""
    inverse = np.linalg.inv(z.T @ z)
    b = inverse @ (z.T @ y)
    error = _left(z, y, np.ones(len(y)), b, inverse)
    leverage = np.einsum("ij,ij->i", z @ inverse, z)
    if leverage.max() >= EXACT:
        reason = "one unit alone sets a coefficient, so its error would come out far too small"
        _refuse("vary_by", reason, "covariates without a value that only one unit has")
    pushed = z @ inverse * (error / np.sqrt(1.0 - leverage))[:, None]
    return b, pushed.T @ pushed


# Whole clusters (§2.2)


def _by_cluster(
    z: np.ndarray, y: np.ndarray, w: np.ndarray, cluster: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weighted least squares, its covariance from sums by cluster, and the directions of the
    coefficients that one cluster alone informs.
    """
    n, p = z.shape
    root = np.sqrt(w)[:, None] * z
    if np.linalg.matrix_rank(np.linalg.qr(root, mode="r"), rtol=max(n, p) * EPS) < p:
        _refuse("vary_by", "one covariate follows from the others", "without one of them")
    lower = np.linalg.cholesky(root.T @ root)
    inverse = linalg.cho_solve((lower, True), np.eye(p))
    b = inverse @ (z.T @ (w * y))
    error = _left(z, y, w, b, inverse)
    count = int(cluster.max()) + 1
    scores = np.column_stack([np.bincount(cluster, w * error * column, count) for column in z.T])
    pushed = scores @ inverse
    v = count / (count - 1) * (pushed.T @ pushed)
    # An eigenvalue of 1 in a cluster's part of the whitened design: a direction it has to itself.
    white = linalg.solve_triangular(lower, root.T, lower=True).T
    least = 1.0 - 128 * EPS * max(n, p)
    found = []
    for one in np.flatnonzero(np.bincount(cluster, (white**2).sum(axis=1), count) >= least):
        own = white[cluster == one]
        values, vectors = np.linalg.eigh(own.T @ own)
        found += [linalg.solve_triangular(lower.T, vector) for vector in vectors.T[values >= least]]
    return b, v, np.array([one / np.linalg.norm(one) for one in found]).reshape(-1, p)


def _varies(slopes: np.ndarray, v: np.ndarray, clusters: int | None) -> tuple[float, int, float]:
    """The joint test that the effect is the same for all; `clusters` less one, or None (§2.1.7)."""
    if not len(slopes):
        return 0.0, 0, 1.0
    if clusters is not None and np.linalg.matrix_rank(v) < len(slopes):
        reason = f"{clusters + 1} clusters are too few to test {len(slopes)} columns together"
        _refuse("vary_by", reason, "fewer covariates, knots or levels")
    statistic = float(slopes @ np.linalg.solve(v, slopes))
    if clusters is None:
        return statistic, len(slopes), float(special.chdtrc(len(slopes), statistic))
    p = float(special.fdtrc(len(slopes), clusters, statistic / len(slopes)))
    return statistic, len(slopes), p


def _error(loading: np.ndarray, v: np.ndarray, alone: np.ndarray) -> float:
    """The standard error of a combination of coefficients, refused where there is none (§2.2.3)."""
    if (np.abs(alone @ loading) > 1e-9 * np.linalg.norm(loading)).any():
        reason = "one cluster alone says how the effect varies"
        _refuse("vary_by", reason, "covariates whose every value several clusters share")
    variance = float(loading @ v @ loading)
    if not math.isfinite(variance):
        route = "metric=<its column divided by a power of ten>"
        refuse("not_representable", field="metric", value=None, route=route)
    if variance <= 0.0:
        _refuse("metric", "a coefficient has no error above zero", "a metric that varies")
    return math.sqrt(variance)


def _refuse(about: str, reason: str, route: str = "without that covariate") -> NoReturn:
    """`about` is an option, or the covariate at fault."""
    option = about in ("vary_by", "metric")
    field, value = (about, None) if option else ("vary_by", about)
    refuse("unusable_model", field=field, value=value, route=route, reason=reason)
