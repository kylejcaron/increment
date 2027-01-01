"""One regression of a metric on its covariates over all arms, and any contrast of the adjusted means.

Each arm has its own intercept and all share the slopes. Errors are HC2 and count the fitted slopes
and the fitted common mean of the covariates; degrees of freedom are Bell and McCaffrey's. Section
numbers are those of docs/development/methods/cuped.md.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy import linalg, special

from increment.cells import Key, Note, note_on
from increment.compare import DIFFERS, UNBALANCED, Estimate, as_float
from increment.cuped.columns import Columns, Unfit
from increment.moments import Moments, exact_mean
from increment.numerics import ALIKE, LOST

EPS = float(np.finfo(float).eps)
# Where the interval's coverage was simulated (§3.4): columns for each unit of the smallest arm,
# and what a single unit may weigh in its own fitted value.
MOST_PER_UNIT, MOST_LEVERAGE = 0.20, 0.45

Weights = Sequence[Sequence[Fraction]]  # of the adjusted means in a contrast, by outcome and arm


@dataclass(frozen=True, slots=True, eq=False)
class Regression:
    """The regression; the arrays by unit hold the units arm by arm."""

    n: np.ndarray  # units, by arm
    means: list[list[Fraction]]  # adjusted for the covariates, by outcome and arm
    away: np.ndarray  # each arm's covariate means less the common ones, by arm and column
    q: np.ndarray  # orthonormal columns: the covariates, centred and weighted by arm, are q @ r
    r: np.ndarray
    explained: np.ndarray  # by the covariates, by outcome and unit
    residual: np.ndarray  # by outcome and unit
    leverage: np.ndarray  # by unit
    # By outcome, the most a unit's part is off by: its value was rounded, and what the covariates give
    # of it is a sum of products that cancels.
    noise: np.ndarray
    filled: list[str]  # covariates with gaps that have no effect of their own

    def contrast(self, point: float, weights: Weights) -> Estimate:
        """A function of the adjusted means, from its derivatives there, with its error (§3.5).

        An error that is only rounding is 0, and so is the point beside it if that is, too.
        """
        # Divided by the largest and multiplied back, so that no square leaves the floats.
        size = max(abs(weight) for own in weights for weight in own)
        scaled = np.array([[float(weight / size) for weight in own] for own in weights])
        own = np.array([self._influence(one) for one in scaled])
        moved = scaled.sum(axis=1) / self.n.sum()  # the common mean's own error, 0 for a difference
        parts = (own * self.residual + moved[:, None] * self.explained).sum(axis=0)
        se = _norm(parts)
        held = np.array([_norm(one) for one in own]) + np.abs(moved) * math.sqrt(len(parts))
        if se <= float(held @ self.noise):
            se = 0.0
            least = size * Fraction(float(np.abs(scaled).sum(axis=1) @ self.noise))
            point = 0.0 if abs(Fraction(point)) <= least else point
        return Estimate(point, as_float(Fraction(se) * size), self._df(own))

    def _influence(self, weights: np.ndarray) -> np.ndarray:
        """What a unit's own deviation weighs, more by what the fit takes of its residual (HC2)."""
        through = self.q @ np.linalg.solve(self.r.T, weights @ self.away)
        plain, root = (np.repeat(one, self.n) for one in (weights / self.n, _roots(self.n)))
        return (plain - root * through) / np.sqrt(1.0 - self.leverage)

    def _df(self, influence: np.ndarray) -> float:
        """(sum of tr K)^2 / (sum of tr K^2) over the outcomes, K = D (I - H)(I - H)' D (§3.5).

        D holds an outcome's influences and H is the hat matrix of the weighted regression. K has a
        row for every unit, so both traces are taken from sums over units instead.
        """
        k = len(self.n) + self.q.shape[1]
        w = _roots(self.n) ** 2
        basis = [np.zeros((n, k)) for n in self.n]  # of the intercepts, then the covariates
        for a, (rows, q) in enumerate(zip(basis, self._by_arm(self.q), strict=True)):
            rows[:, a], rows[:, len(self.n) :] = 1.0 / math.sqrt(len(rows)), q
        inner = sum(one * rows.T @ rows for one, rows in zip(w, basis, strict=True))
        # What the diagonal of (I - H)(I - H)' has beside 1.
        beside = [
            ((rows @ inner) * rows).sum(axis=1) / one for one, rows in zip(w, basis, strict=True)
        ]
        beside = [one - 2.0 * h for one, h in zip(beside, self._by_arm(self.leverage), strict=True)]
        trace = square = 0.0
        for own in influence:
            sums = []
            for rows, off, d in zip(basis, beside, self._by_arm(own), strict=True):
                weight = d * d
                trace += float(weight @ (1.0 + off))
                square += float((weight * weight) @ (1.0 + 2.0 * off))
                sums.append(rows.T @ (rows * weight[:, None]))
            both = sum(sums)
            high = sum(one * part for one, part in zip(w, sums, strict=True))
            low = sum(part / one for one, part in zip(w, sums, strict=True))
            turned = np.block([[-both, -low], [inner @ both - high, inner @ low - both]])
            square += float((turned * turned.T).sum())
        return trace * trace / square

    def imbalance(self, one: int, other: int) -> float | None:
        """The p-value of Hotelling's test that two arms have the same covariate means; None when these arms alone
        do not tell the covariates apart (§10.2).
        """
        parts, w = self._by_arm(self.q), _roots(self.n) ** 2
        scatter = sum(parts[a].T @ parts[a] / w[a] for a in (one, other))
        gap = np.linalg.solve(self.r.T, self.away[other] - self.away[one])
        return hotelling(scatter, gap, [int(self.n[a]) for a in (one, other)])

    def _by_arm(self, rows: np.ndarray) -> list[np.ndarray]:
        return np.split(rows, np.cumsum(self.n)[:-1])


def hotelling(scatter: np.ndarray, gap: np.ndarray, sizes: Sequence[int]) -> float | None:
    """Hotelling's p-value that two groups have the same means, from the summed products of their
    rows less their means (`scatter`), the gap of their means and their sizes; None when the groups
    alone do not tell the columns apart.
    """
    p = gap.size
    below = sum(sizes) - 1 - p
    if not p or below < 1:
        return None
    pooled = scatter / (sum(sizes) - 2)
    spread = np.sqrt(np.diag(pooled))
    if not spread.all():
        return None
    correlation = pooled / np.outer(spread, spread)
    if np.linalg.eigvalsh(correlation)[0] <= p * EPS:
        return None
    scaled = gap / spread
    distance = float(scaled @ np.linalg.solve(correlation, scaled))
    statistic = sizes[0] * sizes[1] / sum(sizes) * distance * below / (p * (sum(sizes) - 2))
    return float(special.fdtrc(p, below, statistic))


def imbalance_note(key: Key, names: Sequence[str], chance: float | None) -> Note | None:
    """The note that the arms' covariates differ, when their one joint test is below the threshold."""
    if chance is None or chance >= UNBALANCED:
        return None
    message = f"{', '.join(map(repr, names))}: at least one {DIFFERS}"
    # One test of all of them together, so no one difference.
    details = {"covariates": list(names), "difference": None, "se": None, "p_value": chance}
    return note_on(key, "covariate_imbalance", message, **details)


def _norm(values: np.ndarray) -> float:
    """The root of the sum of squares, none of which leaves the floats."""
    largest = float(np.abs(values).max())
    return largest * float(np.linalg.norm(values / largest)) if largest else 0.0


def _roots(n: np.ndarray) -> np.ndarray:
    """The root of a unit's weight, by arm: the slopes weigh an arm by the variance of its mean."""
    return 1.0 / np.sqrt(n * (n - 1.0))


def fit(columns: Columns, outcomes: Sequence[np.ndarray], sums: Sequence[Moments]) -> Regression:
    """The regression of each outcome on the covariates' columns, units arm by arm (§3.4).

    `sums` holds each arm's moments of the outcomes: their exact means keep a small difference of
    large values. A column of gaps in which one unit weighs too much is left out (§3.3).
    """
    n = np.array([one.n for one in sums])
    stops, p = np.cumsum(n)[:-1], columns.x.shape[1]
    # By a power of two, which rounds nothing, so that no square leaves the floats.
    x = np.ldexp(columns.x, -np.frexp(np.abs(columns.x).max(axis=0))[1])
    spread = np.sqrt(np.einsum("ij,ij->j", x, x) / len(x))
    first, then = np.empty((len(n), p)), np.empty((len(n), p))
    for a, rows in enumerate(np.split(x, stops)):  # views: `x` itself is centred
        first[a] = rows[0]  # a column that is constant in an arm becomes exactly 0
        rows -= first[a]
        then[a] = rows.mean(axis=0)
        rows -= then[a]
    away = (first - first[0]) + (then - then[0])
    away -= n / n.sum() @ away
    root = np.repeat(_roots(n), n)
    q, r = _factors(x * root[:, None], columns.owners)
    leverage = np.repeat(1.0 / n, n) + (q * q).sum(axis=1)
    over, known = leverage > MOST_LEVERAGE, p - len(columns.gaps)
    # The gaps come last, so the covariates' own part of a weight does not count them.
    own, gaps = ((part * part).sum(axis=1) for part in (q[:, :known], q[:, known:]))
    crowded = over & (gaps > own)
    if crowded.any():
        # By how much each column of gaps alone raises the weights: the worst may be enough.
        raised = (q @ np.linalg.solve(r.T, np.eye(p)[:, known:])) ** 2
        worst = (raised[crowded] / raised.sum(axis=0)).max(axis=0).argmax()
        return fit(columns.without(known + int(worst)), outcomes, sums)
    if p > MOST_PER_UNIT * n.min():
        most = int(MOST_PER_UNIT * n.min())
        raise Unfit("too_many_covariates", covariate=None, columns=p, most=most)
    if p and over.any():  # without a column this is the plain comparison, sound from two units on
        most = int(leverage.argmax())
        # The covariate to look at is the one in which the unit alone would weigh the most.
        alone = np.abs(x[most, :known]) / np.linalg.norm(x[:, :known] * root[:, None], axis=0)
        numbers = {"leverage": float(leverage[most]), "units": int(over.sum())}
        raise Unfit("high_leverage", covariate=columns.owners[int(alone.argmax())], **numbers)
    means, explained, residual, noise = [], [], [], []
    for f, y in enumerate(outcomes):
        parts = zip(np.split(y, stops), sums, strict=True)
        centred = np.concatenate([(own - m.ref[f]) - m.c1[f] / m.n for own, m in parts])
        slopes = np.linalg.solve(r, q.T @ (root * centred))
        explained.append(x @ slopes)
        residual.append(centred - explained[-1])
        noise.append(ALIKE * _norm(y) / math.sqrt(len(y)) + LOST * float(spread @ np.abs(slopes)))
        moved, terms = (away @ slopes).tolist(), (np.abs(away) @ np.abs(slopes)).tolist()
        means.append(
            [_less(exact_mean(m, f), *by) for m, *by in zip(sums, moved, terms, strict=True)]
        )
    held = np.array(explained), np.array(residual), leverage, np.array(noise)
    return Regression(n, means, away, q, r, *held, columns.filled)


def _less(mean: Fraction, moved: float, size: float) -> Fraction:
    """A mean less what the covariates explain of it, zero where only their rounding is left."""
    left = mean - Fraction(moved)
    return left if abs(left) > Fraction(LOST) * (abs(mean) + Fraction(size)) else Fraction(0)


def _factors(x: np.ndarray, owners: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Orthonormal columns and the triangle that turns them into `x`; refused without full rank."""
    size, p = np.linalg.norm(x, axis=0), x.shape[1]
    if not size.all():
        constant = [owners[at] for at in np.flatnonzero(size == 0.0)]
        raise Unfit("redundant_covariates", covariates=_distinct(constant))
    q, r = np.linalg.qr(x / size)
    if p:
        _, triangle, order = linalg.qr(r, pivoting=True)
        rank = int((np.diag(triangle) ** 2 > p * EPS).sum())
        if rank < p:
            found = [owners[at] for at in order[: rank + 1]]
            raise Unfit("redundant_covariates", covariates=_distinct(found))
    return q, r * size


def _distinct(names: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(names))
