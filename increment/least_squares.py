"""Least squares with robust errors, by unit or by cluster.

The formulas are derived in docs/development/methods/cate_targeting.md, §2.1 and §2.2.
"""

import math
from typing import NamedTuple

import numpy as np

DEPENDENT = 1e-8  # share of a column's own spread below which the others already say it
EXACT = 1.0 - 1e-8  # the leverage at which a direction rests on one unit, or cluster, alone
ROUNDING = 1e-12  # of the largest value: what is smaller is no difference


def independent(gram: np.ndarray) -> np.ndarray:
    """Which columns the ones before them do not already say, by a Cholesky factor grown one column
    at a time; `gram` holds the products of the columns with each other. A column of zeros is never
    among them.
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


def least_squares(
    z: np.ndarray, y: np.ndarray, cluster: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """The coefficients of `y` on the columns of `z`, their covariance and the directions of them
    that one unit, or cluster, alone informs, a row each; None where the columns explain every value,
    so that no error is left.

    No column of `z` may be said by the others, and the largest value of `y` is to be about 1, as
    that None is judged beside 1. The covariance is a sum over units, or over the
    clusters that `cluster` numbers from 0 without a gap, each made as large as it would be had it
    not drawn the fit towards itself (HC2, CR2).
    """
    p = z.shape[1]
    back = np.linalg.inv(np.linalg.cholesky(z.T @ z).T)
    white = z @ back  # columns of length 1 at right angles
    b = back @ (white.T @ y)
    error = y - z @ b
    if np.abs(error).max() <= ROUNDING * max(1.0, float((np.abs(z) @ np.abs(b)).max())):
        return None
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


class Totals(NamedTuple):
    """The fit of clusters' totals."""

    b: np.ndarray
    v: np.ndarray
    df: float  # NaN where no error is left
    alone: bool  # one cluster alone informs a direction


def in_totals(
    z: np.ndarray, numerators: np.ndarray, weights: np.ndarray, contrast: np.ndarray
) -> Totals:
    """The values b with sum z (numerator - weight z'b) = 0, a row per cluster, and their HC2 error,
    which is CR2 of the regression of the clusters' units; a weight of 0 is a numerator with no
    denominator. The degrees of freedom are Bell and McCaffrey's, from the clusters' hat matrix
    without forming it. Numerators are to be about 1 per unit of weight, as ROUNDING is judged so.
    """
    back = np.linalg.inv(np.linalg.cholesky((z * weights[:, None]).T @ z).T)
    bread = back @ back.T
    b = bread @ (z.T @ numerators)
    fitted = weights * (z @ b)
    error = numerators - fitted
    if np.abs(error).max() <= ROUNDING * max(1.0, float(np.abs(fitted).max())):
        return Totals(b, np.zeros((len(b), len(b))), math.nan, False)
    pull = weights * np.einsum("ij,jk,ik->i", z, bread, z)
    left = np.maximum(1.0 - pull, 1.0 - EXACT)
    scores = z * (error / np.sqrt(left))[:, None]
    v = bread @ (scores.T @ scores) @ bread
    alone = bool((pull >= EXACT).any())
    if alone:  # no error is counted where a cluster fits a direction on its own
        return Totals(b, v, math.nan, True)
    rows = z * np.sqrt(weights)[:, None]
    a = (rows @ (bread @ contrast)) ** 2 / left
    turned = bread @ ((rows * a[:, None]).T @ rows)
    df = float((a @ (1.0 - pull)) ** 2 / (a * a @ (1.0 - 2.0 * pull) + np.trace(turned @ turned)))
    return Totals(b, v, df, False)


def _sums(cluster: np.ndarray, columns: np.ndarray, count: int) -> np.ndarray:
    """The sum of each column by cluster."""
    return np.column_stack([np.bincount(cluster, column, count) for column in columns.T])
