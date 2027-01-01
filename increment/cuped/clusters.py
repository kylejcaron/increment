"""Covariates where whole clusters were assigned: one row per cluster, made here from the rows of
its units, and one fit of the clusters' totals on their arm and their mean of each covariate."""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from fractions import Fraction
from functools import partial

import numpy as np

from increment import compare
from increment.cells import Cell, Key, Note, note_on
from increment.cuped.regression import hotelling, imbalance_note
from increment.least_squares import EXACT, ROUNDING, independent
from increment.metrics import Metric
from increment.moments import Moments

LEAST = 3  # clusters in each arm
SPARE = 2  # clusters in both arms beyond the two arms and the columns
ALIKE = 1e-12  # of a covariate's largest value: means that differ by less are one value

Fit = tuple[tuple[Fraction, ...], float, compare.Estimate, tuple[Note, ...]]


def cell(
    key: Key,
    metric: Metric,
    sums: tuple[Moments | None, Moments | None],
    rows: Sequence[np.ndarray],
    labels: np.ndarray,
    values: Mapping[str, np.ndarray],
) -> Cell:
    """An arm against control; `sums` and the units' `rows` are control's and then the arm's."""
    plain = partial(compare.compare, key, metric.kind, *sums)
    if any(arm is None or not arm.n for arm in sums):
        return plain()
    kept = [own[~np.isnan(values[metric.outcome][own])] for own in rows]
    units = np.concatenate(kept)
    _, cluster = np.unique(labels[units], return_inverse=True)
    size = np.bincount(cluster)
    treated = np.zeros(len(size), dtype=bool)
    treated[cluster[len(kept[0]) :]] = True

    def total(column: np.ndarray) -> np.ndarray:
        return np.bincount(cluster, column)

    numerators = total(values[metric.outcome][units])
    weights = total(values[metric.denominator][units]) if metric.kind == "ratio" else size * 1.0
    means, constant = {}, []
    for name in metric.covariates:
        column = values[name][units]
        # Taken from their average first, so that large values keep their digits.
        mean = total(column - column.mean()) / size
        used = mean[weights > 0]
        if not used.size or np.ptp(used) <= ALIKE * np.abs(column).max():
            constant.append(name)
        else:
            means[name] = mean
    dropped = ()
    if constant:
        listed = ", ".join(map(repr, constant))
        message = f"{listed} adjusts nothing: every cluster has the same mean"
        dropped = (note_on(key, "constant_covariate", message, covariates=constant),)
    if not means:
        found = plain()
        return replace(found, notes=(*found.notes, *dropped))
    adjusted = partial(_fit, key, means, numerators, weights, treated)
    return compare.over_clusters(key, metric.kind, *sums, adjusted, dropped)


def _fit(
    key: Key,
    means: Mapping[str, np.ndarray],
    numerators: np.ndarray,
    weights: np.ndarray,
    treated: np.ndarray,
) -> Fit | str:
    """Control's value and the change per unit of weight at one mean of each covariate, with CR2
    errors and Bell and McCaffrey's degrees of freedom; or why there are none.
    """
    columns = np.column_stack(list(means.values()))
    if np.isnan(columns).any():  # no unit has a value to fill the gaps with
        return "missing_covariate"
    if (weights < 0).any():  # the fit weighs each cluster by its denominator
        return "nonpositive_denominator"
    least = min(np.count_nonzero(treated), np.count_nonzero(~treated))
    if least < LEAST or len(treated) < columns.shape[1] + 2 + SPARE:
        return "too_many_covariates"
    columns = columns - weights @ columns / weights.sum()
    z = np.column_stack([~treated, treated, columns]).astype(float)
    gram = (z * weights[:, None]).T @ z
    if not independent(gram).all():
        return "redundant_covariates"
    back = np.linalg.inv(np.linalg.cholesky(gram).T)
    bread = back @ back.T
    b = bread @ (z.T @ numerators)
    error = numerators - weights * (z @ b)
    v, df = np.zeros_like(gram), float(least - 1)  # what stands where no error is left
    if np.abs(error).max() > ROUNDING * np.abs(numerators).max():
        pull = weights * ((z @ bread) * z).sum(axis=1)  # each cluster's leverage
        if (pull >= EXACT).any():
            return "high_leverage"
        left = 1.0 - pull
        scores = z * (error / np.sqrt(left))[:, None]
        v = bread @ (scores.T @ scores) @ bread
        rows = z * np.sqrt(weights)[:, None]
        # Bell and McCaffrey's, of the change, from the clusters' hat matrix without forming it.
        a = (rows @ (bread[:, 1] - bread[:, 0])) ** 2 / left
        turned = bread @ ((rows * a[:, None]).T @ rows)
        df = float((a @ left) ** 2 / (a * a @ (1.0 - 2.0 * pull) + np.trace(turned @ turned)))
        if df < 1.0:
            return "too_many_covariates"
    change, variance = float(b[1] - b[0]), max(float(v[0, 0] + v[1, 1] - 2.0 * v[0, 1]), 0.0)
    joint = change, b[0], variance, v[0, 0], v[0, 1] - v[0, 0]
    diff = compare.Estimate(change, variance**0.5, df)
    note = imbalance_note(key, list(means), _imbalance(columns, treated))
    return tuple(Fraction(float(one)) for one in joint), df, diff, (note,) if note else ()


def _imbalance(columns: np.ndarray, treated: np.ndarray) -> float | None:
    """The p-value that the two arms' clusters have the same means of the covariates."""
    parts = [columns[~treated], columns[treated]]
    means = [part.mean(axis=0) for part in parts]
    scatter = sum((part - mean).T @ (part - mean) for part, mean in zip(parts, means, strict=True))
    return hotelling(scatter, means[1] - means[0], [len(part) for part in parts])
