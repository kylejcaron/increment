"""Covariates where whole clusters were assigned: each cluster's mean of a covariate is a column of
the fit of the clusters' totals."""

import math
from dataclasses import replace
from functools import partial

import numpy as np

from increment import compare
from increment.cells import SIZE, Cell, Key, Reading, note_on
from increment.cuped.regression import hotelling
from increment.least_squares import independent
from increment.metrics import Metric
from increment.moments import Moments

LEAST = 3  # clusters in each arm
SPARE = 2  # clusters in both arms beyond the two arms and the columns


def cells(reading: Reading, metric: Metric) -> list[Cell]:
    """A metric's cells: by segment, then arm, each in the reading's order."""
    return [
        compare.apart(key, partial(_cell, key, metric, control, treatment))
        for key, control, treatment in reading.pairs(metric.name)
    ]


def _cell(key: Key, metric: Metric, control: Moments | None, treatment: Moments | None) -> Cell:
    """An arm against control, at one mean of each covariate over their clusters."""
    plain = partial(compare.compare, key, metric.kind, control, treatment)
    if control is None or treatment is None or not control.n or not treatment.n:
        return plain()
    rows = control.by_cluster + treatment.by_cluster
    treated = np.repeat([False, True], [control.n, treatment.n])
    numerators, weights = (rows.of(name) for name in control.names[:2])
    means = {name: rows.of(name) / rows.of(SIZE) for name in metric.covariates}
    constant = [name for name, column in means.items() if _constant(column[weights > 0])]
    dropped = ()
    if constant:
        listed = ", ".join(map(repr, constant))
        message = f"{listed} adjusts nothing: every cluster has the same mean"
        dropped = (note_on(key, "constant_covariate", message, covariates=constant),)
    used = [column for name, column in means.items() if name not in constant]
    if not used:
        cell = plain()
        return replace(cell, notes=(*cell.notes, *dropped))
    checked = compare.cluster_checks(key, control, treatment)
    if isinstance(checked, Cell):
        return replace(checked, notes=(*checked.notes, *dropped))
    notes = (*checked, *dropped)
    columns = np.column_stack(used)
    if np.isnan(columns).any():  # no unit has a value to fill the gaps with
        return compare.unavailable(key, "missing_covariate", notes)
    if (weights < 0).any():  # the fit weighs each cluster by its denominator
        return compare.unavailable(key, "nonpositive_denominator", notes)
    least, both = min(control.n, treatment.n), control.n + treatment.n
    if least < LEAST or both < len(used) + 2 + SPARE:
        return compare.unavailable(key, "too_many_covariates", notes)
    # By a power of two, which rounds nothing, so that no square of a small value vanishes; then
    # centred by exact sums, which no order of the rows changes.
    columns = np.ldexp(columns, -np.frexp(np.abs(columns).max(axis=0))[1])
    centres = [math.fsum((weights * column).tolist()) for column in columns.T]
    columns = columns - np.array(centres) / math.fsum(weights.tolist())
    design = np.column_stack([~treated, treated, columns]) * np.sqrt(weights)[:, None]
    if not independent(design.T @ design).all():
        return compare.unavailable(key, "redundant_covariates", notes)
    fit = compare.over_cluster_rows(numerators, weights, treated, columns)
    if fit.alone:
        return compare.unavailable(key, "high_leverage", notes)
    if fit.df < 1.0:
        return compare.unavailable(key, "too_many_covariates", notes)
    cell = compare.cluster_cell(key, metric.kind, control, treatment, fit, notes)
    chance = _imbalance(columns, treated)
    if chance is None or chance >= compare.UNBALANCED:
        return cell
    names = [name for name in means if name not in constant]
    message = f"{', '.join(map(repr, names))}: at least one {compare.DIFFERS}"
    # One test of all of them together, so no one difference.
    details = {"covariates": names, "difference": None, "se": None, "p_value": chance}
    return replace(
        cell, notes=(*cell.notes, note_on(key, "covariate_imbalance", message, **details))
    )


def _imbalance(columns: np.ndarray, treated: np.ndarray) -> float | None:
    """The p-value that the two arms' clusters have the same means of the covariates."""
    parts = [columns[~treated], columns[treated]]
    means = [part.mean(axis=0) for part in parts]
    scatter = sum((part - mean).T @ (part - mean) for part, mean in zip(parts, means, strict=True))
    sizes = [len(part) for part in parts]
    return hotelling(scatter, means[1] - means[0], sizes)


def _constant(column: np.ndarray) -> bool:
    """Whether clusters' means are one value: each is a total over units, which rounds its own way."""
    return column.size > 0 and np.ptp(column) <= 4 * np.spacing(np.abs(column).max())
