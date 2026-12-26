"""Two arms side by side, unadjusted, when some clusters hold units of both (§2.8).

Section numbers are those of pilot/features/observational/method.md.
"""

import math
from collections.abc import Sequence
from dataclasses import replace
from fractions import Fraction
from functools import partial

import numpy as np

from incr import compare
from incr.cells import Cell, Effect, Key, Note, Reading, Row, Slice, Test
from incr.metrics import Metric
from incr.moments import Moments

ROUNDING = 1e-12  # what counts as zero beside terms near 1


def cells(reading: Reading, metric: Metric) -> list[Cell]:
    """A metric's cells; an arm that shares no cluster with control has the core's."""
    values = reading.values(metric, None)
    y = values[metric.outcome]
    w = values[metric.denominator] if metric.denominator else np.ones(len(y))
    cluster = np.unique(reading.units.cluster.astype(str), return_inverse=True)[1]
    found = []
    for arm in reading.arms.units:
        if arm == reading.control:
            continue
        key, arms = Key(metric.name, arm), (reading.control, arm)
        sums = [reading.moments.get(Slice(metric.name, one)) for one in arms]
        cell = compare.compare(key, metric.kind, *sums)  # refuses an arm in a single cluster
        rows = [(reading.units.arm == one) & ~np.isnan(y) for one in arms]
        shared = np.intersect1d(*(cluster[own] for own in rows))
        if len(shared) and compare.fault(key, "ratio", *sums) is None:
            cell = _spanning(
                key, metric.kind, sums, [(y[own], w[own], cluster[own]) for own in rows]
            )
        found.append(cell)
    return found


def _spanning(
    key: Key, kind: str, sums: Sequence[Moments], arms: Sequence[tuple[np.ndarray, ...]]
) -> Cell:
    """The cell of two arms' totals per unit, with the covariance of the clusters both are in."""
    values = [compare.ratio_of(one).value for one in sums]
    count = max(int(cluster.max()) for *_, cluster in arms) + 1
    shares, scores = [], []
    for value, (y, w, cluster) in zip(values, arms, strict=True):
        total = w.sum()
        shares.append(np.bincount(cluster, w, count) / total)
        scores.append(np.bincount(cluster, y - float(value) * w, count) / total)
    present = [np.bincount(cluster, minlength=count) > 0 for *_, cluster in arms]
    held = present[0] | present[1]
    known = Row(
        key=key,
        method="fieller",
        n_control=sums[0].units,
        n_treatment=sums[1].units,
        clusters=(sums[0].n, sums[1].n),
        control=None if kind == "ratio" else compare.per_unit(sums[0]),
        treatment=None if kind == "ratio" else compare.per_unit(sums[1]),
        reason="unsupported_construction" if kind == "ratio" else None,
    )
    var_c, var_t, cov = _covariances(shares, scores, present, int(held.sum()))
    var_change = var_t + var_c - 2.0 * cov
    change = values[1] - values[0]
    if var_c < 0.0 or var_t * var_c - cov * cov < -ROUNDING * abs(var_t * var_c):
        # Few clusters can leave variances that no numbers have: nothing is tested with them.
        point = Effect(compare.as_float(change))
        row = replace(known, scale="diff", diff=point, reason="unresolved_error")
        cut = partial(_same, row)
    else:
        diff = compare.Estimate(compare.as_float(change), math.sqrt(max(var_change, 0.0)), None)
        joint = change, values[0], *map(Fraction, (var_change, var_c, cov - var_c))
        cut = partial(compare.joint_row, known, joint, None, diff)
    notes = ()
    if held.sum() < compare.FEW_CLUSTERS:
        clusters = int(held.sum())
        message = f"with {clusters} clusters in both arms, intervals can be too narrow"
        details = {"clusters": clusters}
        notes = (Note("few_clusters", message, key.metric, key.arm, details=details),)
    return Cell(key, cut, notes=notes)


def _same(row: Row, _: Test) -> Row:
    return row


def _covariances(
    shares: list[np.ndarray], scores: list[np.ndarray], present: list[np.ndarray], clusters: int
) -> tuple[float, float, float]:
    """The variance of control's value and of the treatment's, and their covariance.

    Each is right on average whatever the clusters' own variances are; where two unequal clusters
    make an arm no such weights exist, and all three are the usual k / (k - 1).
    """
    pairs = ((0, 0), (1, 1), (0, 1))
    weights = [_unbiased(shares[i], shares[j], present[i] & present[j]) for i, j in pairs]
    if any(one is None for one in weights):
        weights = [np.full(len(shares[0]), clusters / (clusters - 1))] * 3
    products = zip(weights, pairs, strict=True)
    return tuple(float((v * scores[i] * scores[j]).sum()) for v, (i, j) in products)


def _unbiased(x: np.ndarray, y: np.ndarray, both: np.ndarray) -> np.ndarray | None:
    """Weights v of the clusters in both arms with v (1 - x - y) + sum(v x y) = 1, where x and y
    are the clusters' shares of the arms; None when there are none.
    """
    at = np.flatnonzero(both)
    found = np.zeros(len(x))
    if not len(at):
        return found
    gap = 1.0 - x[at] - y[at]
    least = gap[np.abs(gap).argmin()]
    # Beside the least gap, so that one of zero divides nothing.
    beside = np.divide(least, gap, out=np.ones(len(at)), where=gap != least)
    whole = least + (beside * x[at] * y[at]).sum()
    if abs(whole) < ROUNDING:
        return None
    found[at] = beside / whole
    return found
