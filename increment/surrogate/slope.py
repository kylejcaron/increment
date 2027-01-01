"""The slope of the outcome's effects on the index's, learned from past experiments.

A random-effects fit over the arms: the slope is weighted by each arm's error plus the spread
between experiments, and its error leaves one experiment out at a time.
"""

import math
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from scipy import integrate, special, stats

if TYPE_CHECKING:
    from collections.abc import Sequence

    from increment.surrogate.record import ArmGap

FEWEST = 4  # past experiments needed before a slope is learned

REASONS = {
    "too_few_experiments": "there are fewer than four past experiments",
    "index_barely_moved": "the index moved too little in the past experiments to tell a slope",
}


class Slope(NamedTuple):
    """The slope learned on a scale, with its interval and the spread of the outcome about it.

    `held` counts, of the arms read from a slope learned without their experiment, those whose
    outcome lay inside the interval; None where no such slope was learned.
    """

    scale: str
    experiments: int
    arms: int
    slope: float | None
    se: float | None
    lower: float | None
    upper: float | None
    spread: float | None
    noise: float | None
    reason: str | None = None
    one_way: bool = False
    held: tuple[int, int] | None = None

    def least_effect(self, alpha: float) -> float | None:
        """The index effect, on the slope's scale, below which the outcome cannot be told from zero."""
        if self.slope is None:
            return None
        t = stats.t.isf(alpha / 2, self.experiments - 1)
        beyond = self.slope**2 - (t * self.se) ** 2
        return t * self.spread / math.sqrt(beyond) if beyond > 0 else None


def numbers(one: "ArmGap", scale: str) -> tuple | None:
    """An arm's index and outcome, each with its error, and the error of their gap, on a scale;
    None where the arm lacks one of them."""
    if scale == "lift":
        row = (one.index_log, one.index_log_se, one.outcome_log, one.outcome_log_se)
        row += (one.gap_log_se,)
    else:
        row = (one.index_diff, one.index_diff_se, one.outcome_diff, one.outcome_diff_se)
        row += (one.gap_diff_se,)
    return None if None in row else row


def spread_mean(residuals2, variances, arms, df: int) -> float:
    """The mean of the spread between experiments, weighting each arm by 1 over its experiment's
    arm count: the integral over t from zero of the chi-square cdf of the weighted residuals."""
    weight = 1 / np.asarray(arms, dtype=float)
    scale = float(np.max(variances) + np.sum(weight * residuals2) / df)

    def cdf(log_t: float) -> float:
        t = scale * math.exp(log_t)
        return float(special.chdtr(df, np.sum(weight * residuals2 / (variances + t)))) * t

    return integrate.quad(cdf, -120.0, 120.0, epsabs=0.0, epsrel=1e-10, limit=200)[0]


def _estimate(x, y, sx, sy, c):
    """The slope with its weights: a first slope, the spread between arms moment-estimated at it,
    then the slope again with the weights that spread gives."""
    sx2, n = sx * sx, len(x)
    w = 1 / (sy * sy)
    b0 = np.sum(w * (x * y - c)) / np.sum(w * (x * x - sx2))
    v = sy * sy - 2 * b0 * c + b0 * b0 * sx2
    r = y - b0 * x
    wv = 1 / v
    spare = wv.sum() - (wv * wv).sum() / wv.sum()
    tau0 = max(0.0, (np.sum(wv * r * r) - (n - 1)) / spare)
    w = 1 / (v + tau0)
    return np.sum(w * (x * y - c)) / np.sum(w * (x * x - sx2)), w


def _fit(names, x, sx, y, sy, c, scale: str, alpha: float) -> Slope:
    """The slope from these arms, without the held-out count."""
    groups, idx, counts = np.unique(names, return_inverse=True, return_counts=True)
    K, sx2 = len(groups), sx * sx
    if K < FEWEST:
        return Slope(scale, K, len(x), *(None,) * 6, "too_few_experiments")
    b, w = _estimate(x, y, sx, sy, c)
    d = np.sum(w * (x * x - sx2))
    per = np.bincount(
        idx, weights=w * np.sqrt(2 * sx2 * sx2 + 4 * np.maximum(x * x - sx2, 0) * sx2)
    )
    if d <= stats.norm.isf(alpha / 2) * math.sqrt(np.sum(per * per)):
        return Slope(scale, K, len(x), *(None,) * 6, "index_barely_moved")
    left = np.array(
        [
            _estimate(x[idx != k], y[idx != k], sx[idx != k], sy[idx != k], c[idx != k])[0]
            for k in range(K)
        ]
    )
    se = math.sqrt((K - 1) / K * np.sum((left - left.mean()) ** 2))
    t = stats.t.isf(alpha / 2, K - 1)
    v = sy * sy - 2 * b * c + b * b * sx2
    r = y - b * x
    noise = float(np.sum(w * v) / np.sum(w))
    spread = math.sqrt(spread_mean(r * r, v, counts[idx], K - 1))
    return Slope(scale, K, len(x), b, se, b - t * se, b + t * se, spread, noise)


def _held(names, x, sx, y, sy, c, scale: str, alpha: float) -> tuple[int, int] | None:
    """Each experiment left out and read from the others' slope: how many of its arms had the
    outcome inside the interval the slope gives them."""
    inside = read = 0
    for k in np.unique(names):
        rest, mine = names != k, names == k
        fit = _fit(names[rest], x[rest], sx[rest], y[rest], sy[rest], c[rest], scale, alpha)
        if fit.reason is not None:
            continue
        t = stats.t.isf(alpha / 2, fit.experiments - 1)
        v = sy[mine] ** 2 - 2 * fit.slope * c[mine] + fit.slope**2 * sx[mine] ** 2
        half = t * np.sqrt(v + (x[mine] ** 2 + sx[mine] ** 2) * fit.se**2 + fit.spread**2)
        inside += int(np.sum(np.abs(y[mine] - fit.slope * x[mine]) <= half))
        read += int(np.sum(mine))
    return (inside, read) if read else None


def learn(arms: "Sequence[ArmGap]", alpha: float) -> Slope:
    """The slope on the log of the lift where any arm has one, else on the difference."""
    scale = "lift" if any(one.gap_log_se is not None for one in arms) else "diff"
    rows = [(one, numbers(one, scale)) for one in arms]
    rows = [(one, row) for one, row in rows if row is not None]
    table = np.array([row for _, row in rows], dtype=float).reshape(-1, 5).T
    sx, sy, gap = table[1], table[3], table[4]
    x, y = table[0], table[2]
    c = (sx * sx + sy * sy - gap * gap) / 2
    names = np.array([one.experiment for one, _ in rows])
    calls = {one.index_call for one, _ in rows}
    fit = _fit(names, x, sx, y, sy, c, scale, alpha)
    held = _held(names, x, sx, y, sy, c, scale, alpha) if fit.slope is not None else None
    return fit._replace(one_way=len(calls) == 1 and calls != {"inconclusive"}, held=held)
