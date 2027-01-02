"""The slope of the outcome's effects on the index's, learned from past experiments.

A random-effects fit over the arms: the slope is weighted by each arm's error plus the spread
between experiments, and its error leaves one experiment out at a time.
"""

import math
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from scipy import integrate, special, stats

from increment import compare
from increment.cells import SLOPE
from increment.moments import exact_sum
from increment.numerics import critical, narrowest_df, welch_df

if TYPE_CHECKING:
    from collections.abc import Sequence
    from fractions import Fraction

    from increment.surrogate.record import ArmGap

FEWEST = 4  # past experiments below which `spread_mean` has no end

REASONS = {
    "too_few_experiments": "fewer than four past experiments can be compared; give more",
    "index_barely_moved": (
        "the index moved too little in the past experiments; more of them, or ones that moved it "
        "further, would give one"
    ),
    "one_experiment_carries_it": (
        "one experiment alone moved the index enough to tell one; another that did would give one"
    ),
}


Three = tuple[float, float, float]
"""`gap`, `cross` and `base`: at a lift x, `T - (1 + x) C` has variance
`gap + 2 cross x + base x^2`."""


def at_lift(three: Three, x: float) -> float:
    gap, cross, base = three
    return max(exact_sum([gap, 2.0 * cross * x, base * x * x]), 0.0)


def carried(three: Three, p: float, q: float) -> Three:
    """The three numbers of C and T as those of C and `p T + q C`."""
    (gap, cross, base), r = three, p + q - 1.0
    held = max(exact_sum([p * p * gap, -2.0 * p * r * cross, r * r * base]), 0.0)
    return held, p * cross - r * base, base


class Applied(NamedTuple):
    """A comparison of an index, T and C, moved by the slope to `p T + q C` and C."""

    step: float  # how far it lies from C
    p: float
    q: float
    variance: Three
    own: float  # today's error, moved by the slope, on the slope's scale
    history: float  # the error that the past experiments add, on the slope's scale
    history_df: float
    columns: dict[str, float | bool]  # what its row says of the slope

    def df(self, own_df: float, tail: float) -> float:
        """The degrees of freedom of the comparison at a test's tail, where today's has `own_df`."""
        found = narrowest_df(self.own, own_df, self.history, self.history_df, tail)
        return min(own_df, found)


class Slope(NamedTuple):
    """The slope learned on a scale, with its interval and the spread of the outcome about it.

    `spread` is one standard deviation of the outcome's effects about the line, on the scale the
    slope is learned on. `one_way` is "higher" or "lower" where every arm used made that call on
    the index; None otherwise.
    """

    scale: str
    experiments: int
    arms: int
    slope: float | None
    se: float | None
    lower: float | None
    upper: float | None
    spread: float | None
    reason: str | None = None
    one_way: str | None = None
    spread_df: float | None = None  # the spread's own degrees of freedom
    reach: tuple[float, float] | None = None  # the checked arms' index effects, with 0

    def added(self, effect: float) -> tuple[float, float]:
        """The error that the past experiments add to this index effect, on the slope's scale, and
        its degrees of freedom. Neither depends on how many users the experiment has."""
        part = abs(effect) * self.se
        error = math.hypot(part, self.spread)
        if not error:
            return error, math.inf
        return error, welch_df(part, self.experiments - 1, self.spread, self.spread_df)

    def settles(self, tail: float, boundary: float | None = None) -> bool:
        """Whether users without end would show a change as large as the furthest checked ones, at
        one readout or at a look, whose `boundary` is this many standard errors from the estimate."""
        wider = 1.0 if boundary is None else boundary / critical(tail, None)
        for effect in self.reach:
            error, df = self.added(effect)
            half = wider * critical(tail, narrowest_df(0.0, math.inf, error, df, tail)) * error
            moved = self.slope * effect
            if boundary is not None and self.scale == "lift":
                moved = math.expm1(-moved)  # a look's set is `exp(moved) (1 +- half)`
            if abs(moved) > half:
                return True
        return False

    def applied(self, control: "Fraction", treatment: "Fraction", variance: Three) -> Applied:
        """The comparison of two means of the index moved by the slope, with the slope's error and
        the spread of past experiments about the line added."""
        b, c, t = self.slope, float(control), float(treatment)
        if self.scale == "lift":
            e = compare.log_ratio(treatment / control)
            own = math.sqrt(at_lift(variance, compare.as_float(treatment / control - 1))) / t
            step, unit = c * math.expm1(b * e), c * math.exp(b * e)
            p, q = b * unit / t, (1.0 - b) * unit / c
        else:
            e, own = compare.as_float(treatment - control), math.sqrt(variance[0])
            step, unit, p, q = b * e, 1.0, b, 1.0 - b
        history, history_df = self.added(e)
        columns = dict(zip(SLOPE, (b, self.se, self.experiments - 1), strict=True))
        # Further than every checked arm of its direction by more than today's error explains.
        columns["beyond_checked"] = not self.reach[0] - 2 * own <= e <= self.reach[1] + 2 * own
        gap, cross, base = carried(variance, p, q)
        variance = gap + (history * unit) ** 2, cross, base
        return Applied(step, p, q, variance, abs(b) * own, history, history_df, columns)


def _row(one: "ArmGap", scale: str) -> tuple | None:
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


def _noise(b, t):
    """The sampling variance of each arm's `y - b x`; never 0, as an exact multiple would have it."""
    _, sx, _, sy, c = t
    return np.maximum(sy * sy - 2 * b * c + b * b * sx * sx, 1e-9 * sy * sy)


def _estimate(t, idx):
    """The slope of the arms `t` (rows x, sx, y, sy, c), whose experiments are `idx`, and the
    ratio D / σ that says whether they moved the index beyond its noise.

    D = Σ w (x² − sx²) and σ is the root of the sum over experiments of their arms' terms squared.
    The weights are a first slope's, then the slope again with the weights that spread between
    arms gives.
    """
    x, sx, y, sy, c = t
    sx2, n = sx * sx, len(x)
    w = 1 / (sy * sy)
    b0 = np.sum(w * (x * y - c)) / np.sum(w * (x * x - sx2))
    v = _noise(b0, t)
    r = y - b0 * x
    wv = 1 / v
    spare = wv.sum() - (wv * wv).sum() / wv.sum()
    tau0 = max(0.0, (np.sum(wv * r * r) - (n - 1)) / spare)
    w = 1 / (v + tau0)
    d = np.sum(w * (x * x - sx2))
    per = np.bincount(
        idx, weights=w * np.sqrt(2 * sx2 * sx2 + 4 * np.maximum(x * x - sx2, 0) * sx2)
    )
    return np.sum(w * (x * y - c)) / d, d / math.sqrt(np.sum(per * per)), w


def _fit(names, t, scale: str, alpha: float) -> Slope:
    """The slope from these arms, with its reason where none is learned."""
    groups, idx, counts = np.unique(names, return_inverse=True, return_counts=True)
    K = len(groups)
    x, y = t[0], t[2]
    if K < FEWEST:
        return Slope(scale, K, len(x), *(None,) * 5, "too_few_experiments")
    b, ratio, w = _estimate(t, idx)
    if ratio <= stats.norm.isf(alpha / 2):
        return Slope(scale, K, len(x), *(None,) * 5, "index_barely_moved")
    left_out = [_estimate(t[:, idx != k], idx[idx != k])[:2] for k in range(K)]
    if min(ratio for _, ratio in left_out) <= 1:
        return Slope(scale, K, len(x), *(None,) * 5, "one_experiment_carries_it")
    left = np.array([one for one, _ in left_out])
    se = math.sqrt((K - 1) / K * np.sum((left - left.mean()) ** 2))
    q = stats.t.isf(alpha / 2, K - 1)
    r = y - b * x
    noise = _noise(b, t)
    spread = math.sqrt(spread_mean(r * r, noise, counts[idx], K - 1))
    share = spread**2 / (spread**2 + np.average(noise, weights=w))  # of what the residuals show
    numbers = map(float, (b, se, b - q * se, b + q * se, spread))
    reach = min(0.0, float(x.min())), max(0.0, float(x.max()))
    df = max(float((K - 1) * share**2), 1.0)
    return Slope(scale, K, len(x), *numbers, spread_df=df, reach=reach)


def _table(arms: "Sequence[ArmGap]", scale: str):
    """The arms' numbers on a scale: their experiments, the rows (x, sx, y, sy, c), and the index
    calls the arms made."""
    rows = [(one, row) for one in arms if (row := _row(one, scale)) is not None]
    x, sx, y, sy, gap = np.array([row for _, row in rows], dtype=float).reshape(-1, 5).T
    t = np.array([x, sx, y, sy, (sx * sx + sy * sy - gap * gap) / 2])
    names = np.array([one.experiment for one, _ in rows])
    return names, t, {one.index_call for one, _ in rows}


def learn(arms: "Sequence[ArmGap]", alpha: float, scale: str = "lift") -> Slope:
    """The slope on the log of the lift, or on the difference; an arm without a number on that
    scale is left out. `one_way` is the call every arm used made on the
    index, where they all made the same one."""
    names, t, calls = _table(arms, scale)
    call = calls.pop() if len(calls) == 1 else None
    fit = _fit(names, t, scale, alpha)
    return fit._replace(one_way=call if call in ("higher", "lower") else None)


def held(
    arms: "Sequence[ArmGap]", alpha: float, scale: str = "lift"
) -> tuple[int, int, int] | None:
    """Each experiment left out and read from the others' slope: how many of its arms had the
    outcome inside the interval that slope gives them, out of the arms read and of all arms with a
    number. None where no slope is learned or no arm can be read."""
    names, t, _ = _table(arms, scale)
    if _fit(names, t, scale, alpha).slope is None:
        return None
    inside = read = 0
    for k in np.unique(names):
        rest, mine = names != k, names == k
        fit = _fit(names[rest], t[:, rest], scale, alpha)
        if fit.reason is not None:
            continue
        x, sx, y = t[:3, mine]
        q = stats.t.isf(alpha / 2, fit.experiments - 1)
        half = q * np.sqrt(
            _noise(fit.slope, t[:, mine]) + (x * x + sx * sx) * fit.se**2 + fit.spread**2
        )
        inside += int(np.sum(np.abs(y - fit.slope * x) <= half))
        read += int(np.sum(mine))
    return (inside, read, len(names)) if read else None
