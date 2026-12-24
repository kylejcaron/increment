"""Fixed-horizon estimate of one treatment arm against control, from each arm's moments."""

from dataclasses import dataclass, replace
from math import inf

import numpy as np
from scipy import stats

from incr.errors import LARGEST, MAX_UNITS, SMALLEST, InternalError, check_alpha, check_alternative
from incr.moments import Moments

KINDS = ("mean", "ratio", "conversion")
EPS = np.finfo(float).eps


@dataclass(frozen=True, slots=True)
class Interval:
    """A confidence interval; a one-sided interval has an infinite bound."""

    lower: float
    upper: float
    level: float


@dataclass(frozen=True, slots=True, kw_only=True)
class Estimate:
    """One treatment arm compared with control on one metric; unavailable numbers are None."""

    metric: str | None = None
    segment: object = None
    arm: object = None
    control: object = None
    n_control: int
    n_treatment: int
    control_level: float | None = None
    treatment_level: float | None = None
    diff: float | None = None
    diff_se: float | None = None
    diff_df: float | None = None
    diff_interval: Interval | None = None
    lift: float | None = None
    lift_interval: Interval | None = None
    p_value: float | None = None
    reason: str | None = None


def _in_range(moments: Moments) -> bool:
    """Whether an arm's unit count, column means and standard deviations are in the operating range."""
    variances = np.diag(moments.cov)
    spread = (variances <= 0) | ((variances >= SMALLEST**2) & (variances <= LARGEST**2))
    level = np.abs(moments.mean) <= LARGEST
    return bool(moments.n <= MAX_UNITS and level.all() and spread.all())


def _level(parts: np.ndarray) -> tuple[float, np.ndarray]:
    """A level and its gradient in its parts: the outcome, over the denominator for a ratio."""
    if len(parts) == 1:
        return parts[0], np.ones(1)
    level = parts[0] / parts[1]
    return level, np.array([1.0, -level]) / parts[1]


def _spread(gradients: np.ndarray, covs: tuple, dfs: tuple) -> tuple[float, float | None]:
    """Variance of a contrast from its gradient in each arm's means, and its Satterthwaite df."""
    parts = []
    for g, cov, df in zip(gradients, covs, dfs, strict=True):
        part, terms = g @ cov @ g, np.abs(g) @ np.abs(cov) @ np.abs(g)
        # A part within rounding of its own terms is an exact zero, as when all units share a ratio.
        # Sums over n units can be off by n rounding steps.
        parts.append(0.0 if part <= max(64, df + 1) * EPS * terms < inf else part)
    v_c, v_t = parts
    variance = v_c + v_t
    if not 0 < variance < inf:
        return variance, None
    return variance, float(1 / ((v_c / variance) ** 2 / dfs[0] + (v_t / variance) ** 2 / dfs[1]))


def _known(row: Estimate, level_c: float, level_t: float) -> Estimate:
    """The row with both levels and their difference."""
    levels = {"control_level": float(level_c), "treatment_level": float(level_t)}
    return replace(row, **levels, diff=float(level_t - level_c))


def _p_value(statistic: float, df: float, alternative: str) -> float:
    """The p-value of a contrast's t statistic against zero, under the alternative."""
    if alternative == "two-sided":
        return float(2 * stats.t.sf(abs(statistic), df))
    return float(
        stats.t.sf(statistic, df) if alternative == "greater" else stats.t.cdf(statistic, df)
    )


def _interval(value: float, se: float, df: float, alpha: float, alternative: str) -> Interval:
    """The Student-t interval for a contrast under the alternative."""
    half = stats.t.isf(alpha / 2 if alternative == "two-sided" else alpha, df) * se
    lower = -inf if alternative == "less" else float(value - half)
    upper = inf if alternative == "greater" else float(value + half)
    return Interval(lower, upper, 1 - alpha)


@np.errstate(over="ignore", invalid="ignore", divide="ignore")
def estimate_pair(
    control: Moments,
    treatment: Moments,
    *,
    kind: str,
    adjusted: bool,
    alpha: float,
    alternative: str,
) -> Estimate:
    """Estimate the absolute difference and the lift of treatment over control."""
    check_alpha(alpha)
    check_alternative(alternative)
    p = 2 if kind == "ratio" else 1
    k = p + adjusted
    if kind not in KINDS or len(control.pivot) != k or len(treatment.pivot) != k:
        raise InternalError(f"a {kind} metric, adjusted={adjusted}, needs moments of {k} columns")
    n_c, n_t = control.n, treatment.n
    row = Estimate(n_control=n_c, n_treatment=n_t)
    if min(n_c, n_t) < 2:
        # One unit still has a level, unless the level needs a slope, which needs a covariance.
        row = replace(row, reason="too_few_units")
        if adjusted or min(n_c, n_t) < 1:
            return row
        level_c, level_t = _level(control.mean)[0], _level(treatment.mean)[0]
        defined = abs(level_c) <= LARGEST and abs(level_t) <= LARGEST
        return _known(row, level_c, level_t) if defined else row
    if not (_in_range(control) and _in_range(treatment)):
        return replace(row, reason="out_of_range")
    m_c, m_t = control.mean, treatment.mean
    covs, dfs = (control.cov / n_c, treatment.cov / n_t), (n_c - 1, n_t - 1)
    if p == 2 and (m_c[1] == 0 or m_t[1] == 0):
        return replace(row, reason="zero_denominator")

    theta = np.zeros((p, k))
    if adjusted:
        covariate_variance = covs[0][-1, -1] + covs[1][-1, -1]
        if covariate_variance <= 0:
            return replace(row, reason="constant_covariate")
        theta[:, -1] = (covs[0][:p, -1] + covs[1][:p, -1]) / covariate_variance
    # Each arm's parts are its means moved to the pooled covariate mean, which depends on both arms.
    # The gap between the arms' means is taken about the pivots, so a far-off covariate costs nothing.
    gap = np.subtract(control.pivot, treatment.pivot)
    gap += np.divide(control.s1, n_c) - np.divide(treatment.s1, n_t)
    pick, share = np.eye(p, k), n_t / (n_c + n_t)
    moved = theta @ gap
    parts_c, parts_t = pick @ m_c - share * moved, pick @ m_t + (1 - share) * moved
    if p == 2 and (parts_c[1] == 0 or parts_t[1] == 0):
        return replace(row, reason="zero_denominator")
    level_c, slope_c = _level(parts_c)
    level_t, slope_t = _level(parts_t)
    if not (abs(level_c) <= LARGEST and abs(level_t) <= LARGEST):
        return replace(row, reason="out_of_range")
    # Gradient of each level in the control means (first row) and in the treatment means (second).
    grad_c = np.array([slope_c @ (pick - share * theta), slope_c @ (share * theta)])
    grad_t = np.array([slope_t @ ((1 - share) * theta), slope_t @ (pick - (1 - share) * theta)])

    diff = level_t - level_c
    variance, df = _spread(grad_t - grad_c, covs, dfs)
    if not variance < inf:
        return replace(row, reason="out_of_range")
    row = _known(row, level_c, level_t)
    if variance <= 0:
        return replace(row, reason="zero_variance")
    se = np.sqrt(variance)
    interval = _interval(diff, se, df, alpha, alternative)
    row = replace(row, diff_se=float(se), diff_df=df, diff_interval=interval)

    # Without a lift the test falls back to the absolute difference.
    reason = "nonpositive_level" if level_c <= 0 or level_t <= 0 else None
    if reason is None:
        ratio = level_t / level_c
        variance, log_df = _spread(grad_t / level_t - grad_c / level_c, covs, dfs)
        reason = None if 0 < ratio < inf and 0 < variance < inf else "out_of_range"
    if reason:
        return replace(row, p_value=_p_value(diff / se, df, alternative), reason=reason)
    log, log_se = np.log(ratio), np.sqrt(variance)
    span = _interval(log, log_se, log_df, alpha, alternative)
    lift_interval = Interval(float(np.expm1(span.lower)), float(np.expm1(span.upper)), span.level)
    p_value = _p_value(log / log_se, log_df, alternative)
    return replace(row, lift=float(np.expm1(log)), lift_interval=lift_interval, p_value=p_value)
