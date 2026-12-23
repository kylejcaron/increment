"""Measure replication intervals on known, estimated and CUPED-adjusted sampling variances."""

from __future__ import annotations

import argparse
import io
import json
import platform
import subprocess
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal, NamedTuple

import numpy as np
import scipy
from numpy.random import PCG64, Generator, SeedSequence, default_rng
from numpy.typing import NDArray
from scipy.special import betaincinv, ndtr, ndtri, stdtrit
from scipy.stats import t as t_dist

from increment.estimation.diagnostics import COVARIATE_BALANCE_ALPHA
from increment.estimation.inference import LOG_DELTA_METHOD_MAX_SE
from increment.estimation.replication_prediction import _PREDICTION_CRITICAL, _lower_q_critical
from increment.synthesis import _QUALIFIED_INTERVALS

FloatArray = NDArray[np.float64]
Scale = Literal["difference", "log_ratio"]
# Synthesis names the log-ratio family's scale percent.
_SYNTHESIS_SCALES = {"log_ratio": "percent"}
Bounds = tuple[FloatArray, FloatArray]
K_GRID = (2, 3, 5, 10, 30)
TAU_GRID = (0.0, 0.25, 1.0, 3.0)
PATTERNS = (("balanced", 1.0), ("precise_4x", 0.25), ("noisy_4x", 4.0), ("precise_10x", 0.1))
FAMILIES = (
    ("known", 0),
    ("difference", 200),
    ("difference", 1000),
    ("log_ratio", 200),
    ("log_ratio", 1000),
)
PRIMARY_CHECKS = len(FAMILIES) * len(K_GRID) * len(PATTERNS) * (1 + 2 * len(TAU_GRID))
SEED = 2026111903
REPS = 20_000
BATCH = 64
PROTOCOL = Path(__file__).with_name("protocols") / "replication_synthesis.md"
_Z = -float(ndtri(0.025))


def _sampling_pair(
    c_mean: FloatArray,
    t_mean: FloatArray,
    c_var: FloatArray,
    t_var: FloatArray,
    *,
    scale: Scale,
) -> tuple[FloatArray, FloatArray]:
    if scale == "difference":
        return t_mean - c_mean, np.sqrt(c_var + t_var)
    with np.errstate(divide="ignore", invalid="ignore"):
        y = np.log(t_mean / c_mean)
        se = np.hypot(np.sqrt(c_var) / c_mean, np.sqrt(t_var) / t_mean)
    valid = (c_mean > 0) & (t_mean > 0) & (c_var > 0) & (t_var > 0) & (se < LOG_DELTA_METHOD_MAX_SE)
    return np.where(valid, y, np.nan), np.where(valid, se, np.nan)


def first_stage(
    control: FloatArray, treatment: FloatArray, *, scale: Scale
) -> tuple[FloatArray, FloatArray]:
    """Compute each raw study's native point and SE over the last axis."""
    return _sampling_pair(
        control.mean(axis=-1),
        treatment.mean(axis=-1),
        control.var(axis=-1, ddof=1) / control.shape[-1],
        treatment.var(axis=-1, ddof=1) / treatment.shape[-1],
        scale=scale,
    )


def _weighted(y: FloatArray, v: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    w = 1.0 / v
    total = w.sum(axis=1)
    center = (w * y).sum(axis=1) / total
    q = (w * (y - center[:, None]) ** 2).sum(axis=1)
    return center, total, q


def _q_crossing(y: FloatArray, v: FloatArray, threshold: float, q0: FloatArray) -> FloatArray:
    threshold *= 1 - 32 * np.finfo(float).eps
    low = np.zeros_like(q0)
    rss = ((y - y.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    high = np.where(q0 <= threshold, 0.0, np.nextafter(rss / threshold, np.inf))
    # Scoped to the preregistered calibration scales; the runtime scalar
    # solver uses the full binary64 domain and also checks representability.
    for _ in range(48):
        mid = (low + high) * 0.5
        _, _, q = _weighted(y, v + mid[:, None])
        above = q > threshold
        low = np.where(above, mid, low)
        high = np.where(above, high, mid)
    return high


def _bounds(center: FloatArray, width: FloatArray) -> Bounds:
    return center - width, center + width


def candidate_bounds(y: FloatArray, se: FloatArray) -> dict[str, Bounds]:
    """Evaluate the runtime interval equations on a block of calibration-scale observations."""
    k = y.shape[1]
    df = k - 1
    v = se * se
    center, total, q0 = _weighted(y, v)
    avg = y.mean(axis=1)
    variance_floor = v.sum(axis=1) / k**2
    empirical = y.std(axis=1, ddof=1) / np.sqrt(float(k))
    interval_scale = np.maximum(empirical, np.sqrt(variance_floor))
    u = _q_crossing(y, v, _lower_q_critical(df), q0)
    return {
        "common": _bounds(center, _Z / np.sqrt(total)),
        "exchangeable": _bounds(avg, -stdtrit(df, 0.025) * interval_scale),
        "prediction": _bounds(
            avg, _PREDICTION_CRITICAL * np.sqrt((1 + 1 / k) * u + variance_floor)
        ),
    }


def _comparators(y: FloatArray, se: FloatArray) -> dict[str, Bounds]:
    k = y.shape[1]
    v = se * se
    _, total, q0 = _weighted(y, v)
    w = 1 / v
    dl = np.maximum(0, (q0 - (k - 1)) / (total - (w * w).sum(axis=1) / total))
    center, weight, q = _weighted(y, v + dl[:, None])
    hk = np.sqrt(q / ((k - 1) * weight))
    return {
        "dl_hksj": _bounds(center, -stdtrit(k - 1, 0.025) * hk),
        "dl_t_prediction": _bounds(center, -stdtrit(k - 2, 0.025) * np.sqrt(dl + hk * hk)),
    }


def _lognormal_arms(
    rng: Generator,
    shape: tuple[int, int],
    n: int,
    cv: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    logvar = np.log1p(cv * cv)
    unit = rng.standard_normal((*shape, n))
    unit *= np.sqrt(logvar)[None, :, None]
    unit -= 0.5 * logvar[None, :, None]
    np.exp(unit, out=unit)
    arms = unit.mean(axis=-1)
    return arms, unit.var(axis=-1, ddof=1) / n


def _draw_native(
    rng: Generator,
    family: str,
    n: int,
    multiplier: FloatArray,
    size: int,
) -> tuple[FloatArray, FloatArray, float]:
    shape = (size, len(multiplier))
    if family == "known":
        se = np.broadcast_to(multiplier, shape)
        return rng.standard_normal(shape) * se, se, 1.0
    typical = float(np.sqrt(2.0 / n))
    if family == "difference":
        c_mean = 10 + rng.standard_normal(shape) * multiplier / np.sqrt(n)
        t_mean = 10 + rng.standard_normal(shape) * multiplier / np.sqrt(n)
        c_var = rng.chisquare(n - 1, shape) * multiplier**2 / (n * (n - 1))
        t_var = rng.chisquare(n - 1, shape) * multiplier**2 / (n * (n - 1))
        y, se = _sampling_pair(c_mean, t_mean, c_var, t_var, scale="difference")
        return y, se, typical
    c_mean, c_var = _lognormal_arms(rng, shape, n, 0.25 * multiplier)
    t_mean, t_var = _lognormal_arms(rng, shape, n, 0.25 * multiplier)
    # Arm rescaling multiplies both its mean and its mean SE, so theta enters
    # the raw log pair as an additive shift without changing either log SE.
    y, se = _sampling_pair(c_mean, t_mean, c_var, t_var, scale="log_ratio")
    return y, se, 0.25 * typical


class _Cell:
    def __init__(self, *, reps: int, k: int, tau: float) -> None:
        self.reps, self.k, self.tau = reps, k, tau
        self.counts: dict[str, int] = {}
        self.widths: dict[str, list[FloatArray]] = {}
        self.points: list[FloatArray] = []
        self.common_points: list[FloatArray] = []
        self.interval_scales: list[FloatArray] = []
        self.unavailable_studies = 0
        self.unexpected = 0

    def accumulate(self, y: FloatArray, se: FloatArray, latent: FloatArray) -> None:
        valid = (np.isfinite(y) & np.isfinite(se) & (se > 0)).all(axis=1)
        self.unavailable_studies += len(valid) - int(valid.sum())
        y, se, latent = y[valid], se[valid], latent[valid]
        bounds = candidate_bounds(y, se)
        self.points.append(y.mean(axis=1))
        v = se * se
        self.common_points.append(_weighted(y, v)[0])
        self.interval_scales.append(
            (bounds["exchangeable"][1] - bounds["exchangeable"][0])
            / (-2 * stdtrit(self.k - 1, 0.025))
        )
        if self.k >= 3:
            bounds.update(_comparators(y, se))
        for method, (lower, upper) in bounds.items():
            target = latent if method in {"prediction", "dl_t_prediction"} else 0.0
            finite = np.isfinite(lower) & np.isfinite(upper) & (upper >= lower)
            if method in {"common", "exchangeable", "prediction"}:
                self.unexpected += len(finite) - int(finite.sum())
            count = np.count_nonzero(finite & (lower <= target) & (target <= upper))
            self.counts[method] = self.counts.get(method, 0) + int(count)
            self.widths.setdefault(method, []).append((upper - lower)[finite])

    def report(self, *, stress: bool = False) -> dict[str, object]:
        methods = {}
        for name, portions in self.widths.items():
            widths = np.concatenate(portions)
            successes = self.counts[name]
            primary = not stress and (
                name in {"exchangeable", "prediction"} or (name == "common" and self.tau == 0)
            )
            lower = (
                None
                if not primary
                else (
                    float(betaincinv(successes, self.reps - successes + 1, 0.05 / PRIMARY_CHECKS))
                    if successes
                    else 0.0
                )
            )
            methods[name] = {
                "primary": primary,
                "covered": successes,
                "available": len(widths),
                "coverage": successes / self.reps,
                "conditional_coverage": successes / len(widths) if len(widths) else None,
                "coverage_lower": lower,
                "width_mean": float(widths.mean()) if len(widths) else None,
                "width_median": float(np.median(widths)) if len(widths) else None,
                "width_p95": float(np.quantile(widths, 0.95)) if len(widths) else None,
            }
        mean = np.concatenate(self.points)
        common = np.concatenate(self.common_points)
        scales = np.concatenate(self.interval_scales)
        return {
            "reps": self.reps,
            "k": self.k,
            "tau_ratio": self.tau,
            "mean_bias": float(mean.mean()) if len(mean) else None,
            "common_bias": float(common.mean()) if len(common) else None,
            "empirical_mean_sd": float(mean.std()) if len(mean) else None,
            "fitted_interval_scale": float(scales.mean()) if len(scales) else None,
            "first_stage_unavailable": self.unavailable_studies,
            "numeric_failures": self.unexpected,
            "intervals": methods,
        }


def _rows(reps: int) -> Iterator[dict[str, object]]:
    for f_index, (family, n) in enumerate(FAMILIES):
        for p_index, (pattern, factor) in enumerate(PATTERNS):
            rng = default_rng(np.random.SeedSequence([SEED, f_index, p_index]))
            multiplier = np.ones(max(K_GRID))
            multiplier[0] = factor
            cells = {(k, tau): _Cell(reps=reps, k=k, tau=tau) for k in K_GRID for tau in TAU_GRID}
            for start in range(0, reps, BATCH):
                size = min(BATCH, reps - start)
                base, se, typical = _draw_native(rng, family, n, multiplier, size)
                theta = rng.standard_normal(base.shape) * typical
                next_theta = rng.standard_normal(size) * typical
                for (k, tau), cell in cells.items():
                    cell.accumulate(base[:, :k] + tau * theta[:, :k], se[:, :k], tau * next_theta)
            for cell in cells.values():
                yield {"family": family, "n": n, "pattern": pattern, **cell.report()}


def _stress_input(
    rng: Generator,
    name: str,
    size: int,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    shape = (size, 10)
    n = 200
    baseline = 0.1 if name == "near_zero_log" else 10.0
    typical = float(np.sqrt(2.0 / n))
    if name == "near_zero_log":
        typical /= baseline
    theta = rng.standard_normal(shape) * typical
    future = rng.standard_normal(size) * typical
    if name == "skew_additive":
        c = rng.lognormal(0, 1.5, (*shape, n))
        t = rng.lognormal(0, 1.5, (*shape, n))
        sd = np.sqrt(np.expm1(2.25) * np.exp(2.25))
        y, se = first_stage(c / sd + 10, t / sd + 10 + theta[:, :, None], scale="difference")
    elif name == "near_zero_log":
        c = baseline + rng.standard_normal((*shape, n))
        t = baseline * np.exp(theta[:, :, None]) + rng.standard_normal((*shape, n))
        y, se = first_stage(c, t, scale="log_ratio")
    else:
        nc = 4 * n if name == "unequal_arms" else n
        if name == "nonnormal_effects":
            theta = rng.standard_t(3, size=shape) * typical / np.sqrt(3.0)
            future = rng.standard_t(3, size=size) * typical / np.sqrt(3.0)
        sd = np.exp(theta / (4 * typical)) if name == "effect_precision" else 1.0
        c = 10 + rng.standard_normal(shape) * sd / np.sqrt(nc)
        t = 10 + theta + rng.standard_normal(shape) * sd / np.sqrt(n)
        vc = rng.chisquare(nc - 1, shape) * sd**2 / (nc * (nc - 1))
        vt = rng.chisquare(n - 1, shape) * sd**2 / (n * (n - 1))
        y, se = _sampling_pair(c, t, vc, vt, scale="difference")
    return y, se, future


def _stress(reps: int) -> Iterator[dict[str, object]]:
    for index, name in enumerate(
        ("skew_additive", "unequal_arms", "effect_precision", "nonnormal_effects", "near_zero_log"),
        start=5,
    ):
        rng = default_rng(np.random.SeedSequence([SEED, index, 0]))
        cell = _Cell(reps=reps, k=10, tau=1)
        for start in range(0, reps, BATCH):
            cell.accumulate(*_stress_input(rng, name, min(BATCH, reps - start)))
        report = cell.report(stress=True)
        yield {"stress": name, **report}


_R_COMPARATORS = """
suppressPackageStartupMessages(library(metafor))
x <- as.matrix(read.csv(file('stdin'),header=FALSE))
for(i in seq_len(nrow(x))) {
  for(method in c('REML','PM')) {
    fit <- rma.uni(yi=x[i,1:3],vi=x[i,4:6]^2,method=method,test='adhoc')
    ci <- c(fit$ci.lb, fit$ci.ub)
    half <- qt(.975,1)*sqrt(fit$tau2+fit$se^2)
    cat(i,method,ci[1],ci[2],coef(fit)-half,coef(fit)+half,'\\n',sep=',')
  }
}
"""


def _r_comparison() -> dict[str, object]:
    rng = default_rng(np.random.SeedSequence([SEED, 0, 3]))
    multiplier = np.ones(max(K_GRID))
    multiplier[0] = 0.1
    base, se, typical = _draw_native(rng, "known", 0, multiplier, BATCH)
    y = base + rng.standard_normal(base.shape) * typical
    future = rng.standard_normal(BATCH) * typical
    raw = io.StringIO()
    np.savetxt(raw, np.column_stack((y[:, :3], se[:, :3])), delimiter=",")
    proc = subprocess.run(
        ["Rscript", "--vanilla", "-e", _R_COMPARATORS],
        check=True,
        input=raw.getvalue(),
        text=True,
        capture_output=True,
    )
    outcomes: dict[str, list[tuple[bool, bool, float]]] = {"REML": [], "PM": []}
    for row in proc.stdout.splitlines():
        index, method, lo, hi, lpred, upred, _ = row.split(",")
        l, u, lp, up = map(float, (lo, hi, lpred, upred))
        j = int(index) - 1
        outcomes[method].append((l <= 0 <= u, bool(lp <= future[j] <= up), up - lp))
    return {
        name: {
            "reps": len(arr),
            "mean_covered": sum(row[0] for row in arr),
            "prediction_covered": sum(row[1] for row in arr),
            "prediction_width_median": float(np.median([row[2] for row in arr])),
        }
        for name, arr in outcomes.items()
    }


def _pm_counterexample(reps: int) -> dict[str, float | int]:
    rng = default_rng(np.random.SeedSequence([SEED, 10, 0]))
    se = np.broadcast_to(np.asarray([0.1, 1.0, 1.0]), (reps, 3))
    y = rng.standard_normal(se.shape) * np.sqrt(1 + se * se)
    v = se * se
    _, _, q0 = _weighted(y, v)
    pm = _q_crossing(y, v, 2, q0)
    center, weight, q = _weighted(y, v + pm[:, None])
    low, high = _bounds(center, -stdtrit(2, 0.025) * np.sqrt(np.maximum(1, q / 2) / weight))
    equal_lo, equal_hi = candidate_bounds(y, se)["exchangeable"]
    return {
        "reps": reps,
        "pm_mkh_coverage": float(np.mean((low <= 0) & (0 <= high))),
        "equal_weight_coverage": float(np.mean((equal_lo <= 0) & (0 <= equal_hi))),
    }


# Sets containing CUPED-adjusted estimates, frozen in protocols/replication_synthesis_adjusted.md.
ADJUSTED_SEED = 2026120201
ADJUSTED_REPS = 50_000
ADJUSTED_FAMILIES = (
    ("difference", 200),
    ("difference", 1000),
    ("log_ratio", 200),
    ("log_ratio", 1000),
)
# (control, treatment) covariate-outcome correlations; unequal pairs give arm-specific slopes.
CORRELATIONS = ((0.0, 0.0), (0.5, 0.5), (0.5, 0.25), (0.9, 0.9), (0.9, 0.45))
FILL_SHARE = 0.3
FILLS = ("refuse", "zero", "impute")
# (K, number of unadjusted studies in the last slots).
COMPOSITIONS = tuple((k, m) for k in K_GRID for m in sorted({0, 1, k // 2}))
ADJUSTED_CHECKS = (
    len(ADJUSTED_FAMILIES)
    * len(CORRELATIONS)
    * len(PATTERNS)
    * len(FILLS)
    * len(COMPOSITIONS)
    * (1 + 2 * len(TAU_GRID))
)
ADJUSTED_PROTOCOL = PROTOCOL.with_name("replication_synthesis_adjusted.md")
STRESS_PANELS = (
    "unequal_allocation",
    "skew_additive",
    "effect_correlation",
    "rho_09_k30",
    "near_zero_log",
    "fill_08_zero",
    "fill_08_impute",
)
_STUDIES = max(K_GRID)
_COMPONENTS = ("common", "exchangeable", "prediction")
IntArray = NDArray[np.int64]
Effect = Literal["shift", "scale", "near_zero"]
# Subgroup order on the leading axis of a stacked draw.
_CONTROL_OBSERVED, _CONTROL_FILLED, _TREAT_OBSERVED, _TREAT_FILLED = range(4)
_TREATED = np.array([0.0, 0.0, 1.0, 1.0])[:, None, None]


class ArmMoments(NamedTuple):
    """Per-arm unit counts, means and centered scatter sums of a covariate X and outcome Y."""

    n: FloatArray
    x_bar: FloatArray
    y_bar: FloatArray
    s_xx: FloatArray
    s_xy: FloatArray
    s_yy: FloatArray


def _pool(a: ArmMoments, b: ArmMoments) -> ArmMoments:
    """Moments of two disjoint subgroups together; an empty subgroup contributes nothing."""
    n = a.n + b.n
    share = np.divide(b.n, n, out=np.zeros_like(n), where=n > 0)
    dx, dy = b.x_bar - a.x_bar, b.y_bar - a.y_bar
    between = a.n * share
    return ArmMoments(
        n,
        a.x_bar + share * dx,
        a.y_bar + share * dy,
        a.s_xx + b.s_xx + between * dx * dx,
        a.s_xy + b.s_xy + between * dx * dy,
        a.s_yy + b.s_yy + between * dy * dy,
    )


def fill_covariate(observed: ArmMoments, filled: ArmMoments, value: FloatArray) -> ArmMoments:
    """Combine an observed subgroup with one whose covariate is replaced by *value*.

    The filled subgroup keeps its Y statistics; its X mean is *value* and its X scatter
    and cross scatter are 0. Production fills 0 under ``missing="zero"`` and the pooled
    observed X mean of both arms under ``missing="impute"``.
    """
    zero = np.zeros_like(filled.s_xx)
    return _pool(observed, filled._replace(x_bar=zero + value, s_xx=zero, s_xy=zero))


def _residual_var(arm: ArmMoments, slope: FloatArray) -> FloatArray:
    """ddof=1 variance of ``Y - slope * X``, rounding deficits clamped to zero."""
    quadratic = arm.s_yy - 2 * slope * arm.s_xy + slope * slope * arm.s_xx
    return np.maximum(quadratic / (arm.n - 1), 0.0)


def cuped_first_stage(
    control: ArmMoments, treat: ArmMoments, *, scale: Scale
) -> tuple[FloatArray, FloatArray]:
    """Production scalar CUPED point and SE for each pair of arms.

    theta is the inverse-n weighted within-arm moment ratio and each adjusted mean is
    ``y_bar - theta * (x_bar - x_pooled)``. The difference SE sums each arm's
    ``Var(Y - theta * X) / n``. The log ratio linearises both arms through the shared
    pooled anchor, so each arm's variance is taken at its own contrast slope.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        covariance = np.zeros_like(control.n)
        weight = np.zeros_like(control.n)
        for arm in (control, treat):
            var_x = arm.s_xx / (arm.n - 1)
            # A constant covariate within an arm identifies nothing about theta.
            covariance += np.where(var_x > 0, arm.s_xy / (arm.n - 1) / arm.n, 0.0)
            weight += np.where(var_x > 0, var_x / arm.n, 0.0)
        theta = np.where(weight > 0, covariance / weight, np.nan)
        total = control.n + treat.n
        anchor = control.x_bar + treat.n / total * (treat.x_bar - control.x_bar)
        mu_c = control.y_bar - theta * (control.x_bar - anchor)
        mu_t = treat.y_bar - theta * (treat.x_bar - anchor)
        if scale == "difference":
            y = mu_t - mu_c
            se = np.sqrt(
                _residual_var(control, theta) / control.n + _residual_var(treat, theta) / treat.n
            )
            valid = np.isfinite(y) & (se > 0)
        else:
            j_t, j_c = 1 / mu_t, -1 / mu_c
            k = j_t * (control.n / total) - j_c * (treat.n / total)
            se_t = np.sqrt(_residual_var(treat, theta * k / j_t) / treat.n) / mu_t
            se_c = np.sqrt(_residual_var(control, -theta * k / j_c) / control.n) / mu_c
            y = np.log(mu_t / mu_c)
            se = np.hypot(se_t, se_c)
            valid = (mu_c > 0) & (mu_t > 0) & (se > 0) & (se < LOG_DELTA_METHOD_MAX_SE)
    return np.where(valid, y, np.nan), np.where(valid, se, np.nan)


def covariate_balance_p(control: ArmMoments, treat: ArmMoments) -> FloatArray:
    """Two-sided Welch p-value of the arm covariate means, as ``covariate_balance``.

    NaN where production reports no balance: fewer than 2 units in an arm or a zero SE.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        se_t = np.sqrt(treat.s_xx / (treat.n - 1) / treat.n)
        se_c = np.sqrt(control.s_xx / (control.n - 1) / control.n)
        se = np.hypot(se_t, se_c)
        statistic = (treat.x_bar - control.x_bar) / se
        a, b = (se_t / se) ** 2, (se_c / se) ** 2
        top = np.maximum(a, b)
        a, b = a / top, b / top
        dof = (a + b) ** 2 / (a * a / (treat.n - 1) + b * b / (control.n - 1))
        p_value = 2.0 * t_dist.sf(np.abs(statistic), dof)
    available = (np.minimum(control.n, treat.n) >= 2) & (se > 0)
    return np.where(available, p_value, np.nan)


def imbalance_flags(
    control: ArmMoments, treat: ArmMoments, *, alpha: float = COVARIATE_BALANCE_ALPHA
) -> NDArray[np.bool_]:
    """Whether production's covariate imbalance advisory fires for each pair of arms."""
    return covariate_balance_p(control, treat) < alpha


@dataclass(frozen=True)
class _Law:
    scale: Scale
    total: int
    p_control: float
    # Binomial realized arm sizes; otherwise each arm has exactly its planned share.
    random_arms: bool
    share: float
    effect: Effect
    typical: float
    # Maps the multiplier and copula Normals to (X, Y, centre); None draws Gaussian
    # sufficient statistics instead of units.
    units: (
        Callable[[FloatArray, FloatArray, FloatArray], tuple[FloatArray, FloatArray, float]] | None
    )


def _arm_sizes(rng: Generator, law: _Law, size: int, studies: int) -> IntArray:
    """Subgroup sizes, stacked in subgroup order: arm sizes first, then ``m_a``."""
    if law.random_arms:
        n_control = rng.binomial(law.total, law.p_control, (size, studies))
    else:
        n_control = np.full((size, studies), round(law.total * law.p_control))
    n_treat = law.total - n_control
    m_control = rng.binomial(n_control, law.share)
    m_treat = rng.binomial(n_treat, law.share)
    return np.stack((n_control - m_control, m_control, n_treat - m_treat, m_treat))


def _gaussian_pieces(rng: Generator, sizes: IntArray) -> tuple[FloatArray, ...]:
    """Standardized subgroup means and Bartlett factors of the Wishart scatter."""
    means = rng.standard_normal((2, *sizes.shape))
    off = rng.standard_normal(sizes.shape)
    df = np.maximum(sizes - 1, 0)
    first = 2 * rng.standard_gamma(df / 2)
    second = 2 * rng.standard_gamma(np.maximum(df - 1, 0) / 2)
    # Subgroups of size 0 or 1 contribute no scatter.
    return means, np.where(sizes >= 2, off, 0.0), first, second


def _gaussian_moments(
    sizes: IntArray, pieces: tuple[FloatArray, ...], rho: FloatArray, sd: FloatArray
) -> ArmMoments:
    """Exact Normal means and Wishart scatter of SD-*sd*, correlation-*rho* (X, Y) at mean 10."""
    means, off, first, second = pieces
    root = np.sqrt(1 - rho * rho)
    n = sizes.astype(float)
    spread = sd / np.sqrt(np.maximum(n, 1))
    occupied = n > 0
    cross = np.sqrt(first) * off
    square = off * off + second
    var = sd * sd
    return ArmMoments(
        n,
        np.where(occupied, 10 + spread * means[0], 0.0),
        np.where(occupied, 10 + spread * (rho * means[0] + root * means[1]), 0.0),
        var * first,
        var * (rho * first + root * cross),
        var * (rho * rho * first + 2 * rho * root * cross + root * root * square),
    )


def _unit_moments(
    rng: Generator, sizes: IntArray, rho: FloatArray, law: _Law, sd: FloatArray
) -> ArmMoments:
    """Subgroup moments of per-unit copula draws.

    Units run control (its first ``m_a`` filled), then treatment (likewise).
    """
    assert law.units is not None
    n_control = sizes[_CONTROL_OBSERVED] + sizes[_CONTROL_FILLED]
    normals = rng.standard_normal((*n_control.shape, law.total, 2))
    treated = np.arange(law.total) >= n_control[..., None]
    corr = np.where(treated, rho[_TREAT_OBSERVED][..., None], rho[_CONTROL_OBSERVED][..., None])
    zx = normals[..., 0]
    zy = corr * zx + np.sqrt(1 - corr * corr) * normals[..., 1]
    x, y, centre = law.units(sd[:, None], zx, zy)
    u, v = x - centre, y - centre
    stats = np.stack((u, v, u * u, u * v, v * v), axis=-1)
    np.cumsum(stats, axis=-2, out=stats)
    ends = np.stack(
        (
            sizes[_CONTROL_FILLED],
            n_control,
            n_control + sizes[_TREAT_FILLED],
            np.full_like(n_control, law.total),
        ),
        axis=-1,
    )
    prefix = np.take_along_axis(stats, np.maximum(ends - 1, 0)[..., None], axis=-2)
    prefix[ends == 0] = 0.0
    segments = np.diff(prefix, axis=-2, prepend=0.0)
    sums = np.moveaxis(segments[..., [1, 0, 3, 2], :], -2, 0)
    n = sizes.astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_u = np.where(n > 0, sums[..., 0] / n, 0.0)
        mean_v = np.where(n > 0, sums[..., 1] / n, 0.0)
    scatter = n >= 2
    return ArmMoments(
        n,
        centre + mean_u,
        centre + mean_v,
        np.where(scatter, np.maximum(sums[..., 2] - sums[..., 0] * mean_u, 0.0), 0.0),
        np.where(scatter, sums[..., 3] - sums[..., 0] * mean_v, 0.0),
        np.where(scatter, np.maximum(sums[..., 4] - sums[..., 1] * mean_v, 0.0), 0.0),
    )


def _lognormal_units(
    sd: FloatArray, zx: FloatArray, zy: FloatArray
) -> tuple[FloatArray, FloatArray, float]:
    log_sd = np.sqrt(np.log1p((0.25 * sd) ** 2))
    shift = np.log(10.0) - 0.5 * log_sd * log_sd
    return np.exp(log_sd * zx + shift), np.exp(log_sd * zy + shift), 10.0


_SKEW_SD = float(np.sqrt(np.expm1(2.25) * np.exp(2.25)))


def _skewed_units(
    sd: FloatArray, zx: FloatArray, zy: FloatArray
) -> tuple[FloatArray, FloatArray, float]:
    """v1's variance-one lognormal of log SD 1.5 plus 10, scaled to SD *sd*."""
    return (
        sd * np.exp(1.5 * zx) / _SKEW_SD + 10,
        sd * np.exp(1.5 * zy) / _SKEW_SD + 10,
        float(np.exp(1.125)) / _SKEW_SD + 10,
    )


def _near_zero_units(
    sd: FloatArray, zx: FloatArray, zy: FloatArray
) -> tuple[FloatArray, FloatArray, float]:
    return 0.1 + sd * zx, 0.1 + sd * zy, 0.1


def _rho(rho_c: float | FloatArray, rho_t: float | FloatArray) -> FloatArray:
    """Correlations stacked in subgroup order, broadcastable to ``(4, size, studies)``."""
    c, t = np.asarray(rho_c, dtype=float), np.asarray(rho_t, dtype=float)
    stacked = np.stack(np.broadcast_arrays(c, c, t, t))
    return stacked.reshape(4, *(stacked.shape[1:] or (1, 1)))


def _draw(rng: Generator, law: _Law, size: int, sd: FloatArray, rho: FloatArray) -> ArmMoments:
    """Draw one block of studies' subgroup moments: arm sizes, ``m_a``, unit values."""
    sizes = _arm_sizes(rng, law, size, len(sd))
    if law.units is None:
        return _gaussian_moments(sizes, _gaussian_pieces(rng, sizes), rho, sd)
    return _unit_moments(rng, sizes, rho, law, sd)


def _with_effect(groups: ArmMoments, theta: FloatArray, effect: Effect) -> ArmMoments:
    """Move each treatment subgroup's outcome by the latent effect *theta*."""
    if effect == "shift":
        return groups._replace(y_bar=groups.y_bar + _TREATED * theta)
    if effect == "near_zero":
        return groups._replace(y_bar=groups.y_bar + _TREATED * 0.1 * np.expm1(theta))
    factor = np.where(_TREATED > 0, np.exp(theta), 1.0)
    return groups._replace(
        y_bar=groups.y_bar * factor, s_xy=groups.s_xy * factor, s_yy=groups.s_yy * factor * factor
    )


def _arms(groups: ArmMoments, fill: str) -> tuple[ArmMoments, ArmMoments]:
    """Control and treatment moments under a fill setting."""
    part = [ArmMoments(*(field[index] for field in groups)) for index in range(4)]
    observed_c, filled_c, observed_t, filled_t = part
    if fill == "refuse":
        return _pool(observed_c, filled_c), _pool(observed_t, filled_t)
    if fill == "zero":
        value = np.zeros_like(observed_c.n)
    else:
        value = _pool(observed_c, observed_t).x_bar
    return fill_covariate(observed_c, filled_c, value), fill_covariate(observed_t, filled_t, value)


def _unadjusted(
    control: ArmMoments, treat: ArmMoments, scale: Scale
) -> tuple[FloatArray, FloatArray]:
    return _sampling_pair(
        control.y_bar,
        treat.y_bar,
        control.s_yy / (control.n - 1) / control.n,
        treat.s_yy / (treat.n - 1) / treat.n,
        scale=scale,
    )


def _lower_bound(successes: int, trials: int, tail: float) -> float | None:
    if not trials:
        return None
    return float(betaincinv(successes, trials - successes + 1, tail)) if successes else 0.0


def _width_summary(widths: NDArray[np.float32]) -> dict[str, float | int | None]:
    finite = widths[np.isfinite(widths)].astype(float)
    return {
        "available": len(finite),
        "width_mean": float(finite.mean()) if len(finite) else None,
        "width_median": float(np.median(finite)) if len(finite) else None,
        "width_p95": float(np.quantile(finite, 0.95)) if len(finite) else None,
    }


class _Tally:
    """Coverage of several cells sharing K, evaluated together one replicate block per cell.

    Conditional counts keep replicates in which no CUPED study's imbalance test flags;
    unavailable or nonfinite intervals count as failures.
    """

    def __init__(self, *, reps: int, k: int, cells: int) -> None:
        self.reps, self.k, self.done = reps, k, 0
        self.retained = np.zeros(cells, np.int64)
        self.unavailable = np.zeros(cells, np.int64)
        self.numeric = np.zeros(cells, np.int64)
        # Count, mean and centered square sum of the per-replicate mean of the K estimates.
        self.points = np.zeros((3, cells))
        self.common_sum = np.zeros(cells)
        self.scale_sum = np.zeros(cells)
        self.scale_count = np.zeros(cells, np.int64)
        self.covered = {name: np.zeros(cells, np.int64) for name in _COMPONENTS}
        self.covered_all = {name: np.zeros(cells, np.int64) for name in _COMPONENTS}
        self.widths = {name: np.full((cells, reps), np.nan, np.float32) for name in _COMPONENTS}

    def add(
        self, y: FloatArray, se: FloatArray, flagged: NDArray[np.bool_], target: FloatArray
    ) -> None:
        """Accumulate ``(cells, size, k)`` estimates, ``(cells, size)`` flags and targets."""
        size = y.shape[1]
        valid = (np.isfinite(y) & np.isfinite(se) & (se > 0)).all(axis=-1)
        kept = ~flagged
        self.retained += kept.sum(axis=1)
        self.unavailable += (~valid).sum(axis=1)
        self._merge_points(y.mean(axis=-1), valid)
        common = np.full(valid.shape, np.nan)
        common[valid] = _weighted(y[valid], se[valid] ** 2)[0]
        self.common_sum += np.where(valid, common, 0.0).sum(axis=1)
        bounds = candidate_bounds(y[valid], se[valid])
        for name in _COMPONENTS:
            lower = np.full(valid.shape, np.nan)
            upper = np.full(valid.shape, np.nan)
            lower[valid], upper[valid] = bounds[name]
            finite = np.isfinite(lower) & np.isfinite(upper) & (upper >= lower)
            self.numeric += (valid & ~finite).sum(axis=1)
            aim = target if name == "prediction" else 0.0
            hit = finite & (lower <= aim) & (aim <= upper)
            self.covered[name] += (hit & kept).sum(axis=1)
            self.covered_all[name] += hit.sum(axis=1)
            if name == "exchangeable":
                scale = (upper - lower) / (-2 * stdtrit(self.k - 1, 0.025))
                self.scale_sum += np.where(finite, scale, 0.0).sum(axis=1)
                self.scale_count += finite.sum(axis=1)
            self.widths[name][:, self.done : self.done + size] = np.where(
                finite & kept, upper - lower, np.nan
            )
        self.done += size

    def _merge_points(self, points: FloatArray, valid: NDArray[np.bool_]) -> None:
        """Merge one block's valid ``(cells, size)`` points into the running moments."""
        count, mean, square = self.points
        batch = valid.sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            batch_mean = np.where(valid, points, 0.0).sum(axis=1) / batch
            batch_square = np.where(valid, (points - batch_mean[:, None]) ** 2, 0.0).sum(axis=1)
        total = count + batch
        share = np.divide(batch, total, out=np.zeros_like(total), where=total > 0)
        delta = np.where(batch > 0, batch_mean - mean, 0.0)
        self.points = np.stack(
            (total, mean + share * delta, square + batch_square + count * share * delta * delta)
        )

    def report(self, cell: int, *, tau: float, tail: float | None) -> dict[str, object]:
        retained = int(self.retained[cell])
        intervals = {}
        for name in _COMPONENTS:
            primary = tail is not None and (name != "common" or tau == 0)
            covered = int(self.covered[name][cell])
            intervals[name] = {
                "primary": primary,
                "covered": covered,
                "conditional_coverage": covered / retained if retained else None,
                "coverage_lower": (
                    _lower_bound(covered, retained, tail) if primary and tail else None
                ),
                "unconditional_covered": int(self.covered_all[name][cell]),
                "unconditional_coverage": int(self.covered_all[name][cell]) / self.reps,
                **_width_summary(self.widths[name][cell]),
            }
        count, mean, square = self.points[:, cell]
        scales = int(self.scale_count[cell])
        return {
            "reps": self.reps,
            "k": self.k,
            "tau_ratio": tau,
            "retained": retained,
            "flag_rate": 1 - retained / self.reps,
            "mean_bias": float(mean) if count else None,
            "common_bias": float(self.common_sum[cell] / count) if count else None,
            "empirical_mean_sd": float(np.sqrt(square / count)) if count else None,
            "fitted_interval_scale": float(self.scale_sum[cell] / scales) if scales else None,
            "first_stage_unavailable": int(self.unavailable[cell]),
            "numeric_failures": int(self.numeric[cell]),
            "intervals": intervals,
        }


def _batches(reps: int) -> list[int]:
    return [min(BATCH, reps - start) for start in range(0, reps, BATCH)]


def _stream(entropy: list[int], batches: int) -> list[Generator]:
    return [Generator(PCG64(child)) for child in SeedSequence(entropy).spawn(batches)]


def _family_law(scale: Scale, n: int) -> _Law:
    # Production withholds every interval when an observed arm has fewer than 200 units,
    # so the n = 200 families keep exactly n per arm; larger families draw realized arms.
    random_arms = n > 200
    if scale == "difference":
        typical = float(np.sqrt(2 / n))
        return _Law(scale, 2 * n, 0.5, random_arms, FILL_SHARE, "shift", typical, None)
    typical = 0.25 * float(np.sqrt(2 / n))
    return _Law(scale, 2 * n, 0.5, random_arms, FILL_SHARE, "scale", typical, _lognormal_units)


class _FirstStageSpread:
    """Average reported SE against the empirical SD of CUPED points, and realized correlations."""

    def __init__(self) -> None:
        self.sums = {fill: np.zeros(4) for fill in FILLS}
        self.correlation = np.zeros(3)

    def add(self, fill: str, y: FloatArray, se: FloatArray) -> None:
        valid = np.isfinite(y) & np.isfinite(se)
        self.sums[fill] += (valid.sum(), se[valid].sum(), y[valid].sum(), (y[valid] ** 2).sum())

    def add_correlation(self, control: ArmMoments, treat: ArmMoments) -> None:
        def corr(arm: ArmMoments) -> FloatArray:
            return arm.s_xy / np.sqrt(arm.s_xx * arm.s_yy)

        self.correlation += (control.n.size, corr(control).sum(), corr(treat).sum())

    def report(self, fill: str) -> dict[str, float | None]:
        count, se, total, square = self.sums[fill]
        variance = (square - total * total / count) / (count - 1) if count > 1 else 0.0
        studies = self.correlation[0]
        return {
            "se_to_sd": float(se / count / np.sqrt(variance)) if variance > 0 else None,
            "realized_correlation_control": float(self.correlation[1] / studies),
            "realized_correlation_treatment": float(self.correlation[2] / studies),
        }


def _adjusted_family(
    f_index: int, r_index: int, reps: int
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Primary cells and first-stage summaries of one family and correlation-slope setting."""
    scale, n = ADJUSTED_FAMILIES[f_index]
    rho_c, rho_t = CORRELATIONS[r_index]
    law = _family_law(scale, n)
    rho = _rho(rho_c, rho_t)
    batches = _batches(reps)
    shared_streams = _stream([ADJUSTED_SEED, f_index, r_index, 0], len(batches))
    first_streams = [
        _stream([ADJUSTED_SEED, f_index, r_index, 1, p], len(batches)) for p in range(len(PATTERNS))
    ]
    layout = {
        k: [
            (p, fill, m, tau)
            for p in range(len(PATTERNS))
            for fill in FILLS
            for kk, m in COMPOSITIONS
            if kk == k
            for tau in TAU_GRID
        ]
        for k in K_GRID
    }
    tallies = {k: _Tally(reps=reps, k=k, cells=len(cells)) for k, cells in layout.items()}
    spread = _FirstStageSpread()
    for b, size in enumerate(batches):
        shared_rng = shared_streams[b]
        shared = _draw(shared_rng, law, size, np.ones(_STUDIES - 1), rho)
        latent = shared_rng.standard_normal((size, _STUDIES + 1))
        estimates: dict[tuple[int, str, float], tuple[Bounds, Bounds]] = {}
        flags: dict[tuple[int, str], NDArray[np.bool_]] = {}
        for p, (_, factor) in enumerate(PATTERNS):
            first = _draw(first_streams[p][b], law, size, np.array([factor]), rho)
            groups = ArmMoments(
                *(np.concatenate(pair, axis=-1) for pair in zip(first, shared, strict=True))
            )
            for fill in FILLS:
                flags[p, fill] = imbalance_flags(*_arms(groups, fill))
            if p == 0:
                spread.add_correlation(
                    *(ArmMoments(*(f[:, 1:] for f in arm)) for arm in _arms(groups, "refuse"))
                )
            for tau in TAU_GRID:
                moved = _with_effect(groups, tau * law.typical * latent[:, :_STUDIES], law.effect)
                unadjusted = _unadjusted(*_arms(moved, "refuse"), scale)
                for fill in FILLS:
                    adjusted = cuped_first_stage(*_arms(moved, fill), scale=scale)
                    estimates[p, fill, tau] = adjusted, unadjusted
                    if p == 0 and tau == 0:
                        spread.add(fill, adjusted[0][:, 1:], adjusted[1][:, 1:])
        for k, cells in layout.items():
            ys, ses, flagged, targets = [], [], [], []
            for p, fill, m, tau in cells:
                (cy, cse), (uy, use) = estimates[p, fill, tau]
                cut = k - m
                ys.append(np.concatenate((cy[:, :cut], uy[:, cut:k]), axis=1))
                ses.append(np.concatenate((cse[:, :cut], use[:, cut:k]), axis=1))
                flagged.append(flags[p, fill][:, :cut].any(axis=1))
                targets.append(tau * law.typical * latent[:, _STUDIES])
            tallies[k].add(np.stack(ys), np.stack(ses), np.stack(flagged), np.stack(targets))
    setting = {"family": scale, "n": n, "rho_control": rho_c, "rho_treatment": rho_t}
    rows = [
        {
            **setting,
            "pattern": PATTERNS[p][0],
            "fill": fill,
            "unadjusted": m,
            **tallies[k].report(index, tau=tau, tail=0.05 / ADJUSTED_CHECKS),
        }
        for k, cells in layout.items()
        for index, (p, fill, m, tau) in enumerate(cells)
    ]
    return rows, [{**setting, "fill": fill, **spread.report(fill)} for fill in FILLS]


def _stress_law(name: str) -> tuple[_Law, FloatArray, str]:
    # n = 200 per planned arm, so arm sizes are fixed as in the n = 200 families.
    n = 200
    typical = float(np.sqrt(2 / n))
    gaussian = _Law("difference", 2 * n, 0.5, False, 0.0, "shift", typical, None)
    if name == "unequal_allocation":
        return replace(gaussian, total=5 * n, p_control=0.8), _rho(0.9, 0.45), "refuse"
    if name == "skew_additive":
        return replace(gaussian, units=_skewed_units), _rho(0.5, 0.5), "refuse"
    if name == "near_zero_log":
        law = replace(
            gaussian,
            scale="log_ratio",
            effect="near_zero",
            typical=typical / 0.1,
            units=_near_zero_units,
        )
        return law, _rho(0.5, 0.5), "refuse"
    if name.startswith("fill_08_"):
        return replace(gaussian, share=0.8), _rho(0.5, 0.5), name.removeprefix("fill_08_")
    return gaussian, _rho(0.9, 0.9), "refuse"


def _adjusted_stress(reps: int) -> Iterator[dict[str, object]]:
    batches = _batches(reps)
    for index, name in enumerate(STRESS_PANELS):
        k = 30 if name == "rho_09_k30" else 10
        law, rho, fill = _stress_law(name)
        tally = _Tally(reps=reps, k=k, cells=1)
        for rng, size in zip(
            _stream([ADJUSTED_SEED, 100 + index], len(batches)), batches, strict=True
        ):
            if name == "effect_correlation":
                sizes = _arm_sizes(rng, law, size, k)
                pieces = _gaussian_pieces(rng, sizes)
                latent = rng.standard_normal((size, k + 1))
                rho = _rho(*(2 * [0.9 * ndtr(latent[:, :k])]))
                groups = _gaussian_moments(sizes, pieces, rho, np.ones(k))
            else:
                groups = _draw(rng, law, size, np.ones(k), rho)
                latent = rng.standard_normal((size, k + 1))
            theta = law.typical * latent
            control, treat = _arms(_with_effect(groups, theta[:, :k], law.effect), fill)
            y, se = cuped_first_stage(control, treat, scale=law.scale)
            flagged = imbalance_flags(control, treat).any(axis=1)
            tally.add(y[None], se[None], flagged[None], theta[None, :, k])
        yield {"stress": name, "fill": fill, **tally.report(0, tau=1.0, tail=None)}


# A compact report stores cells as columns: identifying keys, integer counts, and
# diagnostics to six significant digits. Coverages, flag rates and lower bounds are
# exact functions of the counts, ``reps`` and ``primary_checks``, so they are not stored.
_CELL_KEYS = ("family", "n", "rho_control", "rho_treatment", "pattern", "fill", "unadjusted", "k")
_CELL_COUNTS = ("retained", "first_stage_unavailable", "numeric_failures")
_CELL_DIAGNOSTICS = ("mean_bias", "common_bias", "empirical_mean_sd", "fitted_interval_scale")
_INTERVAL_COUNTS = ("available", "covered", "unconditional_covered")
_INTERVAL_DIAGNOSTICS = ("width_mean", "width_median", "width_p95")
_GATE = 0.94


def _significant(value: object) -> float | None:
    return None if value is None else float(f"{value:.5e}")


def compact_cells(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Columns of the cells' keys, counts and six-significant-digit diagnostics."""
    columns: dict[str, Any] = {
        name: [row[name] for row in rows] for name in (*_CELL_KEYS, "tau_ratio", *_CELL_COUNTS)
    }
    columns |= {name: [_significant(row[name]) for row in rows] for name in _CELL_DIAGNOSTICS}
    columns["intervals"] = {
        component: {
            **{
                name: [row["intervals"][component][name] for row in rows]
                for name in _INTERVAL_COUNTS
            },
            **{
                name: [_significant(row["intervals"][component][name]) for row in rows]
                for name in _INTERVAL_DIAGNOSTICS
            },
        }
        for component in _COMPONENTS
    }
    return columns


class PrimaryCheck(NamedTuple):
    """One adjusted primary check: a cell's identity and the interval component."""

    family: str
    n: int
    rho_control: float
    rho_treatment: float
    pattern: str
    fill: str
    unadjusted: int
    k: int
    tau_ratio: float
    component: str


def primary_lower_bounds(cells: Mapping[str, Any]) -> dict[PrimaryCheck, float | None]:
    """Exact one-sided lower bound of each primary check from compact cells' counts.

    The bound is on conditional coverage, covered over retained replicates; a cell with
    no retained replicate has none.
    """
    tail = 0.05 / ADJUSTED_CHECKS
    keys = list(zip(*(cells[name] for name in (*_CELL_KEYS, "tau_ratio")), strict=True))
    return {
        PrimaryCheck._make((*key, component)): _lower_bound(covered, retained, tail)
        for component in _COMPONENTS
        for key, covered, retained in zip(
            keys, cells["intervals"][component]["covered"], cells["retained"], strict=True
        )
        if component != "common" or key[-1] == 0
    }


def qualified(
    bounds: Mapping[PrimaryCheck, float | None],
) -> tuple[frozenset[tuple[str, str]], frozenset[str]]:
    """Interval classes and missing policies that pass the adjusted protocol's criteria.

    A class needs v1's qualification and every fully observed check at or above the
    gate; a fill policy needs every qualified class to pass all of its checks.
    """
    passed: dict[tuple[str, str, str], bool] = {}
    for check, bound in bounds.items():
        group = (check.family, check.component, check.fill)
        passed[group] = passed.get(group, True) and bound is not None and bound >= _GATE
    classes = frozenset(
        (family, component)
        for (family, component, fill), ok in passed.items()
        if ok
        and fill == "refuse"
        and (_SYNTHESIS_SCALES.get(family, family), component) in _QUALIFIED_INTERVALS
    )
    policies = {"refuse"}
    if classes:
        policies |= {fill for fill in FILLS[1:] if all(passed[(*cls, fill)] for cls in classes)}
    return classes, frozenset(policies)


def _versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }


def _adjusted_report(profile: str, reps: int) -> dict[str, Any]:
    started = time.perf_counter()
    cells: list[dict[str, object]] = []
    first_stage: list[dict[str, object]] = []
    for f_index in range(len(ADJUSTED_FAMILIES)):
        for r_index in range(len(CORRELATIONS)):
            rows, spread = _adjusted_family(f_index, r_index, reps)
            cells += rows
            first_stage += spread
    stress = list(_adjusted_stress(reps))
    return {
        "campaign": "adjusted",
        "profile": profile,
        "protocol_sha256": sha256(ADJUSTED_PROTOCOL.read_bytes()).hexdigest(),
        "base_protocol_sha256": sha256(PROTOCOL.read_bytes()).hexdigest(),
        "versions": _versions(),
        "reps": reps,
        "seed": ADJUSTED_SEED,
        "primary_checks": ADJUSTED_CHECKS,
        "cells": compact_cells(cells),
        "first_stage": first_stage,
        "stress": stress,
        "runtime_seconds": time.perf_counter() - started,
    }


def main(argv: list[str] | None = None) -> int:
    """Run a frozen or smoke campaign and save independently interpretable results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("smoke", "qualification"), required=True)
    parser.add_argument("--campaign", choices=("unadjusted", "adjusted"), default="unadjusted")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.campaign == "adjusted":
        # The smoke profile ends on a partial batch, as the qualification profile does.
        reps = ADJUSTED_REPS if args.profile == "qualification" else BATCH + 16
        report = _adjusted_report(args.profile, reps)
        count = len(report["cells"]["k"])
    else:
        reps = REPS if args.profile == "qualification" else 64
        rows = list(_rows(reps))
        count = len(rows)
        report = {
            "profile": args.profile,
            "protocol_sha256": sha256(PROTOCOL.read_bytes()).hexdigest(),
            "versions": _versions(),
            "reps": reps,
            "seed": SEED,
            "primary_checks": PRIMARY_CHECKS,
            "cells": rows,
            "stress": list(_stress(reps)),
            "r_comparators": _r_comparison() if args.profile == "qualification" else None,
            "pm_mkh_counterexample": _pm_counterexample(reps),
        }
    args.output.write_text(
        json.dumps(report, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"
    )
    print(f"Wrote {count} calibration cells with {reps:,} replicates each to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
