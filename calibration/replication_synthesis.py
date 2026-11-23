"""Measure replication intervals on known and estimated sampling variances."""

from __future__ import annotations

import argparse
import io
import json
import platform
import subprocess
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path
from typing import Literal

import numpy as np
import scipy
from numpy.random import Generator, default_rng
from numpy.typing import NDArray
from scipy.special import betaincinv, ndtri, stdtrit

from increment.estimation.inference import LOG_DELTA_METHOD_MAX_SE
from increment.estimation.replication_prediction import _PREDICTION_CRITICAL, _lower_q_critical

FloatArray = NDArray[np.float64]
Scale = Literal["difference", "log_ratio"]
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


def main(argv: list[str] | None = None) -> int:
    """Run a frozen or smoke campaign and save independently interpretable results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("smoke", "qualification"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    reps = REPS if args.profile == "qualification" else 64
    rows = list(_rows(reps))
    report = {
        "profile": args.profile,
        "protocol_sha256": sha256(PROTOCOL.read_bytes()).hexdigest(),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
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
    print(f"Wrote {len(rows)} calibration cells with {reps:,} replicates each to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
