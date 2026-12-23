"""Coverage of the per-window coin-flip switchback intervals, in float64 NumPy.

Invoke with ``python -m calibration.switchback_windows --out <dir> [--cells <id,...>]``.
The batch estimators mirror ``increment.estimation.switchback_windows`` for
float inputs; the equivalence test pins them to the exact code. Existing output
directories are never overwritten.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import norm

from increment.estimation._student_t import student_t_isf

ALPHA = 0.05
REPS = 2000
ROSTER_UNITS = 10
CHUNK_REPS = 200
NORMAL_Z = float(norm.isf(ALPHA / 2))


@dataclass(frozen=True, slots=True)
class WindowBatch:
    """Per-rep point, standard error and Satterthwaite dof; NaN where unavailable."""

    point: np.ndarray
    se: np.ndarray
    dof: np.ndarray
    available: np.ndarray


@dataclass(frozen=True, slots=True)
class Population:
    level: np.ndarray
    scale: np.ndarray
    effect: np.ndarray


@dataclass(frozen=True, slots=True)
class Draws:
    arms: np.ndarray
    outcomes: np.ndarray
    null_outcomes: np.ndarray
    forecasts: np.ndarray
    tau: np.ndarray


@dataclass(frozen=True, slots=True)
class Cell:
    id: str
    shared: bool
    n_units: int | None
    windows: int
    p: float
    rho: float
    seed: int


def population(rng: np.random.Generator, units: int) -> Population:
    return Population(
        level=rng.normal(50.0, 10.0, units),
        scale=rng.uniform(0.5, 2.0, units),
        effect=rng.standard_normal(units),
    )


def draw(
    rng: np.random.Generator,
    pop: Population,
    *,
    reps: int,
    windows: int,
    p: float,
    rho: float,
    shared: bool,
) -> Draws:
    """Outcomes, arms and forecasts for `reps` redraws of the fixed population.

    Shared draws return one roster series per rep: the mean over units, with one coin per window.
    """
    units = pop.level.size
    t = np.arange(windows, dtype=float)
    seasonal = 5 * np.sin(2 * np.pi * t / 24) + 2 * np.cos(4 * np.pi * t / 24)
    seasonal = seasonal + 3 * np.sin(2 * np.pi * t / 168)
    base = pop.level[:, None] + pop.scale[:, None] * seasonal
    shocks = rng.standard_normal((reps, units, windows))
    noise = np.empty_like(shocks)
    noise[..., 0] = shocks[..., 0]
    innovation = math.sqrt(1 - rho * rho)
    for k in range(1, windows):
        noise[..., k] = rho * noise[..., k - 1] + innovation * shocks[..., k]
    y0 = base + 2.0 * noise
    forecasts = base + rng.standard_normal((reps, units, windows))
    tau = 1.0 + pop.effect[:, None] + 0.5 * np.sin(2 * np.pi * t / 24)
    if shared:
        coins = rng.random((reps, 1, windows)) < p
        y0 = y0.mean(axis=1, keepdims=True)
        forecasts = forecasts.mean(axis=1, keepdims=True)
        outcomes = y0 + coins * tau.mean(axis=0, keepdims=True)
        return Draws(coins, outcomes, y0, forecasts, tau)
    coins = rng.random((reps, units, windows)) < p
    return Draws(coins, y0 + coins * tau, y0, forecasts, tau)


def _validate(arms: np.ndarray, outcomes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    arms = np.asarray(arms, dtype=bool)
    outcomes = np.asarray(outcomes, dtype=float)
    if arms.ndim != 3 or arms.shape != outcomes.shape:
        raise ValueError("arms and outcomes must share shape (reps, series, windows)")
    return arms, outcomes


def _kept(arms: np.ndarray) -> np.ndarray:
    """Series with at least two windows in each arm (Task 4 admission)."""
    treated = arms.sum(axis=2)
    return (treated >= 2) & (arms.shape[2] - treated >= 2)


def _arm_stats(outcomes: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Count, mean and sample variance of one arm of each series."""
    n = mask.sum(axis=2)
    mean = np.where(mask, outcomes, 0.0).sum(axis=2) / np.maximum(n, 1)
    dev = np.where(mask, outcomes - mean[..., None], 0.0)
    variance = (dev * dev).sum(axis=2) / np.maximum(n - 1, 1)
    return n, mean, variance


def _combine(
    weights: np.ndarray,
    variances: np.ndarray,
    dfs: np.ndarray,
    center: np.ndarray,
    available: np.ndarray,
) -> WindowBatch:
    """Variance of the weighted difference and its Satterthwaite dof, per rep."""
    w = weights[..., None]
    variance = (w * w * variances).sum(axis=(1, 2))
    safe_df = np.where(dfs > 0, dfs, 1.0)
    denominator = (w**4 * variances * variances / safe_df).sum(axis=(1, 2))
    se = np.sqrt(variance)
    dof = variance * variance / denominator
    ok = available & np.isfinite(center) & np.isfinite(se) & np.isfinite(dof)
    nan = np.full(center.shape, np.nan)
    return WindowBatch(
        point=np.where(ok, center, nan),
        se=np.where(ok, se, nan),
        dof=np.where(ok, dof, nan),
        available=ok,
    )


def window_difference_batch(arms: np.ndarray, outcomes: np.ndarray) -> WindowBatch:
    """Hájek difference of arm means over kept series, with the Neyman variance."""
    arms, outcomes = _validate(arms, outcomes)
    with np.errstate(divide="ignore", invalid="ignore"):
        kept = _kept(arms)
        n1, m1, v1 = _arm_stats(outcomes, arms)
        n0, m0, v0 = _arm_stats(outcomes, ~arms)
        raw = np.where(kept, (n1 + n0).astype(float), 0.0)
        total = raw.sum(axis=1, keepdims=True)
        weights = np.divide(raw, total, out=np.zeros_like(raw), where=total > 0)
        center = (weights * np.where(kept, m1 - m0, 0.0)).sum(axis=1)
        variances = np.stack([v1 / np.maximum(n1, 1), v0 / np.maximum(n0, 1)], axis=-1)
        dfs = np.stack([n1 - 1, n0 - 1], axis=-1).astype(float)
        variances = np.where(kept[..., None], variances, 0.0)
        return _combine(weights, variances, dfs, center, kept.any(axis=1))


def _hc2_arm(
    outcomes: np.ndarray, forecasts: np.ndarray, mask: np.ndarray, pooled: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Intercept at the pooled forecast mean, and its HC2 variance, for one arm per series."""
    n = mask.sum(axis=2).astype(float)
    safe = np.maximum(n, 1)
    f_mean = np.where(mask, forecasts, 0.0).sum(axis=2) / safe
    y_mean = np.where(mask, outcomes, 0.0).sum(axis=2) / safe
    c = np.where(mask, forecasts - f_mean[..., None], 0.0)
    sxx = (c * c).sum(axis=2)
    beta = (c * (outcomes - y_mean[..., None])).sum(axis=2) / sxx
    intercept = y_mean + beta * (pooled - f_mean)
    xbar = (f_mean - pooled)[..., None]
    leverage = 1.0 / safe[..., None] + c * c / sxx[..., None]
    weight = 1.0 / safe[..., None] - xbar * c / sxx[..., None]
    resid = (outcomes - y_mean[..., None]) - beta[..., None] * c
    contribution = np.where(mask, weight * weight * resid * resid / (1.0 - leverage), 0.0)
    return intercept, contribution.sum(axis=2), n


def window_forecast_adjusted_batch(
    arms: np.ndarray, outcomes: np.ndarray, forecasts: np.ndarray
) -> WindowBatch:
    """Forecast-adjusted difference (Lin fit per arm, HC2) over kept series.

    A rep is unavailable when a kept series has fewer than three windows in an arm,
    as the exact estimator refuses the whole metric then.
    """
    arms, outcomes = _validate(arms, outcomes)
    forecasts = np.asarray(forecasts, dtype=float)
    if forecasts.shape != outcomes.shape:
        raise ValueError("forecasts must match outcomes in shape")
    with np.errstate(divide="ignore", invalid="ignore"):
        kept = _kept(arms)
        n1 = arms.sum(axis=2)
        n0 = arms.shape[2] - n1
        usable = kept.any(axis=1) & ((~kept) | ((n1 >= 3) & (n0 >= 3))).all(axis=1)
        raw = np.where(kept, (n1 + n0).astype(float), 0.0)
        total = raw.sum(axis=1, keepdims=True)
        weights = np.divide(raw, total, out=np.zeros_like(raw), where=total > 0)
        pooled = forecasts.mean(axis=2)
        t_int, t_var, t_n = _hc2_arm(outcomes, forecasts, arms, pooled)
        c_int, c_var, c_n = _hc2_arm(outcomes, forecasts, ~arms, pooled)
        center = (weights * np.where(kept, t_int - c_int, 0.0)).sum(axis=1)
        variances = np.stack([t_var, c_var], axis=-1)
        variances = np.where(kept[..., None], variances, 0.0)
        dfs = np.stack([t_n - 2, c_n - 2], axis=-1)
        return _combine(weights, variances, dfs, center, usable)


def _kept_target(tau: np.ndarray, kept: np.ndarray, *, shared: bool) -> np.ndarray:
    """Mean τ over the kept units and their windows; shared, the roster mean τ."""
    if shared:
        return np.full(kept.shape[0], float(tau.mean()))
    count = kept.sum(axis=1)
    total = (kept * tau.mean(axis=1)).sum(axis=1)
    return np.divide(total, count, out=np.full(total.shape, np.nan), where=count > 0)


def _critical(dof: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Two-sided Welch t critical values at α, for the reps flagged in `ok`."""
    out = np.full(dof.shape, np.nan)
    for i in np.flatnonzero(ok):
        out[i] = student_t_isf(ALPHA / 2, float(dof[i]))
    return out


def _concat(parts: list[WindowBatch]) -> WindowBatch:
    return WindowBatch(
        point=np.concatenate([p.point for p in parts]),
        se=np.concatenate([p.se for p in parts]),
        dof=np.concatenate([p.dof for p in parts]),
        available=np.concatenate([p.available for p in parts]),
    )


def _ok(batch: WindowBatch) -> np.ndarray:
    return np.isfinite(batch.point) & np.isfinite(batch.se) & np.isfinite(batch.dof)


def _rate(hits: np.ndarray, denominator: np.ndarray) -> float | None:
    count = int(denominator.sum())
    return float(hits.sum()) / count if count else None


def run_cell(
    *,
    windows: int,
    p: float,
    rho: float,
    reps: int,
    seed: int,
    shared: bool = False,
    n_units: int | None = None,
) -> dict:
    """One grid cell: coverage, size and width of the Welch and forecast-adjusted intervals."""
    units = ROSTER_UNITS if shared and n_units is None else n_units
    if units is None:
        raise ValueError("n_units is required for unit-grain cells")
    started = time.perf_counter()
    rng = np.random.default_rng(seed)
    pop = population(rng, units)
    diffs, nulls, lins, kept_counts, targets = [], [], [], [], []
    done = 0
    while done < reps:
        size = min(CHUNK_REPS, reps - done)
        done += size
        d = draw(rng, pop, reps=size, windows=windows, p=p, rho=rho, shared=shared)
        kept = _kept(d.arms)
        kept_counts.append(kept.sum(axis=1))
        targets.append(_kept_target(d.tau, kept, shared=shared))
        diffs.append(window_difference_batch(d.arms, d.outcomes))
        nulls.append(window_difference_batch(d.arms, d.null_outcomes))
        lins.append(window_forecast_adjusted_batch(d.arms, d.outcomes, d.forecasts))
    kept_count = np.concatenate(kept_counts)
    target = np.concatenate(targets)
    diff, null, lin = _concat(diffs), _concat(nulls), _concat(lins)
    with np.errstate(invalid="ignore"):
        diff_ok, null_ok, lin_ok = _ok(diff), _ok(null), _ok(lin)
        error = np.abs(diff.point - target)
        crit = _critical(diff.dof, diff_ok)
        welch_hit = diff_ok & (error <= crit * diff.se)
        normal_hit = diff_ok & (error <= NORMAL_Z * diff.se)
        width = np.where(diff_ok, 2 * crit * diff.se, np.nan)
        null_crit = _critical(null.dof, null_ok)
        rejected = null_ok & (np.abs(null.point) > null_crit * null.se)
        lin_crit = _critical(lin.dof, lin_ok)
        lin_hit = lin_ok & (np.abs(lin.point - target) <= lin_crit * lin.se)
    kept_available = kept_count[diff.available]
    return {
        "cell": _cell_id(shared=shared, units=units, windows=windows, p=p, rho=rho),
        "reps": reps,
        "wall_seconds": time.perf_counter() - started,
        "available": int(diff.available.sum()),
        "kept_units": float(kept_available.mean()) if kept_available.size else None,
        "coverage": _rate(welch_hit, diff_ok),
        "coverage_normal": _rate(normal_hit, diff_ok),
        "available_forecast_adjusted": int(lin.available.sum()),
        "coverage_forecast_adjusted": _rate(lin_hit, lin_ok),
        "size": _rate(rejected, null_ok),
        "mean_width": float(np.nanmean(width)) if diff_ok.any() else None,
        "seed": seed,
    }


def _cell_id(*, shared: bool, units: int | None, windows: int, p: float, rho: float) -> str:
    grain = "shared" if shared else f"unit-n{units}"
    return f"{grain}-t{windows}-p{p:g}-rho{rho:g}"


def _grid() -> tuple[Cell, ...]:
    specs: list[tuple[bool, int | None, int, float, float]] = []
    for n in (2, 4, 30):
        for windows in (48, 96, 336):
            for p in (0.5, 0.8):
                for rho in (0.0, 0.95):
                    specs.append((False, n, windows, p, rho))
    for windows in (48, 336):
        for p in (0.5, 0.8):
            for rho in (0.0, 0.95):
                specs.append((True, None, windows, p, rho))
    specs.append((False, 20, 14, 0.8, 0.0))
    return tuple(
        Cell(
            id=_cell_id(shared=shared, units=units, windows=windows, p=p, rho=rho),
            shared=shared,
            n_units=units,
            windows=windows,
            p=p,
            rho=rho,
            seed=index + 1,
        )
        for index, (shared, units, windows, p, rho) in enumerate(specs)
    )


CELLS = _grid()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cells", help="comma-separated cell ids; default all")
    args = parser.parse_args(argv)
    by_id = {cell.id: cell for cell in CELLS}
    if args.cells:
        unknown = [c for c in args.cells.split(",") if c not in by_id]
        if unknown:
            parser.error(f"unknown cells: {', '.join(unknown)}")
        selected = [by_id[c] for c in args.cells.split(",")]
    else:
        selected = list(CELLS)
    if args.out.exists():
        parser.error("output directory already exists; use a new path to preserve prior evidence")
    args.out.mkdir(parents=True)
    path = args.out / "switchback_windows.jsonl"
    for cell in selected:
        record = run_cell(
            shared=cell.shared,
            n_units=cell.n_units,
            windows=cell.windows,
            p=cell.p,
            rho=cell.rho,
            reps=REPS,
            seed=cell.seed,
        )
        with path.open("a", encoding="utf-8") as output:
            output.write(json.dumps(record, allow_nan=False) + "\n")
        print(f"{record['cell']}: {record['wall_seconds']:.1f}s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
