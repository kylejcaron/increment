"""Check the percent scale's data-based rule in about ten minutes.

Implements ``protocols/percent_scale.md``.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import time
from concurrent.futures import Future, ProcessPoolExecutor
from math import sqrt
from pathlib import Path
from typing import Any

import numpy as np
from numpy.random import Generator
from scipy.stats import beta

from calibration.program_track_record import (
    _THREADS,
    _Z,
    _key,
    _moments,
    _paired_units,
    _provenance,
    _require_committed_protocol,
)
from calibration.replication_synthesis import FloatArray, _lower_bound, cuped_first_stage
from calibration.replication_synthesis_large_k import FAMILIES, _units
from increment.estimation.inference import LOG_DELTA_METHOD_MAX_SE
from increment.estimation.percent_effects import (
    corrected_log_ratio,
    leftover_bias_ratio,
    percent_average_se,
)
from increment.estimation.replication import average_of_included, fit_mean

PROTOCOL = Path(__file__).with_name("protocols") / "percent_scale.md"
SEED, TIMING_SEED = 2026122330, 2026122331
# Largest first, so the longest tasks start early.
K_VALUES = (1000, 300, 100, 30, 10)
SMALLER = (200, 1_000, 5_000, 100_000)
ALLOCATIONS = {"1:1": (1, 1), "1:4": (1, 4), "4:1": (4, 1), "1:9": (1, 9), "9:1": (9, 1)}
CONVERSIONS = {"conversion_2pct": 0.02, "conversion_10pct": 0.10}
KINDS = (*FAMILIES, *CONVERSIONS)
SHOW, WITHHOLD = 0.05, 0.15
GATE, UNDER, FLAGGED = 0.94, 0.90, 0.95
TAIL = 0.05 / 15
VALID_SHARE = 0.9
ARMS = 20_000
BLOCK, DIRECT = 5_000, 9_000
FIXED_SPREAD = 0.5
# (name, spread in median standard errors, correlation of effect with log standard error).
MIXED_LAWS = (("independent", 1.0, 0.0), ("tracks_size", 1.0, 0.5), ("tracks_size", 3.0, 0.5))
CUPED_SMALLER = (1_000, 5_000)
CORRELATIONS = (0.5, 0.9)
FIXED_SETS, MIXED_SETS, CUPED_SETS = 300, 600, 1_500
TIMING_FRACTION = 10
UNIT_CHUNK = 4_000_000
RANGES = ("average", "combine")
BANDS = ("show", "caution", "withhold")
_SIZES = tuple(sorted({s * m for s in SMALLER for m in (1, 4, 9)}))
_MAX_VAR = LOG_DELTA_METHOD_MAX_SE**2
FIXED_CELLS = tuple(
    (kind, smaller, allocation)
    for kind in KINDS
    for smaller in SMALLER
    for allocation in ALLOCATIONS
)
CUPED_CELLS = tuple(
    (family, rho, smaller)
    for family in FAMILIES
    for rho in CORRELATIONS
    for smaller in CUPED_SMALLER
)
# Per set and range: S, covered, error over SE; then covered and error over SE uncorrected.
_COLUMNS = 5


def _arms(cell: tuple[str, int, str]) -> tuple[int, int]:
    _, smaller, allocation = cell
    control, treatment = ALLOCATIONS[allocation]
    return control * smaller, treatment * smaller


def _unit_cv2(kind: str) -> float:
    """A unit's variance over its mean squared, by design."""
    if kind in CONVERSIONS:
        p = CONVERSIONS[kind]
        return (1.0 - p) / p
    # Zero-inflated: positives of mean 10 and CV 3 kept with chance .2, so
    # E X^2 / (E X)^2 - 1 = .2 * 1000 / 4 - 1.
    cv2 = {"normal": 0.01, "lognormal_cv1": 1.0, "lognormal_cv3": 9.0, "zero_inflated_cv3": 49.0}
    return cv2[kind]


def _relative(mean: FloatArray, var: FloatArray, n: int) -> FloatArray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return var / n / (mean * mean)


# Pools


def arm_pools(seed: int, kind: int, n: int) -> dict[int, tuple[FloatArray, FloatArray]]:
    """Mean and relative variance of ``ARMS`` arms of ``n`` units, by size.

    A conversion task draws every size. The ``BLOCK`` task also gives each larger size as
    sums of its own arms, merging centred moments.
    """
    name = KINDS[kind]
    rng = _key(seed, 0, kind, n)
    if name in CONVERSIONS:
        p, pools = CONVERSIONS[name], {}
        for size in _SIZES:
            mean = rng.binomial(size, p, ARMS) / size
            pools[size] = mean, _relative(mean, mean * (1.0 - mean) * size / (size - 1), size)
        return pools
    means, m2 = np.empty(ARMS), np.empty(ARMS)
    rows = max(1, UNIT_CHUNK // n)
    for start in range(0, ARMS, rows):
        part = slice(start, min(ARMS, start + rows))
        units = _units(rng, name, (part.stop - start, n))
        means[part] = units.mean(axis=1)
        units -= means[part, None]
        m2[part] = np.einsum("ij,ij->i", units, units)
    pools = {n: (means, _relative(means, m2 / (n - 1), n))}
    if n == BLOCK:
        for size in (s for s in _SIZES if s > DIRECT):
            pick = rng.integers(0, ARMS, (ARMS, size // BLOCK))
            parts = means[pick]
            mean = parts.mean(axis=1)
            spread = m2[pick].sum(axis=1) + BLOCK * ((parts - mean[:, None]) ** 2).sum(axis=1)
            pools[size] = mean, _relative(mean, spread / (size - 1), size)
    return pools


def _pool_tasks() -> list[tuple[int, int]]:
    tasks = []
    for kind, name in enumerate(KINDS):
        sizes = (0,) if name in CONVERSIONS else tuple(s for s in _SIZES if s <= DIRECT)
        tasks += [(kind, n) for n in sizes]
    return tasks


def cuped_pool(seed: int, index: int) -> dict[str, Any]:
    """Production's CUPED percent estimates of ``ARMS`` equal-group tests of no effect."""
    family, rho, n = CUPED_CELLS[index]
    rng = _key(seed, 1, index)
    y, se = np.empty(ARMS), np.empty(ARMS)
    rows = max(1, UNIT_CHUNK // n)
    for start in range(0, ARMS, rows):
        part = slice(start, min(ARMS, start + rows))
        shape = (part.stop - start, n)
        control = _moments(*_paired_units(rng, family, rho, shape))
        treat = _moments(*_paired_units(rng, family, rho, shape))
        y[part], se[part] = cuped_first_stage(control, treat, scale="log_ratio")
    valid = np.isfinite(y) & np.isfinite(se)
    return {"y": y[valid], "se": se[valid], "excluded": int(ARMS - valid.sum())}


def _valid(m_c: FloatArray, q_c: FloatArray, m_t: FloatArray, q_t: FloatArray) -> np.ndarray:
    """Tests production gives a percent lift: positive means, varying arms, log SE under .5."""
    with np.errstate(invalid="ignore"):
        return (m_c > 0) & (m_t > 0) & (q_c > 0) & (q_t > 0) & (q_c + q_t < _MAX_VAR)


def valid_share(seed: int, index: int, pools: dict[int, tuple[FloatArray, FloatArray]]) -> float:
    """Share of random control and treatment pairs of a fixed cell that production analyzes."""
    rng = _key(seed, 2, index)
    n_c, n_t = _arms(FIXED_CELLS[index])
    c, t = rng.integers(0, ARMS, ARMS), rng.integers(0, ARMS, ARMS)
    (m_c, q_c), (m_t, q_t) = pools[n_c], pools[n_t]
    return float(_valid(m_c[c], q_c[c], m_t[t], q_t[t]).mean())


# Sets


def _draw(
    rng: Generator,
    means: FloatArray,
    rel: FloatArray,
    categories: np.ndarray,
    shape: tuple[int, int],
) -> tuple[np.ndarray, FloatArray, FloatArray, FloatArray]:
    """Category, log ratio and relative variances of each test; arms production would not
    analyze are redrawn within their category."""
    cat = rng.integers(0, len(categories), shape)
    rows_c, rows_t = categories[cat, 0], categories[cat, 1]
    c, t = rng.integers(0, ARMS, shape), rng.integers(0, ARMS, shape)
    while True:
        ok = _valid(means[rows_c, c], rel[rows_c, c], means[rows_t, t], rel[rows_t, t])
        if ok.all():
            break
        bad = ~ok
        c[bad], t[bad] = rng.integers(0, ARMS, bad.sum()), rng.integers(0, ARMS, bad.sum())
    y = np.log(means[rows_t, t] / means[rows_c, c])
    return cat, y, rel[rows_c, c], rel[rows_t, t]


def _ranges(raw: FloatArray, q_c: FloatArray, q_t: FloatArray, target: float) -> list[float]:
    """The average and ``combine``'s mean on one set, each as ``_COLUMNS`` numbers."""
    k = len(raw)
    se = np.sqrt(q_c + q_t).tolist()
    lifts = raw.tolist()
    corrected = [
        corrected_log_ratio(y, a, b)
        for y, a, b in zip(lifts, q_c.tolist(), q_t.tolist(), strict=True)
    ]
    pairs = np.column_stack((q_c, q_t))
    point, average_se = float(np.mean(corrected)), percent_average_se(corrected, pairs)
    plain = average_of_included(lifts, se, [None] * k)
    row = [
        leftover_bias_ratio(corrected, average_se, pairs),
        float(abs(point - target) <= _Z * average_se),
        (point - target) / average_se,
        float(plain.lower <= target <= plain.upper),
        (plain.estimate - target) / plain.se,
    ]
    # The setting's mean effect is zero.
    fit, uncorrected = (fit_mean(v, se, model="exchangeable") for v in (corrected, lifts))
    for result in (fit, uncorrected):
        lower, upper, scale = result.lower, result.upper, result.interval_scale
        covered = float(lower is not None and upper is not None and lower <= 0.0 <= upper)
        error = result.estimate / scale if scale else float("nan")
        if result is fit:
            ratio = leftover_bias_ratio(corrected, scale, pairs) if scale else float("inf")
            row += [ratio, covered, error]
        else:
            row += [covered, error]
    return row


def unadjusted_sets(
    seed: int,
    cell: int,
    k: int,
    reps: int,
    means: FloatArray,
    rel: FloatArray,
    categories: np.ndarray,
    design_se: FloatArray,
    law: tuple[float, float],
) -> np.ndarray:
    """Both ranges on ``reps`` sets of ``k`` tests; ``cell`` keys the draws."""
    spread, rho = law
    rng = _key(seed, 3, cell, k)
    log_se = np.log(design_se)
    z = (log_se - log_se.mean()) / log_se.std() if rho else np.zeros_like(log_se)
    scale = spread * float(np.median(design_se))
    cat, y, q_c, q_t = _draw(rng, means, rel, categories, (reps, k))
    theta = scale * (rho * z[cat] + sqrt(1.0 - rho * rho) * rng.standard_normal((reps, k)))
    raw = y + theta
    return np.array([_ranges(raw[r], q_c[r], q_t[r], float(theta[r].mean())) for r in range(reps)])


def cuped_sets(seed: int, index: int, k: int, reps: int, pool: dict[str, Any]) -> np.ndarray:
    """Covered and error over SE of ``combine``'s mean on ``reps`` CUPED sets."""
    rng = _key(seed, 4, index, k)
    y, se = pool["y"], pool["se"]
    pick = rng.integers(0, len(y), (reps, k))
    lifts = y[pick] + FIXED_SPREAD * float(np.median(se)) * rng.standard_normal((reps, k))
    rows = []
    for r in range(reps):
        fit = fit_mean(lifts[r].tolist(), se[pick[r]].tolist(), model="exchangeable")
        lower, upper, scale = fit.lower, fit.upper, fit.interval_scale
        rows.append(
            [
                float(lower is not None and upper is not None and lower <= 0.0 <= upper),
                fit.estimate / scale if scale else float("nan"),
            ]
        )
    return np.array(rows)


# Report


def _band(s: FloatArray) -> np.ndarray:
    return np.where(s <= SHOW, 0, np.where(s <= WITHHOLD, 1, 2))


def _range_summary(rows: np.ndarray) -> dict[str, Any]:
    """One range's columns: S, covered, error, uncorrected covered, uncorrected error."""
    s, covered, raw_covered = rows[:, 0], rows[:, 1], rows[:, 3]
    band = _band(s)
    return {
        "sets": len(rows),
        "covered": int(covered.sum()),
        "uncorrected_covered": int(raw_covered.sum()),
        "bias_in_se": float(np.nanmean(rows[:, 2])),
        "uncorrected_bias_in_se": float(np.nanmean(rows[:, 4])),
        "flagged": int((s > SHOW).sum()),
        "median_s": median if np.isfinite(median := float(np.median(s))) else None,
        "bands": {
            name: {
                "sets": int((band == b).sum()),
                "covered": int(covered[band == b].sum()),
                "uncorrected_covered": int(raw_covered[band == b].sum()),
            }
            for b, name in enumerate(BANDS)
        },
    }


def _upper(covered: int, n: int) -> float:
    """Upper end of the exact two-sided 95% interval on a share."""
    return float(beta.ppf(0.975, covered + 1, n - covered)) if covered < n else 1.0


def _bands_by_k(cells: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for name in RANGES:
        for k in sorted(K_VALUES):
            mine = [c for c in cells if c["range"] == name and c["k"] == k]
            total = sum(c["sets"] for c in mine)
            ordinary = [c for c in mine if c["ordinary"]]
            ordinary_sets = sum(c["sets"] for c in ordinary)
            bands = {}
            for band in BANDS:
                sets = sum(c["bands"][band]["sets"] for c in mine)
                bands[band] = {
                    "sets": sets,
                    "share": sets / total,
                    "covered": sum(c["bands"][band]["covered"] for c in mine),
                    "uncorrected_covered": sum(
                        c["bands"][band]["uncorrected_covered"] for c in mine
                    ),
                    "ordinary_share": sum(c["bands"][band]["sets"] for c in ordinary)
                    / ordinary_sets,
                }
            out.append({"range": name, "k": k, "sets": total, "bands": bands})
    return out


def _checks(cells: list[dict[str, Any]], cuped: list[dict[str, Any]]) -> dict[str, Any]:
    low_s = []
    for name in RANGES:
        for k in sorted(K_VALUES):
            mine = [c["bands"]["show"] for c in cells if c["range"] == name and c["k"] == k]
            n, covered = sum(b["sets"] for b in mine), sum(b["covered"] for b in mine)
            bound = _lower_bound(covered, n, TAIL)
            low_s.append(
                {
                    "range": name,
                    "k": k,
                    "sets": n,
                    "covered": covered,
                    "lower_bound": bound,
                    "passed": bound is not None and bound > GATE,
                }
            )
    under = []
    for c in cells:
        upper = _upper(c["covered"], c["sets"])
        if upper < UNDER:
            share = c["flagged"] / c["sets"]
            under.append({**c, "upper": upper, "flagged_share": share, "passed": share >= FLAGGED})
    by_k = []
    for k in sorted(K_VALUES):
        mine = [c for c in cuped if c["k"] == k]
        n, covered = sum(c["sets"] for c in mine), sum(c["covered"] for c in mine)
        bound = _lower_bound(covered, n, TAIL)
        by_k.append(
            {
                "k": k,
                "sets": n,
                "covered": covered,
                "lower_bound": bound,
                "passed": bound is not None and bound > GATE,
            }
        )
    limit = None
    for check in by_k:
        if not check["passed"]:
            break
        limit = check["k"]
    return {"low_s": low_s, "under": under, "cuped": by_k, "cuped_limit": limit}


def _drawn_cells(
    seed: int, pools: dict[int, dict[int, tuple[FloatArray, FloatArray]]]
) -> tuple[list[int], list[dict[str, Any]]]:
    drawn, skipped = [], []
    for index, cell in enumerate(FIXED_CELLS):
        share = valid_share(seed, index, pools[KINDS.index(cell[0])])
        if share >= VALID_SHARE:
            drawn.append(index)
        else:
            kind, smaller, allocation = cell
            skipped.append(
                {"kind": kind, "smaller": smaller, "allocation": allocation, "valid_share": share}
            )
    return drawn, skipped


def _stack(
    pools: dict[int, tuple[FloatArray, FloatArray]], sizes: list[int]
) -> tuple[FloatArray, FloatArray]:
    return np.stack([pools[s][0] for s in sizes]), np.stack([pools[s][1] for s in sizes])


def _submit_sets(
    executor: ProcessPoolExecutor,
    seed: int,
    pools: dict[int, dict[int, tuple[FloatArray, FloatArray]]],
    drawn: list[int],
    fraction: int,
) -> dict[tuple[Any, ...], Future[np.ndarray]]:
    """One task per cell and K: fixed cells, then each kind's mixed cells over its drawn
    fixed cells."""
    futures: dict[tuple[Any, ...], Future[np.ndarray]] = {}
    for k in K_VALUES:
        for index in drawn:
            cell = FIXED_CELLS[index]
            kind = KINDS.index(cell[0])
            n_c, n_t = _arms(cell)
            means, rel = _stack(pools[kind], [n_c, n_t])
            design = np.array([sqrt(_unit_cv2(cell[0]) * (1 / n_c + 1 / n_t))])
            futures["fixed", index, k] = executor.submit(
                unadjusted_sets,
                seed,
                index,
                k,
                FIXED_SETS // fraction,
                means,
                rel,
                np.array([[0, 1]]),
                design,
                (FIXED_SPREAD, 0.0),
            )
        for kind, name in enumerate(KINDS):
            arms = [_arms(FIXED_CELLS[i]) for i in drawn if FIXED_CELLS[i][0] == name]
            sizes = sorted({n for pair in arms for n in pair})
            means, rel = _stack(pools[kind], sizes)
            categories = np.array([[sizes.index(c), sizes.index(t)] for c, t in arms])
            design = np.sqrt(_unit_cv2(name) * np.array([1 / c + 1 / t for c, t in arms]))
            for law, (_, spread, rho) in enumerate(MIXED_LAWS):
                futures["mixed", kind, law, k] = executor.submit(
                    unadjusted_sets,
                    seed,
                    len(FIXED_CELLS) + kind * len(MIXED_LAWS) + law,
                    k,
                    MIXED_SETS // fraction,
                    means,
                    rel,
                    categories,
                    design,
                    (spread, rho),
                )
    return futures


def _identity(key: tuple[Any, ...]) -> dict[str, Any]:
    if key[0] == "fixed":
        kind, smaller, allocation = FIXED_CELLS[key[1]]
        return {
            "design": "fixed",
            "kind": kind,
            "smaller": smaller,
            "allocation": allocation,
            "law": "normal",
            "spread": FIXED_SPREAD,
            "ordinary": smaller >= 5_000,
            "k": key[2],
        }
    name, spread, _ = MIXED_LAWS[key[2]]
    return {
        "design": "mixed",
        "kind": KINDS[key[1]],
        "law": name,
        "spread": spread,
        "ordinary": False,
        "k": key[3],
    }


def main(argv: list[str] | None = None) -> int:
    """Run the check and save its record, or print only wall time with ``--timing``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if not args.timing and args.output is None:
        parser.error("--output is required")
    if not args.timing:
        _require_committed_protocol(PROTOCOL)
    for name in _THREADS:
        os.environ.setdefault(name, "1")
    seed = TIMING_SEED if args.timing else args.seed
    fraction = TIMING_FRACTION if args.timing else 1
    started = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as executor:
        cuped_futures = [executor.submit(cuped_pool, seed, i) for i in range(len(CUPED_CELLS))]
        pool_futures = {task: executor.submit(arm_pools, seed, *task) for task in _pool_tasks()}
        pools: dict[int, dict[int, tuple[FloatArray, FloatArray]]] = {}
        for (kind, _), future in pool_futures.items():
            pools.setdefault(kind, {}).update(future.result())
        drawn, skipped = _drawn_cells(seed, pools)
        pooled = time.perf_counter() - started
        futures = _submit_sets(executor, seed, pools, drawn, fraction)
        cuped_pools = [future.result() for future in cuped_futures]
        cuped_runs = {
            (i, k): executor.submit(cuped_sets, seed, i, k, CUPED_SETS // fraction, pool)
            for k in K_VALUES
            for i, pool in enumerate(cuped_pools)
        }
        results = {key: future.result() for key, future in futures.items()}
        cuped_rows = {key: future.result() for key, future in cuped_runs.items()}
    wall = time.perf_counter() - started
    if args.timing:
        print(
            f"{wall:.0f} s with {args.workers} workers ({pooled:.0f} s of pools) "
            f"for 1/{fraction} of the sets"
        )
        return 0
    cells = []
    for key, rows in results.items():
        for r, name in enumerate(RANGES):
            columns = rows[:, r * _COLUMNS : (r + 1) * _COLUMNS]
            cells.append({**_identity(key), "range": name, **_range_summary(columns)})
    cuped = []
    for (i, k), rows in cuped_rows.items():
        family, rho, smaller = CUPED_CELLS[i]
        cuped.append(
            {
                "family": family,
                "correlation": rho,
                "smaller": smaller,
                "k": k,
                "sets": len(rows),
                "covered": int(rows[:, 0].sum()),
                "bias_in_se": float(np.nanmean(rows[:, 1])),
                "excluded_tests": cuped_pools[i]["excluded"],
            }
        )
    checks = _checks(cells, cuped)
    passed = all(c["passed"] for part in ("low_s", "under", "cuped") for c in checks[part])
    report = {
        "campaign": "percent_scale",
        "seed": seed,
        "workers": args.workers,
        "wall_seconds": wall,
        "not_drawn": skipped,
        "cells": cells,
        "cuped": cuped,
        "by_k": _bands_by_k(cells),
        "checks": checks,
        "passed": passed,
        **_provenance(PROTOCOL),
    }
    text = json.dumps(report, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"
    args.output.write_bytes(gzip.compress(text.encode(), mtime=0))
    print(f"passed={passed} in {wall:.0f} s; {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
