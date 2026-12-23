"""Check the track record's three revised rules in about ten minutes.

Implements ``protocols/program_track_record_check.md``.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from math import log, sqrt
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import beta

from calibration.program_track_record import (
    _FRACTION,
    _THREADS,
    LAWS,
    LOOKS,
    POOL_CELLS,
    SE_RANGE,
    THRESHOLD,
    _batches,
    _key,
    _model_effects,
    _plain_bounds,
    _provenance,
    _require_committed_protocol,
    _resample,
    build_pool,
)
from calibration.replication_synthesis import _lower_bound
from increment.estimation.program_effects import fit_program_effects

PROTOCOL = Path(__file__).with_name("protocols") / "program_track_record_check.md"
SEED, TIMING_SEED = 2026122310, 2026122311
PROGRAMS: tuple[tuple[str, float | None, str], ...] = (
    ("sparse_positive", 1.0, "win"),
    ("sparse_positive", 3.0, "win"),
    ("sparse_positive", 10.0, "either"),
    ("skewed_lognormal", 1.0, "win"),
    ("skewed_lognormal", 3.0, "win"),
    ("normal", 1.0, "win"),
    ("symmetric_sparse", 1.0, "win"),
    ("model", None, "win"),
)
PROGRAM_K = (500, 30)
SHARE = 0.3
PROGRAM_REPS, PROGRAM_BATCH = 100, 5
POOL_REPS, ROWS = 200_000, 2_000_000
SMALL = tuple((0, k) for k in (10, 30))
UNEQUAL = ((100, 100), (173, 300), (316, 1000))
TAIL = 0.01 / 128


def monitored_programs(
    seed: int, program: int, k: int, start: int, reps: int, share: float = SHARE
) -> list[list[float]]:
    """Covered, error and SE of the corrected average, then of the plain one, per program."""
    law, spread, rule = PROGRAMS[program]
    rows = []
    for rep in range(start, start + reps):
        rng = _key(seed, 5, program, k, rep)
        full = np.exp((rng.random((1, k)) - 0.5) * log(SE_RANGE))
        if spread is None:
            theta = _model_effects(rng, full)[0][:, :k]
        else:
            theta = spread * LAWS[law](rng, (1, k))
        path = np.cumsum(rng.standard_normal((1, k, LOOKS)), axis=2) / sqrt(LOOKS)
        monitored = rng.random(k) < share
        look_se = full[..., None] / np.sqrt(_FRACTION)
        estimate = theta[..., None] + full[..., None] * path / _FRACTION
        z = (estimate / look_se)[..., :-1]
        crossed = z > THRESHOLD if rule == "win" else np.abs(z) > THRESHOLD
        early = monitored & crossed.any(axis=2)
        stop = np.where(early, crossed.argmax(axis=2), LOOKS - 1)[..., None]
        y = np.take_along_axis(estimate, stop, axis=2)[0, :, 0]
        se = np.take_along_axis(look_se, stop, axis=2)[0, :, 0]
        truth = theta.mean()
        point, variance = y[~monitored].sum() / k, (se[~monitored] ** 2).sum() / k**2
        if monitored.any():
            part = fit_program_effects(y.tolist(), se.tolist())._weighted_average(monitored / k)
            point, variance = point + part.estimate, variance + part.sd**2
        plain_se = sqrt((se * se).sum()) / k
        row = []
        for value, scale in ((point, sqrt(variance)), (y.mean(), plain_se)):
            row += [float(abs(value - truth) <= 1.96 * scale), value - truth, scale]
        rows.append([float(v) for v in row])
    return rows


def pool_averages(seed: int, index: int, reps: int) -> list[dict[str, Any]]:
    """Coverage of zero by the average at each (m, K) of this pool's part."""
    cell = POOL_CELLS[index]
    pool = build_pool(seed, index)
    bias = pool["bias"]
    records = []
    for m, k in SMALL if cell.correlation is None else UNEQUAL:
        rng, covered = _key(seed, 6, index, k), 0
        for rows in _batches(k, reps, ROWS):
            y, se, df = _resample(rng, pool, rows, k)
            y[:, m:] -= bias
            lower, upper = _plain_bounds(y, se, df)
            covered += int(np.count_nonzero((lower <= 0) & (upper >= 0)))
        gate = 0.935 if cell.correlation is None else 0.92
        bound = _lower_bound(covered, reps, TAIL)
        records.append(
            {
                **cell.identity(),
                "part": "small_group" if cell.correlation is None else "unequal_cuped",
                "m": m,
                "k": k,
                "reps": reps,
                "covered": covered,
                "coverage": covered / reps,
                "lower_bound": bound,
                "threshold": gate,
                "passed": bound is not None and bound > gate,
                "bias_in_median_se": bias / float(np.median(pool["se"])),
            }
        )
    return records


def _pool_indices() -> list[int]:
    return [
        index
        for index, cell in enumerate(POOL_CELLS)
        if (cell.correlation is None and cell.smaller_arm == 2_000)
        or (
            cell.correlation is not None
            and cell.allocation != "1:1"
            and cell.smaller_arm in (1_000, 2_000)
        )
    ]


def _summarize(rows: np.ndarray) -> dict[str, Any]:
    return {
        "reps": len(rows),
        "covered": int(rows[:, 0].sum()),
        "bias_in_se": float((rows[:, 1] / rows[:, 2]).mean()),
        "plain_covered": int(rows[:, 3].sum()),
        "plain_bias_in_se": float((rows[:, 4] / rows[:, 5]).mean()),
        "width_against_plain": float((rows[:, 2] / rows[:, 5]).mean()),
    }


def main(argv: list[str] | None = None) -> int:
    """Run the check and save its record, or print only wall time with ``--timing``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if not args.timing and args.output is None:
        parser.error("--output is required")
    if not args.timing:
        _require_committed_protocol(PROTOCOL)
    for name in _THREADS:
        os.environ.setdefault(name, "1")
    seed = TIMING_SEED if args.timing else SEED
    reps, pool_reps = (PROGRAM_BATCH, 2_000) if args.timing else (PROGRAM_REPS, POOL_REPS)
    started = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as executor:
        programs = {
            (k, p): [
                executor.submit(monitored_programs, seed, p, k, start, PROGRAM_BATCH)
                for start in range(0, reps, PROGRAM_BATCH)
            ]
            for k in PROGRAM_K
            for p in range(len(PROGRAMS))
        }
        pools = [executor.submit(pool_averages, seed, i, pool_reps) for i in _pool_indices()]
        drawn = {key: np.array([r for f in fs for r in f.result()]) for key, fs in programs.items()}
        checks = [record for future in pools for record in future.result()]
    wall = time.perf_counter() - started
    if args.timing:
        print(f"{wall:.0f} s with {args.workers} workers")
        return 0
    cells: list[dict[str, Any]] = []
    for (k, p), rows in drawn.items():
        law, spread, rule = PROGRAMS[p]
        cells.append({"law": law, "spread": spread, "rule": rule, "k": k, **_summarize(rows)})
    pooled = []
    for k in PROGRAM_K:
        mine = [c for c in cells if c["k"] == k]
        covered, total = sum(c["covered"] for c in mine), sum(c["reps"] for c in mine)
        low = float(beta.ppf(0.025, covered, total - covered + 1))
        fewest = min(c["covered"] for c in mine)
        passed = low > 0.90 and fewest >= 83
        pooled.append({"k": k, "covered": covered, "reps": total, "lower": low, "passed": passed})
    report = {
        "campaign": "program_track_record_check",
        "seed": seed,
        "wall_seconds": wall,
        "monitored": {"cells": cells, "pooled": pooled},
        "pools": checks,
        "passed": all(c["passed"] for c in (*pooled, *checks)),
        **_provenance(PROTOCOL),
    }
    args.output.write_text(json.dumps(report, allow_nan=False, sort_keys=True, indent=1) + "\n")
    print(f"passed={report['passed']} in {wall:.0f} s; {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
