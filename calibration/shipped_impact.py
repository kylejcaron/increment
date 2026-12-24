"""Check the shipped-impact range in about ten minutes.

Implements ``protocols/shipped_impact.md``.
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
    _Z,
    LAWS,
    LOOKS,
    SE_RANGE,
    THRESHOLD,
    _key,
    _model_effects,
    _provenance,
    _require_committed_protocol,
)
from calibration.program_track_record_check import PROGRAMS
from increment.estimation.program_effects import fit_program_effects

PROTOCOL = Path(__file__).with_name("protocols") / "shipped_impact.md"
SEED, TIMING_SEED = 2026122320, 2026122321
SHARES = (0.1, 0.3)
LAUNCH = (("every_win", 1.0), ("win_chance_70", 0.7))
K_VALUES = (500, 30, 10)
UNIT_RANGE = 100.0
MODEL_REPS, REPS, BATCH = 150, 40, 5
TIMING_FRACTION = 10
GATE, WARN = 0.90, 0.75


def shipped_programs(
    seed: int, program: int, share: int, launch: int, k: int, start: int, reps: int
) -> list[list[float]]:
    """Per program: tests launched; covered, error and half-width of the model's range,
    then of the plain sum; whether the model's range includes zero."""
    law, spread, rule = PROGRAMS[program]
    chance = LAUNCH[launch][1]
    rows = []
    for rep in range(start, start + reps):
        rng = _key(seed, 7, program, 2 * share + launch, k, rep)
        full = np.exp((rng.random((1, k)) - 0.5) * log(SE_RANGE))
        if spread is None:
            theta = _model_effects(rng, full)[0][:, :k]
        else:
            theta = spread * LAWS[law](rng, (1, k))
        path = np.cumsum(rng.standard_normal((1, k, LOOKS)), axis=2) / sqrt(LOOKS)
        monitored = rng.random(k) < SHARES[share]
        look_se = full[..., None] / np.sqrt(_FRACTION)
        estimate = theta[..., None] + full[..., None] * path / _FRACTION
        z = (estimate / look_se)[..., :-1]
        crossed = z > THRESHOLD if rule == "win" else np.abs(z) > THRESHOLD
        early = monitored & crossed.any(axis=2)
        stop = np.where(early, crossed.argmax(axis=2), LOOKS - 1)[..., None]
        y = np.take_along_axis(estimate, stop, axis=2)[0, :, 0]
        se = np.take_along_axis(look_se, stop, axis=2)[0, :, 0]
        units = np.exp(rng.random(k) * log(UNIT_RANGE))
        launched = (y > THRESHOLD * se) & (rng.random(k) < chance)
        if not launched.any():
            rows.append([0.0] * 8)
            continue
        weights = units * launched
        truth = float(weights @ theta[0])
        shipped = fit_program_effects(y.tolist(), se.tolist()).weighted_total(weights.tolist())
        half = (shipped.upper - shipped.lower) / 2
        plain = float(weights @ y)
        plain_half = _Z * sqrt(float((weights * se) @ (weights * se)))
        rows.append(
            [
                float(launched.sum()),
                float(shipped.lower <= truth <= shipped.upper),
                shipped.total - truth,
                half,
                float(abs(plain - truth) <= plain_half),
                plain - truth,
                plain_half,
                float(shipped.lower <= 0 <= shipped.upper),
            ]
        )
    return rows


def _summarize(rows: np.ndarray) -> dict[str, Any]:
    some = rows[rows[:, 0] > 0]
    n = len(some)
    covered, plain_covered = int(some[:, 1].sum()), int(some[:, 4].sum())

    def mean(values: np.ndarray) -> float | None:
        return float(values.mean()) if n else None

    return {
        "programs": len(rows),
        "none_launched": len(rows) - n,
        "launched": n,
        "mean_launches": mean(some[:, 0]),
        "covered": covered,
        "coverage": covered / n if n else None,
        "bias_in_half_width": mean(some[:, 2] / some[:, 3]),
        "plain_covered": plain_covered,
        "plain_coverage": plain_covered / n if n else None,
        "plain_bias_in_half_width": mean(some[:, 5] / some[:, 6]),
        "includes_zero": mean(some[:, 7]),
    }


def _interval(covered: int, n: int) -> tuple[float, float]:
    """Exact two-sided 95% interval on a binomial share."""
    lower = float(beta.ppf(0.025, covered, n - covered + 1)) if covered else 0.0
    upper = float(beta.ppf(0.975, covered + 1, n - covered)) if covered < n else 1.0
    return lower, upper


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
    fraction = TIMING_FRACTION if args.timing else 1
    started = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as executor:
        futures = {}
        for k in K_VALUES:
            for p, (law, _, _) in enumerate(PROGRAMS):
                reps = (MODEL_REPS if law == "model" else REPS) // fraction
                for share in range(len(SHARES)):
                    for launch in range(len(LAUNCH)):
                        futures[k, p, share, launch] = [
                            executor.submit(
                                shipped_programs,
                                seed,
                                p,
                                share,
                                launch,
                                k,
                                start,
                                min(BATCH, reps - start),
                            )
                            for start in range(0, reps, BATCH)
                        ]
        drawn = {key: np.array([r for f in fs for r in f.result()]) for key, fs in futures.items()}
    wall = time.perf_counter() - started
    if args.timing:
        print(f"{wall:.0f} s with {args.workers} workers for 1/{fraction} of the programs")
        return 0
    cells: list[dict[str, Any]] = []
    for (k, p, share, launch), rows in drawn.items():
        law, spread, rule = PROGRAMS[p]
        cells.append(
            {
                "law": law,
                "spread": spread,
                "stopping": rule,
                "share": SHARES[share],
                "launch": LAUNCH[launch][0],
                "k": k,
                **_summarize(rows),
            }
        )
    pooled = []
    for k in K_VALUES:
        model = [c for c in cells if c["k"] == k and c["law"] == "model"]
        covered, n = sum(c["covered"] for c in model), sum(c["launched"] for c in model)
        lower, upper = _interval(covered, n)
        pooled.append(
            {
                "k": k,
                "covered": covered,
                "launched": n,
                "lower": lower,
                "upper": upper,
                "passed": lower > GATE,
            }
        )
    report = {
        "campaign": "shipped_impact",
        "seed": seed,
        "workers": args.workers,
        "wall_seconds": wall,
        "cells": cells,
        "pooled": pooled,
        "below_warning": [c for c in cells if c["coverage"] is not None and c["coverage"] < WARN],
        "passed": all(p["passed"] for p in pooled),
        **_provenance(PROTOCOL),
    }
    args.output.write_text(json.dumps(report, allow_nan=False, sort_keys=True, indent=1) + "\n")
    print(f"passed={report['passed']} in {wall:.0f} s; {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
