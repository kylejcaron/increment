"""Descriptively measure replication intervals under non-Normal setting effects.

Implements ``protocols/replication_synthesis_large_k_addendum.md`` without
changing the confirming campaign or its outputs. ``--dry-run`` records only
stage timings and peak memory; it does not report coverage.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
import tracemalloc
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from hashlib import sha256
from math import e, sqrt
from pathlib import Path
from typing import Any

import numpy as np
from numpy.random import PCG64, Generator, SeedSequence

from calibration.replication_synthesis_large_k import (
    FAMILIES,
    Pool,
    _batches,
    _resample,
    candidate_bounds,
    difference_pool,
)

SEED = 2026122005
DRY_SEED = 2026122004
K_GRID = (2, 10, 30, 100, 300, 1000)
TAU_GRID = (1.0, 3.0, 10.0)
REPS_BY_K = {k: (4_000 if k == 1000 else 20_000) for k in K_GRID}
DRY_REPS = 400
CLASSES = ("exchangeable", "prediction")
PROTOCOL = Path(__file__).with_name("protocols") / "replication_synthesis_large_k_addendum.md"
_ROOT = Path(__file__).resolve().parents[1]
_SKEW_SHIFT = sqrt(e)
_SKEW_SD = sqrt((e - 1.0) * e)


def _skewed(rng: Generator, shape: tuple[int, ...]) -> np.ndarray:
    return (np.exp(rng.standard_normal(shape)) - _SKEW_SHIFT) / _SKEW_SD


def _student_t3(rng: Generator, shape: tuple[int, ...]) -> np.ndarray:
    return rng.standard_t(3, shape) / sqrt(3.0)


def _sparse_positive(rng: Generator, shape: tuple[int, ...]) -> np.ndarray:
    return np.where(rng.random(shape) < 0.05, sqrt(19.0), -1.0 / sqrt(19.0))


def _symmetric_sparse(rng: Generator, shape: tuple[int, ...]) -> np.ndarray:
    draw = rng.random(shape)
    return np.select((draw < 0.05, draw >= 0.95), (-sqrt(10.0), sqrt(10.0)), default=0.0)


SETTING_LAWS: dict[str, Callable[[Generator, tuple[int, ...]], np.ndarray]] = {
    "skewed_lognormal": _skewed,
    "student_t3": _student_t3,
    "sparse_positive": _sparse_positive,
    "symmetric_sparse": _symmetric_sparse,
}


class _Stages:
    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    @contextmanager
    def measure(self, name: str) -> Iterator[None]:
        tracemalloc.reset_peak()
        start = time.perf_counter()
        yield
        self.records.append(
            {
                "stage": name,
                "seconds": time.perf_counter() - start,
                "peak_traced_bytes": tracemalloc.get_traced_memory()[1],
            }
        )


def _cell(
    seed: int,
    family_index: int,
    pool: Pool,
    k: int,
    law_index: int,
    reps: int,
    *,
    collect: bool,
) -> Iterator[dict[str, Any]]:
    k_index = K_GRID.index(k)
    rng = Generator(PCG64(SeedSequence([seed, 1, family_index, k_index, law_index])))
    covered = {(tau, cls): 0 for tau in TAU_GRID for cls in CLASSES}
    for rows in _batches(k, reps):
        base, se = _resample(rng, pool, rows, k)
        theta = SETTING_LAWS[tuple(SETTING_LAWS)[law_index]](rng, (rows, k + 1))
        for tau_ratio in TAU_GRID:
            tau = tau_ratio * pool.median_se
            bounds = candidate_bounds(base + tau * theta[:, :k], se)
            targets = {
                "exchangeable": pool.mean,
                "prediction": pool.mean + tau * theta[:, k],
            }
            if collect:
                for cls in CLASSES:
                    lower, upper = bounds[cls]
                    available = np.isfinite(lower) & np.isfinite(upper) & (upper > lower)
                    covered[(tau_ratio, cls)] += int(
                        np.count_nonzero(
                            available & (lower <= targets[cls]) & (targets[cls] <= upper)
                        )
                    )
    if collect:
        for tau_ratio, cls in covered:
            count = covered[tau_ratio, cls]
            yield {
                "family": FAMILIES[family_index],
                "k": k,
                "tau_ratio": tau_ratio,
                "setting_law": tuple(SETTING_LAWS)[law_index],
                "class": cls,
                "replicates": reps,
                "covered": count,
                "coverage": count / reps,
            }


def _measure_cells(
    seed: int, pools: list[Pool], reps_by_k: dict[int, int], *, collect: bool
) -> list[dict[str, Any]]:
    rows = []
    for family_index, pool in enumerate(pools):
        for k in K_GRID:
            for law_index in range(len(SETTING_LAWS)):
                rows.extend(
                    _cell(seed, family_index, pool, k, law_index, reps_by_k[k], collect=collect)
                )
    return rows


def _git(*args: str) -> tuple[int, str]:
    import subprocess

    result = subprocess.run(["git", *args], cwd=_ROOT, capture_output=True, text=True, check=False)
    return result.returncode, result.stdout.strip()


def run(*, dry_run: bool) -> dict[str, Any]:
    seed = DRY_SEED if dry_run else SEED
    reps_by_k = dict.fromkeys(K_GRID, DRY_REPS) if dry_run else REPS_BY_K
    stages = _Stages()
    tracemalloc.start()
    try:
        pools = []
        for family_index, family in enumerate(FAMILIES):
            with stages.measure(f"pool/{family}"):
                pools.append(difference_pool(seed, family_index))
        with stages.measure("replicates"):
            rows = _measure_cells(seed, pools, reps_by_k, collect=not dry_run)
    finally:
        tracemalloc.stop()
    full_equivalent = sum(k * REPS_BY_K[k] for k in K_GRID)
    dry_equivalent = sum(k * reps_by_k[k] for k in K_GRID)
    replicate_seconds = stages.records[-1]["seconds"]
    fixed_seconds = sum(item["seconds"] for item in stages.records[:-1])
    report: dict[str, Any] = {
        "campaign": "replication_synthesis_large_k_addendum",
        "mode": "dry_run" if dry_run else "descriptive",
        "seed": seed,
        "reps_by_k": reps_by_k,
        "stages": stages.records,
        "max_rss_bytes": int(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * (1 if sys.platform == "darwin" else 1024)
        ),
        "protocol_sha256": sha256(PROTOCOL.read_bytes()).hexdigest(),
    }
    if dry_run:
        report["projected_full_seconds"] = (
            fixed_seconds + replicate_seconds * full_equivalent / dry_equivalent
        )
    else:
        report["coverage"] = rows
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    protocol_path = str(PROTOCOL.relative_to(_ROOT))
    if not args.dry_run:
        tracked, _ = _git("ls-files", "--error-unmatch", protocol_path)
        unchanged, _ = _git("diff", "--quiet", "HEAD", "--", protocol_path)
        if tracked != 0 or unchanged != 0:
            raise SystemExit("Commit the addendum protocol unchanged before the full measurement.")
    report = run(dry_run=args.dry_run)
    args.output.write_text(
        json.dumps(report, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"
    )
    if args.dry_run:
        print(
            f"Dry run written to {args.output}; projected full run "
            f"{report['projected_full_seconds'] / 3600:.2f} h"
        )
    else:
        print(f"Wrote {len(report['coverage'])} descriptive coverage cells to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
