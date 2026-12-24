"""Confirm difference-scale replication intervals at large study counts.

Implements ``protocols/replication_synthesis_large_k.md``: resample study estimates
from unit-level pools and measure the exchangeable mean and prediction intervals to
K = 1000. ``--dry-run`` records only wall time and peak memory per stage.
"""

from __future__ import annotations

import argparse
import gzip
import json
import resource
import subprocess
import sys
import time
import tracemalloc
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from hashlib import sha256
from math import e, inf, isfinite, log1p, sqrt
from pathlib import Path
from typing import Any

import numpy as np
from numpy.random import PCG64, Generator, SeedSequence
from numpy.typing import NDArray

from calibration.replication_synthesis import (
    FloatArray,
    Scale,
    _lower_bound,
    _sampling_pair,
    _stream,
    _versions,
    _width_summary,
    candidate_bounds,
)
from increment.estimation.replication import fit_mean
from increment.estimation.replication_prediction import predict_new_effect

SEED = 2026122001
DRY_SEED = 2026122002
REPS = 20_000
DRY_REPS = 2_000
K_GRID = (2, 10, 30, 50, 100, 300, 1000)
TAU_GRID = (0.0, 0.25, 1.0, 3.0)
DESCRIPTIVE_TAUS = TAU_GRID[1:]
FAMILIES = ("normal", "lognormal_cv1", "lognormal_cv3", "zero_inflated_cv3")
# (control units, treatment units, studies in the pool).
POOL_CELLS = (
    (200, 200, 30_000),
    (2_000, 2_000, 20_000),
    (200, 1_800, 30_000),
    (2_000, 18_000, 20_000),
)
POOL_SIZE = sum(studies for _, _, studies in POOL_CELLS)
CLASSES = ("exchangeable", "prediction")
PRIMARY_CHECKS = len(FAMILIES) * len(K_GRID) * len(TAU_GRID) * len(CLASSES)
TAIL = 0.05 / PRIMARY_CHECKS
GATE = 0.94
WITHDRAW_AT_OR_BELOW = 30
LOG_RATIO_FAMILY = "lognormal_cv3"
LOG_RATIO_ARMS = (500, 4_500)
LOG_RATIO_K = 30
SELF_CHECK_REPS = 2
SELF_CHECK_TOLERANCE = 1e-9
UNIT_CHUNK = 4_000_000
ROW_BUDGET = 2_000_000
MAX_REPORT_BYTES = 500_000
PROTOCOL = Path(__file__).with_name("protocols") / "replication_synthesis_large_k.md"
_ROOT = Path(__file__).resolve().parents[1]
_SKEW_SHIFT = sqrt(e)
_SKEW_SD = sqrt((e - 1.0) * e)


class SelfCheckError(RuntimeError):
    """Vectorised campaign bounds disagree with production's interval functions."""


def _units(rng: Generator, family: str, shape: tuple[int, int]) -> FloatArray:
    """Unit outcomes of arm mean 10 (positives' mean 10 for the zero-inflated family)."""
    if family == "normal":
        return 10.0 + rng.standard_normal(shape)
    cv = 1.0 if family == "lognormal_cv1" else 3.0
    log_var = log1p(cv * cv)
    units = rng.standard_normal(shape)
    units *= sqrt(log_var)
    units += np.log(10.0) - 0.5 * log_var
    np.exp(units, out=units)
    if family == "zero_inflated_cv3":
        units[rng.random(shape) >= 0.2] = 0.0
    return units


def _arm(rng: Generator, family: str, size: int, n: int) -> tuple[FloatArray, FloatArray]:
    units = _units(rng, family, (size, n))
    return units.mean(axis=1), units.var(axis=1, ddof=1) / n


def _simulate(
    rng: Generator, family: str, n_c: int, n_t: int, studies: int, scale: Scale
) -> tuple[FloatArray, FloatArray]:
    """Unit-level studies of true effect zero, in chunks of about ``UNIT_CHUNK`` units."""
    y, se = np.empty(studies), np.empty(studies)
    chunk = max(1, UNIT_CHUNK // max(n_c, n_t))
    for start in range(0, studies, chunk):
        stop = min(studies, start + chunk)
        c_mean, c_var = _arm(rng, family, stop - start, n_c)
        t_mean, t_var = _arm(rng, family, stop - start, n_t)
        y[start:stop], se[start:stop] = _sampling_pair(c_mean, t_mean, c_var, t_var, scale=scale)
    return y, se


@dataclass(frozen=True)
class Pool:
    """Valid study estimates of one family, resampled with replacement by every replicate."""

    y: FloatArray
    se: FloatArray
    cell: NDArray[np.int8]
    excluded: int
    mean: float = field(init=False)
    median_se: float = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "mean", float(self.y.mean()))
        object.__setattr__(self, "median_se", float(np.median(self.se)))

    @classmethod
    def build(cls, y: FloatArray, se: FloatArray, cell: NDArray[np.int8]) -> Pool:
        valid = np.isfinite(y) & np.isfinite(se) & (se > 0)
        return cls(y[valid], se[valid], cell[valid], int(len(y) - valid.sum()))

    def summary(self, arms: tuple[tuple[int, int], ...]) -> dict[str, Any]:
        def stats(mask: NDArray[np.bool_]) -> dict[str, Any]:
            y, se = self.y[mask], self.se[mask]
            return {
                "studies": int(mask.sum()),
                "mean": float(y.mean()),
                "sd": float(y.std(ddof=1)),
                "rms_se": float(np.sqrt(np.mean(se * se))),
                "median_se": float(np.median(se)),
            }

        return {
            **stats(np.ones(len(self.y), dtype=bool)),
            "excluded": self.excluded,
            "cells": [
                {"control": n_c, "treatment": n_t, **stats(self.cell == index)}
                for index, (n_c, n_t) in enumerate(arms)
            ],
        }


def difference_pool(seed: int, family_index: int) -> Pool:
    """The family's mixed pool of ``POOL_SIZE`` unit-level difference estimates."""
    family = FAMILIES[family_index]
    ys, ses, cells = [], [], []
    for cell, (n_c, n_t, studies) in enumerate(POOL_CELLS):
        rng = Generator(PCG64(SeedSequence([seed, 0, family_index, cell])))
        y, se = _simulate(rng, family, n_c, n_t, studies, "difference")
        ys.append(y)
        ses.append(se)
        cells.append(np.full(studies, cell, dtype=np.int8))
    return Pool.build(np.concatenate(ys), np.concatenate(ses), np.concatenate(cells))


def log_ratio_pool(seed: int) -> Pool:
    """The descriptive pool of log mean ratios at lognormal CV 3, 500 / 4,500 units."""
    rng = Generator(PCG64(SeedSequence([seed, 0, len(FAMILIES), 0])))
    y, se = _simulate(rng, LOG_RATIO_FAMILY, *LOG_RATIO_ARMS, POOL_SIZE, "log_ratio")
    return Pool.build(y, se, np.zeros(POOL_SIZE, dtype=np.int8))


def _batches(k: int, reps: int) -> list[int]:
    rows = max(64, ROW_BUDGET // k)
    return [min(rows, reps - start) for start in range(0, reps, rows)]


def _resample(rng: Generator, pool: Pool, rows: int, k: int) -> tuple[FloatArray, FloatArray]:
    index = rng.integers(0, len(pool.y), (rows, k))
    return pool.y[index], pool.se[index]


def _skewed(rng: Generator, shape: tuple[int, int]) -> FloatArray:
    return (np.exp(rng.standard_normal(shape)) - _SKEW_SHIFT) / _SKEW_SD


def _heavy(rng: Generator, shape: tuple[int, int]) -> FloatArray:
    return rng.standard_t(3, shape) / sqrt(3.0)


# Mean-zero, variance-one setting-effect laws for the descriptive prediction cells, in draw order.
SETTING_LAWS: dict[str, Callable[[Generator, tuple[int, int]], FloatArray]] = {
    "skewed_lognormal": _skewed,
    "student_t3": _heavy,
}


class _Check:
    """Coverage count, widths and (for a mean) point estimates of one cell."""

    def __init__(self) -> None:
        self.covered = 0
        self.widths: list[NDArray[np.float32]] = []
        self.points: list[FloatArray] = []

    def add(
        self,
        bounds: tuple[FloatArray, FloatArray],
        target: float | FloatArray,
        points: FloatArray | None = None,
    ) -> None:
        lower, upper = bounds
        available = np.isfinite(lower) & np.isfinite(upper) & (upper > lower)
        hits = available & (lower <= target) & (target <= upper)
        self.covered += int(np.count_nonzero(hits))
        self.widths.append(np.where(available, upper - lower, np.nan).astype(np.float32))
        if points is not None:
            self.points.append(points)

    def report(self, reps: int, *, reference: float, tail: float | None) -> dict[str, Any]:
        lower = _lower_bound(self.covered, reps, tail) if tail is not None else None
        result: dict[str, Any] = {
            "reps": reps,
            "covered": self.covered,
            "coverage": self.covered / reps,
            **_width_summary(np.concatenate(self.widths)),
        }
        if tail is not None:
            result |= {"lower_bound": lower, "passed": lower is not None and lower > GATE}
        if self.points:
            points = np.concatenate(self.points)
            result |= {
                "mean_bias": float(points.mean() - reference),
                "empirical_mean_sd": float(points.std(ddof=1)),
            }
        return result


def replicate_cells(
    seed: int, family_index: int, pool: Pool, k_index: int, reps: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Primary checks and descriptive prediction cells of one family at one K."""
    k = K_GRID[k_index]
    family = FAMILIES[family_index]
    batches = _batches(k, reps)
    normal = _stream([seed, 1, family_index, k_index], len(batches))
    other = _stream([seed, 2, family_index, k_index], len(batches))
    primary = {(tau, cls): _Check() for tau in TAU_GRID for cls in CLASSES}
    descriptive = {(law, tau): _Check() for law in SETTING_LAWS for tau in DESCRIPTIVE_TAUS}
    for rows, rng, rng_other in zip(batches, normal, other, strict=True):
        base, se = _resample(rng, pool, rows, k)
        z = rng.standard_normal((rows, k))
        z_new = rng.standard_normal(rows)
        for ratio in TAU_GRID:
            tau = ratio * pool.median_se
            y = base + tau * z
            bounds = candidate_bounds(y, se)
            primary[ratio, "exchangeable"].add(bounds["exchangeable"], pool.mean, y.mean(axis=1))
            primary[ratio, "prediction"].add(bounds["prediction"], pool.mean + tau * z_new)
        for law, draw in SETTING_LAWS.items():
            theta = draw(rng_other, (rows, k + 1))
            for ratio in DESCRIPTIVE_TAUS:
                tau = ratio * pool.median_se
                bounds = candidate_bounds(base + tau * theta[:, :k], se)
                target = pool.mean + tau * theta[:, k]
                descriptive[law, ratio].add(bounds["prediction"], target)
    checks = [
        {
            "family": family,
            "k": k,
            "tau_ratio": tau,
            "class": cls,
            **cell.report(reps, reference=pool.mean, tail=TAIL),
        }
        for (tau, cls), cell in primary.items()
    ]
    cells = [
        {
            "family": family,
            "k": k,
            "tau_ratio": tau,
            "class": "prediction",
            "setting_law": law,
            **cell.report(reps, reference=pool.mean, tail=None),
        }
        for (law, tau), cell in descriptive.items()
    ]
    return checks, cells


def log_ratio_cells(seed: int, pool: Pool, reps: int) -> list[dict[str, Any]]:
    """Descriptive log-ratio common and exchangeable cells at K = 30, tau = 0."""
    batches = _batches(LOG_RATIO_K, reps)
    common_true, common_pool, exchangeable = _Check(), _Check(), _Check()
    for rows, rng in zip(batches, _stream([seed, 1, len(FAMILIES), 0], len(batches)), strict=True):
        y, se = _resample(rng, pool, rows, LOG_RATIO_K)
        bounds = candidate_bounds(y, se)
        common_true.add(bounds["common"], 0.0)
        common_pool.add(bounds["common"], pool.mean)
        exchangeable.add(bounds["exchangeable"], pool.mean, y.mean(axis=1))
    identity = {
        "scale": "log_ratio",
        "family": LOG_RATIO_FAMILY,
        "control": LOG_RATIO_ARMS[0],
        "treatment": LOG_RATIO_ARMS[1],
        "k": LOG_RATIO_K,
        "tau_ratio": 0.0,
    }
    return [
        {
            **identity,
            "class": "common",
            "target": "true_effect",
            **common_true.report(reps, reference=0.0, tail=None),
        },
        {
            **identity,
            "class": "common",
            "target": "pool_mean",
            **common_pool.report(reps, reference=pool.mean, tail=None),
        },
        {
            **identity,
            "class": "exchangeable",
            "target": "pool_mean",
            **exchangeable.report(reps, reference=pool.mean, tail=None),
        },
    ]


def _discrepancy(vector: float, production: float | None) -> float:
    if production is None or not isfinite(vector):
        return inf
    return abs(vector - production) / max(1.0, abs(production))


def _compare(
    label: str,
    vector: tuple[FloatArray, FloatArray],
    production: Iterator[tuple[float | None, float | None]],
) -> float:
    worst = 0.0
    for row, (low, high) in enumerate(production):
        gap = max(
            _discrepancy(float(vector[0][row]), low), _discrepancy(float(vector[1][row]), high)
        )
        if gap > SELF_CHECK_TOLERANCE:
            raise SelfCheckError(
                f"{label} row {row}: vectorised bounds differ from production by {gap:.3e}"
            )
        worst = max(worst, gap)
    return worst


def self_check(seed: int, pools: list[Pool], lr_pool: Pool) -> dict[str, Any]:
    """Compare vectorised bounds with production on dedicated replicates; abort on mismatch."""
    worst, compared = 0.0, 0
    for family_index, pool in enumerate(pools):
        for k_index, k in enumerate(K_GRID):
            rng = Generator(PCG64(SeedSequence([seed, 3, family_index, k_index])))
            base, se = _resample(rng, pool, SELF_CHECK_REPS, k)
            z = rng.standard_normal((SELF_CHECK_REPS, k))
            for ratio in TAU_GRID:
                y = base + ratio * pool.median_se * z
                bounds = candidate_bounds(y, se)
                rows = [
                    (list(map(float, y[r])), list(map(float, se[r])))
                    for r in range(SELF_CHECK_REPS)
                ]
                label = f"{FAMILIES[family_index]} K={k} tau={ratio}"
                fits = [fit_mean(a, b, model="exchangeable") for a, b in rows]
                predictions = [predict_new_effect(a, b) for a, b in rows]
                worst = max(
                    worst,
                    _compare(
                        f"{label} exchangeable",
                        bounds["exchangeable"],
                        ((f.lower, f.upper) for f in fits),
                    ),
                    _compare(
                        f"{label} prediction",
                        bounds["prediction"],
                        ((p.lower, p.upper) for p in predictions),
                    ),
                )
                compared += 4 * SELF_CHECK_REPS
    rng = Generator(PCG64(SeedSequence([seed, 3, len(FAMILIES), 0])))
    y, se = _resample(rng, lr_pool, SELF_CHECK_REPS, LOG_RATIO_K)
    bounds = candidate_bounds(y, se)
    rows = [(list(map(float, y[r])), list(map(float, se[r]))) for r in range(SELF_CHECK_REPS)]
    for model in ("common", "exchangeable"):
        fits = [fit_mean(a, b, model=model) for a, b in rows]
        worst = max(
            worst, _compare(f"log_ratio {model}", bounds[model], ((f.lower, f.upper) for f in fits))
        )
        compared += 2 * SELF_CHECK_REPS
    return {
        "bounds_compared": compared,
        "max_scaled_discrepancy": worst,
        "tolerance": SELF_CHECK_TOLERANCE,
    }


def verdict(checks: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Apply the protocol's rule to each class's checks."""
    result = {}
    for cls in CLASSES:
        failing = [c for c in checks if c["class"] == cls and not c["passed"]]
        first = min((c["k"] for c in failing), default=None)
        if first is None:
            outcome: dict[str, Any] = {"status": "unlimited", "k_measured": max(K_GRID)}
        elif first <= WITHDRAW_AT_OR_BELOW:
            outcome = {"status": "withdrawn", "k_measured": None}
        else:
            outcome = {"status": "limited", "k_measured": max(k for k in K_GRID if k < first)}
        failing_cells = [{key: c[key] for key in ("family", "k", "tau_ratio")} for c in failing]
        result[cls] = {**outcome, "first_failing_k": first, "failing": failing_cells}
    return result


class _Stages:
    """Wall time and peak traced memory of each named stage."""

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    @contextmanager
    def __call__(self, name: str, *, kind: str) -> Iterator[None]:
        tracemalloc.reset_peak()
        started = time.perf_counter()
        yield
        self.records.append(
            {
                "stage": name,
                "kind": kind,
                "seconds": time.perf_counter() - started,
                "peak_traced_bytes": tracemalloc.get_traced_memory()[1],
            }
        )

    def seconds(self, kind: str) -> float:
        return sum(r["seconds"] for r in self.records if r["kind"] == kind)


def _max_rss_bytes() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=_ROOT, capture_output=True, text=True, check=False)


def _require_committed_protocol() -> None:
    path = str(PROTOCOL.relative_to(_ROOT))
    tracked = _git("ls-files", "--error-unmatch", path).returncode == 0
    if not tracked or _git("diff", "--quiet", "HEAD", "--", path).returncode != 0:
        raise SystemExit(f"Commit {path} unchanged before the full run.")


def _provenance() -> dict[str, Any]:
    path = str(PROTOCOL.relative_to(_ROOT))
    return {
        "git_commit": _git("rev-parse", "HEAD").stdout.strip(),
        "git_dirty": bool(_git("status", "--porcelain").stdout.strip()),
        "protocol_commit": _git("log", "-1", "--format=%H", "--", path).stdout.strip(),
        "protocol_sha256": sha256(PROTOCOL.read_bytes()).hexdigest(),
        "versions": {**_versions(), "platform": sys.platform},
    }


def run(*, dry_run: bool) -> dict[str, Any]:
    """Run the campaign; a dry run returns only stage timings and peak memory."""
    seed, reps = (DRY_SEED, DRY_REPS) if dry_run else (SEED, REPS)
    stages = _Stages()
    tracemalloc.start()
    try:
        pools = []
        for family_index, family in enumerate(FAMILIES):
            with stages(f"pool/{family}", kind="pool"):
                pools.append(difference_pool(seed, family_index))
        with stages("pool/log_ratio", kind="pool"):
            lr_pool = log_ratio_pool(seed)
        with stages("self_check", kind="self_check"):
            checked = self_check(seed, pools, lr_pool)
        checks: list[dict[str, Any]] = []
        descriptive: list[dict[str, Any]] = []
        for family_index, pool in enumerate(pools):
            for k_index, k in enumerate(K_GRID):
                with stages(f"replicates/{FAMILIES[family_index]}/k={k}", kind="replicates"):
                    primary, cells = replicate_cells(seed, family_index, pool, k_index, reps)
                checks += primary
                descriptive += cells
        with stages("replicates/log_ratio", kind="replicates"):
            descriptive += log_ratio_cells(seed, lr_pool, reps)
    finally:
        tracemalloc.stop()
    resources = {"stages": stages.records, "max_rss_bytes": _max_rss_bytes()}
    if dry_run:
        fixed = stages.seconds("pool") + stages.seconds("self_check")
        return {
            "campaign": "replication_synthesis_large_k",
            "mode": "dry_run",
            "seed": seed,
            "reps": reps,
            "pool_size": POOL_SIZE,
            **resources,
            "projected_full_seconds": fixed + stages.seconds("replicates") * REPS / reps,
            "projected_peak_traced_bytes": max(r["peak_traced_bytes"] for r in stages.records),
            **_provenance(),
        }
    arms = tuple((n_c, n_t) for n_c, n_t, _ in POOL_CELLS)
    return {
        "campaign": "replication_synthesis_large_k",
        "mode": "confirming",
        "seed": seed,
        "reps": reps,
        "pool_size": POOL_SIZE,
        "primary_checks": PRIMARY_CHECKS,
        "tail": TAIL,
        "gate": GATE,
        "pools": {
            **{family: pool.summary(arms) for family, pool in zip(FAMILIES, pools, strict=True)},
            "log_ratio": lr_pool.summary((LOG_RATIO_ARMS,)),
        },
        "self_check": checked,
        "checks": checks,
        "descriptive": descriptive,
        "verdict": verdict(checks),
        **resources,
        **_provenance(),
    }


def main(argv: list[str] | None = None) -> int:
    """Run the dry run or the confirming campaign and save its record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if not args.dry_run:
        _require_committed_protocol()
    report = run(dry_run=args.dry_run)
    payload = json.dumps(report, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"
    if args.dry_run:
        args.output.write_text(payload)
        hours = report["projected_full_seconds"] / 3600
        print(f"Dry run written to {args.output}; projected full run {hours:.2f} h")
        return 0
    data = gzip.compress(payload.encode(), mtime=0)
    if len(data) >= MAX_REPORT_BYTES:
        raise SystemExit(
            f"Report is {len(data):,} bytes, over the {MAX_REPORT_BYTES:,}-byte limit."
        )
    args.output.write_bytes(data)
    print(f"Wrote {len(report['checks'])} checks to {args.output}: {report['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
