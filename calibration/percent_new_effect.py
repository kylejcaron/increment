"""Check the new-effect ranges on the percent scale and with CUPED in about ten minutes.

Implements ``protocols/percent_new_effect.md``.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import time
from collections.abc import Callable
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from numpy.random import Generator

from calibration.percent_scale import (
    ARMS,
    CUPED_CELLS,
    FIXED_CELLS,
    KINDS,
    UNIT_CHUNK,
    _arms,
    _draw,
    _drawn_cells,
    _pool_tasks,
    _stack,
    _unit_cv2,
    arm_pools,
)
from calibration.program_track_record import (
    _THREADS,
    _key,
    _model_effects,
    _moments,
    _paired_units,
    _provenance,
    _require_committed_protocol,
)
from calibration.replication_synthesis import (
    ArmMoments,
    FloatArray,
    Scale,
    _lower_bound,
    cuped_first_stage,
)
from calibration.replication_synthesis_large_k_addendum import SETTING_LAWS
from increment.errors import CodedError
from increment.estimation.inference import LOG_DELTA_METHOD_MAX_SE
from increment.estimation.percent_effects import corrected_log_ratio
from increment.estimation.program_effects import fit_program_effects
from increment.estimation.replication_prediction import predict_new_effect

PROTOCOL = Path(__file__).with_name("protocols") / "percent_new_effect.md"
SEED, TIMING_SEED = 2026122340, 2026122341
# Largest first, so the longest tasks start early.
K_VALUES = (1000, 300, 100, 30)
CLASSES = ("percent", "cuped_percent", "cuped_difference")
RANGES = ("combine", "track_record")
# (name, spread in median design standard errors); the model sets its own scale.
LAWS = (
    ("normal", 0.5),
    ("normal", 1.0),
    ("normal", 3.0),
    ("model", None),
    ("skewed_lognormal", 3.0),
    ("sparse_positive", 3.0),
    ("symmetric_sparse", 3.0),
)
ASSUMED = {"combine": ("normal",), "track_record": ("normal", "model")}
COMBINE_SETS = {"percent": 10, "cuped_percent": 64, "cuped_difference": 64}
TRACK_SETS = {"normal": 80, "model": 80}
TRACK_OTHER_SETS = 30
# Track-record sets per task, by K, so the slowest fits spread over the workers.
TRACK_BATCH = {1000: 2, 300: 4, 100: 8, 30: 20}
GATE, TRACK_GATE, TAIL = 0.93, 0.92, 0.001
TRACK_SHORT = 287  # of 320 sets at one K: clearly under .93
TIMING_FRACTION = 10
_MAX_VAR = LOG_DELTA_METHOD_MAX_SE**2
_SCALES: dict[str, Scale] = {"cuped_percent": "log_ratio", "cuped_difference": "difference"}


class Design(NamedTuple):
    """Where a class's tests come from: zero-effect estimates by category, each category's
    design standard error and its pool's implied target."""

    cls: str
    means: FloatArray | None
    rel: FloatArray | None
    categories: np.ndarray | None
    arms: ArmMoments | None
    design_se: FloatArray
    offset: FloatArray


# Pools


def offset(m_c: FloatArray, q_c: FloatArray, m_t: FloatArray, q_t: FloatArray) -> float:
    """Mean corrected lift over every analyzable pair of a control and a treatment group.

    The corrected lift is ``g_t - g_c`` with ``g = log(mean) + q / 2``, and a pair is
    analyzable when both means and variances are positive and ``q_c + q_t`` is under the
    largest log variance production accepts.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        ok_c, ok_t = (m_c > 0) & (q_c > 0), (m_t > 0) & (q_t > 0)
    q_c, q_t = q_c[ok_c], q_t[ok_t]
    g_c, g_t = np.log(m_c[ok_c]) + q_c / 2, np.log(m_t[ok_t]) + q_t / 2
    order = np.argsort(q_t)
    sums = np.concatenate(([0.0], np.cumsum(g_t[order])))
    count = np.searchsorted(q_t[order], _MAX_VAR - q_c, side="left")
    return float((sums[count].sum() - (count * g_c).sum()) / count.sum())


def cuped_arm_pool(seed: int, index: int) -> tuple[ArmMoments, dict[str, float]]:
    """``ARMS`` groups of one CUPED cell, and the median standard error of random pairs of
    them on each scale."""
    family, rho, n = CUPED_CELLS[index]
    rng = _key(seed, 5, index)
    parts = []
    rows = max(1, UNIT_CHUNK // n)
    for start in range(0, ARMS, rows):
        parts.append(
            _moments(*_paired_units(rng, family, rho, (min(ARMS, start + rows) - start, n)))
        )
    arms = ArmMoments(*(np.concatenate(field) for field in zip(*parts, strict=True)))
    c, t = rng.integers(0, ARMS, ARMS), rng.integers(0, ARMS, ARMS)
    medians = {}
    for cls, scale in _SCALES.items():
        _, se = cuped_first_stage(_take(arms, c), _take(arms, t), scale=scale)
        medians[cls] = float(np.nanmedian(se))
    return arms, medians


def _take(arms: ArmMoments, index: np.ndarray) -> ArmMoments:
    return ArmMoments(*(field[index] for field in arms))


# Sets


def draw_sets(
    rng: Generator, design: Design, reps: int, k: int
) -> tuple[FloatArray, FloatArray, np.ndarray]:
    """Zero-effect estimates, standard errors and categories of ``reps`` sets of ``k``."""
    if design.arms is None:
        assert design.means is not None and design.rel is not None
        assert design.categories is not None
        cat, y, q_c, q_t = _draw(rng, design.means, design.rel, design.categories, (reps, k))
        lifts = np.fromiter(
            map(corrected_log_ratio, y.ravel(), q_c.ravel(), q_t.ravel()), float, y.size
        )
        return lifts.reshape(y.shape), np.sqrt(q_c + q_t), cat
    scale = _SCALES[design.cls]
    c, t = rng.integers(0, ARMS, (reps, k)), rng.integers(0, ARMS, (reps, k))
    while True:
        y, se = cuped_first_stage(_take(design.arms, c), _take(design.arms, t), scale=scale)
        bad = ~np.isfinite(y)
        if not bad.any():
            return y, se, np.zeros((reps, k), dtype=np.int64)
        c[bad], t[bad] = rng.integers(0, ARMS, bad.sum()), rng.integers(0, ARMS, bad.sum())


def draw_effects(
    rng: Generator, design: Design, law: int, cat: np.ndarray
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """True effects of each set's tests, and its new test's target with and without the
    pool's implied offset."""
    reps, k = cat.shape
    name, spread = LAWS[law]
    if name == "model":
        theta, _ = _model_effects(rng, design.design_se[cat])
    else:
        assert spread is not None
        draw: Callable[[Generator, tuple[int, ...]], np.ndarray] = (
            _standard_normal if name == "normal" else SETTING_LAWS[name]
        )
        theta = spread * float(np.median(design.design_se)) * draw(rng, (reps, k + 1))
    new = rng.integers(0, len(design.offset), reps)
    return theta[:, :k], theta[:, k] + design.offset[new], theta[:, k]


def _standard_normal(rng: Generator, shape: tuple[int, ...]) -> np.ndarray:
    return rng.standard_normal(shape)


def _covers(lower: float | None, upper: float | None, target: float) -> bool:
    return lower is not None and upper is not None and lower <= target <= upper


def combine_cell(seed: int, cls: int, index: int, k: int, design: Design, reps: int) -> np.ndarray:
    """Per law: covered, covered without the offset, and ranges not given, of ``combine``'s
    new-setting range on ``reps`` sets."""
    out = np.zeros((len(LAWS), 3), dtype=np.int64)
    for law in range(len(LAWS)):
        rng = _key(seed, 6, cls, index, k, law)
        y, se, cat = draw_sets(rng, design, reps, k)
        theta, target, plain = draw_effects(rng, design, law, cat)
        y += theta
        for r in range(reps):
            fit = predict_new_effect(y[r].tolist(), se[r].tolist())
            out[law] += (
                _covers(fit.lower, fit.upper, float(target[r])),
                _covers(fit.lower, fit.upper, float(plain[r])),
                fit.lower is None,
            )
    return out


def track_sets(
    rng: Generator, designs: list[Design], law: int, k: int, reps: int
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """``reps`` sets, each from a design drawn at random: estimates, standard errors, and
    the target with and without the offset."""
    pick = rng.integers(0, len(designs), reps)
    y, se = np.empty((reps, k)), np.empty((reps, k))
    target, plain = np.empty(reps), np.empty(reps)
    for d in np.unique(pick):
        rows = np.flatnonzero(pick == d)
        base, errors, cat = draw_sets(rng, designs[d], len(rows), k)
        theta, target[rows], plain[rows] = draw_effects(rng, designs[d], law, cat)
        y[rows], se[rows] = base + theta, errors
    return y, se, target, plain


def track_batch(y: FloatArray, se: FloatArray, target: FloatArray, plain: FloatArray) -> np.ndarray:
    """Covered, covered without the offset, and fits refused, of the next-experiment range."""
    out = np.zeros(3, dtype=np.int64)
    for r in range(len(y)):
        try:
            upcoming = fit_program_effects(y[r].tolist(), se[r].tolist()).next_effect()
        except CodedError:
            out[2] += 1
            continue
        out += (
            _covers(upcoming.lower, upcoming.upper, float(target[r])),
            _covers(upcoming.lower, upcoming.upper, float(plain[r])),
            0,
        )
    return out


# Designs


def percent_designs(
    pools: dict[int, dict[int, tuple[FloatArray, FloatArray]]], drawn: list[int]
) -> tuple[list[Design], list[dict[str, Any]]]:
    """Each drawn fixed cell, then each kind's mixed design, with its identity."""
    designs, identities = [], []
    for index in drawn:
        kind, smaller, allocation = FIXED_CELLS[index]
        n_c, n_t = _arms(FIXED_CELLS[index])
        designs.append(_percent_design(pools[KINDS.index(kind)], [(n_c, n_t)], kind))
        identities.append(
            {"design": "fixed", "kind": kind, "smaller": smaller, "allocation": allocation}
        )
    for kind, name in enumerate(KINDS):
        arms = [_arms(FIXED_CELLS[i]) for i in drawn if FIXED_CELLS[i][0] == name]
        designs.append(_percent_design(pools[kind], arms, name))
        identities.append({"design": "mixed", "kind": name})
    return designs, identities


def _percent_design(
    pools: dict[int, tuple[FloatArray, FloatArray]], arms: list[tuple[int, int]], kind: str
) -> Design:
    sizes = sorted({n for pair in arms for n in pair})
    means, rel = _stack(pools, sizes)
    categories = np.array([[sizes.index(c), sizes.index(t)] for c, t in arms])
    return Design(
        cls="percent",
        means=means,
        rel=rel,
        categories=categories,
        arms=None,
        design_se=np.sqrt(_unit_cv2(kind) * np.array([1 / c + 1 / t for c, t in arms])),
        offset=np.array([offset(*pools[c], *pools[t]) for c, t in arms]),
    )


def cuped_designs(pools: list[tuple[ArmMoments, dict[str, float]]], cls: str) -> list[Design]:
    return [
        Design(cls, None, None, None, arms, np.array([medians[cls]]), np.zeros(1))
        for arms, medians in pools
    ]


def _track_reps(law: int, fraction: int) -> int:
    return max(1, TRACK_SETS.get(LAWS[law][0], TRACK_OTHER_SETS) // fraction)


def _submit_track(
    executor: ProcessPoolExecutor,
    seed: int,
    designs: dict[str, list[Design]],
    fraction: int,
) -> dict[tuple[int, int, int], list[Future[np.ndarray]]]:
    futures: dict[tuple[int, int, int], list[Future[np.ndarray]]] = {}
    for k in K_VALUES:
        for cls, name in enumerate(CLASSES):
            for law in range(len(LAWS)):
                rng = _key(seed, 7, cls, law, k)
                y, se, target, plain = track_sets(
                    rng, designs[name], law, k, _track_reps(law, fraction)
                )
                step = TRACK_BATCH[k]
                futures[cls, law, k] = [
                    executor.submit(
                        track_batch,
                        y[i : i + step],
                        se[i : i + step],
                        target[i : i + step],
                        plain[i : i + step],
                    )
                    for i in range(0, len(y), step)
                ]
    return futures


# Report


def _law_identity(law: int) -> dict[str, Any]:
    name, spread = LAWS[law]
    return {"law": name, "spread": spread}


def _counts(covered: int, without: int, missing: int, sets: int, cls: str) -> dict[str, Any]:
    out: dict[str, Any] = {"sets": sets, "covered": covered, "not_given": missing}
    if cls == "percent":
        out["covered_without_offset"] = without
    return out


def checks(cells: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The pass rule: per class and K for ``combine``, per class over K for the track record."""
    out = []
    for name in RANGES:
        for cls in CLASSES:
            by_k = {}
            for k in sorted(K_VALUES):
                mine = [
                    c
                    for c in cells
                    if (c["range"], c["class"], c["k"]) == (name, cls, k)
                    and c["law"] in ASSUMED[name]
                ]
                by_k[k] = sum(c["sets"] for c in mine), sum(c["covered"] for c in mine)
            if name == "combine":
                out += [_check(name, cls, k, *counts, GATE) for k, counts in by_k.items()]
                continue
            sets, covered = map(sum, zip(*by_k.values(), strict=True))
            pooled = _check(name, cls, None, sets, covered, TRACK_GATE)
            clear = all(c > TRACK_SHORT for _, c in by_k.values())
            covered_by_k = {str(k): c for k, (_, c) in by_k.items()}
            out.append(
                pooled | {"covered_by_k": covered_by_k, "passed": pooled["passed"] and clear}
            )
    return out


def _check(
    name: str, cls: str, k: int | None, sets: int, covered: int, gate: float
) -> dict[str, Any]:
    bound = _lower_bound(covered, sets, TAIL)
    return {
        "range": name,
        "class": cls,
        "k": k,
        "sets": sets,
        "covered": covered,
        "lower_bound": bound,
        "threshold": gate,
        "passed": bound is not None and bound > gate,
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
    fraction = TIMING_FRACTION if args.timing else 1
    started = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as executor:
        cuped_futures = [executor.submit(cuped_arm_pool, seed, i) for i in range(len(CUPED_CELLS))]
        pool_futures = {task: executor.submit(arm_pools, seed, *task) for task in _pool_tasks()}
        pools: dict[int, dict[int, tuple[FloatArray, FloatArray]]] = {}
        for (kind, _), future in pool_futures.items():
            pools.setdefault(kind, {}).update(future.result())
        drawn, skipped = _drawn_cells(seed, pools)
        percent, identities = percent_designs(pools, drawn)
        cuped_pools = [future.result() for future in cuped_futures]
        designs = {
            "percent": percent,
            "cuped_percent": cuped_designs(cuped_pools, "cuped_percent"),
            "cuped_difference": cuped_designs(cuped_pools, "cuped_difference"),
        }
        track = _submit_track(executor, seed, designs, fraction)
        combine = {
            (cls, index, k): executor.submit(
                combine_cell,
                seed,
                cls,
                index,
                k,
                design,
                max(1, COMBINE_SETS[name] // fraction),
            )
            for k in K_VALUES
            for cls, name in enumerate(CLASSES)
            for index, design in enumerate(designs[name])
        }
        track_rows = {
            key: np.sum([f.result() for f in futures], axis=0) for key, futures in track.items()
        }
        combine_rows = {key: future.result() for key, future in combine.items()}
    wall = time.perf_counter() - started
    if args.timing:
        print(f"{wall:.0f} s with {args.workers} workers for 1/{fraction} of the sets")
        return 0
    cells = []
    for (cls, index, k), rows in combine_rows.items():
        name = CLASSES[cls]
        identity = identities[index] if name == "percent" else _cuped_identity(index)
        sets = max(1, COMBINE_SETS[name] // fraction)
        for law, (covered, without, missing) in enumerate(rows.tolist()):
            cell = {"range": "combine", "class": name, **identity, **_law_identity(law), "k": k}
            cell |= _counts(covered, without, missing, sets, name)
            if name == "percent":
                design = designs[name][index]
                cell["offset_in_se"] = float(np.mean(design.offset / design.design_se))
            cells.append(cell)
    for (cls, law, k), rows in track_rows.items():
        covered, without, missing = rows.tolist()
        name = CLASSES[cls]
        cell = {"range": "track_record", "class": name, "design": "random", **_law_identity(law)}
        cell |= {"k": k, **_counts(covered, without, missing, _track_reps(law, fraction), name)}
        cells.append(cell)
    results = checks(cells)
    passed = all(c["passed"] for c in results)
    report = {
        "campaign": "percent_new_effect",
        "seed": seed,
        "workers": args.workers,
        "wall_seconds": wall,
        "not_drawn": skipped,
        "cells": cells,
        "checks": results,
        "passed": passed,
        **_provenance(PROTOCOL),
    }
    text = json.dumps(report, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"
    args.output.write_bytes(gzip.compress(text.encode(), mtime=0))
    print(f"passed={passed} in {wall:.0f} s; {args.output}")
    return 0


def _cuped_identity(index: int) -> dict[str, Any]:
    family, rho, smaller = CUPED_CELLS[index]
    return {"design": "cuped", "family": family, "correlation": rho, "smaller": smaller}


if __name__ == "__main__":
    raise SystemExit(main())
