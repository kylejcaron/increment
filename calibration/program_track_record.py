"""Measure the ranges a program's track record shows.

Implements ``protocols/program_track_record.md``: the plain average of the included
experiments on unit-level pools, with and without CUPED; the two-group model's average
and next-experiment range on simulated programs whose tests may be monitored and
stopped early; and the mean range ``combine`` gives on the same programs. Each unit of
work is saved as it finishes, so an interrupted run continues where it stopped.
``--dry-run`` records only wall time and memory.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import resource
import sys
import time
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass
from hashlib import sha256
from math import log, log1p, sqrt
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from numpy.random import PCG64, Generator, SeedSequence
from scipy.special import ndtri, stdtrit

from calibration.replication_synthesis import (
    ArmMoments,
    FloatArray,
    _lower_bound,
    _residual_var,
    _stream,
    _versions,
    _width_summary,
    cuped_first_stage,
)
from calibration.replication_synthesis_large_k import (
    FAMILIES,
    SelfCheckError,
    _arm,
    _compare,
    _git,
)
from calibration.replication_synthesis_large_k_addendum import SETTING_LAWS
from increment.errors import CodedError
from increment.estimation.program_effects import fit_program_effects
from increment.estimation.replication import average_of_included, fit_mean

SEED = 2026122210
DRY_SEED = 2026122211
GATE = 0.94
UNEQUAL_GATE = 0.92
ALPHA = {"average": 0.02, "model": 0.03}
K_GRID = (2, 5, 10, 30, 100, 300, 1000)
CHECKED_K = tuple(k for k in K_GRID if k >= 10)
# Smaller-arm units, and (control, treatment) multiples of it.
SIZES = (200, 500, 1_000, 2_000, 20_000)
GATE_SIZE = 2_000
ALLOCATIONS = {"1:1": (1, 1), "1:4": (1, 4), "4:1": (4, 1), "1:9": (1, 9)}
CUPED_ALLOCATIONS = ("1:1", "1:4", "1:9")
CORRELATIONS = (0.5, 0.9)
POOL_STUDIES = 50_000
AVERAGE_REPS = 200_000
MONITORED_REPS = 20_000
MODEL_REPS = 16_000
MEASURED_MODEL_REPS = 300
MODEL_BATCH = 50
DRY_AVERAGE_REPS = 2_000
DRY_MONITORED_REPS = 1_000
DRY_MODEL_REPS = 4
LOOKS = 5
THRESHOLD = 1.96
SE_RANGE = 10.0
PRIOR_SCALE = 3.0
SPREADS = (0.5, 1.0, 3.0, 10.0)
MODEL_SPREADS = (1.0, 3.0)
# (share of tests monitored, which crossing stops one).
MONITORING = ((0.0, "none"), (0.1, "either"), (0.1, "win"), (0.3, "either"), (0.3, "win"))
UNIT_CHUNK = 4_000_000
ROW_BUDGET = 2_000_000
PROGRAM_BUDGET = 400_000
SELF_CHECK_REPS = 2
MAX_REPORT_BYTES = 1_000_000
PROTOCOL = Path(__file__).with_name("protocols") / "program_track_record.md"
_ROOT = Path(__file__).resolve().parents[1]
_THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
_Z = float(-ndtri(0.025))
_POSITIVE = float(ndtri(0.2))
_FRACTION = np.arange(1, LOOKS + 1) / LOOKS


def _normal(rng: Generator, shape: tuple[int, ...]) -> np.ndarray:
    return rng.standard_normal(shape)


# Mean-zero, variance-one laws of the true effects; "zero" makes every effect zero.
LAWS: dict[str, Callable[[Generator, tuple[int, ...]], np.ndarray]] = {
    "normal": _normal,
    **SETTING_LAWS,
}


@dataclass(frozen=True)
class PoolCell:
    """One kind of experiment: its estimate, outcome family and arm sizes."""

    method: str
    correlation: float | None
    family: str
    allocation: str
    smaller_arm: int

    @property
    def arms(self) -> tuple[int, int]:
        control, treatment = ALLOCATIONS[self.allocation]
        return control * self.smaller_arm, treatment * self.smaller_arm

    @property
    def kind(self) -> str:
        """What a check of this cell decides from K = 10 on."""
        if self.method == "cuped" and self.allocation != "1:1":
            return "cuped_unequal"
        return "gate" if self.smaller_arm >= GATE_SIZE else "small_group"

    def identity(self) -> dict[str, Any]:
        n_c, n_t = self.arms
        return {
            "method": self.method,
            "correlation": self.correlation,
            "family": self.family,
            "allocation": self.allocation,
            "smaller_arm": self.smaller_arm,
            "control": n_c,
            "treatment": n_t,
        }


POOL_CELLS = tuple(
    [
        PoolCell("unadjusted", None, family, allocation, size)
        for family in FAMILIES
        for allocation in ALLOCATIONS
        for size in SIZES
    ]
    + [
        PoolCell("cuped", rho, family, allocation, size)
        for rho in CORRELATIONS
        for family in FAMILIES
        for allocation in CUPED_ALLOCATIONS
        for size in SIZES
    ]
)
# (law, spread) of the monitored programs; spread is in median standard errors.
PROGRAMS = (
    ("zero", 0.0),
    *((law, spread) for law in LAWS for spread in SPREADS),
    ("model", None),
)


@dataclass(frozen=True)
class ModelCell:
    """Programs fitted by the two-group model."""

    law: str
    spread: float | None
    share: float
    rule: str
    kind: str
    reps: int
    k_values: tuple[int, ...]

    def identity(self) -> dict[str, Any]:
        return {"law": self.law, "spread": self.spread, "share": self.share, "rule": self.rule}


MODEL_CELLS = (
    ModelCell("model", None, 0.3, "win", "gate", MODEL_REPS, K_GRID),
    *(
        ModelCell("model", None, share, rule, "measured", MEASURED_MODEL_REPS, CHECKED_K)
        for share, rule in MONITORING[1:4]
    ),
    *(
        ModelCell(law, spread, 0.3, "win", "measured", MEASURED_MODEL_REPS, CHECKED_K)
        for law in LAWS
        for spread in MODEL_SPREADS
    ),
)
MODEL_CLASSES = ("average", "next", "plain", "combine_listed", "combine_population")
MONITORED_CLASSES = ("plain", "combine_listed", "combine_population")


def _key(seed: int, tag: int, *index: int) -> Generator:
    """The generator of stream ``tag`` at ``index``; every key has the same length."""
    return Generator(PCG64(SeedSequence([seed, tag, *index, *([0] * (4 - len(index)))])))


def _spawned(seed: int, tag: int, index: tuple[int, ...], batches: int) -> list[Generator]:
    return _stream([seed, tag, *index, *([0] * (4 - len(index)))], batches)


def _batches(k: int, reps: int, budget: int) -> list[int]:
    rows = max(64, budget // k)
    return [min(rows, reps - start) for start in range(0, reps, rows)]


# Pools


def _marginal(z: FloatArray, family: str) -> FloatArray:
    """The large-K family's outcomes from standard Normals ``z``, in place."""
    if family == "normal":
        z += 10.0
        return z
    log_var = log1p((1.0 if family == "lognormal_cv1" else 3.0) ** 2)
    z *= sqrt(log_var)
    z += log(10.0) - 0.5 * log_var
    return np.exp(z, out=z)


def _correlated(
    rng: Generator, rho: float, shape: tuple[int, int]
) -> tuple[FloatArray, FloatArray]:
    first = rng.standard_normal(shape)
    second = rng.standard_normal(shape)
    second *= sqrt(1.0 - rho * rho)
    second += rho * first
    return first, second


def _paired_units(
    rng: Generator, family: str, rho: float, shape: tuple[int, int]
) -> tuple[FloatArray, FloatArray]:
    """Pre-period covariate and outcome of each unit, both of the family's law, joined by
    a Gaussian copula of correlation ``rho``; zero-inflated zeros are joined the same way."""
    zx, zy = _correlated(rng, rho, shape)
    x, y = _marginal(zx, family), _marginal(zy, family)
    if family == "zero_inflated_cv3":
        wx, wy = _correlated(rng, rho, shape)
        x[wx >= _POSITIVE] = 0.0
        y[wy >= _POSITIVE] = 0.0
    return x, y


def _moments(x: FloatArray, y: FloatArray) -> ArmMoments:
    x_bar, y_bar = x.mean(axis=1), y.mean(axis=1)
    x -= x_bar[:, None]
    y -= y_bar[:, None]
    return ArmMoments(
        np.full(len(x), float(x.shape[1])),
        x_bar,
        y_bar,
        np.einsum("ij,ij->i", x, x),
        np.einsum("ij,ij->i", x, y),
        np.einsum("ij,ij->i", y, y),
    )


def _welch_df(part_c: FloatArray, n_c: int, part_t: FloatArray, n_t: int) -> FloatArray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return (part_c + part_t) ** 2 / (part_c**2 / (n_c - 1) + part_t**2 / (n_t - 1))


def _cuped(control: ArmMoments, treat: ArmMoments) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Production's CUPED estimate and SE, with Welch degrees of freedom of the arms'
    adjusted variance parts."""
    y, se = cuped_first_stage(control, treat, scale="difference")
    with np.errstate(divide="ignore", invalid="ignore"):
        covariance = np.zeros_like(control.n)
        weight = np.zeros_like(control.n)
        for arm in (control, treat):
            var_x = arm.s_xx / (arm.n - 1)
            covariance += np.where(var_x > 0, arm.s_xy / (arm.n - 1) / arm.n, 0.0)
            weight += np.where(var_x > 0, var_x / arm.n, 0.0)
        slope = covariance / weight
    part_c = _residual_var(control, slope) / control.n
    part_t = _residual_var(treat, slope) / treat.n
    if not np.allclose(np.sqrt(part_c + part_t), se, rtol=1e-12, atol=0.0, equal_nan=True):
        raise SelfCheckError("CUPED variance parts differ from production's standard error")
    return y, se, _welch_df(part_c, int(control.n[0]), part_t, int(treat.n[0]))


def build_pool(seed: int, index: int) -> dict[str, Any]:
    """The cell's ``POOL_STUDIES`` estimates of true effect zero, recentred on their bias.

    An unadjusted estimate is unbiased, so its pool is centred on zero. A CUPED pool is
    centred on its bias, estimated with the unadjusted estimate and the covariate
    difference of the same units as control variates (both of exact mean zero).
    """
    cell = POOL_CELLS[index]
    rng = _key(seed, 0, index)
    n_c, n_t = cell.arms
    y, se, df = (np.empty(POOL_STUDIES) for _ in range(3))
    variates = np.zeros((POOL_STUDIES, 2))
    rows = max(1, UNIT_CHUNK // max(n_c, n_t))
    for start in range(0, POOL_STUDIES, rows):
        part = slice(start, min(POOL_STUDIES, start + rows))
        size = part.stop - start
        if cell.correlation is None:
            c_mean, c_var = _arm(rng, cell.family, size, n_c)
            t_mean, t_var = _arm(rng, cell.family, size, n_t)
            y[part], se[part] = t_mean - c_mean, np.sqrt(c_var + t_var)
            df[part] = _welch_df(c_var, n_c, t_var, n_t)
        else:
            control = _moments(*_paired_units(rng, cell.family, cell.correlation, (size, n_c)))
            treat = _moments(*_paired_units(rng, cell.family, cell.correlation, (size, n_t)))
            y[part], se[part], df[part] = _cuped(control, treat)
            variates[part, 0] = treat.y_bar - control.y_bar
            variates[part, 1] = treat.x_bar - control.x_bar
    valid = np.isfinite(y) & np.isfinite(se) & (se > 0) & np.isfinite(df)
    y, se, df, variates = y[valid], se[valid], df[valid], variates[valid]
    bias = 0.0
    if cell.correlation is not None:
        centred = variates - variates.mean(axis=0)
        slope = np.linalg.lstsq(centred, y - y.mean(), rcond=None)[0]
        bias = float(y.mean() - variates.mean(axis=0) @ slope)
    return {
        "y": y - y.mean() + bias,
        "se": se,
        "df": df,
        "bias": bias,
        "excluded": int(POOL_STUDIES - valid.sum()),
    }


def _pool_summary(pool: dict[str, Any]) -> dict[str, Any]:
    y, se, df = pool["y"], pool["se"], pool["df"]
    median_se = float(np.median(se))
    single = int(np.count_nonzero(np.abs(y) <= -stdtrit(df, 0.025) * se))
    return {
        "studies": len(y),
        "excluded": pool["excluded"],
        "bias": pool["bias"],
        "bias_in_median_se": pool["bias"] / median_se,
        "median_se": median_se,
        "rms_se": float(np.sqrt(np.mean(se * se))),
        "sd": float(y.std(ddof=1)),
        "single_test_covered": single,
        "single_test_coverage": single / len(y),
    }


# Intervals


def _plain_bounds(
    y: FloatArray, se: FloatArray, df: FloatArray | None = None
) -> tuple[FloatArray, FloatArray]:
    """``average_of_included`` on each row: the equal-weight mean, ``sqrt(sum se^2) / K``,
    and a Satterthwaite t (a Normal without degrees of freedom)."""
    k = y.shape[1]
    v = se * se
    point = y.mean(axis=1)
    scale = np.sqrt(v.sum(axis=1)) / k
    if df is None:
        critical: float | FloatArray = _Z
    else:
        share = v / v.max(axis=1, keepdims=True)
        critical = -stdtrit(share.sum(axis=1) ** 2 / (share * share / df).sum(axis=1), 0.025)
    return point - critical * scale, point + critical * scale


def _combine_bounds(y: FloatArray, se: FloatArray) -> tuple[FloatArray, FloatArray]:
    """``fit_mean(model="exchangeable")`` on each row, as ``combine`` reports its mean."""
    k = y.shape[1]
    point = y.mean(axis=1)
    scale = np.maximum(y.std(axis=1, ddof=1) / sqrt(k), np.sqrt((se * se).sum(axis=1)) / k)
    critical = -stdtrit(k - 1, 0.025)
    return point - critical * scale, point + critical * scale


class _Tally:
    """Coverage count, widths and estimate errors of one class in one cell."""

    def __init__(self) -> None:
        self.covered = 0
        self.widths: list[FloatArray] = []
        self.errors: list[FloatArray] = []

    def add(
        self,
        bounds: tuple[FloatArray, FloatArray],
        target: float | FloatArray,
        errors: FloatArray | None = None,
    ) -> None:
        lower, upper = bounds
        available = np.isfinite(lower) & np.isfinite(upper) & (upper > lower)
        self.covered += int(np.count_nonzero(available & (lower <= target) & (target <= upper)))
        self.widths.append(np.where(available, upper - lower, np.nan))
        if errors is not None:
            self.errors.append(errors)

    def summary(self, reps: int) -> dict[str, Any]:
        result = {
            "reps": reps,
            "covered": self.covered,
            "coverage": self.covered / reps,
            **_width_summary(np.concatenate(self.widths).astype(np.float32)),
        }
        if self.errors:
            errors = np.concatenate(self.errors)
            result |= {
                "mean_bias": float(errors.mean()),
                "empirical_mean_sd": float(errors.std(ddof=1)),
            }
        return result

    def raw(self) -> dict[str, Any]:
        widths = np.concatenate(self.widths)
        return {
            "covered": self.covered,
            "widths": [float(w) if np.isfinite(w) else None for w in widths],
        }


def _check_plain(label: str, y: FloatArray, se: FloatArray, df: FloatArray | None) -> float:
    rows = range(len(y))
    fits = [
        average_of_included(
            y[r].tolist(), se[r].tolist(), [None] * y.shape[1] if df is None else df[r].tolist()
        )
        for r in rows
    ]
    return _compare(label, _plain_bounds(y, se, df), ((f.lower, f.upper) for f in fits))


def _check_combine(label: str, y: FloatArray, se: FloatArray) -> float:
    fits = [fit_mean(y[r].tolist(), se[r].tolist(), model="exchangeable") for r in range(len(y))]
    return _compare(label, _combine_bounds(y, se), ((f.lower, f.upper) for f in fits))


# The plain average on pools


def _resample(
    rng: Generator, pool: dict[str, Any], rows: int, k: int
) -> tuple[FloatArray, FloatArray, FloatArray]:
    index = rng.integers(0, len(pool["y"]), (rows, k))
    return pool["y"][index], pool["se"][index], pool["df"][index]


def average_unit(seed: int, index: int, k_index: int, reps: int, pool: dict[str, Any]) -> dict:
    """The plain average's coverage of zero on one pool at one K, after its self-check."""
    k = K_GRID[k_index]
    y, se, df = _resample(_key(seed, 4, 0, index, k_index), pool, SELF_CHECK_REPS, k)
    worst = _check_plain(f"pool {index} K={k}", y, se, df)
    tally = _Tally()
    batches = _batches(k, reps, ROW_BUDGET)
    for rows, rng in zip(batches, _spawned(seed, 1, (index, k_index), len(batches)), strict=True):
        y, se, df = _resample(rng, pool, rows, k)
        tally.add(_plain_bounds(y, se, df), 0.0, y.mean(axis=1))
    return {**tally.summary(reps), "self_check_discrepancy": worst}


# Programs whose tests may be monitored


class Programs(NamedTuple):
    y: FloatArray
    se: FloatArray
    listed: FloatArray
    new: FloatArray
    population: FloatArray
    stopped: int


def _model_effects(rng: Generator, se_full: FloatArray) -> tuple[FloatArray, FloatArray]:
    """True effects of the K tests and a new one, drawn from the two-group model with
    hyperparameters from its prior at ``a = 3 median(se)`` of the planned SEs."""
    rows, k = se_full.shape
    a = PRIOR_SCALE * np.median(se_full, axis=1)
    mu = a * rng.standard_normal(rows)
    narrow, wide = np.sort(np.abs(a[:, None] * rng.standard_normal((rows, 2))), axis=1).T
    p = rng.uniform(0.0, 0.5, rows)
    big = rng.random((rows, k + 1)) < p[:, None]
    sd = np.where(big, wide[:, None], narrow[:, None])
    return mu[:, None] + sd * rng.standard_normal((rows, k + 1)), mu


def simulate_programs(
    rng: Generator, law: str, spread: float | None, share: float, rule: str, rows: int, k: int
) -> Programs:
    """Estimates and SEs of ``rows`` programs of K tests at their stopping look.

    A test's full-length SE is log-uniform over a factor ``SE_RANGE`` around 1. Its
    estimate at look j of ``LOOKS`` equally spaced looks is its true effect plus a
    Brownian path; a monitored test stops at the first earlier look whose z crosses
    ``THRESHOLD`` (either way, or only upward for "win").
    """
    se_full = np.exp((rng.random((rows, k)) - 0.5) * log(SE_RANGE))
    if law == "model":
        theta, population = _model_effects(rng, se_full)
    elif law == "zero":
        theta, population = np.zeros((rows, k + 1)), np.zeros(rows)
    else:
        assert spread is not None
        theta, population = spread * LAWS[law](rng, (rows, k + 1)), np.zeros(rows)
    path = np.cumsum(rng.standard_normal((rows, k, LOOKS)), axis=2) / sqrt(LOOKS)
    monitored = rng.random((rows, k)) < share
    look_se = se_full[..., None] / np.sqrt(_FRACTION)
    estimate = theta[:, :k, None] + se_full[..., None] * path / _FRACTION
    z = estimate[..., :-1] / look_se[..., :-1]
    crossed = z > THRESHOLD if rule == "win" else np.abs(z) > THRESHOLD
    stop = np.where(monitored & crossed.any(axis=2), crossed.argmax(axis=2), LOOKS - 1)
    return Programs(
        y=np.take_along_axis(estimate, stop[..., None], axis=2)[..., 0],
        se=np.take_along_axis(look_se, stop[..., None], axis=2)[..., 0],
        listed=theta[:, :k].mean(axis=1),
        new=theta[:, k],
        population=population,
        stopped=int(np.count_nonzero(stop < LOOKS - 1)),
    )


def monitored_unit(seed: int, program: int, config: int, k_index: int, reps: int) -> dict:
    """The plain average and ``combine``'s mean on monitored programs, after the self-check."""
    k = K_GRID[k_index]
    law, spread = PROGRAMS[program]
    share, rule = MONITORING[config]
    check = simulate_programs(
        _key(seed, 4, 1, program, config, k_index), law, spread, share, rule, SELF_CHECK_REPS, k
    )
    label = f"{law} spread={spread} monitoring={share}/{rule} K={k}"
    worst = max(
        _check_plain(label, check.y, check.se, None), _check_combine(label, check.y, check.se)
    )
    tallies = {name: _Tally() for name in MONITORED_CLASSES}
    stopped = 0
    batches = _batches(k, reps, PROGRAM_BUDGET)
    streams = _spawned(seed, 2, (program, config, k_index), len(batches))
    for rows, rng in zip(batches, streams, strict=True):
        p = simulate_programs(rng, law, spread, share, rule, rows, k)
        combine = _combine_bounds(p.y, p.se)
        tallies["plain"].add(_plain_bounds(p.y, p.se), p.listed, p.y.mean(axis=1) - p.listed)
        tallies["combine_listed"].add(combine, p.listed)
        tallies["combine_population"].add(combine, p.population)
        stopped += p.stopped
    return {
        "classes": {name: tally.summary(reps) for name, tally in tallies.items()},
        "stopped_share": stopped / (reps * k),
        "self_check_discrepancy": worst,
    }


def model_unit(seed: int, cell_index: int, k_index: int, batch: int, reps: int) -> dict:
    """One batch of programs fitted by the two-group model, with the plain average and
    ``combine``'s mean on the same programs."""
    cell = MODEL_CELLS[cell_index]
    k = K_GRID[k_index]
    rng = _key(seed, 3, cell_index, k_index, batch)
    p = simulate_programs(rng, cell.law, cell.spread, cell.share, cell.rule, reps, k)
    average, following = np.full((2, reps), np.nan), np.full((2, reps), np.nan)
    for r in range(reps):
        try:
            fit = fit_program_effects(p.y[r].tolist(), p.se[r].tolist())
            mean, upcoming = fit.average_effect(), fit.next_effect()
        except CodedError:
            continue
        average[:, r] = mean.lower, mean.upper
        following[:, r] = upcoming.lower, upcoming.upper
    combine = _combine_bounds(p.y, p.se)
    targets = {
        "average": ((average[0], average[1]), p.listed),
        "next": ((following[0], following[1]), p.new),
        "plain": (_plain_bounds(p.y, p.se), p.listed),
        "combine_listed": (combine, p.listed),
        "combine_population": (combine, p.population),
    }
    result: dict[str, Any] = {"stopped": p.stopped}
    for name, (bounds, target) in targets.items():
        tally = _Tally()
        tally.add(bounds, target)
        result[name] = tally.raw()
    return result


# Units of work


@dataclass(frozen=True)
class Unit:
    name: str
    part: str
    args: tuple[int, int, int]
    reps: int
    priority: float
    needs: str | None = None


def plan(*, dry_run: bool) -> list[Unit]:
    """Every unit of work, in a fixed order."""
    units = []
    for index, cell in enumerate(POOL_CELLS):
        n_c, n_t = cell.arms
        cost = (n_c + n_t) * (2.0 if cell.correlation is None else 6.0)
        units.append(Unit(f"pool-{index}", "pool", (index, 0, 0), POOL_STUDIES, 1e12 + cost))
        reps = DRY_AVERAGE_REPS if dry_run else AVERAGE_REPS
        for k_index in range(len(K_GRID)):
            units.append(
                Unit(
                    f"average-{index}-{k_index}",
                    "average",
                    (index, k_index, 0),
                    reps,
                    0.0,
                    needs=f"pool-{index}",
                )
            )
    for index in range(len(PROGRAMS)):
        for config in range(len(MONITORING)):
            for k_index, k in enumerate(K_GRID):
                reps = DRY_MONITORED_REPS if dry_run else MONITORED_REPS
                units.append(
                    Unit(
                        f"monitored-{index}-{config}-{k_index}",
                        "monitored",
                        (index, config, k_index),
                        reps,
                        float(k),
                    )
                )
    for index, cell in enumerate(MODEL_CELLS):
        for k in cell.k_values:
            k_index = K_GRID.index(k)
            batches = 1 if dry_run else cell.reps // MODEL_BATCH
            size = DRY_MODEL_REPS if dry_run else MODEL_BATCH
            for batch in range(batches):
                units.append(
                    Unit(
                        f"model-{index}-{k_index}-{batch}",
                        "model",
                        (index, k_index, batch),
                        size,
                        1e6 * k,
                    )
                )
    return units


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, allow_nan=False, sort_keys=True))
    temporary.replace(path)


def _max_rss_bytes() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def _work(unit: Unit, seed: int, work: str, *, dry_run: bool) -> dict[str, Any]:
    """Run one unit in a worker; a dry run keeps only its time and memory."""
    started = time.perf_counter()
    directory = Path(work)
    first, second, third = unit.args
    result: dict[str, Any]
    if unit.part == "pool":
        pool = build_pool(seed, first)
        target = directory / "pools" / f"{unit.name}.npz"
        with open(target.with_suffix(".tmp"), "wb") as handle:
            np.savez(handle, **{name: pool[name] for name in ("y", "se", "df")})
        target.with_suffix(".tmp").replace(target)
        result = {} if dry_run else {"pool": _pool_summary(pool)}
    elif unit.part == "average":
        assert unit.needs is not None
        with np.load(directory / "pools" / f"{unit.needs}.npz") as stored:
            pool = {name: stored[name] for name in ("y", "se", "df")}
        result = average_unit(seed, first, second, unit.reps, pool)
    elif unit.part == "monitored":
        result = monitored_unit(seed, first, second, third, unit.reps)
    else:
        result = model_unit(seed, first, second, third, unit.reps)
    resources = {"seconds": time.perf_counter() - started, "max_rss_bytes": _max_rss_bytes()}
    return resources if dry_run else {**result, **resources}


def execute(units: list[Unit], work: Path, *, seed: int, dry_run: bool, workers: int) -> None:
    """Run every unit without a saved result, ``workers`` at a time, saving each result."""
    (work / "pools").mkdir(parents=True, exist_ok=True)
    (work / "units").mkdir(parents=True, exist_ok=True)
    done = {path.stem for path in (work / "units").glob("*.json")}
    pending = [unit for unit in units if unit.name not in done]
    for name in _THREADS:
        os.environ.setdefault(name, "1")
    with ProcessPoolExecutor(max_workers=workers) as executor:
        running: dict[Future[dict[str, Any]], Unit] = {}
        while pending or running:
            ready = sorted(
                (u for u in pending if u.needs is None or u.needs in done),
                key=lambda u: -u.priority,
            )
            for unit in ready[: max(0, 2 * workers - len(running))]:
                pending.remove(unit)
                future = executor.submit(_work, unit, seed, str(work), dry_run=dry_run)
                running[future] = unit
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in finished:
                unit = running.pop(future)
                _save_json(work / "units" / f"{unit.name}.json", future.result())
                done.add(unit.name)


# Report


def _load(work: Path, name: str) -> dict[str, Any]:
    return json.loads((work / "units" / f"{name}.json").read_text())


def _decide(record: dict[str, Any], kind: str, tails: dict[str, float]) -> dict[str, Any]:
    threshold = UNEQUAL_GATE if kind == "cuped_unequal" else GATE
    lower = _lower_bound(record["covered"], record["reps"], tails[record["part"]])
    passed = lower is not None and lower > threshold
    return {**record, "kind": kind, "lower_bound": lower, "threshold": threshold, "passed": passed}


def _checked_counts() -> dict[str, int]:
    gate_cell = MODEL_CELLS[0]
    next_checks = len(gate_cell.k_values)
    average_checks = sum(k >= CHECKED_K[0] for k in gate_cell.k_values)
    return {"average": len(POOL_CELLS) * len(CHECKED_K), "model": next_checks + average_checks}


def _width_fields(raw: list[dict[str, Any]]) -> dict[str, Any]:
    widths = np.array([np.nan if w is None else w for r in raw for w in r["widths"]])
    return _width_summary(widths.astype(np.float32))


def verdict(checks: list[dict[str, Any]]) -> dict[str, Any]:
    """The protocol's rule: gate checks, the small-group limit and the unequal CUPED limit."""
    failing = [
        {key: c.get(key) for key in ("part", "class", "family", "allocation", "smaller_arm", "k")}
        for c in checks
        if c["kind"] == "gate" and not c["passed"]
    ]
    level = [c for c in checks if c["part"] == "average" and c["kind"] in ("gate", "small_group")]
    small_group = next(
        (
            size
            for size in SIZES[: SIZES.index(GATE_SIZE) + 1]
            if all(c["passed"] for c in level if c["smaller_arm"] >= size)
        ),
        None,
    )
    unequal = [c for c in checks if c["kind"] == "cuped_unequal"]
    limit = 0
    for k in CHECKED_K:
        if not all(c["passed"] for c in unequal if c["k"] == k):
            break
        limit = k
    return {
        "passed": not failing,
        "failing": failing,
        "small_group": small_group,
        "cuped_unequal_limit": limit,
    }


def assemble(work: Path) -> dict[str, Any]:
    """Checks, measured cells, pool summaries and the verdict from the saved units."""
    counts = _checked_counts()
    tails = {part: ALPHA[part] / count for part, count in counts.items()}
    checks: list[dict[str, Any]] = []
    measured: list[dict[str, Any]] = []
    pools = []
    for index, cell in enumerate(POOL_CELLS):
        summary = _load(work, f"pool-{index}")["pool"]
        pools.append({**cell.identity(), **summary})
        for k_index, k in enumerate(K_GRID):
            unit = _load(work, f"average-{index}-{k_index}")
            record = {
                "part": "average",
                "class": "plain",
                **cell.identity(),
                "k": k,
                "single_test_coverage": summary["single_test_coverage"],
                **{key: unit[key] for key in unit if key not in ("seconds", "max_rss_bytes")},
            }
            if k >= CHECKED_K[0]:
                checks.append(_decide(record, cell.kind, tails))
            else:
                measured.append({**record, "kind": "measured"})
    for index, (law, spread) in enumerate(PROGRAMS):
        for config, (share, rule) in enumerate(MONITORING):
            for k_index, k in enumerate(K_GRID):
                unit = _load(work, f"monitored-{index}-{config}-{k_index}")
                identity = {"law": law, "spread": spread, "share": share, "rule": rule, "k": k}
                for name, summary in unit["classes"].items():
                    measured.append(
                        {
                            "part": "monitored",
                            "class": name,
                            "kind": "measured",
                            **identity,
                            **summary,
                            "stopped_share": unit["stopped_share"],
                        }
                    )
    for index, cell in enumerate(MODEL_CELLS):
        for k in cell.k_values:
            k_index = K_GRID.index(k)
            batches = [
                _load(work, f"model-{index}-{k_index}-{b}") for b in range(cell.reps // MODEL_BATCH)
            ]
            stopped = sum(b["stopped"] for b in batches) / (cell.reps * k)
            for name in MODEL_CLASSES:
                raw = [b[name] for b in batches]
                covered = sum(r["covered"] for r in raw)
                record = {
                    "part": "model",
                    "class": name,
                    **cell.identity(),
                    "k": k,
                    "reps": cell.reps,
                    "covered": covered,
                    "coverage": covered / cell.reps,
                    **_width_fields(raw),
                    "stopped_share": stopped,
                }
                gated = cell.kind == "gate" and (
                    name == "next" or (name == "average" and k >= CHECKED_K[0])
                )
                if gated:
                    checks.append(_decide(record, "gate", tails))
                else:
                    measured.append({**record, "kind": "measured"})
    assert {part: sum(c["part"] == part for c in checks) for part in counts} == counts
    return {
        "checks": checks,
        "measured": measured,
        "pools": pools,
        "tails": tails,
        "verdict": verdict(checks),
    }


def _resources(work: Path, units: list[Unit]) -> dict[str, Any]:
    saved = [_load(work, unit.name) for unit in units]
    return {
        "core_seconds": {
            part: sum(s["seconds"] for s, u in zip(saved, units, strict=True) if u.part == part)
            for part in ("pool", "average", "monitored", "model")
        },
        "max_worker_rss_bytes": max(s["max_rss_bytes"] for s in saved),
    }


def projection(work: Path, units: list[Unit], workers: int) -> dict[str, Any]:
    """Full-run core and wall hours from the dry run's units, at today's model speed and
    at two and four times it."""
    full = {unit.name: unit for unit in plan(dry_run=False)}
    seconds = {"pool": 0.0, "average": 0.0, "monitored": 0.0, "model": 0.0}
    per_fit: dict[str, list[float]] = {}
    for unit in units:
        spent = _load(work, unit.name)["seconds"]
        if unit.part == "model":
            cell, k_index, _ = unit.args
            planned = MODEL_CELLS[cell].reps
            per_fit.setdefault(str(K_GRID[k_index]), []).append(spent / unit.reps)
            seconds["model"] += spent / unit.reps * planned
        else:
            seconds[unit.part] += spent * full[unit.name].reps / unit.reps
    fixed = seconds["pool"] + seconds["average"] + seconds["monitored"]
    return {
        "projected_core_seconds": seconds,
        "seconds_per_model_replicate": {k: float(np.mean(v)) for k, v in per_fit.items()},
        "projected_wall_hours": {
            f"model_{speed}x": (fixed + seconds["model"] / speed) / workers / 3600
            for speed in (1, 2, 4)
        },
    }


def _require_committed_protocol(protocol: Path = PROTOCOL) -> None:
    path = str(protocol.relative_to(_ROOT))
    tracked = _git("ls-files", "--error-unmatch", path).returncode == 0
    if not tracked or _git("diff", "--quiet", "HEAD", "--", path).returncode != 0:
        raise SystemExit(f"Commit {path} unchanged before the full run.")


def _provenance(protocol: Path = PROTOCOL) -> dict[str, Any]:
    path = str(protocol.relative_to(_ROOT))
    return {
        "git_commit": _git("rev-parse", "HEAD").stdout.strip(),
        "git_dirty": bool(_git("status", "--porcelain").stdout.strip()),
        "protocol_commit": _git("log", "-1", "--format=%H", "--", path).stdout.strip(),
        "protocol_sha256": sha256(protocol.read_bytes()).hexdigest(),
        "versions": {**_versions(), "platform": sys.platform},
    }


def _claim(work: Path, *, seed: int, dry_run: bool) -> None:
    """Refuse to continue a work directory started with another seed, mode or protocol."""
    identity = {
        "campaign": "program_track_record",
        "seed": seed,
        "dry_run": dry_run,
        "protocol_sha256": None if dry_run else sha256(PROTOCOL.read_bytes()).hexdigest(),
    }
    marker = work / "run.json"
    if marker.exists():
        if json.loads(marker.read_text()) != identity:
            raise SystemExit(f"{work} belongs to another run; use a new work directory.")
        return
    work.mkdir(parents=True, exist_ok=True)
    _save_json(marker, identity)


def main(argv: list[str] | None = None) -> int:
    """Run the dry run or the campaign, continuing any saved units, and save its record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    if not args.dry_run:
        _require_committed_protocol()
    seed = DRY_SEED if args.dry_run else SEED
    _claim(args.work_dir, seed=seed, dry_run=args.dry_run)
    units = plan(dry_run=args.dry_run)
    started = time.perf_counter()
    execute(units, args.work_dir, seed=seed, dry_run=args.dry_run, workers=args.workers)
    wall = time.perf_counter() - started
    resources = {**_resources(args.work_dir, units), "wall_seconds_this_session": wall}
    header = {"campaign": "program_track_record", "seed": seed, "workers": args.workers}
    if args.dry_run:
        report: dict[str, Any] = {
            **header,
            "mode": "dry_run",
            **resources,
            **projection(args.work_dir, units, args.workers),
            **_provenance(),
        }
        args.output.write_text(json.dumps(report, allow_nan=False, sort_keys=True, indent=1))
        hours = report["projected_wall_hours"]["model_1x"]
        print(f"Dry run written to {args.output}; projected full run {hours:.2f} h")
        return 0
    assembled = assemble(args.work_dir)
    report = {**header, "mode": "confirming", **assembled, **resources, **_provenance()}
    payload = json.dumps(report, allow_nan=False, sort_keys=True, separators=(",", ":"))
    data = gzip.compress((payload + "\n").encode(), mtime=0)
    if len(data) >= MAX_REPORT_BYTES:
        raise SystemExit(
            f"Report is {len(data):,} bytes, over the {MAX_REPORT_BYTES:,}-byte limit."
        )
    args.output.write_bytes(data)
    print(f"Wrote {len(assembled['checks'])} checks to {args.output}: {assembled['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
