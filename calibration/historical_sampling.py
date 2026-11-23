"""Measure standardized native reported-error tails on four fixed designs."""

from __future__ import annotations

import argparse
import json
import platform
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import scipy

from calibration import replication_synthesis as native
from increment.estimation.binomial_rr import clopper_pearson

_SEED = 2026112007
_SIZES = (200, 1000)
_EFFECTS = (-0.10, 0.0, 0.10)
_SCALES = ("difference", "log_ratio")
_REPS = 20_000
_BATCH = 64
_CUTOFF = 1.6448536269514722
_NONCOVERAGE = 0.05 / (2 * len(_SCALES) * len(_SIZES) * len(_EFFECTS))
_PROTOCOL = Path(__file__).with_name("protocols") / "historical_sampling.md"


@dataclass(frozen=True, slots=True)
class _CellResult:
    below: int
    above: int
    unavailable: int
    lower_tail_interval: tuple[float, float]
    upper_tail_interval: tuple[float, float]
    qualified: bool


def _check_cell(*, below: int, above: int, unavailable: int) -> _CellResult:
    lower = clopper_pearson(below, _REPS, _NONCOVERAGE)
    upper = clopper_pearson(above, _REPS, _NONCOVERAGE)
    qualified = unavailable == 0 and all(0.04 <= lo <= hi <= 0.06 for lo, hi in (lower, upper))
    return _CellResult(below, above, unavailable, lower, upper, qualified)


def _measure_cell(scale_index: int, size_index: int, effect_index: int) -> _CellResult:
    rng = np.random.Generator(
        np.random.PCG64(np.random.SeedSequence([_SEED, scale_index, size_index, effect_index]))
    )
    scale, size = _SCALES[scale_index], _SIZES[size_index]
    multiplier = np.ones(1)
    below = above = unavailable = 0
    for start in range(0, _REPS, _BATCH):
        attempts = min(_BATCH, _REPS - start)
        # These location models add the declared shift without changing the SE.
        # Work with the centered error to avoid adding and subtracting the truth.
        error, se, _ = native._draw_native(rng, scale, size, multiplier, attempts)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            standardized = error / se
        valid = (se > 0) & np.isfinite(se) & np.isfinite(standardized)
        below += int(np.count_nonzero(valid & (standardized < -_CUTOFF)))
        above += int(np.count_nonzero(valid & (standardized > _CUTOFF)))
        unavailable += attempts - int(np.count_nonzero(valid))
    return _check_cell(below=below, above=above, unavailable=unavailable)


def _digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    """Run exactly the frozen qualification protocol and write all evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    profiles = []
    for i, scale in enumerate(_SCALES):
        for j, size in enumerate(_SIZES):
            cells = [_measure_cell(i, j, k) for k in range(len(_EFFECTS))]
            profiles.append(
                {
                    "scale": scale,
                    "units_per_arm": size,
                    "qualified": all(cell.qualified for cell in cells),
                    "cells": [
                        {"effect": effect, "attempted": _REPS, **asdict(cell)}
                        for effect, cell in zip(_EFFECTS, cells, strict=True)
                    ],
                }
            )
    report = {
        "qualification_version": "historical_sampling_v1",
        "seed": _SEED,
        "protocol_sha256": _digest(_PROTOCOL),
        "campaign_sha256": _digest(Path(__file__)),
        "generator_sha256": _digest(Path(native.__file__)),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "profiles": profiles,
    }
    with args.output.open("x") as out:
        out.write(json.dumps(report, allow_nan=False, sort_keys=True, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
