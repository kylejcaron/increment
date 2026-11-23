"""Verify the native additive sampling likelihood conditional on realized counts."""

from __future__ import annotations

import argparse
import json
import platform
from dataclasses import asdict
from math import sqrt
from pathlib import Path

import numpy as np
import scipy
from scipy.special import ndtr
from scipy.stats import binom, t

from calibration import historical_sampling as balanced
from calibration import replication_synthesis as native

_SEED = 2026112011
_COUNTS = ((160, 240), (200, 200), (240, 160))
_PROTOCOL = Path(__file__).with_name("protocols") / "historical_randomized_sampling.md"


def _conditional_pair(
    rng: np.random.Generator, *, nc: int, nt: int, attempts: int
) -> tuple[native.FloatArray, native.FloatArray]:
    # Work with centered errors; an additive mean shift does not change the SE.
    c_mean = rng.standard_normal(attempts) / sqrt(nc)
    t_mean = rng.standard_normal(attempts) / sqrt(nt)
    c_var = rng.chisquare(nc - 1, attempts) / (nc * (nc - 1))
    t_var = rng.chisquare(nt - 1, attempts) / (nt * (nt - 1))
    return native._sampling_pair(c_mean, t_mean, c_var, t_var, scale="difference")


def _cell(count_index: int, effect_index: int) -> balanced._CellResult:
    nc, nt = _COUNTS[count_index]
    rng = np.random.Generator(
        np.random.PCG64(np.random.SeedSequence([_SEED, count_index, effect_index]))
    )
    below = above = unavailable = 0
    for start in range(0, balanced._REPS, balanced._BATCH):
        size = min(balanced._BATCH, balanced._REPS - start)
        error, reported_se = _conditional_pair(rng, nc=nc, nt=nt, attempts=size)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            score = error / reported_se
        valid = np.isfinite(score) & np.isfinite(reported_se) & (reported_se > 0)
        below += int(np.count_nonzero(valid & (score < -balanced._CUTOFF)))
        above += int(np.count_nonzero(valid & (score > balanced._CUTOFF)))
        unavailable += size - int(np.count_nonzero(valid))
    return balanced._check_cell(below=below, above=above, unavailable=unavailable)


def main(argv: list[str] | None = None) -> int:
    """Write the conditional analytic envelope and full frozen native tail results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    minimum, maximum = _COUNTS[0]
    total = minimum + maximum
    cells = [
        {
            "n_control": nc,
            "n_treatment": nt,
            "effect": effect,
            "attempted": balanced._REPS,
            **asdict(_cell(i, j)),
        }
        for i, (nc, nt) in enumerate(_COUNTS)
        for j, effect in enumerate(balanced._EFFECTS)
    ]
    cutoff = balanced._CUTOFF
    tail_range = (float(ndtr(-cutoff)), float(t.sf(cutoff, minimum - 1)))
    digest = balanced._digest
    report = {
        "qualification_version": "historical_independent_difference_400_v1",
        "seed": _SEED,
        "total_assigned": total,
        "realized_count_range": (minimum, maximum),
        "conditional_tail_range": tail_range,
        "probability_counts_outside_domain": float(2 * binom.cdf(minimum - 1, total, 0.5)),
        "qualified": all(cell["qualified"] for cell in cells)
        and 0.04 <= tail_range[0] <= tail_range[1] <= 0.06,
        "protocol_sha256": digest(_PROTOCOL),
        "campaign_sha256": digest(Path(__file__)),
        "gate_sha256": digest(Path(balanced.__file__)),
        "generator_sha256": digest(Path(native.__file__)),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "cells": cells,
    }
    with args.output.open("x") as saved:
        saved.write(json.dumps(report, allow_nan=False, sort_keys=True, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
