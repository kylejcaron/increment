"""Measure the track record's average as the share of monitored tests grows.

The programs, looks and averages are those of ``program_track_record_check.py``, at 10%,
50% and 100% monitored. Measured only: it sets no pass rule. It supports the caution a
track record gives when ``m`` monitored tests in a set of ``K`` have ``m^2 > 50 K``.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from calibration.program_track_record_check import (
    _THREADS,
    PROGRAMS,
    _provenance,
    _summarize,
    monitored_programs,
)

SEED = 2026122320
SHARES = (0.1, 0.5, 1.0)
REPS = {500: 50, 100: 200, 30: 200, 10: 300}
BATCH = 10


def main(argv: list[str] | None = None) -> int:
    """Run every cell and save its coverage, bias and width."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    for name in _THREADS:
        os.environ.setdefault(name, "1")
    with ProcessPoolExecutor(args.workers) as executor:
        futures = {
            (k, i, p): [
                executor.submit(monitored_programs, SEED + i, p, k, start, BATCH, share)
                for start in range(0, reps, BATCH)
            ]
            for k, reps in REPS.items()
            for i, share in enumerate(SHARES)
            for p in range(len(PROGRAMS))
        }
        cells = []
        for (k, i, p), batches in futures.items():
            law, spread, rule = PROGRAMS[p]
            rows = np.array([row for batch in batches for row in batch.result()])
            identity = {"k": k, "share": SHARES[i], "law": law, "spread": spread, "rule": rule}
            cells.append(identity | _summarize(rows))
    report = {
        "campaign": "program_track_record_share",
        "seed": SEED,
        "cells": cells,
        **{k: v for k, v in _provenance().items() if not k.startswith("protocol")},
    }
    args.output.write_text(json.dumps(report, allow_nan=False, sort_keys=True, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
