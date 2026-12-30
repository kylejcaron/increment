"""How often the pooled interval of a long-term metric's segments holds the true lift.

Normal inputs; an index fitted on 500, 2,000 or 5,000 past users; an experiment of 20,000 users in
four segments that share one true lift. Prints the rates of holding the truth for the pooled
interval of `incr.heterogeneity.test` and for each segment's own interval, with one standard error
of the simulation, and the median width of the pooled interval.

`uv run python scripts/simulate_pooled_segments.py [--runs 5000] [--seed 0] [--jobs 6]`
Progress goes to stderr; the table to stdout.
"""

import argparse
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor

os.environ.update(
    dict.fromkeys(
        ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"),
        "1",
    ),
    POLARS_MAX_THREADS="1",
)

import numpy as np
import polars as pl

import increment as incr
from increment.heterogeneity.answers import Difference

HISTORIES = (500, 2_000, 5_000)
USERS, SEGMENTS = 20_000, 4
E1, E2 = 0.10, 0.05  # what treatment does to the two inputs
TRUE_LIFT = (2.0 * E1 + 1.5 * E2) / 8.0  # the outcome's difference over control's mean, 8

Cell = tuple[int, int | None, list[int], float]  # history, pooled hit, segment hits, width


class Tally:
    """What the runs at one history have seen so far."""

    def __init__(self) -> None:
        self.holds: list[int] = []
        self.own: list[int] = []
        self.width: list[float] = []
        self.missing = 0


def _users(rng: np.random.Generator, n: int, treated: np.ndarray) -> pl.DataFrame:
    """Inputs s1, s2 and covariate x, and an outcome that is a line in them, moved by treatment."""
    x = rng.standard_normal(n)
    noise = rng.standard_normal((3, n))
    s1 = 1.0 + 0.5 * x + E1 * treated + noise[0]
    s2 = 2.0 + 0.3 * x + E2 * treated + noise[1]
    y = 3.0 + 2.0 * s1 + 1.5 * s2 + 0.8 * x + 3.0 * noise[2]
    return pl.DataFrame({"y": y, "s1": s1, "s2": s2, "x": x})


def _holds(lower: float | None, upper: float | None) -> int | None:
    """Whether an interval holds the true lift; None when it has no bounds."""
    if lower is None or upper is None:
        return None
    return int(lower <= TRUE_LIFT <= upper)


def one_run(job: tuple[int, int]) -> tuple[float, list[Cell]]:
    """What one run saw at each history: the pooled hit, the segments' hits, the pooled width."""
    run, seed = job
    begun = time.perf_counter()
    rng = np.random.default_rng(np.random.SeedSequence((seed, run)))
    past = _users(rng, HISTORIES[-1], np.zeros(HISTORIES[-1]))
    treated = (np.arange(USERS) % 2).astype(float)
    data = _users(rng, USERS, treated).with_columns(
        arm=pl.Series(np.where(treated > 0, "t", "c")),
        segment=pl.Series(
            np.array([f"s{k}" for k in range(SEGMENTS)])[(np.arange(USERS) // 2) % SEGMENTS]
        ),
    )
    cells: list[Cell] = []
    for n in HISTORIES:
        index = incr.surrogate.fit(
            past.head(n), outcome="y", short_term=["s1", "s2"], covariate=["x"]
        )
        result = incr.analyze(
            data, arm="arm", control="c", by="segment", metrics=[incr.long_term(index)]
        )
        rows = incr.heterogeneity.test(result).rows
        pooled = next(row for row in rows if isinstance(row, Difference) and row.scale == "lift")
        own = [
            hit
            for row in result.rows
            if row.arm == "t" and (hit := _holds(row.lift_lower, row.lift_upper)) is not None
        ]
        if pooled.pooled_lower is None or pooled.pooled_upper is None:
            cells.append((n, None, own, math.nan))
        else:
            width = pooled.pooled_upper - pooled.pooled_lower
            cells.append((n, _holds(pooled.pooled_lower, pooled.pooled_upper), own, width))
    return time.perf_counter() - begun, cells


def rate(values: list[int]) -> str:
    """A rate and one standard error of the simulation."""
    se = float(np.std(values, ddof=1)) / math.sqrt(len(values)) if len(values) > 1 else 0.0
    return f"{np.mean(values):.3f} ±{se:.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--runs", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    print(f"increment {incr.__file__} at {commit.strip()}, seed {args.seed}", file=sys.stderr)
    begun = time.perf_counter()
    spent: list[float] = []
    found = {n: Tally() for n in HISTORIES}
    jobs = [(run, args.seed) for run in range(args.runs)]
    with ProcessPoolExecutor(args.jobs) as pool:
        for done, (seconds, cells) in enumerate(pool.map(one_run, jobs), 1):
            spent.append(seconds)
            for n, holds, own, width in cells:
                tally = found[n]
                tally.own.extend(own)
                if holds is None:
                    tally.missing += 1
                else:
                    tally.holds.append(holds)
                    tally.width.append(width)
            if done % max(len(jobs) // 20, 1) == 0:
                print(f"{done} of {len(jobs)} runs", file=sys.stderr)
    print("| past users | pooled holds | own rows hold | median pooled width (pp) | no pooled |")
    print("|---|---|---|---|---|")
    for n, tally in found.items():
        width = 100.0 * float(np.median(tally.width)) if tally.width else math.nan
        print(
            f"| {n:,} | {rate(tally.holds)} | {rate(tally.own)} | {width:.2f} | {tally.missing} |"
        )
    print(
        f"{np.mean(spent):.2f} s a run; {time.perf_counter() - begun:.0f} s in all", file=sys.stderr
    )


if __name__ == "__main__":
    main()
