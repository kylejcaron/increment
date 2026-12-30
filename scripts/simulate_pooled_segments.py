"""How often the pooled interval of a long-term metric's segments holds the true effect.

Worlds: `usual` has Normal inputs, a weak change on two inputs and 20,000 users in four segments of
one true lift. `same` and `mixed` have a strong change, a 0.6 difference in every segment, 40,000
users in four equal segments with arms equal within each: `same` moves s1 everywhere, `mixed` moves
s1 in two segments and s2 in the other two. Each history is an index fitted on 500, 2,000 or 5,000
past users. Prints, per world and history, how often the pooled interval holds the lift and the
difference, how often the shrunken and the own segment intervals hold the difference, the median
width of the pooled lift interval and how often no pooled interval exists, with one standard error
of the simulation.

`uv run python scripts/simulate_pooled_segments.py [--runs 5000] [--seed 0] [--jobs 6]`
`[--worlds usual,same,mixed]`. Progress goes to stderr; the table to stdout.
"""

import argparse
import math
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import NamedTuple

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
from increment.heterogeneity.answers import Difference, SegmentEffect

HISTORIES = (500, 2_000, 5_000)
WORLDS = ("usual", "same", "mixed")
USUAL_USERS, STRONG_USERS, SEGMENTS = 20_000, 40_000, 4
E1, E2 = 0.10, 0.05  # usual: what treatment does to the two inputs
STEP = 0.3  # strong worlds: what treatment does to an input; the outcome has slope 2 in each
DIFF_USUAL = 2.0 * E1 + 1.5 * E2  # the outcome's difference; control's mean outcome is 8
DIFF_STRONG = 2.0 * STEP  # the outcome's difference; control's mean outcome is 21
TRUTH = {  # world: (true difference, true lift)
    "usual": (DIFF_USUAL, DIFF_USUAL / 8.0),
    "same": (DIFF_STRONG, DIFF_STRONG / 21.0),
    "mixed": (DIFF_STRONG, DIFF_STRONG / 21.0),
}


class Cell(NamedTuple):
    """What one run saw at one history."""

    lift: int | None  # the pooled lift interval holds the true lift
    diff: int | None  # the pooled difference interval holds the true difference
    shrunk: list[int]  # each segment's shrunken difference interval holds it
    own: list[int]  # each segment's own difference interval holds it
    width: float  # the pooled lift interval's width; nan without one


class Tally:
    """What the runs at one world and history have seen so far."""

    def __init__(self) -> None:
        self.lift: list[int] = []
        self.diff: list[int] = []
        self.shrunk: list[float] = []  # per run: the share of its segments that hold it
        self.own: list[float] = []
        self.width: list[float] = []
        self.missing = 0

    def add(self, cell: Cell) -> None:
        if cell.shrunk:
            self.shrunk.append(float(np.mean(cell.shrunk)))
        if cell.own:
            self.own.append(float(np.mean(cell.own)))
        if cell.lift is None or cell.diff is None:
            self.missing += 1
            return
        self.lift.append(cell.lift)
        self.diff.append(cell.diff)
        self.width.append(cell.width)


def _users(rng: np.random.Generator, n: int, treated: np.ndarray) -> pl.DataFrame:
    """Inputs s1, s2 and covariate x, and an outcome that is a line in them, moved by treatment."""
    x = rng.standard_normal(n)
    noise = rng.standard_normal((3, n))
    s1 = 1.0 + 0.5 * x + E1 * treated + noise[0]
    s2 = 2.0 + 0.3 * x + E2 * treated + noise[1]
    y = 3.0 + 2.0 * s1 + 1.5 * s2 + 0.8 * x + 3.0 * noise[2]
    return pl.DataFrame({"y": y, "s1": s1, "s2": s2, "x": x})


def _strong(rng: np.random.Generator, n: int, move1: np.ndarray, move2: np.ndarray) -> pl.DataFrame:
    """Inputs s1 and s2 ~ N(5, 1), moved by the given steps, and an outcome with slope 2 in each."""
    s1 = 5.0 + rng.standard_normal(n) + move1
    s2 = 5.0 + rng.standard_normal(n) + move2
    y = 1.0 + 2.0 * s1 + 2.0 * s2 + 6.0 * rng.standard_normal(n)
    return pl.DataFrame({"y": y, "s1": s1, "s2": s2})


def _simulate(world: str, rng: np.random.Generator) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The past users, then the experiment, with its arm and segment columns."""
    past_n = HISTORIES[-1]
    if world == "usual":
        past = _users(rng, past_n, np.zeros(past_n))
        treated = (np.arange(USUAL_USERS) % 2).astype(float)
        data = _users(rng, USUAL_USERS, treated)
        users = np.arange(USUAL_USERS)
    else:
        past = _strong(rng, past_n, np.zeros(past_n), np.zeros(past_n))
        users = np.arange(STRONG_USERS)
        treated = (users % 2).astype(float)
        moved = treated * STEP
        segment = (users // 2) % SEGMENTS
        if world == "same":
            move1, move2 = moved, np.zeros(STRONG_USERS)
        else:
            move1, move2 = moved * (segment < 2), moved * (segment >= 2)
        data = _strong(rng, STRONG_USERS, move1, move2)
    segment = (users // 2) % SEGMENTS
    names = np.array([f"s{k}" for k in range(SEGMENTS)])[segment]
    data = data.with_columns(
        arm=pl.Series(np.where(treated > 0, "t", "c")), segment=pl.Series(names)
    )
    return past, data


def _holds(lower: float | None, upper: float | None, truth: float) -> int | None:
    """Whether an interval holds the true effect; None when it has no bounds."""
    if lower is None or upper is None:
        return None
    return int(lower <= truth <= upper)


def _cell(world: str, past: pl.DataFrame, data: pl.DataFrame, n: int) -> Cell:
    """The intervals of one world at one history, and whether each holds its truth."""
    covariate = ["x"] if world == "usual" else None
    index = incr.surrogate.fit(
        past.head(n), outcome="y", short_term=["s1", "s2"], covariate=covariate
    )
    correction = None if world == "usual" else "none"
    result = incr.analyze(
        data,
        arm="arm",
        control="c",
        by="segment",
        metrics=[incr.long_term(index)],
        segment_correction=correction,
    )
    answer = incr.heterogeneity.test(result)
    pooled = {row.scale: row for row in answer.rows if isinstance(row, Difference)}
    true_diff, true_lift = TRUTH[world]
    lift, diff = pooled["lift"], pooled["diff"]
    shrunk = [
        hit
        for row in answer.segments
        if isinstance(row, SegmentEffect)
        and row.arm == "t"
        and row.scale == "diff"
        and (hit := _holds(row.shrunk_lower, row.shrunk_upper, true_diff)) is not None
    ]
    own = [
        hit
        for row in result.rows
        if row.arm == "t" and (hit := _holds(row.diff_lower, row.diff_upper, true_diff)) is not None
    ]
    width = math.nan
    if lift.pooled_lower is not None and lift.pooled_upper is not None:
        width = lift.pooled_upper - lift.pooled_lower
    return Cell(
        lift=_holds(lift.pooled_lower, lift.pooled_upper, true_lift),
        diff=_holds(diff.pooled_lower, diff.pooled_upper, true_diff),
        shrunk=shrunk,
        own=own,
        width=width,
    )


def one_run(job: tuple[int, int, str]) -> tuple[float, str, list[tuple[int, Cell]]]:
    """What one run saw at each history, in its world."""
    run, seed, world = job
    begun = time.perf_counter()
    # The usual world keeps the stream it had before the other worlds were added.
    stream = (seed, run) if world == "usual" else (seed, run, WORLDS.index(world))
    rng = np.random.default_rng(np.random.SeedSequence(stream))
    past, data = _simulate(world, rng)
    cells = [(n, _cell(world, past.head(n), data, n)) for n in HISTORIES]
    return time.perf_counter() - begun, world, cells


def rate(values: Sequence[float]) -> str:
    """A rate and one standard error of the simulation; a dash without values."""
    if not values:
        return "–"
    se = float(np.std(values, ddof=1)) / math.sqrt(len(values)) if len(values) > 1 else 0.0
    return f"{np.mean(values):.3f} ±{se:.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--runs", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--worlds", default=",".join(WORLDS))
    args = parser.parse_args()
    worlds = args.worlds.split(",")
    unknown = [world for world in worlds if world not in WORLDS]
    if unknown:
        parser.error(f"unknown world {unknown[0]!r}; choose from {', '.join(WORLDS)}")
    package = os.path.dirname(incr.__file__)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=package, capture_output=True, text=True
    ).stdout
    print(f"increment {incr.__file__} at {commit.strip()}, seed {args.seed}", file=sys.stderr)
    begun = time.perf_counter()
    spent: list[float] = []
    found = {(world, n): Tally() for world in worlds for n in HISTORIES}
    jobs = [(run, args.seed, world) for world in worlds for run in range(args.runs)]
    with ProcessPoolExecutor(args.jobs) as pool:
        for done, (seconds, world, cells) in enumerate(pool.map(one_run, jobs), 1):
            spent.append(seconds)
            for n, cell in cells:
                found[(world, n)].add(cell)
            if done % max(len(jobs) // 20, 1) == 0:
                print(f"{done} of {len(jobs)} runs", file=sys.stderr)
    print(
        "| world | past users | runs | pooled holds, lift | pooled holds, difference "
        "| shrunken effects hold, difference | own rows hold, difference "
        "| median pooled width, lift (pp) | no pooled |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    for (world, n), tally in found.items():
        width = 100.0 * float(np.median(tally.width)) if tally.width else math.nan
        print(
            f"| {world} | {n:,} | {args.runs} | {rate(tally.lift)} | {rate(tally.diff)} "
            f"| {rate(tally.shrunk)} | {rate(tally.own)} | {width:.2f} | {tally.missing} |"
        )
    print(
        f"{np.mean(spent):.2f} s a run; {time.perf_counter() - begun:.0f} s in all", file=sys.stderr
    )


if __name__ == "__main__":
    main()
