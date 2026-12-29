"""The long-term row at every look, and the verdicts it gives, in worlds whose truth is known.

    uv run python scripts/simulate_long_term_looks.py --blocks A,B,C,D,E [--runs-scale 1] [--jobs 8]
        [--seed 0] [--out PATH]

`--check-truths` compares each draw with its closed form; `--selftest` shows that two naive ways
of reading an interval miss the truth more often than the bar allows. Each block's tables go to
stderr as it finishes; the whole document, with the seed, commit and wall time above it, goes to
stdout and to `--out`.
"""

import argparse
import math
import os
import subprocess
import sys
import time
import zlib
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import NamedTuple, TextIO

os.environ.update(
    {
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "POLARS_MAX_THREADS": "1",
    }
)

import numpy as np
import polars as pl

import increment as incr
from increment.result import ResultRow

CONTROL, TREATMENT = "control", "treatment"
DESIGN = incr.Randomized(allocation={CONTROL: 0.5, TREATMENT: 0.5})


def analyze_look(
    data: pl.DataFrame, metrics=None, *, sequential=None, previous=None
) -> incr.Result:
    """A look: the first states the experiment; a later one takes the look before, which carries it."""
    if previous is not None:
        return incr.analyze(data, previous=previous)
    return incr.analyze(
        data,
        metrics=metrics,
        sequential=sequential,
        previous=previous,
        arm="arm",
        control=CONTROL,
        unit="id",
        exposed="entered",
        design=DESIGN,
    )


PASTS = (500, 2_000, 5_000, 50_000)
WIDTH_RUNS = 50  # the first runs of block A also keep the half-width ratio
TRUTH_SEED = 7
TRUTH_USERS = 4_000_000
REDO_OFFSET = 1_000  # a rerun takes seed + REDO_OFFSET
BARRED = ("miss", "better", "bw", "clears")
NOT_RATES = ("ratio", "unscored")  # per-run values that are not rates
OUTCOME = {"normal": "y", "skewed": "y", "shop": "revenue_180d"}
LABELS = {
    "miss": "lift missed at any look",
    "better": "primary `better` at any look",
    "bw": "primary `better` or `worse` at any look",
    "clears": "guardrail clears its margin at any look",
}

# Control's means, which the closed forms divide by.
NORMAL_CONTROL = 8.0  # 3 + 2·1 + 1.5·2
SKEWED_CONTROL = 50.0  # 5 + 2·(0.3·50) + 1.5·10
SIDE, LOSS = 0.4, 0.02  # the side move in standard deviations; the loss's true lift
# world: (normal steps on s1 and s2, skewed steps on the buyers' share and on visits)
MOVES = {
    "none": ((0.0, 0.0), (0.0, 0.0)),
    "main": ((0.08, 0.0), (0.01, 0.0)),
    "side": ((0.0, SIDE * math.sqrt(1.09)), (0.0, SIDE)),  # s2's standard deviation is √1.09
    "loss main": ((-0.08, 0.0), (-0.01, 0.0)),
    "loss side": ((0.0, -LOSS * NORMAL_CONTROL / 1.5), (0.0, -LOSS * SKEWED_CONTROL / 1.5)),
}
# The probe's shop; the failing worlds of the role probes.
SHOP = {
    "none": {},
    "hidden-primary": {"more_buyers": 0.01, "direct": -0.10},
    "hidden-guardrail": {"direct": -0.10},
}
SHOP_ROOT = 5.0 * math.gamma(2.5) / math.gamma(2.0)  # E[√spend] for a buyer, spend Gamma(2, 25)


class Cell(NamedTuple):
    block: str
    world: str
    inputs: str
    past: int  # users the index is fitted on
    expected: int  # users the plan expects
    looks: tuple[int, ...]  # cumulative sizes of the looks
    runs: int

    @property
    def label(self) -> str:
        looks = f"{len(self.looks)} looks"
        if self.looks[-1] != self.expected:
            looks += f" out to {self.looks[-1]:,} units"
        return f"{self.world}, {self.inputs}, {self.past:,} past, {self.expected:,} units, {looks}"


class Outcome(NamedTuple):
    found: list[dict[str, float]]
    seconds: float


# --- Worlds ---------------------------------------------------------------------------------------


def normal(rng: np.random.Generator, n: int, step1: float, step2: float) -> tuple[dict, np.ndarray]:
    """The outcome is linear in the inputs s1, s2 and the covariate x; the change moves the
    inputs by fixed steps. Unit-variance noise throughout."""
    # Arms are drawn at random, as users arrive: no unit is left out to level the arms.
    treated = rng.random(n) < 0.5
    x = rng.standard_normal(n)
    s1 = 1.0 + 0.5 * x + rng.standard_normal(n) + step1 * treated
    s2 = 2.0 + 0.3 * x + rng.standard_normal(n) + step2 * treated
    y = 3.0 + 2.0 * s1 + 1.5 * s2 + 0.8 * x + 3.0 * rng.standard_normal(n)
    return {"y": y, "s1": s1, "s2": s2, "x": x}, treated


def skewed(
    rng: np.random.Generator, n: int, more_buyers: float, step: float
) -> tuple[dict, np.ndarray]:
    """Spend is zero for most users and Gamma(2, 25) for buyers; the noise grows with spend."""
    treated = rng.random(n) < 0.5  # arms drawn at random, as in normal()
    bought = rng.random(n) < 0.3 + more_buyers * treated
    spend = np.where(bought, rng.gamma(2.0, 25.0, n), 0.0)
    visits = 10.0 + rng.standard_normal(n) + step * treated
    y = 5.0 + 2.0 * spend + 1.5 * visits + (10.0 + 1.5 * spend) * rng.standard_normal(n)
    return {"y": y, "spend": spend, "visits": visits}, treated


def shop(rng: np.random.Generator, n: int, more_buyers: float = 0.0, direct: float = 0.0):
    """14-day spend and purchases, a covariate, and 180-day revenue; the change may act on the
    repeat revenue, outside the inputs."""
    treated = rng.random(n) < 0.5  # arms drawn at random, as in normal()
    bought = rng.random(n) < 0.2 + more_buyers * treated
    spend = bought * rng.gamma(2.0, 25.0, n)
    before = rng.gamma(2.0, 10.0, n)
    repeat = bought * (60.0 + 12.0 * np.sqrt(spend)) * rng.gamma(4.0, 0.25, n)
    repeat = repeat * (1.0 + direct * treated)
    revenue = spend + repeat + 2.0 * before + rng.gamma(2.0, 5.0, n)
    return {
        "revenue_14d": spend,
        "bought_14d": bought.astype(float),
        "pre_revenue": before,
        "revenue_180d": revenue,
    }, treated


def draw(rng: np.random.Generator, inputs: str, n: int, world: str) -> tuple[dict, np.ndarray]:
    """Users of one world, and which of them are treated; `none` is the control law."""
    if inputs == "shop":
        return shop(rng, n, **SHOP[world])
    normal_steps, skewed_steps = MOVES[world]
    if inputs == "normal":
        return normal(rng, n, *normal_steps)
    return skewed(rng, n, *skewed_steps)


def shop_lift(world: str) -> float:
    """Expected 180-day revenue per arm: a buyer's spend (mean 50) and repeat revenue, 60 + 12·√spend
    times a mean-one gamma and the direct change, plus a constant 50 from twice the pre-period
    revenue and the last gamma."""
    more, direct = SHOP[world].get("more_buyers", 0.0), SHOP[world].get("direct", 0.0)
    repeat = 60.0 + 12.0 * SHOP_ROOT
    treated = (0.2 + more) * (50.0 + repeat * (1.0 + direct)) + 50.0
    control = 0.2 * (50.0 + repeat) + 50.0
    return treated / control - 1.0


def truth(inputs: str, world: str) -> float:
    """The true lift in closed form: each expectation is linear in the steps."""
    if inputs == "shop":
        return shop_lift(world)
    (step1, step2), (buyers, visits) = MOVES[world]
    if inputs == "normal":
        return (2.0 * step1 + 1.5 * step2) / NORMAL_CONTROL
    return (100.0 * buyers + 1.5 * visits) / SKEWED_CONTROL


def drawn_truth(inputs: str, world: str) -> tuple[float, float]:
    """The lift and its standard error from one draw of 4,000,000 users; for --check-truths."""
    rng = np.random.default_rng(
        np.random.SeedSequence([TRUTH_SEED, zlib.crc32(f"{inputs} {world}".encode())])
    )
    columns, treated = draw(rng, inputs, TRUTH_USERS, world)
    y = columns[OUTCOME[inputs]]
    yt, yc = y[treated], y[~treated]
    se = math.sqrt(yt.var(ddof=1) / len(yt) + yc.var(ddof=1) / len(yc)) / yc.mean()
    return float(yt.mean() / yc.mean() - 1), float(se)


def fit(inputs: str, history: dict):
    frame = pl.DataFrame(history)
    if inputs == "normal":
        return incr.surrogate.fit(frame, outcome="y", short_term=["s1", "s2"], covariate=["x"])
    if inputs == "skewed":
        return incr.surrogate.fit(frame, outcome="y", short_term=["spend", "visits"])
    return incr.surrogate.fit(
        frame,
        outcome="revenue_180d",
        short_term=["revenue_14d", "bought_14d"],
        covariate=["pre_revenue"],
    )


def experiment(columns: dict, treated: np.ndarray) -> pl.DataFrame:
    """Units in arrival order; `entered` is the arrival index."""
    n = len(treated)
    arms = np.where(treated, TREATMENT, CONTROL)
    return pl.DataFrame(columns | {"id": np.arange(n), "entered": np.arange(n), "arm": arms})


# --- Looks ----------------------------------------------------------------------------------------


def rows_of(result: incr.Result) -> dict[tuple[str | None, str | None], ResultRow]:
    return {(row.metric, row.arm): row for row in result.rows}


def chain(data: pl.DataFrame, sizes: tuple[int, ...], metrics: list, expected: int) -> list:
    """Each look takes the look before as `previous=`, on the table of all units so far."""
    if data.height < sizes[-1]:
        raise ValueError(f"{data.height:,} units cannot fill the looks out to {sizes[-1]:,}")
    plan = incr.Sequential(method="asymptotic", expected_units=expected)
    first = analyze_look(data.head(sizes[0]), metrics, sequential=plan)
    results = [first]
    for size in sizes[1:]:
        results.append(analyze_look(data.head(size), previous=results[-1]))
    return results


def misses_lift(row: ResultRow, truth_lift: float) -> bool | None:
    """Whether the interval misses the truth; None where the row has no interval. A missing
    end is open."""
    if row.lift_lower is None and row.lift_upper is None:
        return None
    low = -math.inf if row.lift_lower is None else row.lift_lower
    high = math.inf if row.lift_upper is None else row.lift_upper
    return not low <= truth_lift <= high


def unscored(row: ResultRow) -> bool:
    """The row has a reason, or no interval end at all."""
    return row.reason is not None or (row.lift_lower is None and row.lift_upper is None)


def coverage(rows: list[ResultRow], truth_lift: float) -> dict[str, float]:
    """Whether any look's interval misses the truth, and how many looks' rows are unscored."""
    return {
        "miss": float(any(misses_lift(row, truth_lift) for row in rows)),
        "unscored": float(sum(unscored(row) for row in rows)),
    }


def interval_width(row: ResultRow) -> float | None:
    """The width of the row's lift interval; None where the row has none."""
    if row.lift_lower is None or row.lift_upper is None:
        return None
    return row.lift_upper - row.lift_lower


def looks_run(cell: Cell, rng: np.random.Generator, *, width: bool) -> dict[str, float]:
    fitted = fit(cell.inputs, draw(rng, cell.inputs, cell.past, "none")[0])
    data = experiment(*draw(rng, cell.inputs, cell.looks[-1], cell.world))
    if cell.block == "D":
        guard = incr.long_term(
            fitted, name="guard", role="guardrail", better="higher", margin_lift=0.02
        )
        seen = [rows_of(look) for look in chain(data, cell.looks, [guard], cell.expected)]
        return {
            "clears": float(
                any(one[("guard", TREATMENT)].finding in ("no_worse", "better") for one in seen)
            )
        }
    metrics = [incr.long_term(fitted, name="row")]
    if cell.world == "none":
        metrics.append(incr.long_term(fitted, name="primary", role="primary", better="higher"))
    if width:
        data = fitted.score(data, name="scored")
        metrics.append(incr.mean("scored"))
    seen = [rows_of(look) for look in chain(data, cell.looks, metrics, cell.expected)]
    truth_lift = truth(cell.inputs, cell.world)
    found = coverage([one[("row", TREATMENT)] for one in seen], truth_lift)
    if cell.world == "none":
        said = [one[("primary", TREATMENT)].finding for one in seen]
        found["better"] = float("better" in said)
        found["bw"] = float(any(word in ("better", "worse") for word in said))
    if width:
        row_width = interval_width(seen[-1][("row", TREATMENT)])
        mean_width = interval_width(seen[-1][("scored", TREATMENT)])
        if row_width is not None and mean_width is not None:
            found["ratio"] = row_width / mean_width
    return found


def shop_run(cell: Cell, rng: np.random.Generator) -> dict[str, float]:
    fitted = fit("shop", draw(rng, "shop", cell.past, "none")[0])
    data = experiment(*draw(rng, "shop", cell.expected, cell.world))
    primary = incr.long_term(fitted, name="primary", role="primary", better="higher")
    guard = incr.long_term(
        fitted, name="guard", role="guardrail", better="higher", margin_lift=0.02
    )
    readout = rows_of(analyze_look(data, [primary, guard]))
    seen = [rows_of(look) for look in chain(data, cell.looks, [primary, guard], cell.expected)]
    clear = ("no_worse", "better")
    return {
        "readout primary better": float(readout[("primary", TREATMENT)].finding == "better"),
        "readout guard clears": float(readout[("guard", TREATMENT)].finding in clear),
        "looks primary better": float(
            any(one[("primary", TREATMENT)].finding == "better" for one in seen)
        ),
        "looks guard clears": float(
            any(one[("guard", TREATMENT)].finding in clear for one in seen)
        ),
    }


def selftest_run(cell: Cell, rng: np.random.Generator) -> dict[str, float]:
    """`side`: a plain interval on the scored column of the fitted index, through the looks.
    `none`: the long-term row's plain interval at every look, with no sequential bar."""
    fitted = fit(cell.inputs, draw(rng, cell.inputs, cell.past, "none")[0])
    truth_lift = truth(cell.inputs, cell.world)
    if cell.world == "side":
        data = experiment(*draw(rng, cell.inputs, cell.expected, "side"))
        data = fitted.score(data, name="scored")
        looks = chain(data, cell.looks, [incr.mean("scored")], cell.expected)
        rows = [rows_of(look)[("scored", TREATMENT)] for look in looks]
    else:
        data = experiment(*draw(rng, cell.inputs, cell.expected, "none"))
        row = incr.long_term(fitted, name="row")
        rows = [
            rows_of(analyze_look(data.head(size), [row]))[("row", TREATMENT)] for size in cell.looks
        ]
    return {"miss": float(any(misses_lift(row, truth_lift) for row in rows))}


def run(job: tuple[Cell, int, int]) -> tuple[Cell, float, dict[str, float]]:
    cell, number, seed = job
    begun = time.perf_counter()
    rng = np.random.default_rng(
        np.random.SeedSequence([seed, zlib.crc32(repr(cell).encode()), number])
    )
    if cell.block == "E":
        one = shop_run(cell, rng)
    elif cell.block == "S":
        one = selftest_run(cell, rng)
    else:
        one = looks_run(cell, rng, width=cell.block == "A" and number < WIDTH_RUNS)
    return cell, time.perf_counter() - begun, one


def warm(number: int) -> int:
    """Sent to every worker before the first cell, so each has imported this file."""
    return number


def execute(jobs: list[tuple[Cell, int, int]], pool: ProcessPoolExecutor) -> dict[Cell, Outcome]:
    found: dict[Cell, list] = defaultdict(list)
    took: dict[Cell, float] = defaultdict(float)
    for cell, seconds, one in pool.map(run, jobs, chunksize=4):
        found[cell].append(one)
        took[cell] += seconds
    return {cell: Outcome(found[cell], took[cell]) for cell in found}


# --- Grid -----------------------------------------------------------------------------------------


def looks_of(step: int, count: int) -> tuple[int, ...]:
    return tuple(step * k for k in range(1, count + 1))


def cells_for(block: str, worlds: tuple[str, ...], **given) -> list[Cell]:
    return [
        Cell(block, world, inputs, past, **given)
        for world in worlds
        for inputs in ("normal", "skewed")
        for past in PASTS
        if not (block == "C" and past not in (500, 5_000))
    ]


def blocks() -> dict[str, list[Cell]]:
    return {
        "A": cells_for(
            "A", ("none", "main", "side"), expected=16_000, looks=looks_of(3_200, 5), runs=1_000
        ),
        "B": cells_for(
            "B", ("none", "side"), expected=100_000, looks=looks_of(20_000, 5), runs=500
        ),
        "C": cells_for("C", ("none", "side"), expected=16_000, looks=looks_of(3_200, 15), runs=500),
        "D": cells_for(
            "D", ("loss main", "loss side"), expected=16_000, looks=looks_of(3_200, 5), runs=1_000
        ),
        "E": [
            Cell("E", world, "shop", past, expected, looks_of(expected // 5, 5), 500)
            for expected in (16_000, 100_000)
            for world in ("hidden-primary", "hidden-guardrail")
            for past in (5_000, 50_000)
        ],
    }


def unit_error(runs: int) -> float:
    """The standard error of a rate of 0.05 over `runs` runs."""
    return math.sqrt(0.05 * 0.95 / runs)


def bar(runs: int) -> float:
    return 0.05 + 3.0 * unit_error(runs)


def barred(cell: Cell) -> bool:
    return cell.block in ("A", "B", "C", "D") and (cell.inputs == "normal" or cell.past >= 5_000)


def rates(found: list[dict[str, float]]) -> dict[str, tuple[float, float]]:
    """Each key's mean and standard error over the runs."""
    keys = [key for key in found[0] if key not in NOT_RATES and all(key in one for one in found)]
    out = {}
    for key in keys:
        values = np.array([one[key] for one in found])
        err = float(np.std(values, ddof=1) / math.sqrt(len(values))) if len(values) > 1 else 0.0
        out[key] = (float(values.mean()), err)
    return out


def over_bar(cell: Cell, outcome: Outcome, runs: int) -> dict[str, tuple[float, float]]:
    if not barred(cell):
        return {}
    return {
        key: stat
        for key, stat in rates(outcome.found).items()
        if key in BARRED and stat[0] > bar(runs)
    }


def close(cell: Cell, outcome: Outcome, runs: int) -> bool:
    """Over its bar by less than two further standard errors at 0.05: one more run decides it."""
    missed = over_bar(cell, outcome, runs)
    return bool(missed) and all(
        rate - bar(runs) < 2.0 * unit_error(runs) for rate, _ in missed.values()
    )


def text(cell: Cell, stats: dict, key: str, runs: int) -> str:
    if key not in stats:
        return "—"
    rate, err = stats[key]
    if rate in (0.0, 1.0):  # every run agrees, so the sample has no spread: the error at 0.05
        err = unit_error(runs)
    if not barred(cell):
        return f"{rate:.3f} ±{err:.3f}"
    return f"{rate:.3f} ±{err:.3f} {'ok' if rate <= bar(runs) else 'FAIL'}"


def key_column(key: str) -> Callable[[Cell, Outcome, int], str]:
    return lambda cell, got, runs: text(cell, rates(got.found), key, runs)


def ratio_column(cell: Cell, got: Outcome, runs: int) -> str:
    ratios = [one["ratio"] for one in got.found if "ratio" in one]
    return f"{np.median(ratios):.2f}" if ratios else "—"


def unscored_column(cell: Cell, got: Outcome, runs: int) -> str:
    return f"{sum(one['unscored'] for one in got.found):,.0f}"


def exceeds_bar(cell: Cell, got: Outcome, runs: int) -> str:
    rate = rates(got.found)["miss"][0]
    return f"{'yes' if rate > bar(runs) else 'no'} (bar {bar(runs):.3f})"


def table(
    title: str,
    cells: list[Cell],
    outcome: dict[Cell, Outcome],
    plan: dict[Cell, int],
    redone: set[Cell],
    columns: list[tuple[str, Callable[[Cell, Outcome, int], str]]],
) -> str:
    """A Markdown table: each cell's runs, true lift and readings."""
    if not cells:
        return ""
    heads = " | ".join(head for head, _ in columns)
    lines = [
        f"### {title}",
        "",
        f"| Cell | Runs | True lift | {heads} |",
        "|---|---|---|" + "---|" * len(columns),
    ]
    for cell in cells:
        runs = f"{plan[cell]:,}" + (" (rerun)" if cell in redone else "")
        readings = " | ".join(read(cell, outcome[cell], plan[cell]) for _, read in columns)
        lift = f"{truth(cell.inputs, cell.world):+.2%}"
        lines.append(f"| {cell.label} | {runs} | {lift} | {readings} |")
    return "\n".join(lines)


def block_tables(
    name: str,
    cells: list[Cell],
    outcome: dict[Cell, Outcome],
    plan: dict[Cell, int],
    redone: set[Cell],
) -> list[str]:
    if name == "E":
        columns = [
            ("Primary `better`, one readout", key_column("readout primary better")),
            ("Guardrail clears, one readout", key_column("readout guard clears")),
            ("Primary `better`, any of five looks", key_column("looks primary better")),
            ("Guardrail clears, any of five looks", key_column("looks guard clears")),
        ]
        return [table("Block E: the shop, no bar", cells, outcome, plan, redone, columns)]
    if name == "D":
        columns = [("Guardrail clears its margin at any look", key_column("clears"))]
        return [
            table("Block D: the guardrail in the losses", cells, outcome, plan, redone, columns)
        ]
    coverage_columns = [
        ("Lift missed at any look", key_column("miss")),
        ("Rows with no interval or a reason, all looks and runs", unscored_column),
    ]
    if name == "A":
        coverage_columns.append(("Half-width over the mean's (first 50 runs)", ratio_column))
    verdict_columns = [
        ("Primary `better` at any look", key_column("better")),
        ("Primary `better` or `worse` at any look", key_column("bw")),
    ]
    return [
        table(f"Block {name}: coverage", cells, outcome, plan, redone, coverage_columns),
        table(
            f"Block {name}: verdicts, the primary in `none`",
            [cell for cell in cells if cell.world == "none"],
            outcome,
            plan,
            redone,
            verdict_columns,
        ),
    ]


def rerun_table(
    cells: list[Cell],
    first: dict[Cell, Outcome],
    first_plan: dict[Cell, int],
    outcome: dict[Cell, Outcome],
    plan: dict[Cell, int],
    seed: int,
) -> str:
    lines = [
        "### Reruns: the first result, and the rerun that replaced it",
        "",
        "| Cell | Reading | First: rate (bar) | Rerun: runs, seed | Rerun: rate (bar) |",
        "|---|---|---|---|---|",
    ]
    for cell in cells:
        for key, (rate, _) in rates(first[cell].found).items():
            if key not in BARRED:
                continue
            again = rates(outcome[cell].found)[key][0]
            lines.append(
                f"| {cell.label} | {LABELS[key]} | {rate:.3f} ({bar(first_plan[cell]):.3f}) "
                f"| {plan[cell]:,}, seed {seed + REDO_OFFSET} "
                f"| {again:.3f} ({bar(plan[cell]):.3f}) |"
            )
    return "\n".join(lines)


def run_block(
    name: str, cells: list[Cell], args: argparse.Namespace, pool: ProcessPoolExecutor
) -> list[str]:
    plan = {cell: max(1, round(cell.runs * args.runs_scale)) for cell in cells}
    outcome = execute(
        [(cell, number, args.seed) for cell in cells for number in range(plan[cell])], pool
    )
    redo = [cell for cell in cells if close(cell, outcome[cell], plan[cell])]
    first = {cell: outcome[cell] for cell in redo}
    first_plan = {cell: plan[cell] for cell in redo}
    for cell in redo:
        plan[cell] *= 4
    if redo:
        outcome |= execute(
            [
                (cell, number, args.seed + REDO_OFFSET)
                for cell in redo
                for number in range(plan[cell])
            ],
            pool,
        )
    sections = block_tables(name, cells, outcome, plan, set(redo))
    if redo:
        sections.append(rerun_table(redo, first, first_plan, outcome, plan, args.seed))
    total = sum(outcome[cell].seconds for cell in cells) + sum(first[cell].seconds for cell in redo)
    count = sum(plan.values()) + sum(first_plan.values())
    failing = sum(1 for cell in cells if over_bar(cell, outcome[cell], plan[cell]))
    lines = [
        f"Block {name}: {failing} of {len(cells)} cells over their bar; {len(redo)} rerun at "
        f"seed {args.seed + REDO_OFFSET} with four times the runs. {count:,} runs, "
        f"{total:,.0f} CPU s, {total / count:.2f} s per run (first runs of reruns included)."
    ]
    for cell in cells:
        for key in over_bar(cell, outcome[cell], plan[cell]):
            kind = "coverage" if key == "miss" else "verdict"
            lines.append(f"- {kind}: {cell.label}, {LABELS[key]}")
    sections.append("\n".join(lines))
    return sections


def emit(section: str, document: list[str], out: TextIO | None) -> None:
    """Shows a section on stderr, keeps it for stdout, and writes it to `--out` as it is ready."""
    if not section:
        return
    print(section + "\n", file=sys.stderr, flush=True)
    document.append(section)
    if out is not None:
        out.write(section + "\n\n")
        out.flush()


def check_truths() -> str:
    lines = [
        "### Truths: one draw against the closed form",
        "",
        "| Inputs | World | Draw of 4,000,000 | Its standard error | Closed form "
        "| Draw minus form, in standard errors |",
        "|---|---|---|---|---|---|",
    ]
    for inputs in ("normal", "skewed", "shop"):
        worlds = SHOP if inputs == "shop" else MOVES
        for world in worlds:
            drawn, se = drawn_truth(inputs, world)
            form = truth(inputs, world)
            lines.append(
                f"| {inputs} | {world} | {drawn:+.4f} | {se:.4f} | {form:+.4f} "
                f"| {(drawn - form) / se:+.2f} |"
            )
    return "\n".join(lines)


def selftest(args: argparse.Namespace, pool: ProcessPoolExecutor) -> list[str]:
    runs = max(1, round(200 * args.runs_scale))
    cells = [
        Cell("S", "side", "normal", 500, 100_000, looks_of(20_000, 5), 200),
        Cell("S", "none", "normal", 500, 16_000, looks_of(3_200, 5), 200),
    ]
    plan = dict.fromkeys(cells, runs)
    outcome = execute([(cell, n, args.seed) for cell in cells for n in range(runs)], pool)
    passed = all(rates(outcome[cell].found)["miss"][0] > bar(runs) for cell in cells)
    verdict = (
        "Both readings exceed their bar."
        if passed
        else "A reading does not exceed its bar, so the bar would not catch it."
    )
    readings = (
        "Reading 1, `side`: `incr.mean` on the scored column of the fitted index, through the "
        "looks. Reading 2, `none`: a plain one-readout interval of the long-term row at every look."
    )
    columns = [("Miss at any look", key_column("miss")), ("Above the bar", exceeds_bar)]
    body = table("Selftest: naive readings", cells, outcome, plan, set(), columns)
    return [readings, body, verdict]


def repo_state() -> tuple[str, bool]:
    """The short commit of HEAD, and whether the worktree differs from it."""
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
    ).stdout.strip()
    return commit, bool(dirty)


def describe(state: tuple[str, bool]) -> str:
    commit, dirty = state
    return f"{commit} (dirty)" if dirty else commit


def header(seed: int, state: tuple[str, bool]) -> str:
    return (
        f"Seed {seed}, commit {describe(state)}.\n"
        f"Bar {bar(1_000):.4f} at 1,000 runs, {bar(500):.4f} at 500 runs."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--blocks", default="A,B,C,D,E")
    parser.add_argument("--runs-scale", type=float, default=1.0)
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, help="also write the document here")
    parser.add_argument("--check-truths", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
    begun = time.perf_counter()
    before = repo_state()
    document: list[str] = []
    with args.out.open("w") if args.out is not None else nullcontext() as out:
        emit(header(args.seed, before), document, out)
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(warm, range(args.jobs * 4)))
            if args.check_truths:
                emit(check_truths(), document, out)
            elif args.selftest:
                for section in selftest(args, pool):
                    emit(section, document, out)
            else:
                chosen = blocks()
                for name in args.blocks.split(","):
                    for section in run_block(name, chosen[name], args, pool):
                        emit(section, document, out)
        after = repo_state()
        emit(f"Wall time {time.perf_counter() - begun:,.0f} s.", document, out)
        if after != before:
            emit(
                f"The worktree changed during the run: {describe(before)} -> {describe(after)}; "
                "the workers had loaded the code before the first cell.",
                document,
                out,
            )
    print("\n\n".join(document) + "\n", end="")


if __name__ == "__main__":
    main()
