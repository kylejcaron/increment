"""The long-term row at every look, and the verdicts it gives, in worlds whose truth is known.

    uv run python scripts/simulate_long_term_looks.py --blocks A,B,C,D,E [--runs-scale 1] [--jobs 8]

`--check-truths` compares each truth with its closed form; `--selftest` shows that two naive ways
of reading an interval miss. Prints Markdown tables and the bars on stdout.
"""

import argparse
import math
import os
import subprocess
import time
import zlib
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from typing import NamedTuple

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
TRUTH_SEED, REDO_SEED = 7, 1000
TRUTH_USERS = 4_000_000
BARRED = ("miss", "better", "bw", "clears")
OUTCOME = {"normal": "y", "skewed": "y", "shop": "revenue_180d"}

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


class Cell(NamedTuple):
    block: str
    world: str
    inputs: str
    past: int  # users the index is fitted on
    expected: int  # users in the experiment
    looks: tuple[int, ...]  # cumulative sizes of the looks
    runs: int

    @property
    def label(self) -> str:
        return (
            f"{self.world}, {self.inputs}, {self.past:,} past, "
            f"{self.expected:,} units, {len(self.looks)} looks"
        )


class Outcome(NamedTuple):
    found: list[dict[str, float]]
    seconds: float


# --- Worlds ---------------------------------------------------------------------------------------


def normal(rng: np.random.Generator, n: int, step1: float, step2: float) -> tuple[dict, np.ndarray]:
    """The outcome is linear in the inputs s1, s2 and the covariate x; the change moves the
    inputs by fixed steps. Unit-variance noise throughout."""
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
    treated = rng.random(n) < 0.5
    bought = rng.random(n) < 0.3 + more_buyers * treated
    spend = np.where(bought, rng.gamma(2.0, 25.0, n), 0.0)
    visits = 10.0 + rng.standard_normal(n) + step * treated
    y = 5.0 + 2.0 * spend + 1.5 * visits + (10.0 + 1.5 * spend) * rng.standard_normal(n)
    return {"y": y, "spend": spend, "visits": visits}, treated


def shop(rng: np.random.Generator, n: int, more_buyers: float = 0.0, direct: float = 0.0):
    """14-day spend and purchases, a covariate, and 180-day revenue; the change may act on the
    repeat revenue, outside the inputs."""
    treated = rng.random(n) < 0.5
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


@cache
def drawn_truth(inputs: str, world: str) -> tuple[float, float]:
    """The lift and its standard error from one draw of 4,000,000 users."""
    rng = np.random.default_rng(
        np.random.SeedSequence([TRUTH_SEED, zlib.crc32(f"{inputs} {world}".encode())])
    )
    columns, treated = draw(rng, inputs, TRUTH_USERS, world)
    y = columns[OUTCOME[inputs]]
    yt, yc = y[treated], y[~treated]
    se = math.sqrt(yt.var(ddof=1) / len(yt) + yc.var(ddof=1) / len(yc)) / yc.mean()
    return float(yt.mean() / yc.mean() - 1), float(se)


def truth(inputs: str, world: str) -> float:
    """The true lift: the closed form where the expectations are linear, else the draw."""
    form = closed_form(inputs, world)
    return drawn_truth(inputs, world)[0] if form is None else form


def closed_form(inputs: str, world: str) -> float | None:
    """The lift the arithmetic of the worlds gives; for the normal and skewed inputs only."""
    if inputs == "shop":
        return None
    (step1, step2), (buyers, visits) = MOVES[world]
    if inputs == "normal":
        return (2.0 * step1 + 1.5 * step2) / NORMAL_CONTROL
    return (100.0 * buyers + 1.5 * visits) / SKEWED_CONTROL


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
    plan = incr.Sequential(method="asymptotic", expected_units=expected)
    first = analyze_look(data.head(sizes[0]), metrics, sequential=plan)
    results = [first]
    for size in sizes[1:]:
        results.append(analyze_look(data.head(size), previous=results[-1]))
    return results


def misses_lift(row, truth_lift: float) -> bool:
    """The interval is there and does not hold the truth."""
    return row.lift_lower is not None and not row.lift_lower <= truth_lift <= row.lift_upper


def interval_width(row: ResultRow) -> float | None:
    """The width of the row's lift interval; None where the row has none."""
    if row.lift_lower is None or row.lift_upper is None:
        return None
    return row.lift_upper - row.lift_lower


def looks_run(cell: Cell, rng: np.random.Generator, *, width: bool) -> dict[str, float]:
    fitted = fit(cell.inputs, draw(rng, cell.inputs, cell.past, "none")[0])
    data = experiment(*draw(rng, cell.inputs, cell.expected, cell.world))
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
    found = {"miss": float(any(misses_lift(one[("row", TREATMENT)], truth_lift) for one in seen))}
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
    """`side`: a plain interval on the scored column. `none`: a plain interval at every look."""
    fitted = fit(cell.inputs, draw(rng, cell.inputs, cell.past, "none")[0])
    truth_lift = truth(cell.inputs, cell.world)
    if cell.world == "side":
        data = experiment(*draw(rng, cell.inputs, cell.expected, "side"))
        data = fitted.score(data, name="scored")
        mean = rows_of(analyze_look(data, [incr.mean("scored")]))
        return {"miss": float(misses_lift(mean[("scored", TREATMENT)], truth_lift))}
    data = experiment(*draw(rng, cell.inputs, cell.expected, "none"))
    row = incr.long_term(fitted, name="row")
    missed = []
    for size in cell.looks:
        one = rows_of(analyze_look(data.head(size), [row]))
        missed.append(misses_lift(one[("row", TREATMENT)], truth_lift))
    return {"miss": float(any(missed))}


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


def execute(jobs: list[tuple[Cell, int, int]], workers: int) -> dict[Cell, Outcome]:
    found: dict[Cell, list] = defaultdict(list)
    took: dict[Cell, float] = defaultdict(float)
    with ProcessPoolExecutor(max_workers=workers) as pool:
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


def bar(runs: int) -> float:
    return 0.05 + 3.0 * math.sqrt(0.05 * 0.95 / runs)


def barred(cell: Cell) -> bool:
    return cell.block in ("A", "B", "C", "D") and (cell.inputs == "normal" or cell.past >= 5_000)


def rates(found: list[dict[str, float]]) -> dict[str, tuple[float, float]]:
    """Each key's mean and standard error over the runs."""
    keys = [key for key in found[0] if key != "ratio" and all(key in one for one in found)]
    out = {}
    for key in keys:
        values = np.array([one[key] for one in found])
        err = float(np.std(values, ddof=1) / math.sqrt(len(values))) if len(values) > 1 else 0.0
        out[key] = (float(values.mean()), err)
    return out


def over_bar(cell: Cell, outcome: Outcome, runs: int) -> dict[str, tuple[float, float]]:
    if not barred(cell):
        return {}
    return {k: v for k, v in rates(outcome.found).items() if k in BARRED and v[0] > bar(runs)}


def close(cell: Cell, outcome: Outcome, runs: int) -> bool:
    """Over its bar by less than two standard errors: one more run decides it."""
    missed = over_bar(cell, outcome, runs)
    return bool(missed) and all(rate - bar(runs) < 2.0 * err for rate, err in missed.values())


def text(cell: Cell, stats: dict, key: str, runs: int) -> str:
    if key not in stats:
        return "—"
    rate, err = stats[key]
    if not barred(cell):
        return f"{rate:.3f} ±{err:.3f}"
    return f"{rate:.3f} ±{err:.3f} {'ok' if rate <= bar(runs) else 'FAIL'}"


def key_column(key: str) -> Callable[[Cell, Outcome, int], str]:
    return lambda cell, got, runs: text(cell, rates(got.found), key, runs)


def ratio_column(cell: Cell, got: Outcome, runs: int) -> str:
    ratios = [one["ratio"] for one in got.found if "ratio" in one]
    return f"{np.median(ratios):.2f}" if ratios else "—"


def show(
    title: str,
    cells: list[Cell],
    outcome: dict[Cell, Outcome],
    plan: dict[Cell, int],
    columns: list[tuple[str, Callable[[Cell, Outcome, int], str]]],
) -> None:
    if not cells:
        return
    print(f"\n### {title}\n")
    print("| Cell | Runs | " + " | ".join(head for head, _ in columns) + " |")
    print("|---|---|" + "---|" * len(columns))
    for cell in cells:
        cols = [read(cell, outcome[cell], plan[cell]) for _, read in columns]
        print(f"| {cell.block} {cell.label} | {plan[cell]:,} | " + " | ".join(cols) + " |")


def report(cells: list[Cell], outcome: dict[Cell, Outcome], plan: dict[Cell, int]) -> None:
    coverage = [c for c in cells if c.block in ("A", "B", "C")]
    show(
        "Coverage: the long-term row misses the true lift at some look",
        coverage,
        outcome,
        plan,
        [
            ("Lift missed at any look", key_column("miss")),
            ("Half-width over the mean's (first 50 runs of A)", ratio_column),
        ],
    )
    show(
        "Verdicts: the primary in `none`",
        [c for c in coverage if c.world == "none"],
        outcome,
        plan,
        [
            ("Primary `better` at any look", key_column("better")),
            ("Primary `better` or `worse` at any look", key_column("bw")),
        ],
    )
    show(
        "Verdicts: the guardrail in the losses",
        [c for c in cells if c.block == "D"],
        outcome,
        plan,
        [("Guardrail clears its margin at any look", key_column("clears"))],
    )
    show(
        "Hidden conditions: the shop (no bar)",
        [c for c in cells if c.block == "E"],
        outcome,
        plan,
        [
            ("Primary `better`, one readout", key_column("readout primary better")),
            ("Guardrail clears, one readout", key_column("readout guard clears")),
            ("Primary `better`, any of five looks", key_column("looks primary better")),
            ("Guardrail clears, any of five looks", key_column("looks guard clears")),
        ],
    )


def run_grid(cells: list[Cell], args: argparse.Namespace) -> None:
    plan = {cell: max(1, round(cell.runs * args.runs_scale)) for cell in cells}
    outcome = execute(
        [(cell, number, args.seed) for cell in cells for number in range(plan[cell])], args.jobs
    )
    redo = [cell for cell in cells if close(cell, outcome[cell], plan[cell])]
    for cell in redo:
        plan[cell] *= 4
    if redo:
        outcome |= execute(
            [(cell, number, REDO_SEED) for cell in redo for number in range(plan[cell])], args.jobs
        )
    report(cells, outcome, plan)
    failing = [cell for cell in cells if over_bar(cell, outcome[cell], plan[cell])]
    print(f"\nCells over their bar: {len(failing)} of {len(cells)}.")
    for cell in failing:
        print(f"- {cell.block} {cell.label}")
    print(f"Cells rerun with seed {REDO_SEED} and four times the runs: {len(redo)}.")
    for block in sorted({cell.block for cell in cells}):
        mine = [cell for cell in cells if cell.block == block]
        total = sum(outcome[cell].seconds for cell in mine)
        count = sum(plan[cell] for cell in mine)
        print(f"Block {block}: {count:,} runs, {total:,.0f} CPU s, {total / count:.2f} s per run.")


def check_truths() -> None:
    print(
        "| Inputs | World | Draw of 4,000,000 | Its standard error | Closed form | Draw minus form, in standard errors |"
    )
    print("|---|---|---|---|---|---|")
    for inputs in ("normal", "skewed", "shop"):
        worlds = SHOP if inputs == "shop" else MOVES
        for world in worlds:
            drawn, se = drawn_truth(inputs, world)
            form = closed_form(inputs, world)
            tail = "— | —" if form is None else f"{form:+.4f} | {(drawn - form) / se:+.2f}"
            print(f"| {inputs} | {world} | {drawn:+.4f} | {se:.4f} | {tail} |")


def selftest(args: argparse.Namespace) -> None:
    cells = [
        Cell("S", world, inputs, past, 16_000, looks_of(3_200, 5), 200)
        for world in ("side", "none")
        for inputs in ("normal", "skewed")
        for past in PASTS
    ]
    outcome = execute([(c, n, args.seed) for c in cells for n in range(200)], args.jobs)
    plan = dict.fromkeys(cells, 200)
    show(
        "Selftest: naive readings miss",
        cells,
        outcome,
        plan,
        [
            (
                "Scored column's plain interval (side), or plain interval at every look (none)",
                key_column("miss"),
            ),
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--blocks", default="A,B,C,D,E")
    parser.add_argument("--runs-scale", type=float, default=1.0)
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--check-truths", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    print(f"Seed {args.seed}, commit {commit}.")
    begun = time.perf_counter()
    if args.check_truths:
        check_truths()
    elif args.selftest:
        selftest(args)
    else:
        chosen = blocks()
        run_grid([cell for block in args.blocks.split(",") for cell in chosen[block]], args)
    print(f"Wall time {time.perf_counter() - begun:,.0f} s.")


if __name__ == "__main__":
    main()
