"""Simulate how often the checks of an index speak falsely.

Four parts, as the spec's S3: the tenths of an index, the joint shift of alike users, the check on
other users, and the range a new experiment's gap is quoted in. Each run is one history drawn in a
world where the claim holds, except the reported worlds; a rate is how often the check says
otherwise. Runs are saved in blocks, so a stopped run resumes where it stopped.

    python scripts/simulate_index_checks.py --out DIR [--seed 0] [--runs-scale 1.0] [--cell NAME]
    python scripts/simulate_index_checks.py --report DIR
"""

import argparse
import json
import math
import os
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import NormalDist
from typing import Any, NamedTuple, cast

# Set before numpy and polars load: one thread a run, since the jobs share the machine.
for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "POLARS_MAX_THREADS",
):
    os.environ[_name] = "1"

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

import increment as incr  # noqa: E402
from increment.surrogate.record import ExperimentGap, IndexCheck  # noqa: E402

BLOCK = 25  # runs per file
BAR = 0.060  # a sentence prints only while its rate stays at or under this
EXPERIMENTS = 12  # per history in the tenths
EXPERIMENT_N = 20_000
PAST_N = 50_000
PART_N = 2_500  # per part of the check on other users
Z = NormalDist().inv_cdf(0.975)
TENTHS = ("uneven", "trend")


class Names(NamedTuple):
    outcome: str
    short: list[str]
    covariate: list[str]


SHOP = Names("revenue_180d", ["revenue_14d", "bought_14d"], ["pre_revenue"])
GENERIC = Names("y", ["s1", "s2"], ["x"])
SPREADS = {"none": 0.0, "half": 0.5, "one": 1.0, "three": 3.0}


class Setting(NamedTuple):
    part: str
    runs: int
    judged: tuple[str, ...]  # the measures a bar judges, if any
    params: dict[str, Any]


SETTINGS: dict[str, Setting] = {
    "tenths-normal-equal": Setting("tenths", 5000, TENTHS, {"law": "normal", "treated": 0.5}),
    "tenths-normal-10-90": Setting("tenths", 5000, TENTHS, {"law": "normal", "treated": 0.1}),
    "tenths-zero-equal": Setting("tenths", 5000, TENTHS, {"law": "zero", "treated": 0.5}),
    "tenths-zero-10-90": Setting("tenths", 5000, TENTHS, {"law": "zero", "treated": 0.1}),
    "tenths-past-5000": Setting(
        "tenths", 1000, (), {"law": "normal", "treated": 0.5, "past": 5_000}
    ),
    "tenths-offset": Setting("tenths", 1000, (), {"world": "offset", "treated": 0.5}),
    "tenths-bent": Setting("tenths", 1000, (), {"law": "normal", "treated": 0.5, "bent": 0.02}),
    "tenths-constant-gap": Setting(
        "tenths", 1000, (), {"law": "normal", "treated": 0.5, "lift": 0.1}
    ),
    "tenths-normal-10-90-5000": Setting(
        "tenths", 5000, TENTHS, {"law": "normal", "treated": 0.1, "users": 5_000}
    ),
    "tenths-zero-equal-2000": Setting(
        "tenths", 5000, TENTHS, {"law": "zero", "treated": 0.5, "users": 2_000}
    ),
    "tenths-zero-10-90-5000": Setting(
        "tenths", 5000, TENTHS, {"law": "zero", "treated": 0.1, "users": 5_000}
    ),
    "users-normal": Setting("users", 5000, ("level", "s1"), {"law": "normal"}),
    "users-shop": Setting("users", 5000, (), {"law": "shop"}),
    "users-lognormal": Setting("users", 5000, (), {"law": "lognormal"}),
}
for _width in (3, 14):
    for _size in (1_000, 4_000, 100_000):
        for _kind in ("normal", "skewed"):
            SETTINGS[f"joint-{_width}-{_size}-{_kind}"] = Setting(
                "joint", 1000, (), {"columns": _width, "control": _size, "kind": _kind}
            )
for _past in (4, 12, 30, 100):
    for _label, _spread in SPREADS.items():
        if _past == 100 and _label != "half":
            continue
        for _sizes in ("equal", "unequal"):
            SETTINGS[f"tipping-{_past}-{_label}-{_sizes}"] = Setting(
                "tipping", 5000, (), {"past": _past, "spread": _spread, "sizes": _sizes}
            )


def _rng(seed: int, name: str, run: int) -> np.random.Generator:
    """A run's own stream, so its numbers do not depend on the block it sits in."""
    return np.random.default_rng(np.random.SeedSequence([seed, zlib.crc32(name.encode()), run]))


def _columns(rng: np.random.Generator, law: str, treated: np.ndarray) -> tuple[np.ndarray, ...]:
    """The index's two columns; treatment moves them, and the outcome follows them alone."""
    n = treated.size
    if law == "normal":
        return rng.normal(10.0, 3.0, n) + 0.5 * treated, rng.normal(0.2, 0.4, n) + 0.05 * treated
    bought = rng.random(n) < np.where(treated, 0.25, 0.2)  # 1 user in 5 buys, as in the guide
    return bought * rng.gamma(2.0, 25.0, n), bought.astype(float)


def _draw(
    rng: np.random.Generator, law: str, treated: np.ndarray, *, bent: float = 0.0, lift: float = 0.0
) -> pl.DataFrame:
    """A table of the outcome, the columns and an arm. `bent` adds a curve in `s1`, `lift` a gap."""
    n = treated.size
    s1, s2 = _columns(rng, law, treated)
    x = rng.normal(0.0, 1.0, n)
    y = 5.0 + 2.0 * s1 + 3.0 * s2 + 0.5 * x + rng.normal(0.0, 2.0, n)
    y = y + bent * s1**2 + lift * treated
    return pl.DataFrame({"y": y, "s1": s1, "s2": s2, "x": x, "arm": np.where(treated, "t", "c")})


def _offset(rng: np.random.Generator, treated: np.ndarray) -> pl.DataFrame:
    """The offsetting world of the tests: non-buyers gain 1.0 in treatment, buyers lose 4.0."""
    n = treated.size
    bought = rng.random(n) < 0.2
    s1 = bought * rng.gamma(2.0, 25.0, n)
    y = 5.0 + s1 + rng.normal(0.0, 1.0, n) + treated * np.where(bought, -4.0, 1.0)
    return pl.DataFrame({"y": y, "s1": s1, "arm": np.where(treated, "t", "c")})


def _experiment(rng: np.random.Generator, params: dict, treated: np.ndarray) -> pl.DataFrame:
    if params.get("world") == "offset":
        return _offset(rng, treated)
    lift, bent = params.get("lift", 0.0), params.get("bent", 0.0)
    return _draw(rng, params["law"], treated, bent=bent, lift=lift)


def _tenths(params: dict, rng: np.random.Generator) -> dict[str, Any]:
    """One history: an index, 12 experiments, of 20,000 users unless `users` says, and the checks
    of the tenths; `uneven` is None where no experiment has two tenths to compare."""
    if params.get("world") == "offset":
        index = incr.surrogate.scored("s1", outcome="y")
    else:
        past = _draw(
            rng,
            params["law"],
            np.zeros(params.get("past", PAST_N), dtype=bool),
            bent=params.get("bent", 0.0),
        )
        index = incr.surrogate.fit(past, outcome="y", short_term=["s1", "s2"], covariate=["x"])
    tables = {}
    for k in range(EXPERIMENTS):
        treated = rng.random(params.get("users", EXPERIMENT_N)) < params["treated"]
        tables[f"e{k}"] = _experiment(rng, params, treated)
    check = incr.surrogate.check(index, tables, arm="arm", control="c")
    uneven, several = check.uneven()
    trend = check.trend()
    left_out = (
        None
        if trend.lower is None or trend.upper is None
        else int(trend.lower > 0 or trend.upper < 0)
    )
    return {"uneven": uneven / several if several else None, "trend": left_out}


def _many(rng: np.random.Generator, n: int, columns: int, kind: str) -> pl.DataFrame:
    """Users whose columns are alike: Normal, or zero-heavy with lognormal baskets."""
    if kind == "normal":
        values = rng.normal(1.0, 1.0, (n, columns))
    else:
        values = (rng.random((n, columns)) < 0.3) * rng.lognormal(0.0, 1.5, (n, columns))
    named = {f"c{j}": values[:, j] for j in range(columns)}
    return pl.DataFrame({"y": values.sum(axis=1) + rng.normal(0.0, 1.0, n), **named})


def _joint(params: dict, rng: np.random.Generator) -> dict[str, Any]:
    """One index fitted on past users, then control and treatment alike: the joint shift of control."""
    columns, size, kind = params["columns"], params["control"], params["kind"]
    names = [f"c{j}" for j in range(columns)]
    index = incr.surrogate.fit(_many(rng, PAST_N, columns, kind), outcome="y", short_term=names)
    control = _many(rng, size, columns, kind).with_columns(arm=pl.lit("c"))
    treatment = _many(rng, size, columns, kind).with_columns(arm=pl.lit("t"))
    table = pl.concat([control, treatment])
    result = incr.analyze(
        table, metrics=[incr.long_term(index, name="long")], arm="arm", control="c"
    )
    return {"shift": float(cast(float, result.rows[0].extra["inputs_shift"]))}


def _users_table(rng: np.random.Generator, n: int, law: str) -> pl.DataFrame:
    """Users of one population: the guide's shop, lognormal baskets, or Normal columns."""
    if law == "shop":
        bought = rng.random(n) < 0.2
        spend = bought * rng.gamma(2.0, 25.0, n)
        before = rng.gamma(2.0, 10.0, n)
        repeat = bought * (60 + 12 * np.sqrt(spend)) * rng.gamma(4.0, 0.25, n)
        revenue = spend + repeat + 2 * before + rng.gamma(2.0, 5.0, n)
        return pl.DataFrame(
            {
                "revenue_180d": revenue,
                "revenue_14d": spend,
                "bought_14d": bought.astype(float),
                "pre_revenue": before,
            }
        )
    if law == "lognormal":
        bought = rng.random(n) < 0.2
        s1, s2 = bought * rng.lognormal(0.0, 1.5, n), bought.astype(float)
    else:
        s1, s2 = rng.normal(10.0, 3.0, n), rng.normal(0.2, 0.4, n)
    x = rng.normal(0.0, 1.0, n)
    y = 5.0 + 2.0 * s1 + 3.0 * s2 + 0.5 * x + rng.normal(0.0, 2.0, n)
    return pl.DataFrame({"y": y, "s1": s1, "s2": s2, "x": x})


def _users(params: dict, rng: np.random.Generator) -> dict[str, Any]:
    """An index fitted on one part of 2,500 alike users, checked on another part."""
    law = params["law"]
    names = SHOP if law == "shop" else GENERIC
    fitted = _users_table(rng, PART_N, law)
    index = incr.surrogate.fit(
        fitted,
        outcome=names.outcome,
        short_term=names.short,
        covariate=names.covariate,
    )
    check = incr.surrogate.check_users(index, _users_table(rng, PART_N, law))
    out: dict[str, Any] = {}
    if check.level is not None and check.level_se is not None:
        out["level"] = int(abs(check.level) > Z * check.level_se)
    for one in check.weights:
        if one.change is not None and one.change_se is not None:
            out[one.column] = int(abs(one.change) > Z * one.change_se)
    return out


def _tipping(params: dict, rng: np.random.Generator) -> dict[str, Any]:
    """Past gaps spread around a common value; does the range cover a further experiment's gap?

    The spread is a multiple of the error of a 16,000-user experiment; with unequal sizes each
    past experiment has its own error, from 800 to 80,000 users.
    """
    count, spread = params["past"], params["spread"]
    if params["sizes"] == "equal":
        sizes = np.full(count, 16_000)
    else:
        sizes = np.exp(rng.uniform(np.log(800.0), np.log(80_000.0), count)).round().astype(int)
    se = np.sqrt(16_000 / sizes)
    diff = spread * rng.normal(size=count) + se * rng.normal(size=count)
    gaps = tuple(
        ExperimentGap(
            experiment=f"e{k}",
            arms=1,
            n_control=int(sizes[k] // 2),
            n_treatment=int(sizes[k] - sizes[k] // 2),
            diff=float(diff[k]),
            diff_se=float(se[k]),
            log=None,
            log_lift_se=None,
            level=None,
            level_se=None,
        )
        for k in range(count)
    )
    check = IndexCheck(
        outcome="y",
        columns=("s1",),
        constant=0.0,
        weights=(1.0,),
        alpha=0.05,
        better=None,
        arms=(),
        experiments=gaps,
    )
    ends = check.new_gap("diff")
    assert ends is not None  # every cell has four past experiments or more
    low, high = ends
    new = spread * rng.normal()
    return {"covered": int(low <= new <= high), "width": float(high - low)}


WORK = {"tenths": _tenths, "joint": _joint, "users": _users, "tipping": _tipping}


def _run_block(job: tuple[str, int, int, int, Path]) -> tuple[str, Path, float]:
    name, seed, start, stop, path = job
    setting = SETTINGS[name]
    began = time.perf_counter()
    runs = [WORK[setting.part](setting.params, _rng(seed, name, run)) for run in range(start, stop)]
    seconds = time.perf_counter() - began
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"seconds": seconds, "runs": runs}))
    os.replace(tmp, path)
    return name, path, seconds


def _load(out: Path, name: str, seed: int) -> tuple[list[dict[str, Any]], float]:
    runs: list[dict[str, Any]] = []
    seconds = 0.0
    for path in sorted((out / name / f"seed{seed}").glob("block-*.json")):
        block = json.loads(path.read_text())
        runs += block["runs"]
        seconds += block["seconds"]
    return runs, seconds


def _summary(values: list[float]) -> tuple[int, float, float]:
    arr = np.asarray(values, dtype=float)
    se = float(arr.std(ddof=1) / math.sqrt(arr.size)) if arr.size > 1 else float("nan")
    return arr.size, float(arr.mean()), se


def _table_rows(name: str, setting: Setting, runs: list[dict[str, Any]]) -> list[str]:
    """One row per measure: runs, those left out for want of a value, the value with one standard
    error, and the bar's verdict."""
    rows = []
    for key in dict.fromkeys(k for run in runs for k in run):
        values = [run[key] for run in runs if run.get(key) is not None]
        left = sum(key in run and run[key] is None for run in runs)
        if not values:
            rows.append(f"| {name} | {key} | 0 | {left} | none | | |")
            continue
        count, mean, se = _summary(values)
        bar, verdict = "", ""
        if key in setting.judged:
            bar = f"{BAR:.3f}"
            verdict = "printed" if mean <= BAR else "over, not printed"
        rows.append(
            f"| {name} | {key} | {count} | {left} | {mean:.4f} ± {se:.4f} | {bar} | {verdict} |"
        )
    return rows


def _joint_rows(name: str, runs: list[dict[str, Any]]) -> list[str]:
    values = np.asarray([run["shift"] for run in runs if run.get("shift") is not None])
    if values.size == 0:
        return []
    return [
        f"| {name} | {values.size} | {values.mean():.4f} | {np.median(values):.4f} | "
        f"{np.percentile(values, 95):.4f} | {np.mean(values == 0):.1%} |"
    ]


def report(out: Path, names: list[str], seed: int, jobs: int) -> None:
    """Print one Markdown table per part from the saved runs, with the cost of each cell."""
    parts: dict[str, list[str]] = {part: [] for part in WORK}
    timing = []
    projected = 0.0
    for name in names:
        setting = SETTINGS[name]
        runs, seconds = _load(out, name, seed)
        if not runs:
            continue
        per_run = seconds / len(runs)
        projected += setting.runs * per_run
        timing.append(f"| {name} | {len(runs)} | {setting.runs} | {per_run:.2f} |")
        if setting.part == "joint":
            parts["joint"] += _joint_rows(name, runs)
        else:
            parts[setting.part] += _table_rows(name, setting, runs)
    heads = {
        "tenths": "| Cell | Measure | Runs | Left out | Share ± one error | Bar | Verdict |",
        "users": "| Cell | Measure | Runs | Left out | Share ± one error | Bar | Verdict |",
        "tipping": "| Cell | Measure | Runs | Left out | Value ± one error | Bar | Verdict |",
        "joint": "| Cell | Runs | Mean | Median | 95th percentile | At zero |",
    }
    titles = {
        "tenths": "Tenths: uneven = share of an experiment's tenths that differ; trend = share "
        "of histories whose trend leaves out zero.",
        "joint": "Joint shift: inputs_shift of alike users.",
        "users": "Users check: share of intervals that leave out zero; the constant is '(constant)'.",
        "tipping": "Tipping range: covered = share of new gaps inside new_gap; width = its width.",
    }
    for part in ("tenths", "joint", "users", "tipping"):
        if not parts[part]:
            continue
        print(f"\n### {part.capitalize()}\n\n{titles[part]}\n")
        print(heads[part])
        print("|" + "---|" * (heads[part].count("|") - 1))
        print("\n".join(parts[part]))
    print("\n### Cost\n\n| Cell | Runs done | Runs planned | Seconds a run |\n|---|---|---|---|")
    print("\n".join(timing))
    print(
        f"\nFull run at {jobs} jobs, projected from these blocks: {projected / jobs / 3600:.2f} h"
    )


def run(out: Path, names: list[str], seed: int, scale: float, jobs: int) -> None:
    pending: list[tuple[str, int, int, int, Path]] = []
    for name in names:
        total = max(1, round(SETTINGS[name].runs * scale))
        folder = out / name / f"seed{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        for block, start in enumerate(range(0, total, BLOCK)):
            stop = min(total, start + BLOCK)
            path = folder / f"block-{block:05d}.json"
            if not path.exists() or len(json.loads(path.read_text())["runs"]) < stop - start:
                pending.append((name, seed, start, stop, path))
    with ProcessPoolExecutor(jobs) as pool:
        for name, path, seconds in pool.map(_run_block, pending):
            print(f"{name} {path.name}: {seconds:.1f} s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, help="the folder the runs are saved in")
    parser.add_argument("--report", type=Path, help="print the tables of the runs in this folder")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--runs-scale", type=float, default=1.0, help="a share of each cell's runs")
    parser.add_argument("--cell", help="one cell only; the names are in SETTINGS")
    parser.add_argument("--jobs", type=int, default=5)
    args = parser.parse_args()
    if args.cell is not None and args.cell not in SETTINGS:
        parser.error(f"no cell {args.cell!r}")
    names = [args.cell] if args.cell is not None else list(SETTINGS)
    if args.report is not None:
        report(args.report, names, args.seed, args.jobs)
    elif args.out is not None:
        run(args.out, names, args.seed, args.runs_scale, args.jobs)
    else:
        parser.error("give --out to run the cells, or --report to print them")


if __name__ == "__main__":
    main()
