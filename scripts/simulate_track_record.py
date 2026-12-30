"""Simulate how often the ranges of `incr.program.record` hold, against the true effects.

`run` writes one JSON line per simulated programme of one cell to `--out`/{cell}.jsonl, and `all`
does so for every cell through a pool; `report` prints the coverage tables from those files.
Run `python scripts/simulate_track_record.py all --programmes 200 --jobs 4 --seed 20261230`, then
`python scripts/simulate_track_record.py report`.
"""

import argparse
import hashlib
import json
import math
import multiprocessing
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl

import increment as incr

DEFAULT_OUT = Path("track-record-simulation")  # the folder of the cells' files, under the cwd
N = 10_000  # units per experiment unless the cell is mixed; ten equal days of them
LOOKS = 5  # planned looks; each reads one more fifth of the units
MONITORED = 0.3  # chance that an experiment of a looks cell is monitored
UNITS = 20_000.0  # units each launched experiment gets
METRIC = "revenue"
SCALES = ("lift", "diff")
MEAN, SD = 10.0, 30.0  # control's revenue: lognormal, three times as spread as its mean
SIGMA2 = math.log(1 + (SD / MEAN) ** 2)
SIGMA = math.sqrt(SIGMA2)
MU = math.log(MEAN) - SIGMA2 / 2
TARGETS = (
    ("Average lift", ("lift", "average")),
    ("Average diff", ("diff", "average")),
    ("Next lift", ("lift", "next")),
    ("Next diff", ("diff", "next")),
    ("Shipped", ("shipped",)),
)


def _setting(k, effects, arms, *, covariate=False, looks=False, mixed=False):
    return {
        "k": k,
        "effects": effects,
        "arms": arms,
        "covariate": covariate,
        "looks": looks,
        "mixed": mixed,
    }


def _cells():
    """The nineteen cells, the K=100 ones first."""
    cells = {}
    for k in (100, 30, 10):
        for effects in ("a", "b"):
            for arms in ("even", "uneven"):
                cells[f"k{k}-{effects}-{arms}"] = _setting(k, effects, arms)
    cells["k30-a-even-covariate"] = _setting(30, "a", "even", covariate=True)
    cells["k30-a-even-looks"] = _setting(30, "a", "even", looks=True)
    cells["k30-a-even-mixed"] = _setting(30, "a", "even", mixed=True)
    cells["k5-a-even"] = _setting(5, "a", "even")
    cells["k5-b-even"] = _setting(5, "b", "even")
    cells["k5-a-uneven"] = _setting(5, "a", "uneven")
    cells["k5-a-even-looks"] = _setting(5, "a", "even", looks=True)
    return dict(sorted(cells.items(), key=lambda item: -item[1]["k"]))


CELLS = _cells()


def programme_seed(root, cell, index):
    """A seed for one programme, the same in every process: from the root, the cell and the index."""
    digest = hashlib.sha256(f"{root}:{cell}:{index}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def draw_lifts(rng, effects, count):
    """True lifts: Normal(0.005, 0.06), or a mixture with heavy tails redrawn until above -0.9."""
    if effects == "a":
        return rng.normal(0.005, 0.06, count)
    lifts = []
    for _ in range(count):
        while True:
            spread = 0.015 if rng.random() < 0.95 else 0.48
            lift = rng.normal(0.005, spread)
            if lift > -0.9:
                break
        lifts.append(lift)
    return lifts


def allocation(setting):
    """The planned shares of control and treatment: half and half, or one unit in ten treated."""
    treated = 0.5 if setting["arms"] == "even" else 0.1
    return {"control": 1 - treated, "treatment": treated}


def experiment_units(rng, setting):
    """The units of one experiment: N, or in a mixed cell exp(Uniform(log 2,000, log 50,000))
    rounded to a multiple of 10."""
    if not setting["mixed"]:
        return N
    return round(math.exp(rng.uniform(math.log(2_000), math.log(50_000))) / 10) * 10


def experiment(rng, lift, setting, units):
    """One experiment's units: control-like draws, the treated ones times (1 + lift)."""
    z = rng.standard_normal(units)
    control_like = np.exp(MU + SIGMA * z)
    treated = round(units * allocation(setting)["treatment"])
    arm = rng.permutation(np.array(["control"] * (units - treated) + ["treatment"] * treated))
    columns = {
        "user_id": np.arange(units),
        "variant": arm,
        "revenue": np.where(arm == "treatment", control_like * (1 + lift), control_like),
        "day": np.arange(units) * 10 // units,
    }
    if setting["covariate"]:  # correlated 0.7 with the log of the control-like draw
        w = 0.7 * z + math.sqrt(1 - 0.7**2) * rng.standard_normal(N)
        columns["before"] = np.exp(MU + SIGMA * w)
    return pl.DataFrame(columns)


def metric(covariate):
    if covariate:
        return incr.mean(METRIC, covariate="before", better="higher")
    return incr.mean(METRIC, better="higher")


def analyse_plain(df, measure, shares):
    design = incr.Randomized(allocation=shares)
    return incr.analyze(
        df, arm="variant", control="control", unit="user_id", metrics=[measure], design=design
    )


def analyse_looks(df, measure, folder, shares, units):
    """Analysed at each look as docs/guides/looks.md says, saving and loading each look, and
    stopping at the first look whose finding is better or worse, else at the last one."""
    plan = incr.Spec(
        arm="variant",
        control="control",
        unit="user_id",
        exposed="day",
        design=incr.Randomized(allocation=shares),
        metrics=[measure],
        sequential=incr.Sequential(method="asymptotic", expected_units=units, looks=LOOKS),
    )
    folder.mkdir(parents=True, exist_ok=True)
    for look in range(1, LOOKS + 1):
        through = df.filter(pl.col("day") <= 2 * look - 1)  # the first look*fifth of the units
        if look == 1:
            result = incr.analyze(through, plan)
        else:
            result = incr.analyze(through, previous=incr.load(folder / f"look{look - 1}.look"))
        result.save(folder / f"look{look}.look")
        if result.row(metric=METRIC).finding in ("better", "worse") or look == LOOKS:
            return result
    raise AssertionError("unreachable: the last look returns")


def interval(lower, upper, truth):
    if lower is None or upper is None:
        return {"range": False, "held": None, "truth": truth}
    held = None if truth is None else bool(lower <= truth <= upper)
    return {"range": True, "held": held, "lower": lower, "upper": upper, "truth": truth}


def score(found, names, lifts, next_lift):
    """What a record gave, and the truths it is measured against, on each scale and for shipped."""
    true = dict(zip(names, lifts, strict=True))
    rows = {row.experiment: row for row in found.experiments}
    lift_on = [name for name in names if rows[name].lift is not None]
    diff_on = [name for name in names if rows[name].diff is not None]
    counted = [
        name
        for name in names
        if rows[name].launched and rows[name].units and rows[name].diff is not None
    ]
    truths = {
        "lift": (
            math.expm1(float(np.mean([math.log1p(true[name]) for name in lift_on])))
            if lift_on
            else None,
            next_lift,
        ),
        "diff": (
            float(np.mean([10 * true[name] for name in diff_on])) if diff_on else None,
            10 * next_lift,
        ),
    }
    lines = {line.scale: line for line in found.lines}
    out = {}
    for scale in SCALES:
        line = lines[scale]
        average, forecast = truths[scale]
        out[scale] = {
            "included": line.included,
            "reason": line.reason,
            "average": interval(line.average_lower, line.average_upper, average),
            "next": interval(line.next_lower, line.next_upper, forecast),
        }
    total = float(sum(rows[name].units * 10 * true[name] for name in counted))
    shipped = found.shipped
    out["shipped"] = {
        "counted": shipped.counted,
        "reason": shipped.reason,
        **interval(shipped.lower, shipped.upper, total),
    }
    out["notes"] = [note.code for note in found.notes]
    return out


def evaluate(rng, setting):
    """One programme: its experiments saved in a store, the record of the store, and its scores."""
    k = setting["k"]
    draws = [float(x) for x in draw_lifts(rng, setting["effects"], k + 1)]
    lifts, next_lift = draws[:k], draws[k]
    names = [f"e{index}" for index in range(k)]
    measure = metric(setting["covariate"])
    shares = allocation(setting)
    launched = []
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        store = incr.Store(folder / "store")
        for name, lift in zip(names, lifts, strict=True):
            units = experiment_units(rng, setting)
            df = experiment(rng, lift, setting, units)
            if setting["looks"] and rng.random() < MONITORED:
                saved = analyse_looks(df, measure, folder / name, shares, units)
            else:
                saved = analyse_plain(df, measure, shares)
            store.save(saved, name)
            launched.append(saved.row(metric=METRIC).finding == "better")
        table = pl.DataFrame(
            {
                "experiment": names,
                "launched": launched,
                "units": pl.Series([UNITS if one else None for one in launched], dtype=pl.Float64),
            }
        )
        found = incr.program.record(store, table, METRIC)
    return score(found, names, lifts, next_lift)


def programme(cell, index, root):
    """One programme's line; a call that raises is recorded with its type and message."""
    seed = programme_seed(root, cell, index)
    line = {"cell": cell, "programme": index, "seed": seed}
    started = time.perf_counter()
    try:
        line |= evaluate(np.random.default_rng(seed), CELLS[cell]) | {"error": None}
    except Exception as error:
        line["error"] = {"type": type(error).__name__, "message": str(error)}
    line["seconds"] = time.perf_counter() - started
    return line


def finished(path, root, cell):
    """The programmes a cell's file already has; a line cut short by a crash is ignored.

    A line from another seed stops the run: one file must hold one seed's programmes."""
    if not path.exists():
        return set()
    done = set()
    for text in path.read_text().splitlines():
        try:
            line = json.loads(text)
            index, seed = line["programme"], line["seed"]
        except (json.JSONDecodeError, KeyError):
            continue
        if seed != programme_seed(root, cell, index):
            raise ValueError(f"{path} holds programmes from another seed; use a new --out")
        done.add(index)
    return done


def run_cell(cell, programmes, root, out):
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{cell}.jsonl"
    done = finished(path, root, cell)
    with path.open("a") as file:
        if path.read_bytes()[-1:] not in (b"", b"\n"):
            file.write("\n")
        for index in range(programmes):
            if index not in done:
                file.write(json.dumps(programme(cell, index, root)) + "\n")
                file.flush()


def load_lines(folder):
    """Every programme line of every cell, in the cells' order, without repeats."""
    lines = {}
    for cell in CELLS:
        path = folder / f"{cell}.jsonl"
        found = {}
        if path.exists():
            for text in path.read_text().splitlines():
                try:
                    line = json.loads(text)
                except json.JSONDecodeError:
                    continue
                found[line["programme"]] = line
        lines[cell] = list(found.values())
    return lines


def share(items):
    """The share of held ranges among the ranges given, with its count, and the share with none."""
    total = len(items)
    given = [one for one in items if one["range"]]
    held = sum(one["held"] is True for one in given)
    none = total - len(given)
    if given:
        text = f"{100 * held / len(given):.1f}% ({held}/{len(given)})"
    else:
        text = "no range given"
    return f"{text}; no range {100 * none / total:.1f}%" if total else "no programmes"


def report(folder):
    lines = load_lines(folder)
    head = (
        "| Cell | Programmes | Errors | "
        + " | ".join(name for name, _ in TARGETS)
        + " | Mean seconds per programme |"
    )
    out = [
        "Share held among ranges given; no range is the share of programmes without one.",
        "",
        head,
    ]
    out.append("|" + "---|" * (len(TARGETS) + 4))
    counts = []
    for cell, cell_lines in lines.items():
        ok = [line for line in cell_lines if line["error"] is None]
        errors = len(cell_lines) - len(ok)
        shares = []
        for _, path in TARGETS:
            items = []
            for line in ok:
                one = line
                for key in path:
                    one = one[key]
                items.append(one)
            shares.append(share(items))
        seconds = [line["seconds"] for line in cell_lines]
        mean = f"{np.mean(seconds):.2f}" if seconds else "-"
        out.append(
            f"| {cell} | {len(cell_lines)} | {errors} | " + " | ".join(shares) + f" | {mean} |"
        )
        counted = Counter()
        for line in ok:
            for scale in SCALES:
                if line[scale]["reason"] is not None:
                    counted[f"reason {scale}: {line[scale]['reason']}"] += 1
            if line["shipped"]["reason"] is not None:
                counted[f"reason shipped: {line['shipped']['reason']}"] += 1
            for code in line["notes"]:
                counted[f"note: {code}"] += 1
        for line in cell_lines:
            if line["error"] is not None:
                counted[f"error: {line['error']['type']}"] += 1
        counts.append((cell, counted))
    out += ["", "| Cell | Reason or note | Programmes |", "|---|---|---|"]
    for cell, counted in counts:
        for key, value in sorted(counted.items()):
            out.append(f"| {cell} | {key} | {value} |")
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("run", help="simulate programmes of one cell")
    one.add_argument("--cell", required=True, choices=list(CELLS))
    one.add_argument("--programmes", type=int, required=True)
    one.add_argument("--seed", type=int, required=True)
    one.add_argument("--out", type=Path, default=DEFAULT_OUT)
    every = commands.add_parser("all", help="every cell, through a pool of processes")
    every.add_argument("--programmes", type=int, required=True)
    every.add_argument("--jobs", type=int, required=True)
    every.add_argument("--seed", type=int, required=True)
    every.add_argument("--out", type=Path, default=DEFAULT_OUT)
    show = commands.add_parser("report", help="print the coverage tables")
    show.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if args.command == "run":
        run_cell(args.cell, args.programmes, args.seed, args.out)
    elif args.command == "all":
        jobs = [(cell, args.programmes, args.seed, args.out) for cell in CELLS]
        with multiprocessing.Pool(args.jobs) as pool:
            pool.starmap(run_cell, jobs, chunksize=1)
    else:
        print(report(args.out))


if __name__ == "__main__":
    main()
