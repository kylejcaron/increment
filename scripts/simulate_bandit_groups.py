"""The simulation of what groups of units gain and cost a bandit, read against six bars.

Run from the repository root: `uv run python scripts/simulate_bandit_groups.py [--smoke]
[--save PATH]`. The worlds, volumes and runs are those of the design's "Evidence the design
needs"; every set of weights is made by the package. Markdown tables and the bar lines go to
standard output, progress to standard error. With `--save`, each finished run is appended to
PATH as one JSON line, and a later run skips the runs it finds there. Nothing imports this file
and no test runs it.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
import zlib
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import IO, Any, cast

import numpy as np
import polars as pl

import increment as incr
from increment.assignment import bandit_weights
from increment.assignment.bandits import BanditWeights

ARMS = {"yes": ("a", "b", "c"), "bar": ("cheap", "dear")}
YES_CASES = (
    "tied",
    "one_arm",
    "visits_add",
    "visits_mult",
    "plan_strong",
    "plan_weak",
    "from_6",
    "smooth",
    "pro_5",
)
NO_BEST_YES = ("tied", "one_arm", "visits_add", "visits_mult")
NO_BEST_BAR = ("kind_flat", "not_clean_cost", "hard_cost")
BAR_CASES = ("hard_clean", "kind_flat", "not_clean_cost", "hard_cost")
BASE_VARY = {"yes": ("plan", "platform", "visits"), "bar": ("kind", "repo", "files")}
YES_GRID = ((2_000, 10), (20_000, 10), (200_000, 10))
BAR_GRID = ((408, 12), (2_000, 10), (20_000, 10))
NO_BEST_GRID = ((20_000, 50),)  # one more horizon, for the cases where no unit's best arm differs
TABLES = ("regret", "groups", "chances", "bar", "columns", "added", "time")
POLARS_THREADS = "POLARS_MAX_THREADS"
REPORT_EVERY = 120.0
TIMED_UNITS = 1_000_000
TIMED_SMOKE_UNITS = 100_000
BAR_ASKS = (
    "updates at which groups appear after none in at most 1.5%, each of 18 rows held alone: "
    "the four yes cases "
    "where no unit's best arm differs, at 2,000 and 20,000 units over 10 updates and at 20,000 "
    "over 50, and the three bar cases at 2,000 and 20,000 over 10",
    "regret at most 1.05 times one set of weights in every yes row, and later right-arm traffic "
    "at least one set's less 0.01 in every bar row",
    "regret at most 0.65 times one set, at 20,000 units over 10 updates, where the best arm "
    "differs strongly by plan, and from 6 visits",
    "at least 85% of groups reading 0.9 or more are right, where best arms differ, at 20,000 and "
    "200,000 units, and for the hard bar case at 20,000 units",
    "at least 85% of later traffic on the right arm for hard work where cheap fails the bar, "
    "at 2,000 units over 10 updates",
    "one call on 1,000,000 units, five properties and three arms, at most 10 seconds",
)


@dataclass(frozen=True)
class Config:
    family: str  # "yes": a yes or no goal with three arms; "bar": a cost with a bar, two arms
    case: str
    units: int
    updates: int
    entry: bool = False  # the third arm joins after the fifth update
    country: bool = False  # the tree is also cut by a column of 50 values


@dataclass
class YesWorld:
    props: dict[str, np.ndarray]
    assign: np.ndarray  # the uniform draw that sends each unit to an arm, shared by policies
    chance: np.ndarray  # each arm's chance of a yes, by unit
    yes: np.ndarray  # the outcome each arm would give


@dataclass
class BarWorld:
    props: dict[str, np.ndarray]
    assign: np.ndarray
    cost: np.ndarray  # the cost each arm would show
    clean: np.ndarray  # 1 where the arm would be clean
    chance: np.ndarray  # each arm's chance of being clean, by unit
    expected: np.ndarray  # each arm's expected cost, by unit
    right: np.ndarray  # the arm that is right for each unit


World = YesWorld | BarWorld


@dataclass
class Run:
    regret: float
    regret_late: float  # after the third arm joins; nan when it does not
    later_right: float  # bar: later traffic on the right arm; nan for yes or no
    new_groups: int  # updates at which groups appear after none
    changed: int  # updates with a group that the update before did not have, by its name
    any_group: bool
    readings: list[tuple[float, bool | None]]  # groups reading 0.9 or more, and whether right
    refusals: Counter[str]


Job = tuple[Config, int]
Results = dict[Config, list[dict[str, Run]]]


def additions(case: str, pro: np.ndarray, v: np.ndarray) -> np.ndarray:
    n = len(pro)
    if case == "tied":
        return np.zeros((n, 3))
    if case in ("one_arm", "visits_add"):
        return np.broadcast_to(np.array([0.0, 0.01, 0.03]), (n, 3))
    if case == "plan_strong":
        return pick(pro, [0, 0.08, 0], [0, 0, 0.06])
    if case == "plan_weak":
        return pick(pro, [0, 0.03, 0], [0, 0, 0.02])
    if case == "from_6":
        return pick(v >= 6, [0, 0.08, 0], [0, 0, 0.06])
    if case == "smooth":
        return np.column_stack([np.zeros(n), 0.015 * (v - 4), np.full(n, 0.02)])
    if case == "pro_5":
        return pick(pro & (v >= 5), [0, 0.10, 0], [0, 0, 0.05])
    raise ValueError(case)


def pick(mask: np.ndarray, on: list[float], off: list[float]) -> np.ndarray:
    return np.where(mask[:, None], np.array(on, float), np.array(off, float))


def yes_world(rng: np.random.Generator, case: str, n: int) -> World:
    pro = rng.random(n) < 0.2
    visits = rng.poisson(4, n)
    v = visits.astype(float)
    if case == "visits_mult":
        base = np.clip(0.04 + 0.03 * v, 0.02, 0.6)
        chance = base[:, None] * np.array([1.0, 1.1, 1.3])
    else:
        base = 0.05 + 0.04 * v if case == "visits_add" else 0.08 + 0.05 * pro + 0.01 * (v - 4)
        chance = base[:, None] + additions(case, pro, v)
    chance = np.clip(chance, 0.02, 0.9)
    props = {
        "plan": np.where(pro, "pro", "free"),
        "platform": rng.choice(["android", "ios", "web"], n, p=[0.48, 0.48, 0.04]),
        "visits": visits,
    }
    return YesWorld(props, rng.random(n), chance=chance, yes=rng.random((n, 3)) < chance)


def bar_world(rng: np.random.Generator, case: str, n: int) -> World:
    hard = rng.random(n) < 0.3
    cheap_clean = np.where(hard & (case == "hard_clean"), 0.60, 0.95)
    clean_chance = np.column_stack([cheap_clean, np.full(n, 0.97)])
    doubled = np.where(hard & (case == "hard_cost"), 2.0, 1.0)
    mult = np.column_stack([doubled, doubled])
    penalty = 3.0 if case == "not_clean_cost" else 1.0
    mean = np.array([0.25, 8.9])
    sd = np.array([0.7, 0.9])
    cost = mult * np.exp(np.log(mean) - sd**2 / 2 + sd * rng.standard_normal((n, 2)))
    clean = rng.random((n, 2)) < clean_chance
    expected = mult * mean * (clean_chance + penalty * (1 - clean_chance))
    right = np.argmin(np.where(clean_chance >= 0.9, expected, np.inf), axis=1)
    props = {
        "kind": np.where(hard, "hard", "easy"),
        "repo": rng.choice(["a", "b", "c"], n),
        "files": rng.poisson(3, n),
    }
    return BarWorld(
        props,
        rng.random(n),
        cost=cost * np.where(clean, 1.0, penalty),
        clean=clean.astype(np.int64),
        chance=clean_chance,
        expected=expected,
        right=right,
    )


def make_world(family: str, case: str, n: int, rng: np.random.Generator) -> World:
    world = yes_world(rng, case, n) if family == "yes" else bar_world(rng, case, n)
    world.props["country"] = rng.integers(0, 50, n).astype(str)
    return world


def units_frame(world: World, lo: int, hi: int, vary: tuple[str, ...]) -> pl.DataFrame:
    columns: dict[str, np.ndarray] = {"id": np.arange(lo, hi)}
    columns.update({name: world.props[name][lo:hi] for name in vary})
    return pl.DataFrame(columns)


def observed(
    world: World, lo: int, hi: int, arm: np.ndarray, arms: tuple[str, ...], vary: tuple[str, ...]
) -> pl.DataFrame:
    rows = np.arange(hi - lo)
    columns: dict[str, np.ndarray] = {"id": np.arange(lo, hi), "arm": np.array(arms)[arm]}
    columns.update({name: world.props[name][lo:hi] for name in vary})
    if isinstance(world, YesWorld):
        columns["y"] = world.yes[lo:hi][rows, arm].astype(np.int64)
    elif isinstance(world, BarWorld):
        columns["cost"] = world.cost[lo:hi][rows, arm]
        columns["clean"] = world.clean[lo:hi][rows, arm]
    return pl.DataFrame(columns)


def options(family: str, vary: tuple[str, ...], *, designed: bool) -> dict[str, Any]:
    if family == "yes":
        goal: dict[str, Any] = {"maximize": "y", "metrics": [incr.conversion("y")]}
    else:
        goal = {
            "minimize": "cost",
            "metrics": [incr.mean("cost"), incr.conversion("clean")],
            "require": {"clean": {"at_least": 0.9}},
        }
    if designed:  # the arm that joins has no rows yet; the design gives it weight
        goal["design"] = incr.Randomized(allocation=dict.fromkeys(ARMS["yes"], 1 / 3))
    return {"arm": "arm", "unit": "id", "vary_by": list(vary) or None, **goal}


def weights_for(
    current: BanditWeights | None, frame: pl.DataFrame, arms: tuple[str, ...], present: np.ndarray
) -> np.ndarray:
    if current is None:
        weights = np.zeros((frame.height, len(arms)))
        weights[:, present] = 1 / present.sum()
        return weights
    served = cast(pl.DataFrame, current.to_frame(frame))
    weights = np.zeros((frame.height, len(arms)))
    for j, arm in enumerate(arms):
        if arm in served.columns:
            weights[:, j] = served[arm].to_numpy()
    return weights / weights.sum(axis=1, keepdims=True)


def draw_arm(weights: np.ndarray, uniform: np.ndarray) -> np.ndarray:
    cumulative = np.cumsum(weights, axis=1)
    cumulative[:, -1] = 1.0
    return np.argmax(cumulative > uniform[:, None], axis=1)


def group_truth(world: World, members: np.ndarray, hi: int) -> str | None:
    if not members.any():
        return None
    if isinstance(world, YesWorld):
        score = world.chance[:hi][members].mean(axis=0)
        names = ARMS["yes"]
    else:
        # The right arm is the cheapest whose average chance of clean clears 0.9 over the group.
        clean = world.chance[:hi][members].mean(axis=0)
        cost = world.expected[:hi][members].mean(axis=0)
        score = np.where(clean >= 0.9, -cost, -np.inf)
        names = ARMS["bar"]
    ordered = np.sort(score)
    top, second = ordered[-1], ordered[-2]
    if not np.isfinite(top) or top - second <= 1e-9:
        return None
    return names[int(np.argmax(score))]


def readings_of(
    current: BanditWeights, labels: np.ndarray, world: World, hi: int
) -> list[tuple[float, bool | None]]:
    found: list[tuple[float, bool | None]] = []
    for group in current.segments:
        if not group.segment:
            continue
        chance = group.chance_right_pick
        reading = max(chance.values())
        if reading < 0.9:
            continue
        pick_arm = max(chance, key=chance.__getitem__)
        truth = group_truth(world, labels[:hi] == group.segment, hi)
        found.append((float(reading), None if truth is None else pick_arm == truth))
    return found


def run_policy(config: Config, world: World, vary: tuple[str, ...]) -> Run:
    arms = ARMS[config.family]
    n, updates = config.units, config.updates
    bounds = np.linspace(0, n, updates + 1).astype(int)
    present = np.ones(len(arms), bool)
    if config.entry:
        present[-1] = False
    regret = np.zeros(n)
    right = np.zeros(n)
    parts: list[pl.DataFrame] = []
    current: BanditWeights | None = None
    before: set[str] = set()
    refusals: Counter[str] = Counter()
    new_groups = 0
    changed = 0
    any_group = False
    found: list[tuple[float, bool | None]] = []
    for k in range(updates):
        lo, hi = int(bounds[k]), int(bounds[k + 1])
        weights = weights_for(current, units_frame(world, lo, hi, vary), arms, present)
        arm = draw_arm(weights, world.assign[lo:hi])
        if isinstance(world, YesWorld):
            chance = world.chance[lo:hi]
            regret[lo:hi] = chance.max(axis=1) - (weights * chance).sum(axis=1)
        else:
            right[lo:hi] = weights[np.arange(hi - lo), world.right[lo:hi]]
        parts.append(observed(world, lo, hi, arm, arms, vary))
        if k == updates - 1:
            break
        if config.entry and k == 4:
            present[-1] = True
        designed = config.entry and k >= 4
        try:
            current = bandit_weights(
                pl.concat(parts), **options(config.family, vary, designed=designed)
            )
        except incr.IncrementError as error:
            refusals[error.code] += 1
            continue
        names = {group.segment for group in current.segments if group.segment}
        new_groups += int(bool(names) and not before)
        changed += int(bool(names - before))
        any_group = any_group or bool(names)
        before = names
        if vary:
            frame = cast(pl.DataFrame, current.to_frame(units_frame(world, 0, hi, vary)))
            found += readings_of(current, frame["segment"].to_numpy(), world, hi)
    late = int(bounds[updates // 2])
    return Run(
        regret=float(regret.mean()),
        regret_late=float(regret[bounds[5] :].mean()) if config.entry else float("nan"),
        later_right=float(right[late:].mean()) if isinstance(world, BarWorld) else float("nan"),
        new_groups=new_groups,
        changed=changed,
        any_group=any_group,
        readings=found,
        refusals=refusals,
    )


def simulate(job: Job) -> tuple[Config, int, dict[str, Run], float]:
    config, run = job
    started = time.perf_counter()
    seed = [0, zlib.crc32(repr(config).encode()), run]
    world = make_world(config.family, config.case, config.units, np.random.default_rng(seed))
    base = BASE_VARY[config.family]
    runs = {"single": run_policy(config, world, ()), "tree": run_policy(config, world, base)}
    if config.country:
        runs["tree_country"] = run_policy(config, world, (*base, "country"))
    return config, run, runs, time.perf_counter() - started


def timed_call(units: int) -> float:
    rng = np.random.default_rng([0, 6])
    pro = rng.random(units) < 0.2
    arm = rng.integers(0, 3, units)
    # The best arm is b for pro and c for free, so the right arm differs by plan.
    chance = np.where(pro, np.array([0.12, 0.15, 0.10])[arm], np.array([0.10, 0.08, 0.12])[arm])
    frame = pl.DataFrame(
        {
            "id": np.arange(units),
            "arm": np.array(ARMS["yes"])[arm],
            "y": (rng.random(units) < chance).astype(np.int64),
            "plan": np.where(pro, "pro", "free"),
            "platform": rng.choice(["android", "ios", "web"], units),
            "visits": rng.poisson(4, units),
            "country": rng.integers(0, 50, units).astype(str),
            "tenure": rng.integers(0, 12, units),
        }
    )
    started = time.perf_counter()
    bandit_weights(
        frame,
        arm="arm",
        unit="id",
        metrics=[incr.conversion("y")],
        maximize="y",
        vary_by=["plan", "platform", "visits", "country", "tenure"],
    )
    return time.perf_counter() - started


def processor() -> str:
    try:
        found = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return platform.processor() or platform.machine()
    return found.stdout.strip()


def machine() -> dict[str, str]:
    memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    return {
        "processor": processor(),
        "cores": str(os.cpu_count()),
        "memory_gb": f"{memory / 2**30:.0f}",
        "python": platform.python_version(),
        "polars": pl.__version__,
    }


def timed_record(units: int) -> dict[str, Any]:
    """Three timed calls, run alone: the least is reported, with the load before each."""
    details = machine()
    print(f"timing on {details}", file=sys.stderr, flush=True)
    times: list[float] = []
    loads: list[float] = []
    for number in range(1, 4):
        loads.append(os.getloadavg()[0])
        print(
            f"timed call {number} of 3 at {units:,} units, load average {loads[-1]:.2f}",
            file=sys.stderr,
            flush=True,
        )
        times.append(timed_call(units))
    return {
        "kind": "timed",
        "units": units,
        "seconds": min(times),
        "times": times,
        "loads": loads,
        "machine": details,
    }


def full_units(units: int) -> int:
    return units


def smoke_units(units: int) -> int:
    return {200_000: 20_000, 20_000: 2_000}.get(units, units)


def key(
    scale: Callable[[int], int],
    family: str,
    case: str,
    units: int,
    updates: int,
    **flags: bool,
) -> Config:
    return Config(family, case, scale(units), updates, **flags)


def yes_plan(scale: Callable[[int], int], cases: Sequence[str] = YES_CASES) -> list[Config]:
    out = [key(scale, "yes", c, n, u) for c in cases for n, u in YES_GRID]
    out += [key(scale, "yes", c, n, u) for c in cases if c in NO_BEST_YES for n, u in NO_BEST_GRID]
    return out


def bar_plan(scale: Callable[[int], int], cases: Sequence[str] = BAR_CASES) -> list[Config]:
    return [key(scale, "bar", c, n, u) for c in cases for n, u in BAR_GRID]


def plan(tables: Sequence[str], scale: Callable[[int], int]) -> list[Config]:
    out: list[Config] = []
    if "regret" in tables:
        out += yes_plan(scale)
    if "groups" in tables:
        out += yes_plan(scale, NO_BEST_YES) + bar_plan(scale, NO_BEST_BAR)
    if "chances" in tables:
        out += yes_plan(scale) + bar_plan(scale)
    if "bar" in tables:
        out += bar_plan(scale)
    if "columns" in tables:
        out += [
            key(scale, "yes", c, n, 10, country=True)
            for c in ("one_arm", "visits_mult", "plan_strong")
            for n in (2_000, 20_000)
        ]
    if "added" in tables:
        out += [
            key(scale, "yes", c, 20_000, 10, entry=True) for c in ("plan_strong", "visits_mult")
        ]
    return list(dict.fromkeys(out))


def runs_for(config: Config, args: argparse.Namespace) -> int:
    if args.runs:
        return args.runs
    if args.smoke:
        return 4
    return 100 if config.units >= 200_000 else 400


def values(results: Results, config: Config, policy: str, attr: str) -> np.ndarray:
    return np.array([getattr(one[policy], attr) for one in results[config]], dtype=float)


def ratio(results: Results, config: Config, policy: str) -> float:
    single = values(results, config, "single", "regret").mean()
    other = values(results, config, policy, "regret").mean()
    return float(other / single) if single > 1e-12 else float("nan")


def ratio_half(results: Results, config: Config, policy: str) -> float:
    single = values(results, config, "single", "regret")
    other = values(results, config, policy, "regret")
    if single.mean() <= 1e-12:
        return float("nan")
    return float(1.96 * (other - single).std(ddof=1) / np.sqrt(len(single)) / single.mean())


def new_rate(
    results: Results, config: Config, policy: str = "tree", count: str = "new_groups"
) -> float:
    """The share of updates at which groups appear after none; with `count="changed"`, of
    updates with a group that the update before did not have.
    """
    return float(values(results, config, policy, count).mean() / (config.updates - 1))


def right_share(results: Results, config: Config) -> tuple[int, float]:
    readings = [r for one in results[config] for r in one["tree"].readings]
    decided = [right for _, right in readings if right is not None]
    return len(readings), float(np.mean(decided)) if decided else float("nan")


def share_cell(total: int, share: float) -> str:
    if total == 0:
        return "no reading"
    return "no decided reading" if np.isnan(share) else fmt(share)


def fmt(value: float, digits: int = 3) -> str:
    return "n/a" if np.isnan(value) else f"{value:.{digits}f}"


def markdown(title: str, header: list[str], rows: list[list[str]]) -> str:
    lines = [f"## {title}", "", "| " + " | ".join(header) + " |"]
    lines.append("|" + "|".join("---" for _ in header) + "|")
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def table_sections(results: Results, configs: list[Config], tables: Sequence[str]) -> list[str]:
    out: list[str] = []
    if "regret" in tables:
        rows = []
        for c in configs:
            if c.family == "yes" and not (c.entry or c.country):
                single = values(results, c, "single", "regret").mean()
                tree = values(results, c, "tree", "regret").mean()
                rows.append([
                    c.case, f"{c.units:,}", str(c.updates), fmt(single, 4), fmt(tree, 4),
                    fmt(ratio(results, c, "tree")), fmt(ratio_half(results, c, "tree")),
                ])  # fmt: skip
        out.append(markdown(
            "Regret: average over units, one set of weights and by groups",
            ["case", "units", "updates", "one set", "by groups", "ratio", "95% half-width"],
            rows,
        ))  # fmt: skip
    if "groups" in tables:
        rows = [
            [c.family, c.case, f"{c.units:,}", str(c.updates), fmt(new_rate(results, c), 4),
             fmt(new_rate(results, c, count="changed"), 4),
             fmt(values(results, c, "tree", "any_group").mean())]
            for c in configs
            if c.case in NO_BEST_YES + NO_BEST_BAR and not (c.entry or c.country)
        ]  # fmt: skip
        out.append(markdown(
            "Where no unit's best arm differs: updates at which groups appear after none",
            ["family", "case", "units", "updates", "updates at which groups appear after none",
             "updates with a group the update before lacked", "bandits with a group"],
            rows,
        ))  # fmt: skip
    if "chances" in tables:
        rows = []
        for c in configs:
            if not (c.entry or c.country):
                total, share = right_share(results, c)
                rows.append([c.family, c.case, f"{c.units:,}", str(c.updates), str(total),
                             share_cell(total, share)])  # fmt: skip
        out.append(markdown(
            "Groups reading 0.9 or more, and how many of them are right",
            ["family", "case", "units", "updates", "groups reading 0.9 or more", "share right"],
            rows,
        ))  # fmt: skip
    if "bar" in tables:
        rows = []
        for c in configs:
            if c.family == "bar" and not (c.entry or c.country):
                single = values(results, c, "single", "later_right").mean()
                tree = values(results, c, "tree", "later_right").mean()
                rows.append([c.case, f"{c.units:,}", str(c.updates), fmt(single), fmt(tree),
                             fmt(tree - single)])  # fmt: skip
        out.append(markdown(
            "Bar case: later traffic on the right arm",
            ["case", "units", "updates", "one set", "by groups", "difference"],
            rows,
        ))  # fmt: skip
    if "columns" in tables:
        rows = [
            [c.case, f"{c.units:,}", fmt(ratio(results, c, "tree_country")),
             fmt(new_rate(results, c)), fmt(new_rate(results, c, "tree_country"))]
            for c in configs
            if c.country
        ]  # fmt: skip
        out.append(markdown(
            "A column of 50 values added to the groups' properties",
            ["case", "units", "regret ratio with it",
             "updates at which groups appear after none, without it",
             "updates at which groups appear after none, with it"],
            rows,
        ))  # fmt: skip
    if "added" in tables:
        rows = []
        for c in configs:
            if c.entry:
                late_ratio = (
                    values(results, c, "tree", "regret_late").mean()
                    / values(results, c, "single", "regret_late").mean()
                )
                rows.append([c.case, fmt(new_rate(results, c), 4),
                             fmt(values(results, c, "tree", "any_group").mean()),
                             fmt(late_ratio)])  # fmt: skip
        out.append(markdown(
            "The third arm joins after the fifth update",
            ["case", "updates at which groups appear after none", "bandits with a group",
             "regret ratio after it joins"],
            rows,
        ))  # fmt: skip
    return out


def variant(config: Config) -> str:
    extra = " + third arm joins" if config.entry else ""
    return config.case + extra + (" + 50-value column" if config.country else "")


def time_table(
    configs: list[Config],
    spent: dict[Config, float],
    counts: dict[Config, int],
    timed: dict[str, Any],
) -> str:
    rows = [
        [c.family, variant(c), f"{c.units:,}", str(c.updates), str(counts[c]),
         f"{spent[c] / counts[c]:.3f}"]
        for c in configs
    ]  # fmt: skip
    rows.append(["one call", "five properties, three arms", f"{timed['units']:,}", "1", "1",
                 f"{timed['seconds']:.2f}"])  # fmt: skip
    return markdown(
        "Time: seconds per bandit, and one call",
        ["family", "case", "units", "updates", "bandits", "seconds per bandit"],
        rows,
    )


def bar_line(number: int, measured: str, *, met: bool) -> str:
    return f"Bar {number}: {BAR_ASKS[number - 1]}. Measured: {measured}. " + (
        "met." if met else "not met."
    )


def bar1(results: Results) -> tuple[str, bool]:
    rows = [
        Config("yes", c, n, u)
        for c in NO_BEST_YES
        for n, u in ((2_000, 10), (20_000, 10), (20_000, 50))
    ]
    rows += [Config("bar", c, n, u) for c in NO_BEST_BAR for n, u in ((2_000, 10), (20_000, 10))]
    rates = [new_rate(results, c) for c in rows]
    worst = max(rates)
    other = max(new_rate(results, c, count="changed") for c in rows)
    said = (
        f"worst {worst:.4f} updates at which groups appear after none, over {len(rows)} rows; "
        f"counting every update with a group the update before lacked, worst {other:.4f}"
    )
    return said, all(rate <= 0.015 for rate in rates)


def bar2(results: Results) -> tuple[str, bool]:
    yes = [c for c in results if c.family == "yes" and not (c.entry or c.country)]
    bars = [c for c in results if c.family == "bar" and not (c.entry or c.country)]
    regret_ok = all(
        values(results, c, "tree", "regret").mean()
        <= 1.05 * values(results, c, "single", "regret").mean() + 1e-9
        for c in yes
    )
    worst = max(
        (r for r in (ratio(results, c, "tree") for c in yes) if not np.isnan(r)),
        default=float("nan"),
    )
    gap = min(
        values(results, c, "tree", "later_right").mean()
        - values(results, c, "single", "later_right").mean()
        for c in bars
    )
    return f"worst regret ratio {worst:.3f}, worst traffic difference {gap:+.3f}", (
        regret_ok and gap >= -0.01
    )


def bar3(results: Results) -> tuple[str, bool]:
    plan_c = Config("yes", "plan_strong", 20_000, 10)
    visit_c = Config("yes", "from_6", 20_000, 10)
    rp, rv = ratio(results, plan_c, "tree"), ratio(results, visit_c, "tree")
    return f"plan {rp:.3f}, from 6 visits {rv:.3f}", rp <= 0.65 and rv <= 0.65


def bar4(results: Results) -> tuple[str, bool]:
    rows = [Config("yes", c, n, 10) for c in ("plan_strong", "plan_weak", "from_6", "smooth", "pro_5")
            for n in (20_000, 200_000)]  # fmt: skip
    rows.append(Config("bar", "hard_clean", 20_000, 10))
    reads = [right_share(results, c) for c in rows]
    no_reading = sum(total == 0 for total, _ in reads)
    finite = [share for _, share in reads if not np.isnan(share)]
    worst = min(finite, default=float("nan"))
    return (
        f"lowest share right {fmt(worst)}; {no_reading} of {len(rows)} rows had no reading",
        bool(finite) and worst >= 0.85,
    )


def bar5(results: Results) -> tuple[str, bool]:
    hard = Config("bar", "hard_clean", 2_000, 10)
    share = float(values(results, hard, "tree", "later_right").mean())
    return f"{share:.3f}", share >= 0.85


def bar6(timed: dict[str, Any]) -> tuple[str, bool]:
    seconds = timed["seconds"]
    return f"{seconds:.2f} s, least of {len(timed['times'])} timed calls", seconds <= 10


def bar_sections(results: Results, timed: dict[str, Any] | None, *, smoke: bool) -> list[str]:
    if smoke:
        return [
            f"Bar {number}: {ask}. Measured: not read (smoke run)."
            for number, ask in enumerate(BAR_ASKS, 1)
        ]
    assert timed is not None
    checks = [bar1(results), bar2(results), bar3(results), bar4(results), bar5(results)]
    checks.append(bar6(timed))
    return [bar_line(number, measured, met=met) for number, (measured, met) in enumerate(checks, 1)]


def heading(args: argparse.Namespace, configs: list[Config]) -> str:
    counts = Counter(runs_for(c, args) for c in configs)
    parts = "; ".join(
        f"{runs} runs on {count} configurations" for runs, count in sorted(counts.items())
    )
    if args.smoke:
        return f"Smoke run: seed 0; {parts}, at cut volumes. No bar is read from it."
    return f"Full run: seed 0; {parts}."


def encode_run(config: Config, run: int, runs: dict[str, Run], elapsed: float) -> str:
    record = {
        "kind": "run",
        "config": asdict(config),
        "run": run,
        "elapsed": elapsed,
        "runs": {
            name: {**asdict(one), "refusals": dict(one.refusals)} for name, one in runs.items()
        },
    }
    return json.dumps(record)


def decode_run(one: dict[str, Any]) -> Run:
    readings = [
        (float(reading), None if right is None else bool(right))
        for reading, right in one["readings"]
    ]
    return Run(
        regret=float(one["regret"]),
        regret_late=float(one["regret_late"]),
        later_right=float(one["later_right"]),
        new_groups=int(one["new_groups"]),
        changed=int(one["changed"]),
        any_group=bool(one["any_group"]),
        readings=readings,
        refusals=Counter(one["refusals"]),
    )


def decode_runs(record: dict[str, Any]) -> dict[str, Run]:
    return {name: decode_run(one) for name, one in record.items()}


def read_saved(path: Path) -> tuple[dict[Job, tuple[dict[str, Run], float]], dict[str, Any]]:
    """The finished runs and timed records in the file; a partial last line is dropped."""
    if not path.exists():
        return {}, {}
    text = path.read_bytes()
    cut = text.rfind(b"\n") + 1
    if cut != len(text):
        with path.open("r+b") as handle:
            handle.truncate(cut)
    runs: dict[Job, tuple[dict[str, Run], float]] = {}
    timed: dict[str, Any] = {}
    for line in text[:cut].splitlines():
        record = json.loads(line)
        if record["kind"] == "run":
            config = Config(**record["config"])
            runs[(config, record["run"])] = (decode_runs(record["runs"]), record["elapsed"])
        else:
            timed[str(record["units"])] = record
    return runs, timed


def write_line(handle: IO[str], line: str) -> None:
    handle.write(line + "\n")
    handle.flush()


def run_jobs(
    todo: list[Job],
    workers: int,
    finish: Callable[[Config, int, dict[str, Run], float], None],
    done: int,
    total: int,
) -> None:
    started = time.monotonic()
    report_at = started + REPORT_EVERY
    # The workers spawned below inherit this and start their polars pools with one thread.
    # The parent's own polars pool is sized at import, so the timed call is not limited.
    os.environ[POLARS_THREADS] = "1"
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            owner = {pool.submit(simulate, job): job for job in todo}
            pending = set(owner)
            while pending:
                ready, pending = wait(
                    pending,
                    timeout=max(0.0, report_at - time.monotonic()),
                    return_when=FIRST_COMPLETED,
                )
                for future in ready:
                    try:
                        result = future.result()
                    except Exception as error:
                        for other in pending:
                            other.cancel()
                        config, run = owner[future]
                        raise RuntimeError(f"run {run} of {config} failed") from error
                    finish(*result)
                    done += 1
                if time.monotonic() >= report_at:
                    minutes = (time.monotonic() - started) / 60
                    print(
                        f"{done} runs done, {total - done} to do, {minutes:.1f} min elapsed",
                        file=sys.stderr,
                        flush=True,
                    )
                    report_at += REPORT_EVERY
    finally:
        os.environ.pop(POLARS_THREADS, None)


def refusals_met(results: Results) -> Counter[str]:
    total: Counter[str] = Counter()
    for runs_list in results.values():
        for runs in runs_list:
            for run in runs.values():
                total += run.refusals
    return total


def main(arguments: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, help="runs for every row")
    parser.add_argument("--jobs", type=int, default=1, help="processes to run in parallel")
    parser.add_argument("--smoke", action="store_true", help="a few runs at cut volumes")
    parser.add_argument("--only", choices=TABLES, help="run one table alone")
    parser.add_argument("--save", type=Path, help="append each finished run to this file")
    args = parser.parse_args(arguments)
    held = os.environ.get("AGENT_SLOTS_HELD")  # the cores a shared budget granted this run
    workers = min(args.jobs, int(held)) if held else args.jobs
    tables = (args.only,) if args.only else TABLES
    configs = plan(tables, smoke_units if args.smoke else full_units)
    jobs = [(c, run) for c in configs for run in range(runs_for(c, args))]
    counts = {c: runs_for(c, args) * (2 + c.country) for c in configs}
    saved, timed = read_saved(args.save) if args.save else ({}, {})
    if args.save:
        print(
            f"{len(saved)} runs and {len(timed)} timed records read from {args.save}",
            file=sys.stderr,
        )
    print(
        f"{len(configs)} configurations, {len(jobs)} runs, {sum(counts.values())} bandits in all, "
        f"on {workers} processes",
        file=sys.stderr,
    )

    results: Results = {c: [] for c in configs}
    spent = dict.fromkeys(configs, 0.0)

    def tally(config: Config, runs: dict[str, Run], elapsed: float) -> None:
        results[config].append(runs)
        spent[config] += elapsed

    for job in jobs:
        if job in saved:
            tally(job[0], *saved[job])
    todo = [job for job in jobs if job not in saved]
    handle = args.save.open("a", encoding="utf-8") if args.save else None

    def finish(config: Config, run: int, runs: dict[str, Run], elapsed: float) -> None:
        tally(config, runs, elapsed)
        if handle is not None:
            write_line(handle, encode_run(config, run, runs, elapsed))

    try:
        run_jobs(todo, workers, finish, len(jobs) - len(todo), len(jobs))
        print(f"refusals met: {dict(refusals_met(results)) or 'none'}", file=sys.stderr)
        record = None
        if "time" in tables:
            units = TIMED_SMOKE_UNITS if args.smoke else TIMED_UNITS
            record = timed.get(str(units))
            if record is None:
                record = timed_record(units)
                if handle is not None:
                    write_line(handle, json.dumps(record))
    finally:
        if handle is not None:
            handle.close()

    sections = [heading(args, configs)]
    sections += table_sections(results, configs, tables)
    if record is not None:
        sections.append(time_table(configs, spent, counts, record))
    if tables == TABLES or args.smoke:
        sections += bar_sections(results, record, smoke=args.smoke)
    print("\n\n".join(sections))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
