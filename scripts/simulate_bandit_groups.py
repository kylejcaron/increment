"""The simulation of what groups of units gain and cost a bandit, read against six bars.

Run from the repository root: `uv run python scripts/simulate_bandit_groups.py [--smoke]`. The
worlds, volumes and runs are those of the design's "Evidence the design needs"; every set of
weights is made by the package. Markdown tables and the bar lines go to standard output, progress
to standard error. Nothing imports this file and no test runs it.
"""

from __future__ import annotations

import argparse
import sys
import time
import zlib
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any, cast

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
YES_GRID = ((2_000, 10), (20_000, 10), (200_000, 10), (2_000, 50), (20_000, 50))
BAR_GRID = ((408, 12), (2_000, 10), (20_000, 10), (2_000, 50), (20_000, 50))
TABLES = ("regret", "groups", "chances", "bar", "columns", "added", "time")
SMOKE_LINE = "Smoke run: a few runs at cut volumes. No bar is read from it."
FULL_LINE = "Full run: seed 0, 400 runs (100 at 200,000 units)."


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
    right: np.ndarray  # the arm that is right for each unit


World = YesWorld | BarWorld


@dataclass
class Run:
    regret: float
    regret_late: float  # after the third arm joins; nan when it does not
    later_right: float  # bar: later traffic on the right arm; nan for yes or no
    new_groups: int
    any_group: bool
    readings: list[tuple[float, bool | None]]  # groups reading 0.9 or more, and whether right
    refusals: Counter[str]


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
        right=right,
    )


def make_world(family: str, case: str, n: int, rng: np.random.Generator) -> World:
    world = yes_world(rng, case, n) if family == "yes" else bar_world(rng, case, n)
    world.props["country"] = rng.integers(0, 50, n)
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
        share = world.chance[:hi][members].mean(axis=0)
        arm_names = ARMS["yes"]
    else:
        share = np.bincount(world.right[:hi][members], minlength=2) / members.sum()
        arm_names = ARMS["bar"]
    top, second = np.sort(share)[-1], np.sort(share)[-2]
    return arm_names[int(np.argmax(share))] if top - second > 1e-9 else None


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
        new_groups += len(names - before)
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
        any_group=any_group,
        readings=found,
        refusals=refusals,
    )


def simulate(job: tuple[Config, int]) -> tuple[Config, dict[str, Run], float]:
    config, run = job
    started = time.perf_counter()
    seed = [0, zlib.crc32(repr(config).encode()), run]
    world = make_world(config.family, config.case, config.units, np.random.default_rng(seed))
    base = BASE_VARY[config.family]
    runs = {"single": run_policy(config, world, ()), "tree": run_policy(config, world, base)}
    if config.country:
        runs["tree_country"] = run_policy(config, world, (*base, "country"))
    return config, runs, time.perf_counter() - started


def timed_call(units: int) -> float:
    rng = np.random.default_rng([0, 6])
    frame = pl.DataFrame(
        {
            "id": np.arange(units),
            "arm": np.array(ARMS["yes"])[rng.integers(0, 3, units)],
            "y": (rng.random(units) < 0.1).astype(np.int64),
            "plan": np.where(rng.random(units) < 0.2, "pro", "free"),
            "platform": rng.choice(["android", "ios", "web"], units),
            "visits": rng.poisson(4, units),
            "country": rng.integers(0, 50, units),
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


def plan(tables: Sequence[str], scale: Callable[[int], int]) -> list[Config]:
    out: list[Config] = []
    if "regret" in tables:
        out += [key(scale, "yes", c, n, u) for c in YES_CASES for n, u in YES_GRID]
    if "groups" in tables:
        out += [key(scale, "yes", c, n, u) for c in NO_BEST_YES for n, u in YES_GRID]
        out += [key(scale, "bar", c, n, u) for c in NO_BEST_BAR for n, u in BAR_GRID]
    if "chances" in tables:
        out += [key(scale, "yes", c, n, u) for c in YES_CASES for n, u in YES_GRID]
        out += [key(scale, "bar", c, n, u) for c in BAR_CASES for n, u in BAR_GRID]
        out += [key(scale, "bar", "hard_clean", 200_000, 10)]
    if "bar" in tables:
        out += [key(scale, "bar", c, n, u) for c in BAR_CASES for n, u in BAR_GRID]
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


def values(results: dict[Config, list[dict[str, Run]]], config: Config, policy: str, attr: str):
    return np.array([getattr(one[policy], attr) for one in results[config]], dtype=float)


def ratio(results: dict[Config, list[dict[str, Run]]], config: Config, policy: str) -> float:
    single = values(results, config, "single", "regret").mean()
    other = values(results, config, policy, "regret").mean()
    return float(other / single) if single > 1e-12 else float("nan")


def ratio_half(results: dict[Config, list[dict[str, Run]]], config: Config, policy: str) -> float:
    single = values(results, config, "single", "regret")
    other = values(results, config, policy, "regret")
    if single.mean() <= 1e-12:
        return float("nan")
    return float(1.96 * (other - single).std(ddof=1) / np.sqrt(len(single)) / single.mean())


def new_rate(results: dict[Config, list[dict[str, Run]]], config: Config) -> float:
    return float(values(results, config, "tree", "new_groups").mean() / (config.updates - 1))


def right_share(results: dict[Config, list[dict[str, Run]]], config: Config) -> tuple[int, float]:
    readings = [r for one in results[config] for r in one["tree"].readings]
    decided = [right for _, right in readings if right is not None]
    return len(readings), float(np.mean(decided)) if decided else float("nan")


def fmt(value: float, digits: int = 3) -> str:
    return "n/a" if np.isnan(value) else f"{value:.{digits}f}"


def markdown(title: str, header: list[str], rows: list[list[str]]) -> str:
    lines = [f"## {title}", "", "| " + " | ".join(header) + " |"]
    lines.append("|" + "|".join("---" for _ in header) + "|")
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def table_sections(
    results: dict[Config, list[dict[str, Run]]], configs: list[Config], tables: Sequence[str]
) -> list[str]:
    out: list[str] = []
    if "regret" in tables:
        rows = []
        for c in configs:
            if c.family == "yes" and not c.entry and not c.country:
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
             fmt(values(results, c, "tree", "any_group").mean())]
            for c in configs
            if c.case in NO_BEST_YES + NO_BEST_BAR and not c.entry and not c.country
        ]  # fmt: skip
        out.append(markdown(
            "Where no unit's best arm differs: new groups per update, and bandits with a group",
            ["family", "case", "units", "updates", "new groups per update", "bandits with a group"],
            rows,
        ))  # fmt: skip
    if "chances" in tables:
        rows = []
        for c in configs:
            if c.entry or c.country:
                continue
            total, share = right_share(results, c)
            rows.append([c.family, c.case, f"{c.units:,}", str(c.updates), str(total), fmt(share)])
        out.append(markdown(
            "Groups reading 0.9 or more, and how many of them are right",
            ["family", "case", "units", "updates", "groups reading 0.9 or more", "share right"],
            rows,
        ))  # fmt: skip
    if "bar" in tables:
        rows = []
        for c in configs:
            if c.family == "bar" and not c.entry and not c.country:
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
             fmt(new_rate(results, c)), fmt(values(results, c, "tree_country", "new_groups").mean()
                                           / (c.updates - 1), 4)]
            for c in configs if c.country
        ]  # fmt: skip
        out.append(markdown(
            "A column of 50 values added to the groups' properties",
            ["case", "units", "regret ratio with it", "new groups per update without it",
             "new groups per update with it"],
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
            ["case", "new groups per update", "bandits with a group", "regret ratio after it joins"],
            rows,
        ))  # fmt: skip
    return out


def bar_sections(
    results: dict[Config, list[dict[str, Run]]],
    configs: list[Config],
    seconds: float | None,
    scale: Callable[[int], int],
    *,
    smoke: bool,
) -> list[str]:
    def runs_at(family: str, case: str, units: int, updates: int) -> Config | None:
        found = key(scale, family, case, units, updates)
        return found if found in results else None

    def lines_for(number: int, ask: str, measured: str | None, met: bool | None) -> str:  # noqa: FBT001
        if smoke:
            return f"Bar {number}: {ask}. Measured: not read. not read."
        if measured is None:
            return f"Bar {number}: {ask}. Measured: not computed in this run. not computed."
        return f"Bar {number}: {ask}. Measured: {measured}. {'met' if met else 'not met'}."

    out: list[str] = []
    no_best = [runs_at("yes", c, n, 50) for c in NO_BEST_YES for n in (2_000, 20_000)]
    if None in no_best:
        out.append(
            lines_for(
                1,
                "a new group in at most 1.5% of updates where no unit's best arm "
                "differs, at 2,000 and 20,000 units over 50 updates",
                None,
                None,
            )
        )
    else:
        worst = max(new_rate(results, c) for c in no_best if c)
        out.append(
            lines_for(
                1,
                "a new group in at most 1.5% of updates where no unit's best arm "
                "differs, at 2,000 and 20,000 units over 50 updates",
                f"worst {worst:.4f} new groups per update",
                worst <= 0.015,
            )
        )

    yes_cfg = [runs_at("yes", c, n, u) for c in YES_CASES for n, u in YES_GRID]
    bar_cfg = [runs_at("bar", c, n, u) for c in BAR_CASES for n, u in BAR_GRID]
    if None in yes_cfg or None in bar_cfg:
        out.append(
            lines_for(
                2,
                "regret at most 1.05 times one set of weights in every case, volume "
                "and horizon; in the bar cases, later right-arm traffic at least "
                "one set's less 0.01",
                None,
                None,
            )
        )
    else:
        worst_ratio = max(
            ratio(results, c, "tree")
            for c in yes_cfg
            if c and not np.isnan(ratio(results, c, "tree"))
        )
        ok_regret = all(
            values(results, c, "tree", "regret").mean()
            <= 1.05 * values(results, c, "single", "regret").mean() + 1e-9
            for c in yes_cfg
            if c
        )
        gap = min(
            values(results, c, "tree", "later_right").mean()
            - values(results, c, "single", "later_right").mean()
            for c in bar_cfg
            if c
        )
        out.append(
            lines_for(
                2,
                "regret at most 1.05 times one set of weights in every case, volume "
                "and horizon; in the bar cases, later right-arm traffic at least "
                "one set's less 0.01",
                f"worst regret ratio {worst_ratio:.3f}, worst traffic difference {gap:+.3f}",
                ok_regret and gap >= -0.01,
            )
        )

    plan_c = runs_at("yes", "plan_strong", 20_000, 10)
    visit_c = runs_at("yes", "from_6", 20_000, 10)
    if plan_c is None or visit_c is None:
        out.append(
            lines_for(
                3,
                "regret at most 0.65 times one set, at 20,000 units, where the best "
                "arm differs strongly by plan, and from 6 visits",
                None,
                None,
            )
        )
    else:
        rp, rv = ratio(results, plan_c, "tree"), ratio(results, visit_c, "tree")
        out.append(
            lines_for(
                3,
                "regret at most 0.65 times one set, at 20,000 units, where the best "
                "arm differs strongly by plan, and from 6 visits",
                f"plan {rp:.3f}, from 6 visits {rv:.3f}",
                rp <= 0.65 and rv <= 0.65,
            )
        )

    share_cfg = [
        runs_at("yes", c, n, 10)
        for c in ("plan_strong", "plan_weak", "from_6", "smooth", "pro_5")
        for n in (20_000, 200_000)
    ]
    share_cfg += [runs_at("bar", "hard_clean", n, 10) for n in (20_000, 200_000)]
    if None in share_cfg:
        out.append(
            lines_for(
                4,
                "at least 85% of groups reading 0.9 or more are right, where best "
                "arms differ, at 20,000 and 200,000 units",
                None,
                None,
            )
        )
    else:
        shares = [right_share(results, c)[1] for c in share_cfg if c]
        finite = [s for s in shares if not np.isnan(s)]
        worst = min(finite) if finite else float("nan")
        out.append(
            lines_for(
                4,
                "at least 85% of groups reading 0.9 or more are right, where best "
                "arms differ, at 20,000 and 200,000 units",
                f"lowest share right {fmt(worst)}",
                bool(finite) and worst >= 0.85,
            )
        )

    hard = runs_at("bar", "hard_clean", 2_000, 10)
    if hard is None:
        out.append(
            lines_for(
                5,
                "at least 85% of later traffic on the right arm where cheap fails "
                "the bar on hard work, at 2,000 units",
                None,
                None,
            )
        )
    else:
        share = float(values(results, hard, "tree", "later_right").mean())
        out.append(
            lines_for(
                5,
                "at least 85% of later traffic on the right arm where cheap fails "
                "the bar on hard work, at 2,000 units",
                f"{share:.3f}",
                share >= 0.85,
            )
        )

    if seconds is None:
        out.append(
            lines_for(
                6,
                "one call on 1,000,000 units, five properties and three arms, at most 10 seconds",
                None,
                None,
            )
        )
    else:
        out.append(
            lines_for(
                6,
                "one call on 1,000,000 units, five properties and three arms, at most 10 seconds",
                f"{seconds:.2f} s",
                seconds <= 10,
            )
        )
    return out


def main(arguments: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, help="runs for every row")
    parser.add_argument("--jobs", type=int, default=1, help="processes to run in parallel")
    parser.add_argument("--smoke", action="store_true", help="a few runs at cut volumes")
    parser.add_argument("--only", choices=TABLES, help="run one table alone")
    args = parser.parse_args(arguments)
    tables = (args.only,) if args.only else TABLES
    scale = smoke_units if args.smoke else full_units
    configs = plan(tables, scale)
    jobs = [(c, run) for c in configs for run in range(runs_for(c, args))]
    bandits = sum(runs_for(c, args) * (2 + c.country) for c in configs)
    print(
        f"{len(configs)} configurations, {len(jobs)} runs, {bandits} bandits in all",
        file=sys.stderr,
    )
    results: dict[Config, list[dict[str, Run]]] = {c: [] for c in configs}
    spent: dict[Config, float] = dict.fromkeys(configs, 0.0)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for config, runs, elapsed in pool.map(simulate, jobs):
            results[config].append(runs)
            spent[config] += elapsed
    refusals: Counter[str] = Counter()
    for runs_list in results.values():
        for runs in runs_list:
            for run in runs.values():
                refusals += run.refusals
    print(f"refusals met: {dict(refusals) or 'none'}", file=sys.stderr)

    seconds = None
    if "time" in tables:
        seconds = timed_call(100_000 if args.smoke else 1_000_000)
    sections = [SMOKE_LINE if args.smoke else FULL_LINE]
    sections += table_sections(results, configs, tables)
    if "time" in tables:
        rows = []
        for c in configs:
            bandit_count = runs_for(c, args) * (2 + c.country)
            rows.append([c.family, c.case, f"{c.units:,}", str(c.updates), str(bandit_count),
                         f"{spent[c] / bandit_count:.3f}"])  # fmt: skip
        rows.append(["one call", "five properties, three arms", "1,000,000" if not args.smoke
                     else "100,000", "1", "1", fmt(seconds or float("nan"), 2)])  # fmt: skip
        sections.append(markdown(
            "Time: seconds per bandit, and one call",
            ["family", "case", "units", "updates", "bandits", "seconds per bandit"],
            rows,
        ))  # fmt: skip
    if tables == TABLES or args.smoke:
        sections += bar_sections(results, configs, seconds, scale, smoke=args.smoke)
    print("\n\n".join(sections))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
