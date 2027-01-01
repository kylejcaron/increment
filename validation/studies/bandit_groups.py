"""What a bandit's groups of units gain and cost: the figures of docs/limitations.md."""

from __future__ import annotations

import math
import os
import sys
import time
import zlib
from collections import Counter
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import polars as pl

import increment as incr
from increment.assignment import bandit_weights
from increment.assignment.bandits import BanditWeights
from validation._report import Figure, Measured, Section, average, share, study

LIMITS = "docs/limitations.md"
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
BASE_VARY = {"yes": ("plan", "platform", "visits"), "bar": ("kind", "repo", "files")}
YES_GRID = ((2_000, 10), (20_000, 10), (200_000, 10))
BAR_GRID = ((408, 12), (2_000, 10), (20_000, 10))
REPORT_EVERY = 120.0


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
    refusals: dict[str, int]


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
        refusals=dict(refusals),
    )


def simulate(job: Job) -> dict[str, Run]:
    config, run = job
    seed = [0, zlib.crc32(repr(config).encode()), run]
    world = make_world(config.family, config.case, config.units, np.random.default_rng(seed))
    base = BASE_VARY[config.family]
    runs = {"single": run_policy(config, world, ()), "tree": run_policy(config, world, base)}
    if config.country:
        runs["tree_country"] = run_policy(config, world, (*base, "country"))
    return runs


def plan() -> list[Config]:
    out = [Config("yes", c, n, u) for c in YES_CASES for n, u in YES_GRID]
    # all arms equally good: no regret at 200,000 units, and no figure of the page
    out.remove(Config("yes", "tied", 200_000, 10))
    # one more horizon, for the cases where no unit's best arm differs
    out += [Config("yes", c, 20_000, 50) for c in NO_BEST_YES]
    out += [Config("bar", c, n, u) for c in (*NO_BEST_BAR, "hard_clean") for n, u in BAR_GRID]
    out += [
        Config("yes", c, n, 10, country=True)
        for c in ("one_arm", "visits_mult")
        for n in (2_000, 20_000)
    ]
    out.append(Config("yes", "plan_strong", 20_000, 10, country=True))
    out += [Config("yes", c, 20_000, 10, entry=True) for c in ("plan_strong", "visits_mult")]
    return list(dict.fromkeys(out))


def _results(configs: Sequence[Config], runs: int) -> Results:
    """Run numbers 0 to runs-1 of each configuration, in processes."""
    jobs = [(config, run) for config in configs for run in range(runs)]
    workers = int(os.environ.get("AGENT_SLOTS_HELD") or os.cpu_count() or 1)
    # The workers spawned below inherit this and start their polars pools with one thread.
    os.environ["POLARS_MAX_THREADS"] = "1"
    done: dict[Job, dict[str, Run]] = {}
    started = told = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        owner = {pool.submit(simulate, job): job for job in jobs}
        for future in as_completed(owner):
            config, run = owner[future]
            try:
                done[config, run] = future.result()
            except Exception as error:
                pool.shutdown(cancel_futures=True)
                raise RuntimeError(f"run {run} of {config} failed") from error
            now = time.monotonic()
            if now - told >= REPORT_EVERY:
                told, minutes = now, (now - started) / 60
                print(
                    f"{len(done)} of {len(jobs)} runs done, {minutes:.1f} min",
                    file=sys.stderr,
                    flush=True,
                )
    return {config: [done[config, run] for run in range(runs)] for config in configs}


def values(results: Results, config: Config, policy: str, attr: str) -> np.ndarray:
    return np.array([getattr(one[policy], attr) for one in results[config]], dtype=float)


def ratio(results: Results, config: Config, policy: str = "tree", attr: str = "regret") -> float:
    single = values(results, config, "single", attr).mean()
    other = values(results, config, policy, attr).mean()
    return float(other / single) if single > 1e-12 else float("nan")


def ratio_half(
    results: Results, config: Config, policy: str = "tree", attr: str = "regret"
) -> float:
    single = values(results, config, "single", attr)
    other = values(results, config, policy, attr)
    if single.mean() <= 1e-12:
        return float("nan")
    return float(1.96 * (other - single).std(ddof=1) / np.sqrt(len(single)) / single.mean())


def regret_share(
    results: Results, config: Config, policy: str = "tree", attr: str = "regret"
) -> Measured:
    """Regret with groups as a share of one set's."""
    error = ratio_half(results, config, policy, attr) / 1.96
    return Measured(ratio(results, config, policy, attr), error)


def new_rate(results: Results, config: Config) -> Measured:
    """The share of updates at which groups appear after none."""
    return average(values(results, config, "tree", "new_groups") / (config.updates - 1))


def some_time(results: Results, config: Config) -> Measured:
    """The share of bandits with a group at some time."""
    found = values(results, config, "tree", "any_group")
    return share(int(found.sum()), len(found))


def right_share(results: Results, config: Config) -> Measured:
    """The share right of the confident groups for which one arm is right."""
    decided = [
        [right for _, right in one["tree"].readings if right is not None] for one in results[config]
    ]
    hits = np.array([sum(one) for one in decided])
    counts = np.array([len(one) for one in decided])
    total = counts.sum()
    if not total:
        return share(0, 0)
    value = hits.sum() / total
    # One bandit reads a group many times over, so the error is over bandits, not readings;
    # it is never under that of as many separate readings, which is never zero.
    over_bandits = float(np.sqrt(((hits - value * counts) ** 2).sum()) / total)
    separate = share(int(hits.sum()), int(total)).error or 0.0
    return Measured(float(value), max(over_bandits, separate))


def lowest(rows: Iterable[Measured]) -> Measured:
    """The lowest of the rows that have a value."""
    valued = (row for row in rows if not math.isnan(row.value))
    return min(valued, key=lambda row: row.value, default=share(0, 0))


def highest(rows: Iterable[Measured]) -> Measured:
    """The highest of the rows that have a value."""
    valued = (row for row in rows if not math.isnan(row.value))
    return max(valued, key=lambda row: row.value, default=share(0, 0))


# The studies share out the plan, so that no configuration is simulated twice.
PLAIN = [c for c in plan() if c.family == "yes" and not (c.entry or c.country)]
DIFFERS = [c for c in PLAIN if c.case not in NO_BEST_YES and c.units < 200_000]
SAME_BEST = [c for c in PLAIN if c.case in NO_BEST_YES and c.units < 200_000]
LARGE = [c for c in PLAIN if c.units == 200_000]
BAR = [c for c in plan() if c.family == "bar"]
COLUMN = [c for c in plan() if c.country]
JOINS = [c for c in plan() if c.entry]

# The rows of the page's table of regret, as it names them.
TABLE_ROWS = {
    "plan_strong": "The best arm differs by plan, strongly",
    "plan_weak": "The best arm differs by plan, weakly",
    "from_6": "The best arm changes from 6 visits on",
    "smooth": "The best arm changes smoothly with visits",
    "pro_5": "The best arm differs only for pro users with 5 visits or more",
}
GAIN_LITTLE = (LIMITS, "Groups gain little")
CHANCE = "A group can appear by chance"
CONFIDENT = "A confident group is not always right"
VOLUME = (LIMITS, "Groups need volume")
COLUMN_LINE = "A column of 50 values"
THIRD = "A third arm that joins"


def _cell(case: str, units: int, shown: str, *also: tuple[str, str], **row: str) -> Figure:
    return Figure(
        LIMITS,
        f"regret with groups over one set's, {case}, {units:,} units",
        shown,
        near=f"| {TABLE_ROWS[case]} |",
        also=also,
        **row,  # ty: ignore[invalid-argument-type]
    )


# No study here uses `rng`: as in the first measurement, each bandit's seed comes from its
# configuration and its run number.


def _best_arm_differs_figures(results: Results) -> dict[str, Measured]:
    found = {f"regret {c.case} {c.units}": regret_share(results, c) for c in DIFFERS}
    at_20k = [right_share(results, c) for c in DIFFERS if c.units == 20_000]
    found["confident right, lowest"] = lowest(at_20k)
    found["confident right, highest"] = highest(at_20k)
    return found


@study(
    runs=400,
    figures={
        "regret plan_strong 2000": _cell("plan_strong", 2_000, "96.0%"),
        "regret plan_strong 20000": _cell(
            "plan_strong",
            20_000,
            "51.2%",
            (LIMITS, COLUMN_LINE),
            tried="The best arm differs by plan, strongly, 20,000 units: how much of one set's "
            "regret do groups lose?",
            right="under 100%",
            verdict="a large gain",
        ),
        "regret plan_weak 2000": _cell("plan_weak", 2_000, "99.9%"),
        "regret plan_weak 20000": _cell("plan_weak", 20_000, "93.2%"),
        "regret from_6 2000": _cell("from_6", 2_000, "95.2%", GAIN_LITTLE),
        "regret from_6 20000": _cell("from_6", 20_000, "47.5%"),
        "regret smooth 2000": _cell("smooth", 2_000, "99.3%"),
        "regret smooth 20000": _cell("smooth", 20_000, "93.0%"),
        "regret pro_5 2000": _cell("pro_5", 2_000, "100.0%", GAIN_LITTLE),
        "regret pro_5 20000": _cell("pro_5", 20_000, "98.9%"),
        "confident right, lowest": Figure(
            LIMITS,
            "confident groups that are right where the best arm differs, 20,000 units, the "
            "lowest of the five cases",
            "96.8%",
            near=CONFIDENT,
        ),
        "confident right, highest": Figure(
            LIMITS,
            "confident groups that are right where the best arm differs, 20,000 units, the "
            "highest of the five cases",
            "100%",
            near=CONFIDENT,
        ),
    },
)
def best_arm_differs(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    return _best_arm_differs_figures(_results(DIFFERS, runs))


def _large_volumes_figures(results: Results) -> dict[str, Measured]:
    found = {
        f"regret {c.case} {c.units}": regret_share(results, c)
        for c in LARGE
        if c.case in TABLE_ROWS
    }
    worst = highest(regret_share(results, c) for c in LARGE if c.case in NO_BEST_YES)
    found["same best, more regret 200000"] = Measured(worst.value - 1, worst.error)
    mult = Config("yes", "visits_mult", 200_000, 10)
    found["chance updates 200000"] = new_rate(results, mult)
    found["chance bandits 200000"] = some_time(results, mult)
    return found


@study(
    runs=100,
    figures={
        "regret plan_strong 200000": _cell("plan_strong", 200_000, "38.5%"),
        "regret plan_weak 200000": _cell("plan_weak", 200_000, "42.6%"),
        "regret from_6 200000": _cell("from_6", 200_000, "36.9%"),
        "regret smooth 200000": _cell("smooth", 200_000, "59.2%"),
        "regret pro_5 200000": _cell("pro_5", 200_000, "56.4%"),
        "same best, more regret 200000": Figure(
            LIMITS,
            "where the best arm is the same for all, 200,000 units, no more extra regret than "
            "the worst of the smaller volumes",
            "1.6%",
            kind="at most",
            near="groups cost little",
        ),
        "chance updates 200000": Figure(
            LIMITS,
            "updates at which groups appear, visits multiply every rate, 200,000 units",
            "1.6%",
            near=CHANCE,
        ),
        "chance bandits 200000": Figure(
            LIMITS,
            "bandits with a group at some time, visits multiply every rate, 200,000 units",
            "12.0%",
            near=CHANCE,
        ),
    },
)
def large_volumes(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    return _large_volumes_figures(_results(LARGE, runs))


def _best_arm_the_same_figures(results: Results) -> dict[str, Measured]:
    # Where all arms are equally good there is no regret, so no share of it and no right pick.
    worst = highest(regret_share(results, c) for c in SAME_BEST)
    mult = Config("yes", "visits_mult", 20_000, 10)
    found = {
        "same best, more regret": Measured(worst.value - 1, worst.error),
        "chance updates": highest(new_rate(results, c) for c in SAME_BEST),
        "chance bandits": some_time(results, mult),
    }
    for updates in (10, 50):
        right = [right_share(results, c) for c in SAME_BEST if c.updates == updates]
        found[f"fluke right, lowest, {updates}"] = lowest(right)
        found[f"fluke right, highest, {updates}"] = highest(right)
    return found


@study(
    runs=400,
    figures={
        "same best, more regret": Figure(
            LIMITS,
            "most extra regret of groups where the best arm is the same for all, 2,000 and "
            "20,000 units",
            "1.6%",
            near="groups cost little",
        ),
        "chance updates": Figure(
            LIMITS,
            "most updates at which groups appear where the best arm is the same for all, 2,000 "
            "and 20,000 units",
            "1.3%",
            near=CHANCE,
            tried="The best arm is the same for every unit: at how many updates do groups "
            "appear, at worst?",
            right="0%",
            verdict="rarely",
        ),
        "chance bandits": Figure(
            LIMITS,
            "bandits with a group at some time, visits multiply every rate, 20,000 units",
            "10.7%",
            near=CHANCE,
        ),
        "fluke right, lowest, 10": Figure(
            LIMITS,
            "lowest share right of confident groups where the best arm is the same for all, "
            "2,000 and 20,000 units, 10 updates",
            "35%",
            near=CONFIDENT,
        ),
        "fluke right, highest, 10": Figure(
            LIMITS,
            "highest share right of confident groups where the best arm is the same for all, "
            "2,000 and 20,000 units, 10 updates",
            "83%",
            near=CONFIDENT,
        ),
        "fluke right, lowest, 50": Figure(
            LIMITS,
            "lowest share right of confident groups where the best arm is the same for all, "
            "20,000 units, 50 updates",
            "63%",
            near=CONFIDENT,
        ),
        "fluke right, highest, 50": Figure(
            LIMITS,
            "highest share right of confident groups where the best arm is the same for all, "
            "20,000 units, 50 updates",
            "92%",
            near=CONFIDENT,
        ),
    },
)
def best_arm_the_same(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    return _best_arm_the_same_figures(_results(SAME_BEST, runs))


def _quality_bar_figures(results: Results) -> dict[str, Measured]:
    found = {}
    for c in BAR:
        if c.case == "hard_clean":
            for policy in ("single", "tree"):
                traffic = average(values(results, c, policy, "later_right").tolist())
                found[f"traffic {policy} {c.units}"] = traffic
    gaps = []
    for c in BAR:
        if c.case in NO_BEST_BAR:
            gap = values(results, c, "tree", "later_right") - values(
                results, c, "single", "later_right"
            )
            measured = average(100 * gap)
            gaps.append(Measured(abs(measured.value), measured.error))
    found["bar passed, points"] = highest(gaps)
    return found


def _traffic(policy: str, units: int, shown: str, *also: tuple[str, str], **row: str) -> Figure:
    weights = "groups" if policy == "tree" else "one set of weights"
    return Figure(
        LIMITS,
        f"later traffic on the right arm with {weights}, {units:,} units",
        shown,
        near=f"| {units:,} |",
        also=also,
        **row,  # ty: ignore[invalid-argument-type]
    )


@study(
    runs=400,
    figures={
        "traffic single 408": _traffic("single", 408, "35.8%", VOLUME),
        "traffic tree 408": _traffic("tree", 408, "54.1%", VOLUME),
        "traffic single 2000": _traffic("single", 2_000, "32.7%"),
        "traffic tree 2000": _traffic(
            "tree",
            2_000,
            "94.2%",
            tried="A cheap arm fails the bar on hard work only, 2,000 units: how much later "
            "traffic do groups send to the right arm?",
            right="more than one set's",
            verdict="far more",
        ),
        "traffic single 20000": _traffic("single", 20_000, "32.0%"),
        "traffic tree 20000": _traffic("tree", 20_000, "95.0%"),
        "bar passed, points": Figure(
            LIMITS,
            "most that groups change later right-arm traffic, in points, where every arm "
            "passes the bar",
            "0.1",
            kind="at most",
            near="Where the bar is passed everywhere",
        ),
    },
)
def quality_bar(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    return _quality_bar_figures(_results(BAR, runs))


def _many_valued_column_figures(results: Results) -> dict[str, Measured]:
    ratios = [regret_share(results, c, "tree_country") for c in COLUMN if c.case in NO_BEST_YES]
    mult = Config("yes", "visits_mult", 20_000, 10, country=True)
    strong = Config("yes", "plan_strong", 20_000, 10, country=True)
    return {
        "column, strong": regret_share(results, strong, "tree_country"),
        "column same best, lowest": lowest(ratios),
        "column same best, highest": highest(ratios),
        "column updates without": new_rate(results, mult),
        "column updates with": average(
            values(results, mult, "tree_country", "new_groups") / (mult.updates - 1)
        ),
    }


@study(
    runs=400,
    figures={
        "column, strong": Figure(
            LIMITS,
            "regret with a column of 50 values over one set's, plan strongly, 20,000 units",
            "56.4%",
            near=COLUMN_LINE,
        ),
        "column same best, lowest": Figure(
            LIMITS,
            "lowest regret with the column over one set's where the best arm is the same for all",
            "99.9%",
            near=COLUMN_LINE,
        ),
        "column same best, highest": Figure(
            LIMITS,
            "highest regret with the column over one set's where the best arm is the same for all",
            "100.7%",
            near=COLUMN_LINE,
        ),
        "column updates without": Figure(
            LIMITS,
            "updates at which groups appear without the column, visits multiply, 20,000 units",
            "1.2%",
            near=COLUMN_LINE,
        ),
        "column updates with": Figure(
            LIMITS,
            "updates at which groups appear with the column, visits multiply, 20,000 units",
            "0.6%",
            near=COLUMN_LINE,
        ),
    },
)
def many_valued_column(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    return _many_valued_column_figures(_results(COLUMN, runs))


def _arm_joins_late_figures(results: Results) -> dict[str, Measured]:
    found = {}
    for c in JOINS:
        found[f"joins regret {c.case}"] = regret_share(results, c, attr="regret_late")
        found[f"joins updates {c.case}"] = new_rate(results, c)
        found[f"joins bandits {c.case}"] = some_time(results, c)
    return found


@study(
    runs=400,
    figures={
        "joins regret visits_mult": Figure(
            LIMITS,
            "regret after a third arm joins over one set's, visits multiply every rate",
            "102.5%",
            near=THIRD,
        ),
        "joins updates visits_mult": Figure(
            LIMITS,
            "updates at which groups appear, third arm joins, visits multiply every rate",
            "1.6%",
            near=THIRD,
        ),
        "joins bandits visits_mult": Figure(
            LIMITS,
            "bandits with a group, third arm joins, visits multiply every rate",
            "14.0%",
            near=THIRD,
        ),
        "joins regret plan_strong": Figure(
            LIMITS,
            "regret after a third arm joins over one set's, plan strongly",
            "41.5%",
            near=THIRD,
        ),
        "joins updates plan_strong": Figure(
            LIMITS,
            "updates at which groups appear, third arm joins, plan strongly",
            "13.0%",
            near=THIRD,
        ),
        "joins bandits plan_strong": Figure(
            LIMITS,
            "bandits with a group, third arm joins, plan strongly",
            "every bandit",
            near=THIRD,
            value=1.0,
            rounding=0.0005,
        ),
    },
)
def arm_joins_late(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    return _arm_joins_late_figures(_results(JOINS, runs))


SECTIONS = (
    Section(
        "Bandit groups: where the best arm differs between units, do groups lose less than "
        "one set of weights?",
        "We made up bandits with three arms and a yes-or-no goal, whose true rates we know. "
        "Which arm is best depends on a unit's plan or on how often it visits. Each bandit "
        "ran 10 updates, once with one set of weights and once with groups.",
        (best_arm_differs, large_volumes),
        "Groups gain little with few units and much with many.",
    ),
    Section(
        "Bandit groups: where the best arm is the same for every unit, what do groups cost?",
        "We made up {runs} bandits for each case and volume, of 10 or 50 updates: one arm is "
        "best for everyone, visits raise or multiply every arm's rate alike, or all arms are "
        "equally good. A group that appears there is there by chance.",
        (best_arm_the_same,),
    ),
    Section(
        "Bandit groups: where an arm must pass a quality bar, do groups send units to the "
        "right arm?",
        "We made up {runs} bandits for each case and volume, with a cheap and a dear arm, a "
        "cost and a pass rate that must reach 90%. In one case the cheap arm fails the bar on "
        "hard work only; in the others it passes everywhere.",
        (quality_bar,),
    ),
    Section(
        "Bandit groups: do they still hold with a column of many values, or an arm that joins "
        "late?",
        "We made up {runs} bandits for each case and added either a column of 50 values that "
        "means nothing to the groups' properties, or a third arm after the fifth update.",
        (many_valued_column, arm_joins_late),
    ),
)
