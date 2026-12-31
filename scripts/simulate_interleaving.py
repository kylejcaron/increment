"""Simulate interleaved experiments, beside A/B tests, from the merge to the verdict.

Use `--small` for a quick run and `--new` to add only the cells the results file lacks.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import time
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import polars as pl

import increment as incr

SEED = 2026
EXPERIMENT, CURRENT, NEW = "ranking", "current", "new"
ITEMS, SHOWN, TOPICS, MAX_VISITS = 40, 10, 8, 50
PREF_SD, FACTOR_SD, LOOK_EXPONENT = 0.7, 0.8, 0.7
CONTINUE_NO_CLICK, CONTINUE_CLICK = 0.9, 0.5
SIZES = (100, 300, 1000, 3000, 10_000)
MODES = ("place", "top")
POOL_USERS, EXPERIMENTS, WORKERS, CHUNK = 200_000, 2000, 4, 20_000
PRE_USERS, PRE_SEED = 60_000, 99  # the pre-period of the adjusted A/B test
POWER_Z = (1.96 + 0.84) ** 2  # 5% two-sided and 80% power, squared
# The bars, set before the first full run.
FALSE_WINNER_BAR, COVERAGE_BAR, BLOCKED_BAR, POWER = 0.075, 0.925, 0.005, 0.8
# (shared error sd, current's own error sd, new's own error sd); lower own error ranks better.
WORLDS = {
    "equal": (0.0, 1.0, 1.0), "slightly better": (0.0, 1.0, 0.913),
    "clearly better": (0.0, 1.0, 0.747), "mostly agree": (1.0, 1.0, 0.85),
    "almost the same": (1.0, 0.272, 0.05),
}  # fmt: skip
TMP_DIR = pathlib.Path("/tmp/simulate-interleaving")
SHOWN_SCHEMA = {"user": pl.Int64, "request": pl.String, "position": pl.Int64,
                "item": pl.Int64, "ranker": pl.String, "pair": pl.Int64}  # fmt: skip
CLICK_SCHEMA = {"user": pl.Int64, "request": pl.String, "item": pl.Int64}
KEY = ["user", "request", "item"]
PLACE_LOOK = np.arange(1, SHOWN + 1) ** -LOOK_EXPONENT


@dataclass(frozen=True)
class Fault:
    new_first: float = 0.5  # above one half, new is first in this share of pairs
    one_coin: bool = False  # one coin per page; the two lists are merged by hand
    lose_clicks: float = 0.0  # share of all clicks lost
    lose_new_clicks: float = 0.0  # share of clicks on new's rows lost
    lose_new_rows: float = 0.0  # share of new's shown rows missing from the log
    duplicate: float = 0.0  # share of visits logged twice
    agreed_to_new: bool = False  # clicks on items both rankers agree on credited to new


DUPLICATE = Fault(duplicate=0.2)
FAULTS = {
    "swap-55": Fault(new_first=0.55), "swap-60": Fault(new_first=0.60),
    "swap-80": Fault(new_first=0.80), "one-coin": Fault(one_coin=True),
    "lose-clicks": Fault(lose_clicks=0.1), "lose-new-clicks": Fault(lose_new_clicks=0.1),
    "lose-new-rows": Fault(lose_new_rows=0.1), "agreed-to-new": Fault(agreed_to_new=True),
    "duplicate-unique": DUPLICATE,
}  # fmt: skip
# (label, pool label, whether users with no clicks are left out of the log)
FAULT_CASES = (
    ("new first 55% (swap)", "swap-55", False), ("new first 60% (swap)", "swap-60", False),
    ("new first 80% (swap)", "swap-80", False), ("one coin per page", "one-coin", False),
    ("10% of all clicks lost", "lose-clicks", False),
    ("10% of clicks on new lost", "lose-new-clicks", False),
    ("10% of new's rows missing from the log", "lose-new-rows", False),
    ("users with no clicks missing from the log", "clean", True),
    ("20% of visits logged twice, with unique", "duplicate-unique", False),
    ("20% of visits logged twice, without unique", "duplicate-no-unique", False),
    ("clicks on agreed items credited to new", "agreed-to-new", False),
)  # fmt: skip


@dataclass(frozen=True)
class Pool:
    world: str
    mode: str
    label: str
    fault: Fault = Fault()
    unique: bool = True
    users: int = POOL_USERS

    @property
    def name(self) -> str:
        return f"{self.world.replace(' ', '-')}-{self.mode}-{self.label}-{self.users}"


@dataclass(frozen=True)
class Cell:
    name: str
    pool: str
    size: int
    experiments: int
    equal: bool = False
    drop_zero: bool = False
    fault: bool = False


@dataclass
class User:
    pref: np.ndarray
    factor: float
    topic: np.ndarray  # (visits, items)
    quality: np.ndarray
    shared: np.ndarray
    own: np.ndarray  # (2, visits, items): current's error, new's error
    unif: np.ndarray  # (visits, 5, items): look, click, swap, click loss, row loss
    coin: np.ndarray  # (visits, 2): page coin, duplicate coin


def draw_user(user: int) -> User:
    rng = np.random.default_rng([SEED, user])
    pref = rng.normal(0, PREF_SD, TOPICS)
    factor = math.exp(rng.normal(0, FACTOR_SD))
    visits = min(MAX_VISITS, math.ceil(math.exp(rng.normal(math.log(2), 1))))
    shape = (visits, ITEMS)
    return User(
        pref, factor, rng.integers(0, TOPICS, shape), rng.normal(size=shape),
        rng.normal(size=shape), rng.normal(size=(2, *shape)), rng.random((visits, 5, ITEMS)),
        rng.random((visits, 2)),
    )  # fmt: skip


def orders(u: User, visit: int, world: tuple[float, float, float]):
    """The utility of each item of a visit, and each ranker's order of the items."""
    c, s_current, s_new = world
    util = u.pref[u.topic[visit]] + u.quality[visit]
    shared = util + c * u.shared[visit]
    ranked = {
        CURRENT: np.argsort(-(shared + s_current * u.own[0, visit]))[:SHOWN],
        NEW: np.argsort(-(shared + s_new * u.own[1, visit]))[:SHOWN],
    }
    return util, ranked


def chance(u: User, util: np.ndarray, items: np.ndarray) -> np.ndarray:
    """The chance that the user clicks each item: how much they like it, times their factor."""
    return np.minimum(1.0, u.factor / (1 + np.exp(2 - util[items])))


def page_clicks(p: np.ndarray, mode: str, look: np.ndarray, click: np.ndarray) -> np.ndarray:
    """Which places are clicked: each place looked at by its own chance, or read down the page."""
    if mode == "place":
        return (look < PLACE_LOOK) & (click < p)
    out = np.zeros(SHOWN, bool)
    for place in range(SHOWN):
        out[place] = click[place] < p[place]
        if look[place] >= (CONTINUE_CLICK if out[place] else CONTINUE_NO_CLICK):
            break
    return out


def one_coin(order: dict, lead: str, follow: str) -> list[tuple]:
    """The fault: one coin leads every pair; each pair takes the next unplaced item of each list."""
    rows, placed = [], set()
    for pair in range(SHOWN):
        picks = {}
        for ranker in (lead, follow):
            free = [int(i) for i in order[ranker] if int(i) not in placed]
            if free:
                picks[ranker] = free[0]
        if len(picks) == 2 and picks[lead] == picks[follow]:
            rows.append((picks[lead], None, None))
            placed.add(picks[lead])
        else:
            for ranker, item in picks.items():
                rows.append((item, ranker, pair))
                placed.add(item)
    return rows


def swap_pairs(rows: list, unif: np.ndarray, share: float) -> list:
    """A pair with current first is swapped with chance `share`, so new leads more often."""
    rows = list(rows)
    for k in range(len(rows) - 1):
        (_, ranker, pair), (_, _, after) = rows[k], rows[k + 1]
        if pair is not None and pair == after and ranker == CURRENT and unif[pair] < share:
            rows[k], rows[k + 1] = rows[k + 1], rows[k]
    return rows


def merged(u: User, visit: int, user: int, order: dict, fault: Fault) -> list[tuple]:
    """The page's rows as (item, ranker, pair): the library's merge, or a fault's version of it."""
    if fault.one_coin:
        lead, follow = (CURRENT, NEW) if u.coin[visit, 0] < 0.5 else (NEW, CURRENT)
        return one_coin(order, lead, follow)
    lists = {ranker: [str(i) for i in o.tolist()] for ranker, o in order.items()}
    page = incr.assignment.interleave(EXPERIMENT, str(user), f"visit-{visit}", lists)
    rows = [
        (int(str(r["item"])), r["ranker"], r["pair"])
        for r in sorted(page.rows(), key=lambda r: int(str(r["position"])))
    ]
    if fault.new_first > 0.5:
        rows = swap_pairs(rows, u.unif[visit, 2], 2 * fault.new_first - 1)
    return rows


def play_user(user: int, world: tuple, mode: str, fault: Fault):
    """One user's visits: the logged rows, the clicks, and the clicks on each page alone."""
    u = draw_user(user)
    shown, clicks = [], []
    totals = [0, 0, 0, 0]  # current's page, new's page, merged page, agreed clicks on merged page
    for visit in range(len(u.topic)):
        util, order = orders(u, visit, world)
        look, click = u.unif[visit, 0, :SHOWN], u.unif[visit, 1, :SHOWN]
        for index, ranker in enumerate((CURRENT, NEW)):
            p = chance(u, util, order[ranker])
            totals[index] += int(page_clicks(p, mode, look, click).sum())
        rows = merged(u, visit, user, order, fault)[:SHOWN]
        items = np.array([item for item, _, _ in rows])
        is_new = np.array([ranker == NEW for _, ranker, _ in rows])
        agreed = np.array([ranker is None for _, ranker, _ in rows])
        clicked = page_clicks(chance(u, util, items), mode, look, click)
        totals[2] += int(clicked.sum())
        totals[3] += int((clicked & agreed).sum())
        loss = u.unif[visit, 3, :SHOWN]
        clicked &= ~((loss < fault.lose_clicks) | (is_new & (loss < fault.lose_new_clicks)))
        missing = is_new & (u.unif[visit, 4, :SHOWN] < fault.lose_new_rows)
        copies = 2 if u.coin[visit, 1] < fault.duplicate else 1
        request = f"visit-{visit}"
        for place, (item, ranker, pair) in enumerate(rows):
            if not missing[place]:
                credit = NEW if ranker is None and fault.agreed_to_new else ranker
                shown += [(user, request, place, item, credit, pair)] * copies
        clicks += [(user, request, rows[place][0]) for place in np.flatnonzero(clicked)]
    return shown, clicks, totals


def count(shown, clicks, start: int, n: int, *, unique: bool) -> dict[str, np.ndarray]:
    """The guide's counting, for a chunk of users: clicks and first picks of each ranker."""
    rows = pl.DataFrame(shown, schema=SHOWN_SCHEMA, orient="row")
    if unique:
        rows = rows.unique(KEY)
    taps = pl.DataFrame(clicks, schema=CLICK_SCHEMA, orient="row").group_by(KEY).len("clicks")
    per_user = (
        rows.join(taps, on=KEY, how="left")
        .filter(pl.col("ranker").is_not_null())
        .group_by("user", "ranker")
        .agg(pl.col("clicks").fill_null(0).sum())
    )
    picks = (
        rows.filter(pl.col("pair").is_not_null())
        .sort("position")
        .group_by("user", "request", "pair", maintain_order=True)
        .agg(pl.col("ranker").first())
        .group_by("user", "ranker")
        .len("picks")
    )
    out = {}
    for name, frame, column in (("clicks", per_user, "clicks"), ("picks", picks, "picks")):
        for ranker in (CURRENT, NEW):
            part = frame.filter(pl.col("ranker") == ranker)
            values = np.zeros(n, np.int64)
            values[part["user"].to_numpy() - start] = part[column].to_numpy()
            out[f"{name}_{ranker}"] = values
    return out


def pool_path(name: str) -> pathlib.Path:
    return TMP_DIR / f"{name}.parquet"


def build_chunk(pool: Pool, users: range) -> pl.DataFrame:
    world = WORLDS[pool.world]
    shown, clicks, totals = [], [], []
    for user in users:
        rows, taps, total = play_user(user, world, pool.mode, pool.fault)
        shown += rows
        clicks += taps
        totals.append(total)
    cols = count(shown, clicks, users.start, len(users), unique=pool.unique)
    t = np.array(totals, np.int64).T
    names = {"ab_current": t[0], "ab_new": t[1], "page": t[2], "agreed": t[3]}
    return pl.DataFrame({"user": np.arange(users.start, users.stop), **cols, **names})


def build_pool(pool: Pool) -> str:
    """Simulate every user of a pool, a chunk at a time, and save one row per user."""
    chunks = [
        build_chunk(pool, range(start, min(start + CHUNK, pool.users)))
        for start in range(0, pool.users, CHUNK)
    ]
    pl.concat(chunks).write_parquet(pool_path(pool.name))
    return pool.name


def hand_count(shown, clicks) -> list[int]:
    """The counts of `count`, by plain loops over one user's rows: a check on it."""
    clicked = Counter((request, item) for _, request, item in clicks)
    credit, first = Counter(), {}
    for _, request, _, item, ranker, pair in sorted(shown, key=lambda row: row[2]):
        if ranker is not None:
            credit[ranker] += clicked[(request, item)]
        if pair is not None:
            first.setdefault((request, pair), ranker)
    picks = Counter(first.values())
    return [credit[CURRENT], credit[NEW], picks[CURRENT], picks[NEW]]


def run_checks(name: str) -> dict:
    """Equal rankers agree; credited plus agreed clicks equal the page's; hand counts match."""
    frame = pl.read_parquet(pool_path(name))
    cc, cn = frame["clicks_current"].to_numpy(), frame["clicks_new"].to_numpy()
    diff = cn - cc
    z = float(diff.mean() / (diff.std(ddof=1) / math.sqrt(len(diff))))
    balanced = int(cc.sum() + cn.sum() + frame["agreed"].sum()) == int(frame["page"].sum())
    if abs(z) >= 4:
        raise RuntimeError(f"equal rankers differ: z={z:.2f}")
    hand = []
    keys = ("clicks_current", "clicks_new", "picks_current", "picks_new", "ab_current", "ab_new")
    for user in range(3):
        shown, clicks, totals = play_user(user, WORLDS["equal"], "place", Fault())
        row = frame.filter(pl.col("user") == user).row(0, named=True)
        counted = hand_count(shown, clicks) + totals[:2]
        hand.append(counted == [row[key] for key in keys])
    if not (balanced and all(hand)):
        raise RuntimeError(f"checks failed: balanced={balanced} hand={hand}")
    return {
        "equal_mean_clicks": [float(cc.mean()), float(cn.mean())],
        "z_new_minus_current": z,
        "credited_plus_agreed_equals_page": balanced,
        "hand_counts_match_pool_users": hand,
    }


def before(args: tuple[int, str, str]) -> int:
    """Clicks in a pre-period: the user's visit count, fresh items, and rankers not in the test."""
    user, world, mode = args
    u = draw_user(user)
    rng = np.random.default_rng([PRE_SEED, user])
    c, s_current, _ = WORLDS[world]
    clicks = 0
    for _ in range(len(u.topic)):
        topic = rng.integers(0, TOPICS, ITEMS)
        util = u.pref[topic] + rng.normal(size=ITEMS)
        order = np.argsort(
            -(util + c * rng.normal(size=ITEMS) + s_current * rng.normal(size=ITEMS))
        )
        look, click = rng.random(SHOWN), rng.random(SHOWN)
        clicks += int(page_clicks(chance(u, util, order[:SHOWN]), mode, look, click).sum())
    return clicks


def adjusted_stats(frame: pl.DataFrame, world: str, mode: str, executor) -> dict[str, float]:
    """A/B users with the pre-period as a covariate: each arm's variance shrinks by 1 - r^2."""
    n = min(PRE_USERS, frame.height)
    pre = executor.map(before, [(u, world, mode) for u in range(n)], chunksize=500)
    pre = np.array(list(pre), float)
    ac, an = frame["ab_current"].to_numpy(), frame["ab_new"].to_numpy()
    ra = np.corrcoef(pre, ac[:n])[0, 1]
    rb = np.corrcoef(pre, an[:n])[0, 1]
    diff = float((an - ac).mean())
    var_c, var_n = np.var(ac, ddof=1), np.var(an, ddof=1)
    users = POWER_Z * 2 * (var_c * (1 - ra**2) + var_n * (1 - rb**2)) / diff**2
    return {"corr_current": float(ra), "corr_new": float(rb), "users": float(users)}


def top_overlap(world: str, users: int = 1500) -> float:
    """Shared items in the top 10 of current and new, over each user's first three visits."""
    shared = []
    for user in range(users):
        u = draw_user(user)
        for visit in range(min(3, len(u.topic))):
            _, order = orders(u, visit, WORLDS[world])
            shared.append(len(set(order[CURRENT].tolist()) & set(order[NEW].tolist())))
    return float(np.mean(shared))


def lift(new, current) -> tuple[float, float]:
    """The lift of the means and its standard error, by the delta method."""
    new, current = np.asarray(new, float), np.asarray(current, float)
    mn, mc, n = new.mean(), current.mean(), len(new)
    cov = np.cov(new, current)[0, 1]
    var = (new.var(ddof=1) / mc**2 + mn**2 * current.var(ddof=1) / mc**4 - 2 * mn * cov / mc**3) / n
    return float(mn / mc - 1), float(math.sqrt(var))


def closed_form_users(cols: dict[str, np.ndarray]) -> dict[str, float]:
    """Users for 80% power at 5%, from the pool's own moments: n = z^2 V / D^2."""
    cc, cn, ac, an = (
        np.asarray(cols[k], float) for k in ("clicks_current", "clicks_new", "ab_current", "ab_new")
    )
    diff, ab_diff = cn - cc, an - ac
    return {
        "interleaved": POWER_Z * diff.var(ddof=1) / diff.mean() ** 2,
        "ab": POWER_Z * 2 * (ac.var(ddof=1) + an.var(ddof=1)) / ab_diff.mean() ** 2,
    }


def truths(cols: dict[str, np.ndarray]) -> dict[str, dict[str, tuple[float, float]]]:
    """True lifts and standard errors, each on its method's own estimand, from the pool means."""
    cc, cn = cols["clicks_current"], cols["clicks_new"]
    ac, an = cols["ab_current"], cols["ab_new"]
    return {
        "interleaved": {
            "clicks": lift(cn, cc),
            "any_click": lift(cn > 0, cc > 0),
            "earned_more": lift(cn > cc, cc > cn),
        },
        "ab": {"clicks": lift(an, ac), "any_click": lift(an > 0, ac > 0)},
    }


def number(value) -> float:
    return np.nan if value is None else float(value)


def outcome(result, names: tuple[str, ...]) -> dict:
    """One experiment's answer for new against current, per metric, and its verdict."""
    record: dict = {"verdict": result.decision.verdict}
    record["blocked"] = "allocation_mismatch" in result.decision.reasons
    for name in names:
        row = result.row(metric=name, arm=NEW)
        record[name] = (row.finding, number(row.lift_lower), number(row.lift_upper))
    return record


def experiment(cell: Cell, cols: dict[str, np.ndarray], rng: np.random.Generator):
    idx = rng.integers(0, len(cols["user"]), cell.size)
    if cell.drop_zero:
        idx = idx[cols["clicks_current"][idx] + cols["clicks_new"][idx] > 0]
    m = len(idx)
    cc, cn = cols["clicks_current"][idx], cols["clicks_new"][idx]
    clicks, other = np.concatenate([cc, cn]), np.concatenate([cn, cc])
    table = pl.DataFrame({
        "user": np.tile(np.arange(m), 2), "ranker": np.repeat([CURRENT, NEW], m),
        "clicks": clicks, "any_click": (clicks > 0).astype(np.int64),
        "earned_more": (clicks > other).astype(np.int64),
    })  # fmt: skip
    picks = {CURRENT: int(cols["picks_current"][idx].sum()), NEW: int(cols["picks_new"][idx].sum())}
    primary = incr.mean("clicks", role="primary", better="higher")
    inter = incr.analyze(
        table, unit="user", arm="ranker", control=CURRENT,
        design=incr.Interleaved(first_picks=picks),
        metrics=[primary, incr.conversion("any_click", better="higher"),
                 incr.conversion("earned_more", better="higher")],
    )  # fmt: skip
    coin = rng.random(m) < 0.5
    arm_clicks = np.where(coin, cols["ab_new"][idx], cols["ab_current"][idx])
    ab_table = pl.DataFrame({
        "user": np.arange(m), "ranker": np.where(coin, NEW, CURRENT), "clicks": arm_clicks,
        "any_click": (arm_clicks > 0).astype(np.int64),
    })  # fmt: skip
    ab = incr.analyze(
        ab_table,
        unit="user",
        arm="ranker",
        control=CURRENT,
        design=incr.Randomized(allocation={CURRENT: 0.5, NEW: 0.5}),
        metrics=[primary, incr.conversion("any_click", better="higher")],
    )
    return outcome(inter, ("clicks", "any_click", "earned_more")), outcome(
        ab, ("clicks", "any_click")
    )


def summarise(records: list[dict], truth: dict[str, tuple[float, float]]) -> dict:
    """Shares over the experiments: findings, false winners, and whether intervals cover the truth."""
    out: dict = {
        "experiments": len(records),
        "verdict_pass": float(np.mean([r["verdict"] == "pass" for r in records])),
        "blocked": float(np.mean([r["blocked"] for r in records])),
    }
    for name, (value, se) in truth.items():
        found = [r[name][0] for r in records]
        lower = np.array([r[name][1] for r in records])
        upper = np.array([r[name][2] for r in records])
        has = ~(np.isnan(lower) | np.isnan(upper))
        covered = ((lower <= value) & (value <= upper))[has]
        out[name] = {
            "truth": value,
            "truth_se": se,
            "better": float(np.mean([f == "better" for f in found])),
            "worse": float(np.mean([f == "worse" for f in found])),
            "inconclusive": float(np.mean([f == "inconclusive" for f in found])),
            "false_winner": float(np.mean([f in ("better", "worse") for f in found])),
            "no_interval": float(np.mean(~has)),
            "coverage": float(np.mean(covered)) if has.any() else float("nan"),
        }
    return out


def run_cell(cell: Cell) -> dict:
    frame = pl.read_parquet(pool_path(cell.pool))
    cols = {name: frame[name].to_numpy() for name in frame.columns}
    records: dict[str, list[dict]] = {"interleaved": [], "ab": []}
    for e in range(cell.experiments):
        rng = np.random.default_rng([SEED, zlib.crc32(cell.name.encode()), cell.size, e])
        inter, ab = experiment(cell, cols, rng)
        records["interleaved"].append(inter)
        records["ab"].append(ab)
    truth = truths(cols)
    return {
        "name": cell.name, "size": cell.size, "equal": cell.equal, "fault": cell.fault,
        "pool": cell.pool, "formula": closed_form_users(cols),
        **{method: summarise(records[method], truth[method]) for method in records},
    }  # fmt: skip


def pool_specs(users: int) -> list[Pool]:
    specs = [Pool(world, mode, "clean", users=users) for world in WORLDS for mode in MODES]
    specs += [Pool("equal", "place", label, fault, users=users) for label, fault in FAULTS.items()]
    specs.append(Pool("equal", "place", "duplicate-no-unique", DUPLICATE, False, users))
    return specs


def cells_for(users: int, experiments: int) -> list[Cell]:
    main = [
        Cell(
            f"{world}, {mode}",
            Pool(world, mode, "clean", users=users).name,
            size,
            experiments,
            equal=world == "equal",
        )  # fmt: skip
        for world in WORLDS
        for mode in MODES
        for size in SIZES
    ]
    faults = [
        Cell(
            label,
            Pool("equal", "place", key, users=users).name,
            1000,
            experiments,
            equal=True,
            drop_zero=drop,
            fault=True,
        )  # fmt: skip
        for label, key, drop in FAULT_CASES
    ]
    return main + faults


def users_needed(shares: list[float]):
    """The size where the share of `better` reaches POWER, read on a log scale between sizes."""
    if shares[0] >= POWER:
        return f"{SIZES[0]} or fewer"
    for n0, p0, n1, p1 in zip(SIZES, shares, SIZES[1:], shares[1:], strict=False):
        if p1 >= POWER:
            t = (POWER - p0) / (p1 - p0)
            return round(math.exp(math.log(n0) + t * (math.log(n1) - math.log(n0))))
    return f"over {SIZES[-1]:,}"


def failures(cell: dict) -> list[str]:
    """The bars a main cell misses, each named by method and metric."""
    if cell["fault"]:
        return []
    found = []
    for method in ("interleaved", "ab"):
        for name, stats in ((k, v) for k, v in cell[method].items() if isinstance(v, dict)):
            if cell["equal"] and stats["false_winner"] > FALSE_WINNER_BAR:
                found.append(f"{method} {name} false winner {stats['false_winner']:.1%}")
            if not stats["coverage"] >= COVERAGE_BAR:
                found.append(f"{method} {name} coverage {stats['coverage']:.1%}")
    if cell["interleaved"]["blocked"] > BLOCKED_BAR:
        found.append(f"interleaved blocked {cell['interleaved']['blocked']:.1%}")
    return [f"{cell['name']}, n={cell['size']}: {text}" for text in found]


def pct(x: float) -> str:
    return f"{x:.1%}"


def cover(stats: dict) -> str:
    return f"{pct(stats['coverage'])} ({pct(stats['no_interval'])})"


def users_text(value) -> str:
    return f"{math.ceil(value):,}" if isinstance(value, float | int) else value


def markdown(cells: list[dict], meta: dict, adjusted: dict, overlap: dict) -> str:
    main = [c for c in cells if not c["fault"]]
    failing = [t for c in cells for t in failures(c)]
    head = "| n | I better | I worse | I cover | I pass | I blocked | A/B better | A/B worse | A/B cover | A/B pass |"
    lines = ["# Simulation of interleaved experiments", "", f"Settings: `{json.dumps(meta)}`", ""]
    lines += ["## Failing cells", "", *([f"- {t}" for t in failing] or ["None."])]
    for name in dict.fromkeys(c["name"] for c in main):
        rows = sorted((c for c in main if c["name"] == name), key=lambda c: c["size"])
        lines += ["", f"## {name}", "", head, "|" + "---|" * 10]
        for c in rows:
            i, a = c["interleaved"]["clicks"], c["ab"]["clicks"]
            values = [
                c["size"],
                pct(i["better"]),
                pct(i["worse"]),
                cover(i),
                pct(c["interleaved"]["verdict_pass"]),
                pct(c["interleaved"]["blocked"]),
                pct(a["better"]),
                pct(a["worse"]),
                cover(a),
                pct(c["ab"]["verdict_pass"]),
            ]
            lines.append("| " + " | ".join(str(v) for v in values) + " |")
    lines += [
        "",
        "## Users needed for 80% power",
        "",
        "| scenario | I formula | I curve | A/B formula | A/B curve | A/B adjusted | r |",
        "|---|---|---|---|---|---|---|",
    ]
    gaps = []
    for name in dict.fromkeys(c["name"] for c in main if not c["equal"]):
        rows = sorted((c for c in main if c["name"] == name), key=lambda c: c["size"])
        f, adj = rows[0]["formula"], adjusted[name]
        curve_i = users_needed([c["interleaved"]["clicks"]["better"] for c in rows])
        curve_a = users_needed([c["ab"]["clicks"]["better"] for c in rows])
        r = f"{adj['corr_current']:.2f}, {adj['corr_new']:.2f}"
        values = [name, f["interleaved"], curve_i, f["ab"], curve_a, adj["users"], r]
        lines.append("| " + " | ".join(users_text(v) for v in values) + " |")
        gaps += [
            abs(curve / f[m] - 1)
            for curve, m in ((curve_i, "interleaved"), (curve_a, "ab"))
            if isinstance(curve, int)
        ]
    overlap_text = ", ".join(f"{w} {overlap[w]:.1f}" for w in WORLDS)
    lines += [
        "",
        f"The curve and the formula differ by at most {max(gaps, default=0):.0%}.",
        "",
        f"Shared items in the top 10 (first three visits): {overlap_text}.",
        "",
        "A/B adjusted uses pre-period clicks as a covariate; r is their correlation (current, new).",
        "",
        "## Faults (equal rankers, by place, n=1,000)",
        "",
        "| fault | names new | names current | pass | blocked |",
        "|---|---|---|---|---|",
    ]
    for c in (c for c in cells if c["fault"]):
        i = c["interleaved"]
        lines.append(
            f"| {c['name']} | {pct(i['clicks']['better'])} | {pct(i['clicks']['worse'])} "
            f"| {pct(i['verdict_pass'])} | {pct(i['blocked'])} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate interleaved experiments.")
    parser.add_argument("--small", action="store_true", help="5,000 users, 100 experiments")
    parser.add_argument("--new", action="store_true", help="run only what the results file lacks")
    parser.add_argument("--out", default="simulation-output", help="folder for the results")
    args = parser.parse_args()
    users, experiments = (5_000, 100) if args.small else (POOL_USERS, EXPERIMENTS)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    path = out / "simulation-results.json"
    old = json.loads(path.read_text()) if args.new else {}
    if old and (old["meta"]["pool_users"], old["meta"]["experiments"]) != (users, experiments):
        raise SystemExit(f"{path} has other settings; run without --new")
    plan = cells_for(users, experiments)
    have = {(c["name"], c["size"]) for c in old.get("cells", [])}
    todo = [cell for cell in plan if (cell.name, cell.size) not in have]
    adjusted, overlap = old.get("adjusted", {}), old.get("overlap", {})
    lacking = [(w, m) for w in WORLDS if w != "equal" for m in MODES if f"{w}, {m}" not in adjusted]
    check = Pool("equal", "place", "clean", users=users)
    needed = {cell.pool for cell in todo} | {
        Pool(w, m, "clean", users=users).name for w, m in lacking
    }
    if "checks" not in old:
        needed.add(check.name)
    timings = old.get("timings", {})
    started = time.perf_counter()
    with ProcessPoolExecutor(WORKERS) as executor:
        list(executor.map(build_pool, [p for p in pool_specs(users) if p.name in needed]))
    timings["pools_seconds"] = round(time.perf_counter() - started, 1)
    checks = old.get("checks") or run_checks(check.name)
    started = time.perf_counter()
    with ProcessPoolExecutor(WORKERS) as executor:
        fresh = list(executor.map(run_cell, todo))
        timings["experiments_seconds"] = round(time.perf_counter() - started, 1)
        started = time.perf_counter()
        for w, m in lacking:
            frame = pl.read_parquet(pool_path(Pool(w, m, "clean", users=users).name))
            adjusted[f"{w}, {m}"] = adjusted_stats(frame, w, m, executor)
    timings["adjusted_seconds"] = round(time.perf_counter() - started, 1)
    overlap |= {w: top_overlap(w) for w in WORLDS if w not in overlap}
    rank = {(cell.name, cell.size): i for i, cell in enumerate(plan)}
    cells = sorted([*old.get("cells", []), *fresh], key=lambda c: rank[(c["name"], c["size"])])
    meta = {
        "seed": SEED,
        "pool_users": users,
        "experiments": experiments,
        "sizes": SIZES,
        "worlds": WORLDS,
        "bars": [FALSE_WINNER_BAR, COVERAGE_BAR, BLOCKED_BAR],
        "pre_users": PRE_USERS,
        "pre_seed": PRE_SEED,
    }
    results = {
        "meta": meta,
        "checks": checks,
        "timings": timings,
        "cells": cells,
        "adjusted": adjusted,
        "overlap": overlap,
    }
    path.write_text(json.dumps(results, indent=2))
    (out / "simulation-results.md").write_text(markdown(cells, meta, adjusted, overlap))
    print(json.dumps({"checks": checks, "timings": timings}, indent=2))


if __name__ == "__main__":
    main()
