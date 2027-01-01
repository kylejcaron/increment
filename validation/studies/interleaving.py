"""The simulated figures of docs/guides/interleaving.md."""

from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import polars as pl

import increment as incr
from validation._report import Figure, Measured, Section, share, study

PAGE = "docs/guides/interleaving.md"
POOL, CHUNK = 100_000, 10_000  # users credited once per case; chunks bound memory
EXPERIMENT, RUNS = 2_000, 2_000  # users per experiment; experiments per case
VISITS, DAYS = 6, 28
ITEMS, CANDIDATES, SHOWN = 200, 14, 10
SPREAD = 2.0  # each ranker's noise around the shared order, in places
ORDER = 0.10  # chance that a click leads to an order
DAY_US = 86_400_000_000
START = np.datetime64("2026-01-01T00:00:00", "us")
POSITION = 1 / (1 + 0.5 * np.arange(SHOWN))  # the chance to click falls with place
LIMITS = {"none": None, "7 days": timedelta(days=7), "1 day": timedelta(days=1)}
RANKERS = ("current", "new")


@dataclass(frozen=True)
class World:
    """How new differs from current."""

    clicks: float = 1.0  # multiplier on the chance of a click on one of new's items
    orders: float = 1.0  # multiplier on the chance that a click of new's leads to an order
    delays: tuple[float, float] = (1.0, 1.0)  # mean days to an order after current's click, new's
    bought: float = 0.2  # share of clicked items bought anyway, once, at a random time


EQUAL = World()
MORE_CLICKS = World(clicks=1.3, orders=1 / 1.3)
ALONE = World(clicks=1.3, orders=1 / 1.3, bought=0.0)
SLOW = World(orders=1.3, delays=(7.0, 7.0))
NEW_SLOW = World(orders=1.3, delays=(1.0, 7.0))


def _time(days: np.ndarray) -> np.ndarray:
    return START + (days * DAY_US).astype(np.int64).astype("timedelta64[us]")


def _chunk(rng, world: World, first: int, quality: np.ndarray) -> dict[str, np.ndarray]:
    """Credited orders per limit for users first .. first + CHUNK: (2, CHUNK), current then new."""
    users = np.repeat(np.arange(first, first + CHUNK), VISITS)
    requests = np.arange(first * VISITS, (first + CHUNK) * VISITS)
    day = rng.uniform(0, DAYS, len(users))  # when each visit is made
    shown = []
    for user, request in zip(users.tolist(), requests.tolist(), strict=True):
        cands = rng.choice(ITEMS, CANDIDATES, replace=False)
        keys = np.arange(CANDIDATES) + rng.normal(0, SPREAD, (2, CANDIDATES))
        lists = {
            name: [str(i) for i in cands[np.argsort(key)[:SHOWN]]]
            for name, key in zip(RANKERS, keys, strict=True)
        }
        merged = incr.assignment.interleave("credit-study", str(user), str(request), lists)
        shown.extend(
            (user, request, one.position, int(one.item), one.ranker, one.pair)
            for one in merged.items[:SHOWN]
        )
    table = pl.DataFrame(
        shown, schema=["user", "request", "position", "item", "ranker", "pair"], orient="row"
    )
    item = table["item"].to_numpy()
    new = (table["ranker"] == "new").fill_null(False).to_numpy()
    chance = quality[item] * POSITION[table["position"].to_numpy()]
    clicked = rng.random(len(item)) < chance * np.where(new, world.clicks, 1.0)
    c_user, c_req = table["user"].to_numpy()[clicked], table["request"].to_numpy()[clicked]
    c_item, c_new = item[clicked], new[clicked]
    c_day = day[c_req - first * VISITS]
    buys = rng.random(len(c_day)) < ORDER * np.where(c_new, world.orders, 1.0)
    delay = rng.exponential(np.where(c_new, *world.delays[::-1]))
    bought = np.unique(c_user * ITEMS + c_item)
    bought = bought[rng.random(len(bought)) < world.bought]
    orders = pl.DataFrame(
        {
            "user": np.concatenate([c_user[buys], bought // ITEMS]),
            "item": np.concatenate([c_item[buys], bought % ITEMS]),
            "time": _time(
                np.concatenate([c_day[buys] + delay[buys], rng.uniform(0, DAYS, len(bought))])
            ),
        }
    )
    clicks = pl.DataFrame({"user": c_user, "request": c_req, "item": c_item, "time": _time(c_day)})
    out = {}
    for name, within in LIMITS.items():
        frame = incr.interleaving.credit(
            table, {"clicks": clicks, "orders": orders}, unit="user", within=within
        ).to_frame()
        credited = np.zeros((2, CHUNK))
        arm = (frame["ranker"] == "new").to_numpy().astype(int)
        credited[arm, frame["user"].to_numpy() - first] = frame["orders"].to_numpy()
        out[name] = credited
    return out


def _pool(rng, world: World) -> dict[str, np.ndarray]:
    quality = rng.uniform(0.05, 0.6, ITEMS)  # how much each item draws a click in place
    parts = [_chunk(rng, world, first, quality) for first in range(0, POOL, CHUNK)]
    return {name: np.concatenate([part[name] for part in parts], axis=1) for name in parts[0]}


def _finding(orders: np.ndarray) -> str:
    data = pl.DataFrame(
        {
            "user": np.tile(np.arange(EXPERIMENT), 2),
            "ranker": np.repeat(RANKERS, EXPERIMENT),
            "orders": orders.ravel(),
        }
    )
    (row,) = incr.analyze(
        data,
        unit="user",
        arm="ranker",
        control="current",
        design=incr.Interleaved(),  # without first picks: they change no finding
        metrics=[incr.mean("orders", better="higher")],
    ).rows
    if row.finding is None:
        raise RuntimeError("the analysis named no finding, which would count as no win")
    return row.finding


def _shares(
    world: World, runs: int, rng: np.random.Generator, case: str, *named: str
) -> dict[str, Measured]:
    """Share of experiments whose finding is one of `named`, per limit."""
    pool = _pool(rng, world)
    hits = dict.fromkeys(LIMITS, 0)
    for _ in range(runs):
        pick = rng.choice(POOL, EXPERIMENT, replace=False)
        for name in LIMITS:
            hits[name] += _finding(pool[name][:, pick]) in named
    return {f"{case} {name}": share(count, runs) for name, count in hits.items()}


def _figures(
    case: str,
    claim: str,
    shown: tuple[str, ...],
    right: str,
    verdict: tuple[str, ...],
    near: str = "",
) -> dict[str, Figure]:
    """One figure per limit, in the limit's row of the page's table or beside the words `near`."""
    return {
        f"{case} {name}": Figure(
            PAGE,
            f"{claim}, limit {name}",
            shown[i],
            near=near or f"| {name} |",
            tried=f"{claim} (limit: {name})",
            right=right,
            verdict=verdict[i],
        )
        for i, name in enumerate(LIMITS)
    }


WRONG = "too high: don't trust it"


@study(
    runs=RUNS,
    figures=_figures(
        "equal", "Equal rankers: how often does either win?", ("6%", "5%", "5%"), "5%",
        ("right",) * 3,
    ),
)  # fmt: skip
def equal_rankers(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    return _shares(EQUAL, runs, rng, "equal", "better", "worse")


@study(
    runs=RUNS,
    figures=_figures(
        "clicks", "New only draws more clicks: how often does it win?", ("97%", "53%", "7%"),
        "2.5%", (WRONG,) * 3,
    ),
)  # fmt: skip
def more_clicks(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    return _shares(MORE_CLICKS, runs, rng, "clicks", "better")


@study(
    runs=RUNS,
    figures=_figures(
        "alone", "The same, and no order comes anyway: how often does new win?", ("2%",) * 3,
        "2.5%", ("right",) * 3, near="drew more clicks and nothing else",
    ),
)  # fmt: skip
def alone(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    return _shares(ALONE, runs, rng, "alone", "better")


@study(
    runs=RUNS,
    figures=_figures(
        "slow", "New is better, all orders take a week: how often does it win?",
        ("93%", "87%", "33%"), "often", ("found", "found", "mostly missed"),
    ),
)  # fmt: skip
def slow_orders(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    return _shares(SLOW, runs, rng, "slow", "better")


@study(
    runs=RUNS,
    figures=_figures(
        "loses", "New is better, only its orders take a week: how often does it lose?",
        ("0%", "80%", "100%"), "0%", ("right", WRONG, WRONG),
    ),
)  # fmt: skip
def new_slow_orders(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    return _shares(NEW_SLOW, runs, rng, "loses", "worse")


SECTIONS = (
    Section(
        "Interleaving: which ranker wins on orders, by how long after a click they count?",
        "We made up {runs} experiments of 2,000 users per case, drawn from a pool of 100,000. "
        "Each user made 6 visits in 28 days, and but for one case buys a fifth of what they "
        "click anyway.",
        (equal_rankers, more_clicks, alone, slow_orders, new_slow_orders),
    ),
)
