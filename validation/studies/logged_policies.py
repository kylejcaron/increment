"""The simulated figures of docs/guides/logged-policies.md and docs/limitations.md."""

from collections.abc import Iterator

import numpy as np
import polars as pl

import increment as incr
from validation._report import Figure, Measured, Section, held, share, study

PAGE = "docs/guides/logged-policies.md"
LIMITS = "docs/limitations.md"
RARE = 0.05  # the chance the logger gave the rarely taken action B; A got the rest
BUYING = 0.10
LOG_MEAN, LOG_SD = 3.0, 1.0  # what a buyer spends
LOGGER = incr.logged_policy.Table("logger", "v1", default={"A": 1 - RARE, "B": RARE})
ALWAYS_A = incr.logged_policy.Table("always-A", "v1", default={"A": 1.0})
ALWAYS_B = incr.logged_policy.Table("always-B", "v1", default={"B": 1.0})


def _compared(
    rng: np.random.Generator, runs: int, units: int, *, amounts: bool
) -> Iterator[incr.logged_policy.Comparison]:
    """What `compare` says of each run's log.

    Both policies earn the same, so zero is the truth. The new policy always takes B, which the
    logger took for 5% of units, so about units * 0.05 * 0.10 buyers are under it.
    """
    users = np.arange(units)
    step = np.ones(units, dtype=np.int64)
    offers = np.full(units, "A,B")
    for _ in range(runs):
        rare = rng.random(units) < RARE
        buys = rng.random(units) < BUYING
        spend = rng.lognormal(LOG_MEAN, LOG_SD, units) if amounts else np.ones(units)
        log = pl.DataFrame(
            {
                "user_id": users,
                "step": step,
                "offers": offers,
                "offer": np.where(rare, "B", "A"),
                "chance": np.where(rare, RARE, 1 - RARE),
                "revenue": np.where(buys, spend, 0.0),
            }
        )
        trace = incr.logged_policy.read(
            log,
            logging=LOGGER,
            unit="user_id",
            decision="step",
            candidates="offers",
            action="offer",
            propensity="chance",
            reward="revenue",
        )
        yield incr.logged_policy.compare(trace, target=ALWAYS_B, reference=ALWAYS_A)


@study(
    runs=2_000,
    figures={
        "amounts, 20 buyers": Figure(
            PAGE,
            "95% interval for amounts, about 20 buyers under the new policy",
            "90%",
            also=((LIMITS, "logged amounts with about 20 buyers"),),
            tried="Amount spent, 20 buyers: how often does the 95% interval hold the true gain?",
            right="95%",
            verdict="too low: few buyers",
        ),
        "misses below, 20 buyers": Figure(
            PAGE,
            "misses for amounts that made the new policy look worse, about 20 buyers",
            "nearly every miss",
            kind="at least",
            # 0.9 is this study's reading of "nearly every"; the page prints no number.
            value=0.9,
            tried="Amount spent, 20 buyers: of the misses, how many make the new policy look worse?",
            right="50%",
            verdict="nearly one-sided",
        ),
        "bought or not, 20 buyers": Figure(
            PAGE,
            "95% interval for bought or not, 20 buyers under the new policy",
            "95% with 20",
            value=0.95,
            rounding=0.005,
            tried="Bought or not, 20 buyers: how often does the 95% interval hold the true gain?",
            right="95%",
            verdict="right",
        ),
    },
)
def twenty_buyers(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    amounts = list(_compared(rng, runs, 4_000, amounts=True))
    below = sum(one.diff_upper is not None and one.diff_upper < 0 for one in amounts)
    above = sum(one.diff_lower is not None and one.diff_lower > 0 for one in amounts)
    return {
        "amounts, 20 buyers": held(amounts, "diff"),
        "bought or not, 20 buyers": held(_compared(rng, runs, 4_000, amounts=False), "diff"),
        "misses below, 20 buyers": share(below, below + above),
    }


@study(
    runs=2_000,
    figures={
        "amounts, 100 buyers": Figure(
            PAGE,
            "95% interval for amounts, about 100 buyers under the new policy",
            "93%",
            tried="Amount spent, 100 buyers: how often does the 95% interval hold the true gain?",
            right="95%",
            verdict="a little low",
        ),
    },
)
def hundred_buyers(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    return {"amounts, 100 buyers": held(_compared(rng, runs, 20_000, amounts=True), "diff")}


SECTIONS = (
    Section(
        "Logged policies: can the estimate for a policy you never ran be trusted?",
        "A policy decides which offer a user sees. We made up {runs} logs where offer B was "
        "shown to 5% of users and 10% of users buy, then asked what always showing B would "
        "gain over always showing A: in truth, nothing. With 4,000 users about 20 buyers saw "
        "B; with 20,000 users, about 100.",
        (twenty_buyers, hundred_buyers),
        "Amounts, where a few buyers spend far more than the rest, need many more buyers "
        "than a yes or no such as bought or not.",
    ),
)
