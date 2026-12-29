"""The simulated figures of docs/guides/logged-policies.md and docs/limitations.md."""

import numpy as np
import polars as pl

import increment as incr
from validation._report import Figure, Measured, share, study

PAGE = "docs/guides/logged-policies.md"
LIMITS = "docs/limitations.md"
RARE = 0.05  # the chance the logger gave the rarely taken action B
BUYING = 0.10
LOG_MEAN, LOG_SD = 3.0, 1.0  # what a buyer spends
LOGGER = incr.logged_policy.Table("logger", "v1", default={"A": 0.95, "B": 0.05})
ALWAYS_A = incr.logged_policy.Table("always-A", "v1", default={"A": 1.0})
ALWAYS_B = incr.logged_policy.Table("always-B", "v1", default={"B": 1.0})


def _coverage(rng: np.random.Generator, runs: int, units: int, *, amounts: bool) -> Measured:
    """How often the 95% interval holds zero, among the runs it answers.

    Both policies earn the same, so zero is the truth. The new policy always takes B, which the
    logger took for 5% of units, so about units * 0.05 * 0.10 buyers are under it.
    """
    users = np.arange(units)
    step = np.ones(units, dtype=np.int64)
    offers = np.full(units, "A,B")
    answered = covered = 0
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
                "chance": np.where(rare, 0.05, 0.95),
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
        result = incr.logged_policy.compare(trace, target=ALWAYS_B, reference=ALWAYS_A)
        if result.diff_lower is None or result.diff_upper is None:
            continue  # withheld: no interval to hold zero
        answered += 1
        covered += result.diff_lower <= 0.0 <= result.diff_upper
    return share(covered, answered)


@study(
    runs=2_000,
    figures={
        "amounts, 20 buyers": Figure(
            PAGE,
            "95% interval for amounts, about 20 buyers under the new policy",
            "90%",
            also=((LIMITS, "logged amounts with about 20 buyers"),),
        ),
        "bought or not, 20 buyers": Figure(
            PAGE,
            "95% interval for bought or not, 20 buyers under the new policy",
            "95%",
            near="For bought or not",
        ),
    },
)
def twenty_buyers(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    return {
        "amounts, 20 buyers": _coverage(rng, runs, 4_000, amounts=True),
        "bought or not, 20 buyers": _coverage(rng, runs, 4_000, amounts=False),
    }


@study(
    runs=2_000,
    figures={
        "amounts, 100 buyers": Figure(
            PAGE,
            "95% interval for amounts, about 100 buyers under the new policy",
            "93%",
        ),
    },
)
def hundred_buyers(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    return {"amounts, 100 buyers": _coverage(rng, runs, 20_000, amounts=True)}
