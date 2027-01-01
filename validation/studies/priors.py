"""Misses of a 95% posterior interval, from docs/guides/priors.md and docs/limitations.md."""

import numpy as np
import polars as pl

import increment as incr
from validation._report import Figure, Measured, Section, held, study

GUIDE = "docs/guides/priors.md"
LIMITS = "docs/limitations.md"
# Its sd is a thousand times the data's, so it says next to nothing. On the difference, because
# a zero-mean metric has no lift to put a prior on.
NOTHING = incr.bayes.Normal(0, 1_000, on="diff")


def _covered(users: int, runs: int, rng: np.random.Generator) -> Measured:
    """How often a 95% posterior interval holds zero, the truth, with this many users an arm."""
    rows = []
    for _ in range(runs):
        df = pl.DataFrame({"arm": ["a"] * users + ["b"] * users, "y": rng.normal(0, 1, 2 * users)})
        result = incr.analyze(df, arm="arm", control="a", metrics=[incr.mean("y", prior=NOTHING)])
        row = result.row()
        if row.posterior_lower is None or row.posterior_upper is None:
            raise ValueError(f"no posterior with {users} users an arm")
        rows.append(row)
    return held(rows, "posterior")


@study(
    runs=40_000,
    seed=8,
    figures={
        "3 users": Figure(
            GUIDE,
            "misses, 3 users an arm",
            "12.5%",
            tried="3 users per arm: how often does the 95% interval miss the true difference?",
            right="5%",
            verdict="too high",
        ),
        "10 users": Figure(
            GUIDE,
            "misses, 10 users an arm",
            "6.6%",
            tried="10 users per arm: how often does the 95% interval miss the true difference?",
            right="5%",
            verdict="a little high",
        ),
        "30 users": Figure(
            GUIDE,
            "misses, 30 users an arm",
            "5.4%",
            tried="30 users per arm: how often does the 95% interval miss the true difference?",
            right="5%",
            verdict="a little high",
        ),
        "covered": Figure(LIMITS, "holds the truth, a prior with 3 users an arm", "87.5%"),
    },
)
def nothing_known(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    covered = {users: _covered(users, runs, rng) for users in (3, 10, 30)}
    misses = {
        f"{users} users": Measured(1 - got.value, got.error) for users, got in covered.items()
    }
    return misses | {"covered": covered[3]}


SECTIONS = (
    Section(
        "Priors: with few users, can the interval be trusted when you use a prior?",
        "A prior says which effects you expect before you see the data. We made up {runs} "
        "experiments of each size, with ordinary bell-shaped values and no real difference, "
        "and gave incr.mean a prior that says next to nothing.",
        (nothing_known,),
        "The method takes the spread of the data as exactly known. With few users it is not, "
        "so the interval is too narrow. Below 30 users a note on the result says so.",
    ),
)
