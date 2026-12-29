"""Misses of a 95% posterior interval, from docs/guides/priors.md and docs/limitations.md."""

from typing import cast

import numpy as np
import polars as pl

import increment as incr
from validation._report import Figure, share, study

GUIDE = "docs/guides/priors.md"
LIMITS = "docs/limitations.md"
# Its sd is a thousand times the data's, so it says next to nothing. On the difference, because
# a zero-mean metric has no lift to put a prior on.
NOTHING = incr.bayes.Normal(0, 1_000, on="diff")


def count_misses(users: int, runs: int, rng: np.random.Generator) -> int:
    """How many experiments with no effect have a 95% posterior interval that misses zero."""
    misses = 0
    for _ in range(runs):
        df = pl.DataFrame({"arm": ["a"] * users + ["b"] * users, "y": rng.normal(0, 1, 2 * users)})
        result = incr.analyze(df, arm="arm", control="a", metrics=[incr.mean("y", prior=NOTHING)])
        row = result.row(metric="y")
        lower, upper = row.posterior_lower, row.posterior_upper
        if lower is None or upper is None:
            raise ValueError(f"no posterior with {users} users an arm")
        misses += not cast(float, lower) <= 0 <= cast(float, upper)
    return misses


@study(
    runs=40_000,
    seed=8,
    figures={
        "3 users": Figure(GUIDE, "misses, 3 users an arm", "12.5%"),
        "10 users": Figure(GUIDE, "misses, 10 users an arm", "6.6%"),
        "30 users": Figure(GUIDE, "misses, 30 users an arm", "5.4%"),
        "covered": Figure(LIMITS, "holds the truth, a prior with 3 users an arm", "87.5%"),
    },
)
def nothing_known(runs: int, rng: np.random.Generator):
    misses = {users: count_misses(users, runs, rng) for users in (3, 10, 30)}
    return {
        "3 users": share(misses[3], runs),
        "10 users": share(misses[10], runs),
        "30 users": share(misses[30], runs),
        "covered": share(runs - misses[3], runs),
    }
