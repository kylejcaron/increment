"""The simulated figures of docs/guides/covariates.md, docs/limitations.md and the pages that
repeat them."""

import math

import numpy as np
import polars as pl

import increment as incr
from validation._report import Figure, Measured, Section, average, held, study

GUIDE = "docs/guides/covariates.md"
LIMITS = "docs/limitations.md"
DIFFERENCES = "docs/differences.md"
LATER = "docs/development/later.md"
TRUE_EFFECT = 1.0
USERS = 8_000
FILLS = ("mean", "indicator", "zero")


def _experiment(rng: np.random.Generator) -> pl.DataFrame:
    """One table as first measured: treated users lose x, high spenders most often."""
    treated = rng.random(USERS) < 0.5
    x = rng.gamma(2, 15, USERS)
    y = 30 + 0.8 * x + TRUE_EFFECT * treated + rng.normal(0, 8, USERS)
    loses = rng.random(USERS) < np.clip(x / 60, 0, 1) * 0.6
    gap = treated & loses
    return pl.DataFrame(
        {
            "arm": np.where(treated, "treatment", "control"),
            "y": y,
            "x": pl.Series(np.where(gap, np.nan, x), nan_to_null=True),
        }
    )


@study(
    runs=200,
    figures={
        "mean": Figure(
            GUIDE,
            "effect found with a mean fill",
            "4.2",
            near="found 4.2",
            tried='Gaps filled with the average ("mean"): what effect is found?',
            right="1.0",
            verdict="far too high",
        ),
        "mean held": Figure(
            GUIDE,
            "interval holds the truth, mean fill",
            "no interval",
            kind="at most",
            value=0.0,
            near="no interval held",
            tried='Gaps filled with the average ("mean"): how often does the interval hold the '
            "true effect?",
            right="95%",
            verdict="never: don't do this",
        ),
        "zero": Figure(
            GUIDE,
            "effect found with a zero fill",
            "8",
            near="8, and no interval",
            tried='Gaps filled with 0 ("zero"): what effect is found?',
            right="1.0",
            verdict="far too high",
        ),
        "zero held": Figure(
            GUIDE,
            "interval holds the truth, zero fill",
            "no interval",
            kind="at most",
            value=0.0,
            near="no interval held",
            tried='Gaps filled with 0 ("zero"): how often does the interval hold the true effect?',
            right="95%",
            verdict="never: don't do this",
        ),
        "indicator": Figure(
            GUIDE,
            "effect found with an indicator",
            "1.0",
            near="found 1.0",
            tried='Gaps marked as gaps ("indicator"): what effect is found?',
            right="1.0",
            verdict="right",
        ),
        "indicator held": Figure(
            GUIDE,
            "interval holds the truth, indicator",
            "93%",
            near="93% did",
            tried='Gaps marked as gaps ("indicator"): how often does the interval hold the '
            "true effect?",
            right="95%",
            verdict="a little low",
        ),
    },
)
def gap_fills(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    metrics = [incr.mean("y", covariate="x", covariate_missing=name, name=name) for name in FILLS]
    rows: dict[str, list] = {name: [] for name in FILLS}
    for _ in range(runs):
        data = _experiment(rng)
        found = incr.analyze(data, arm="arm", control="control", metrics=metrics).rows
        for got, row in zip(rows.values(), found, strict=True):  # rows come as the metrics do
            got.append(row)
    result = {name: average([row.diff for row in got]) for name, got in rows.items()}
    return result | {f"{name} held": held(got, "diff", TRUE_EFFECT) for name, got in rows.items()}


@study(
    runs=6_000,
    figures={
        "5 against 50": Figure(
            LIMITS,
            "covariate, 5 users against 50, interval holds 0",
            "88%",
            near="a covariate, 5 users against 50",
            also=(DIFFERENCES,),
            tried="5 treated against 50, with a covariate: how often does the interval hold "
            "the truth?",
            right="95%",
            verdict="too low",
        ),
        "5 against 50 plain": Figure(
            LATER,
            "plain interval, 5 users against 50, holds 0",
            "94.2",
            value=0.942,
            rounding=0.0005,
            near="plain interval covers 94.2",
            tried="5 treated against 50, no covariate: how often does the interval hold the truth?",
            right="95%",
            verdict="a little low",
        ),
        "10 against 100": Figure(
            LIMITS,
            "covariate, 10 users against 100, interval holds 0",
            "92%",
            near="a covariate, 10 users against 100",
            tried="10 treated against 100, with a covariate: how often does the interval hold "
            "the truth?",
            right="95%",
            verdict="a little low",
        ),
        "10 against 100 plain": Figure(
            LATER,
            "plain interval, 10 users against 100, holds 0",
            "94.8%",
            near="and 94.8%",
            tried="10 treated against 100, no covariate: how often does the interval hold the "
            "truth?",
            right="95%",
            verdict="right",
        ),
        "5 against 50 later": Figure(
            LATER,
            "covariate, 5 users against 50, interval holds 0, one more digit",
            "87.8%",
            near="87.8% instead of 95%",
        ),
        "10 against 100 later": Figure(
            LATER,
            "covariate, 10 users against 100, interval holds 0, one more digit",
            "92.4%",
            near="92.4% at 10 against 100",
        ),
    },
)
def covariate_coverage(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    metrics = [incr.mean("y", covariate="x", name="one"), incr.mean("y", name="plain")]
    result: dict[str, Measured] = {}
    for name, treated_n, control_n in (("5 against 50", 5, 50), ("10 against 100", 10, 100)):
        arm = np.array(["control"] * control_n + ["treatment"] * treated_n)
        adjusted, plain = [], []
        for _ in range(runs):
            x = rng.normal(size=len(arm))
            y = 20 + 0.7 * x + rng.normal(size=len(arm))
            data = pl.DataFrame({"arm": arm, "x": x, "y": y})
            one, other = incr.analyze(data, arm="arm", control="control", metrics=metrics).rows
            adjusted.append(one)
            plain.append(other)
        result[name] = result[f"{name} later"] = held(adjusted, "diff")
        result[f"{name} plain"] = held(plain, "diff")
    return result


def _stores(rng: np.random.Generator, arm: str) -> pl.DataFrame:
    """Ten stores of one arm, of lognormal sizes, no effect; the covariate's store effect is correlated 0.834 with the value's."""
    sizes = np.maximum(2, np.round(40 * rng.lognormal(0, 0.9, 10))).astype(int)
    store = np.repeat(np.arange(10), sizes)
    effect = rng.normal(size=10)
    x_effect = 0.834 * effect + math.sqrt(1 - 0.834**2) * rng.normal(size=10)
    n = len(store)
    return pl.DataFrame(
        {
            "arm": [arm] * n,
            "store": [f"{arm}{s}" for s in store],
            "y": 10 + effect[store] + 3 * rng.normal(size=n),
            "x": 10 + x_effect[store] + 3 * rng.normal(size=n),
        }
    )


@study(
    runs=3_000,
    figures={
        "held": Figure(
            LIMITS,
            "covariate with 10 stores an arm of very different sizes, interval holds 0",
            "93%",
            near="a covariate with 10 stores an arm of very different sizes",
            tried="Ten stores an arm of very different sizes, a covariate, no effect: how often does the 95% interval hold 0?",
            right="95%",
            verdict="a little low",
        ),
    },
)
def covariate_unequal_stores(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    metric = incr.mean("y", covariate="x", name="lift")
    design = incr.Randomized(cluster="store")
    rows = []
    for _ in range(runs):
        data = pl.concat([_stores(rng, "control"), _stores(rng, "treatment")])
        data = data.with_row_index("id")
        found = incr.analyze(
            data,
            arm="arm",
            control="control",
            unit="id",
            metrics=[metric],
            design=design,
        ).rows
        rows.append(found[0])
    return {"held": held(rows, "lift", 0.0)}


SECTIONS = (
    Section(
        "Covariates: what if a value from before is missing for treated users only?",
        "A covariate is a number known before the experiment, here past spending. We made up "
        "{runs} experiments of 8,000 users with a true effect of 1, where only treated users "
        "lacked it, big spenders most often. covariate_missing= says how to fill the gaps.",
        (gap_fills,),
        'Use "indicator" when one arm may have more gaps than the other.',
    ),
    Section(
        "Covariates: does the interval hold with a covariate and very few treated users?",
        "We made up {runs} experiments per row with no effect, bell-shaped values and a "
        "covariate (covariate=) that predicts the outcome.",
        (covariate_coverage,),
        "A note on the row says when the interval with a covariate can be too narrow.",
    ),
    Section(
        "Covariates: does the interval hold with a covariate when stores are of very different sizes?",
        "We made up {runs} experiments per row with no effect: ten stores an arm, of very different "
        "sizes, and a covariate that follows each store's effect.",
        (covariate_unequal_stores,),
        "With so few stores, read an interval that barely clears zero as no finding.",
    ),
)
