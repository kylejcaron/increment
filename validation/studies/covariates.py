"""The simulated figures of docs/guides/covariates.md, docs/limitations.md and the pages that repeat them."""

import numpy as np
import polars as pl

import increment as incr
from validation._report import Figure, Measured, average, share, study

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


def _interval(row) -> tuple[float, float, float]:
    """The difference and its 95% interval; a row without one is a broken design here."""
    if row.diff is None or row.diff_lower is None or row.diff_upper is None:
        raise ValueError(f"{row.metric} gave no estimate")
    return row.diff, row.diff_lower, row.diff_upper


@study(
    runs=200,
    figures={
        "mean": Figure(GUIDE, "effect found with a mean fill", "4.2", near="found 4.2"),
        "zero": Figure(GUIDE, "effect found with a zero fill", "8", near="8, and no interval"),
        "indicator": Figure(GUIDE, "effect found with an indicator", "1.0", near="found 1.0"),
        "mean held": Figure(
            GUIDE,
            "interval holds the truth, mean fill",
            "no interval",
            kind="at most",
            value=0.0,
            near="no interval held",
        ),
        "zero held": Figure(
            GUIDE,
            "interval holds the truth, zero fill",
            "no interval",
            kind="at most",
            value=0.0,
            near="no interval held",
        ),
        "indicator held": Figure(
            GUIDE, "interval holds the truth, indicator", "93%", near="93% did"
        ),
    },
)
def gap_fills(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    found: dict[str, list[float]] = {name: [] for name in FILLS}
    covered = dict.fromkeys(FILLS, 0)
    for _ in range(runs):
        rows = incr.analyze(
            _experiment(rng),
            arm="arm",
            control="control",
            metrics=[
                incr.mean("y", covariate="x", covariate_missing=name, name=name) for name in FILLS
            ],
        ).rows
        intervals = {row.metric: _interval(row) for row in rows}
        for name in FILLS:
            estimate, low, high = intervals[name]
            found[name].append(estimate)
            covered[name] += low <= TRUE_EFFECT <= high
    return {
        "mean": average(found["mean"]),
        "zero": average(found["zero"]),
        "indicator": average(found["indicator"]),
        "mean held": share(covered["mean"], runs),
        "zero held": share(covered["zero"], runs),
        "indicator held": share(covered["indicator"], runs),
    }


@study(
    runs=6_000,
    figures={
        "5 against 50": Figure(
            LIMITS,
            "covariate, 5 users against 50, interval holds 0",
            "88%",
            near="a covariate, 5 users against 50",
            also=(DIFFERENCES,),
        ),
        "10 against 100": Figure(
            LIMITS,
            "covariate, 10 users against 100, interval holds 0",
            "92%",
            near="a covariate, 10 users against 100",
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
        "5 against 50 plain": Figure(
            LATER,
            "plain interval, 5 users against 50, holds 0",
            "94.2",
            value=0.942,
            rounding=0.0005,
            near="plain interval covers 94.2",
        ),
        "10 against 100 plain": Figure(
            LATER,
            "plain interval, 10 users against 100, holds 0",
            "94.8",
            value=0.948,
            rounding=0.0005,
            near="and 94.8%",
        ),
    },
)
def covariate_coverage(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    sizes = {"5 against 50": (5, 50), "10 against 100": (10, 100)}
    result: dict[str, Measured] = {}
    for name, (treated_n, control_n) in sizes.items():
        arm = np.array(["control"] * control_n + ["treatment"] * treated_n)
        covered = {"one": 0, "plain": 0}
        for _ in range(runs):
            x = rng.normal(size=len(arm))
            y = 20 + 0.7 * x + rng.normal(size=len(arm))
            data = pl.DataFrame({"arm": arm, "x": x, "y": y})
            rows = incr.analyze(
                data,
                arm="arm",
                control="control",
                metrics=[
                    incr.mean("y", covariate="x", name="one"),
                    incr.mean("y", name="plain"),
                ],
            ).rows
            intervals = {row.metric: _interval(row) for row in rows}
            for metric in covered:
                _, low, high = intervals[metric]
                covered[metric] += low <= 0 <= high
        result[name] = share(covered["one"], runs)
        result[f"{name} later"] = result[name]
        result[f"{name} plain"] = share(covered["plain"], runs)
    return result
