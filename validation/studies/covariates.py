"""The simulated figures of docs/guides/covariates.md and docs/limitations.md."""

import numpy as np
import polars as pl

import increment as incr
from validation._report import Figure, Measured, average, share, study

GUIDE = "docs/guides/covariates.md"
LIMITS = "docs/limitations.md"
TRUE_EFFECT = 1.0
USERS = 1_000  # per arm
MISSING = ("mean", "zero", "indicator")


def _gaps(rng: np.random.Generator, y: np.ndarray, treated: np.ndarray) -> np.ndarray:
    """Only treated users lose their covariate, big spenders most often."""
    big = y > np.median(y[treated])
    return treated & (rng.random(len(y)) < np.where(big, 0.4, 0.1))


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
    found: dict[str, list[float]] = {name: [] for name in MISSING}
    covered = dict.fromkeys(MISSING, 0)
    for _ in range(runs):
        arm = np.repeat(["control", "treatment"], USERS)
        treated = arm == "treatment"
        x = rng.normal(size=2 * USERS)
        y = 20 + 0.7 * x + rng.normal(size=2 * USERS) + TRUE_EFFECT * treated
        gap = _gaps(rng, y, treated)
        data = pl.DataFrame(
            {"arm": arm, "x": pl.Series(np.where(gap, np.nan, x), nan_to_null=True), "y": y}
        )
        rows = incr.analyze(
            data,
            arm="arm",
            control="control",
            metrics=[
                incr.mean("y", covariate="x", covariate_missing=name, name=name) for name in MISSING
            ],
        ).rows
        intervals = {row.metric: _interval(row) for row in rows}
        for name in MISSING:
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
    runs=2_000,
    figures={
        "5 against 50": Figure(
            LIMITS,
            "covariate, 5 users against 50, interval holds 0",
            "88%",
            near="a covariate, 5 users against 50",
        ),
        "10 against 100": Figure(
            LIMITS,
            "covariate, 10 users against 100, interval holds 0",
            "92%",
            near="a covariate, 10 users against 100",
        ),
    },
)
def covariate_coverage(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    sizes = {"5 against 50": (5, 50), "10 against 100": (10, 100)}
    result: dict[str, Measured] = {}
    for name, (treated_n, control_n) in sizes.items():
        arm = np.array(["control"] * control_n + ["treatment"] * treated_n)
        covered = 0
        for _ in range(runs):
            x = rng.normal(size=len(arm))
            y = 20 + 0.7 * x + rng.normal(size=len(arm))
            data = pl.DataFrame({"arm": arm, "x": x, "y": y})
            rows = incr.analyze(
                data,
                arm="arm",
                control="control",
                metrics=[incr.mean("y", covariate="x", name="one")],
            ).rows
            _, low, high = _interval(rows[0])
            covered += low <= 0 <= high
        result[name] = share(covered, runs)
    return result
