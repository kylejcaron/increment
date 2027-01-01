"""The simulated figures of docs/guides/caps.md."""

import math
from collections.abc import Sequence
from statistics import NormalDist

import numpy as np
import polars as pl

import increment as incr
from validation._report import Figure, Measured, Section, average, share, study

PAGE = "docs/guides/caps.md"
USERS = 10_000  # per arm
BUYING = 0.10
LOG_MEAN, LOG_SD = 3.0, 1.5  # what a buyer spends: a heavy tail
QUANTILE = 0.999
LIFT = 0.20
ALPHA = 0.05
# The quantile of all users before the experiment, zeros included.
FIXED_CAP = math.exp(LOG_MEAN + LOG_SD * NormalDist().inv_cdf(1 - (1 - QUANTILE) / BUYING))
ARMS = np.repeat(["control", "treatment"], USERS)


def _spend(rng: np.random.Generator, lift: float) -> np.ndarray:
    """Both arms' values, control first; treatment multiplies what a buyer spends."""
    buys = rng.random(2 * USERS) < BUYING
    values = np.where(buys, rng.lognormal(LOG_MEAN, LOG_SD, 2 * USERS), 0.0)
    values[USERS:] *= 1 + lift
    return values


def _rows(columns: dict[str, np.ndarray], metrics: list) -> Sequence:
    data = pl.DataFrame({"arm": ARMS, **columns})
    return incr.analyze(data, arm="arm", control="control", metrics=metrics).rows


@study(
    runs=3_000,
    figures={
        "fixed": Figure(
            PAGE,
            "false alarms, cap fixed beforehand",
            "5%",
            near="against 5%",
            tried="No real effect, cap set beforehand: how often is one reported?",
            right="5%",
            verdict="right",
        ),
        "each arm": Figure(
            PAGE,
            "false alarms, cap taken in each arm",
            "9.8%",
            tried="No real effect, cap taken from each arm: how often is one reported?",
            right="5%",
            verdict="too high: don't do this",
        ),
    },
)
def false_alarms(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    each_arm = fixed = 0
    for _ in range(runs):
        values = _spend(rng, 0.0)
        own = values.copy()
        for arm in (own[:USERS], own[USERS:]):
            np.minimum(arm, np.quantile(arm, QUANTILE), out=arm)
        rows = _rows(
            {"revenue": values, "own": own},
            [incr.mean("own"), incr.mean("revenue", cap=FIXED_CAP)],
        )
        by_metric = {row.metric: row.p_value < ALPHA for row in rows}
        each_arm += by_metric["own"]
        fixed += by_metric["revenue"]
    return {"each arm": share(each_arm, runs), "fixed": share(fixed, runs)}


@study(
    runs=3_000,
    figures={
        "estimate": Figure(
            PAGE,
            "capped estimate of a true +20%",
            "+17.6%",
            tried="Real effect of +20%, cap set beforehand: what is reported on average?",
            right="+20%",
            verdict="a little low",
        ),
        "found capped": Figure(PAGE, "effect found with the cap", "42%"),
        "found raw": Figure(PAGE, "effect found without the cap", "31%"),
    },
)
def accuracy(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    lifts = []
    capped = raw = 0
    for _ in range(runs):
        rows = _rows(
            {"revenue": _spend(rng, LIFT)},
            [incr.mean("revenue", cap=FIXED_CAP, name="capped"), incr.mean("revenue")],
        )
        by_metric = {row.metric: row for row in rows}
        lifts.append(by_metric["capped"].lift)
        capped += by_metric["capped"].p_value < ALPHA
        raw += by_metric["revenue"].p_value < ALPHA
    return {
        "estimate": average(lifts),
        "found capped": share(capped, runs),
        "found raw": share(raw, runs),
    }


SECTIONS = (
    Section(
        "Caps: is a result still right when extreme values are cut off?",
        "We made up {runs} experiments where we know the true effect, and analyzed each one. "
        "Each has 10,000 users per arm, and one in ten buys.",
        (false_alarms, accuracy),
        "Why use a cap: it found the real effect in {found capped} of experiments, "
        "against {found raw} without.",
    ),
)
