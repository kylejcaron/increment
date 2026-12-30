"""The exact conversion test, summed over every table of two arms: docs/guides/small-samples.md."""

from collections.abc import Callable
from typing import Any

import numpy as np
import polars as pl

import increment as incr
from increment.metrics import Metric
from validation._report import Figure, Measured, study

PAGE = "docs/guides/small-samples.md"
SIZES = ((2, 2), (5, 5), (20, 20), (120, 12), (100, 100))  # control and treatment units
RATES = np.concatenate(([0.0002, 0.001, 0.0015], np.arange(0.005, 0.996, 0.005)))  # 202 rates
MARGINS = (  # control units, treatment units, the margin's kind, and its size
    (30, 30, "margin_diff", 0.1),
    (30, 30, "margin_diff", 0.05),
    (25, 50, "margin_diff", 0.1),
    (30, 30, "margin_lift", 0.5),
)
MARGIN_RATES = np.arange(1, 1000) / 1000  # 999 control rates
METRIC = incr.conversion("converted")


def _row(n: int, x: int, m: int, y: int, metric: Metric):
    """The row of the table where control converts x of n units and treatment y of m."""
    stats = pl.DataFrame(
        {
            "metric": ["converted", "converted"],
            "arm": ["control", "treatment"],
            "n": [n, m],
            "successes": [x, y],
        }
    )
    summary = incr.Summary.from_stats(stats, metrics=[metric])
    return incr.analyze(summary, control="control", alpha=0.05).rows[0]


def _rows(n: int, m: int, metric: Metric) -> list[list[Any]]:
    """The row of every table, by control count and then treatment count."""
    return [[_row(n, x, m, y, metric) for y in range(m + 1)] for x in range(n + 1)]


def _grid(rows: list[list[Any]], value: Callable[[Any], Any]) -> np.ndarray:
    return np.array([[value(row) for row in line] for line in rows])


def _weights(units: int, rates: np.ndarray) -> np.ndarray:
    """For each rate, the binomial chance of each count of conversions among `units`."""
    count = np.arange(units + 1)
    log_factorial = np.concatenate(([0.0], np.cumsum(np.log(np.arange(1, units + 1)))))
    choose = np.exp(log_factorial[units] - log_factorial[count] - log_factorial[units - count])
    rate = rates[:, None]
    return choose * np.power(rate, count) * np.power(1 - rate, units - count)


def _sums(n: int, m: int) -> tuple[np.ndarray, np.ndarray]:
    """Over every pair of rates (control, treatment): the chance of a finding, and of a held interval."""
    rows = _rows(n, m, METRIC)
    found = _grid(rows, lambda row: row.finding in ("higher", "lower")).astype(float)
    low = _grid(rows, lambda row: np.nan if row.effect_lower is None else row.effect_lower)
    high = _grid(rows, lambda row: np.nan if row.effect_upper is None else row.effect_upper)
    lift = _grid(rows, lambda row: row.scale == "lift")
    weights_control, weights_treatment = _weights(n, RATES), _weights(m, RATES)
    found_sums = weights_control @ found @ weights_treatment.T
    held_sums = np.empty((len(RATES), len(RATES)))
    for i, rate_control in enumerate(RATES):
        truth_lift = RATES / rate_control - 1  # the truth of each treatment rate, by scale
        truth_diff = RATES - rate_control
        truth = np.where(lift, truth_lift[:, None, None], truth_diff[:, None, None])
        holds = ((low <= truth) & (truth <= high)).astype(float)
        held_sums[i] = np.einsum("x,txy,ty->t", weights_control[i], holds, weights_treatment)
    return found_sums, held_sums


def _margin_chance(n: int, m: int, kind: str, margin: float) -> float:
    """The largest chance, over the control rates, of a worse finding at a true effect on the margin."""
    if kind == "margin_diff":
        metric = incr.conversion("converted", role="guardrail", better="higher", margin_diff=margin)
        treatment = MARGIN_RATES - margin
    else:
        metric = incr.conversion("converted", role="guardrail", better="higher", margin_lift=margin)
        treatment = MARGIN_RATES * (1 - margin)
    worse = _grid(_rows(n, m, metric), lambda row: row.finding == "worse").astype(float)
    kept = treatment >= 0
    chance = np.einsum(
        "ix,xy,iy->i",
        _weights(n, MARGIN_RATES[kept]),
        worse,
        _weights(m, treatment[kept]),
    )
    return float(chance.max())


@study(
    runs=1,
    figures={
        "null": Figure(
            PAGE,
            "largest chance of a finding with equal rates, over 202 rates, lift and difference",
            "5%",
            kind="at most",
            near="true null is rejected",
        ),
        "miss": Figure(
            PAGE,
            "largest chance that the interval misses the truth, over 202 rates, lift and difference",
            "5%",
            kind="at most",
            near="true effect missed",
        ),
        "coverage": Figure(
            PAGE,
            "smallest chance that the interval holds the truth, over 202 rates, lift and difference",
            "95%",
            kind="at least",
            near="Few conversions",
        ),
    },
)
def exact_sums(_runs: int, _rng: np.random.Generator) -> dict[str, Measured]:
    """An exact sum over every table, so there is no run and no error."""
    sums = [_sums(n, m) for n, m in SIZES]
    null = max(float(np.diag(found).max()) for found, _ in sums)
    coverage = min(float(held.min()) for _, held in sums)
    return {
        "null": Measured(null),
        "miss": Measured(1 - coverage),
        "coverage": Measured(coverage),
    }


@study(
    runs=1,
    figures={
        "margin": Figure(
            PAGE,
            "largest chance of a worse finding at a margin, over 999 rates, lift and difference",
            "5%",
            kind="at most",
            near="a margin alike",
            also=(("docs/differences.md", "the exact test, at most 5%"),),
        ),
    },
)
def margins(_runs: int, _rng: np.random.Generator) -> dict[str, Measured]:
    """The worst chance over the margins of the page; the true effect is on the margin."""
    chance = max(_margin_chance(n, m, kind, margin) for n, m, kind, margin in MARGINS)
    return {"margin": Measured(chance)}


@study(
    runs=1,
    figures={
        "power": Figure(
            PAGE,
            "chance that a rise from 10% to 14% is found, 1,000 per arm",
            "79%",
            near="A rise from 10% to 14%",
        ),
    },
)
def found_power(_runs: int, _rng: np.random.Generator) -> dict[str, Measured]:
    """The planned power of the exact test, which is the chance of a finding at these sizes."""
    plan = incr.power(
        incr.Baseline.conversion(0.10),
        lift=0.4,
        n_control=1000,
        n_treatment=1000,
        alpha=0.05,
    )
    return {"power": Measured(plan.power)}
