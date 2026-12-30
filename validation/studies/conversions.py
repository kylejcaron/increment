"""The exact conversion test, summed over every table of two arms: docs/guides/small-samples.md."""

from math import comb

import numpy as np
import polars as pl

import increment as incr
from validation._report import Figure, Measured, study

PAGE = "docs/guides/small-samples.md"
SIZES = ((2, 2), (5, 5), (20, 20), (120, 12), (100, 100))  # control and treatment units
RATES = (0.01, 0.05, 0.1, 0.3, 0.5, 0.9)
# Lift and difference only: a margin needs its own event, so the page's margin claim is not run.
METRIC = incr.conversion("converted")


def _row(n: int, x: int, m: int, y: int):
    """The row of the table where control converts x of n units and treatment y of m."""
    stats = pl.DataFrame(
        {
            "metric": ["converted", "converted"],
            "arm": ["control", "treatment"],
            "n": [n, m],
            "successes": [x, y],
        }
    )
    summary = incr.Summary.from_stats(stats, metrics=[METRIC])
    return incr.analyze(summary, control="control", alpha=0.05).rows[0]


def _chances(units: int) -> dict[float, list[float]]:
    """For each rate, the binomial chance of each count of conversions among `units`."""
    return {
        rate: [comb(units, k) * rate**k * (1 - rate) ** (units - k) for k in range(units + 1)]
        for rate in RATES
    }


def _holds(row, rate_control: float, rate_treatment: float) -> bool:
    """Whether the row's interval holds the true value on the scale it reports."""
    if row.effect_lower is None or row.effect_upper is None:  # no interval: not held
        return False
    if row.scale == "lift":
        truth = rate_treatment / rate_control - 1
    else:
        truth = rate_treatment - rate_control
    return row.effect_lower <= truth <= row.effect_upper


def _sums(n: int, m: int) -> dict[tuple[float, float], tuple[float, float]]:
    """For each pair of rates (control, treatment): the chance of a finding, and of a held interval."""
    rows = {(x, y): _row(n, x, m, y) for x in range(n + 1) for y in range(m + 1)}
    chances_control, chances_treatment = _chances(n), _chances(m)
    sums = {}
    for rate_control in RATES:
        for rate_treatment in RATES:
            found = held = 0.0
            for (x, y), row in rows.items():
                weight = chances_control[rate_control][x] * chances_treatment[rate_treatment][y]
                found += weight * (row.finding in ("higher", "lower"))
                held += weight * _holds(row, rate_control, rate_treatment)
            sums[rate_control, rate_treatment] = (found, held)
    return sums


@study(
    runs=1,
    figures={
        "null": Figure(
            PAGE,
            "largest chance of a finding with equal rates, lift and difference",
            "5%",
            kind="at most",
            near="true null is rejected",
        ),
        "miss": Figure(
            PAGE,
            "largest chance that the interval misses the truth, lift and difference",
            "5%",
            kind="at most",
            near="true effect missed",
        ),
        "coverage": Figure(
            PAGE,
            "smallest chance that the interval holds the truth, lift and difference",
            "95%",
            kind="at least",
            near="Few conversions",
        ),
    },
)
def exact_sums(_runs: int, _rng: np.random.Generator) -> dict[str, Measured]:
    """An exact sum over every table, so there is no run and no error."""
    sums = [_sums(n, m) for n, m in SIZES]
    null = max(found for size in sums for (c, t), (found, _) in size.items() if c == t)
    coverage = min(held for size in sums for _, held in size.values())
    return {
        "null": Measured(null),
        "miss": Measured(1 - coverage),
        "coverage": Measured(coverage),
    }
