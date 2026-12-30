"""The exact conversion test, summed over every table of two arms.

For docs/guides/small-samples.md and docs/validation.md.
"""

import bisect
from collections.abc import Callable
from functools import partial
from typing import Any

import numpy as np
import polars as pl

import increment as incr
from validation._report import Figure, Measured, study

PAGE = "docs/guides/small-samples.md"
LIMITS = "docs/limitations.md"
CHECKED = "docs/validation.md"
SIZES = ((2, 2), (5, 5), (20, 20), (30, 30), (120, 12), (100, 100))  # control and treatment units
RATES = np.concatenate(([0.0002, 0.001, 0.0015], np.arange(0.005, 0.996, 0.005)))  # 202 rates
MARGINS = (  # control units, treatment units, the margin's kind, and its size
    (30, 30, "margin_diff", 0.1),
    (30, 30, "margin_diff", 0.05),
    (25, 50, "margin_diff", 0.1),
    (30, 30, "margin_lift", 0.5),
)
MARGIN_RATES = np.arange(1, 1000) / 1000  # 999 control rates
METRIC = incr.conversion("converted")
Extreme = tuple[float, tuple[int, int], tuple[float, float]]  # value, arm sizes, rates


def _row(n: int, x: int, m: int, y: int, metric: incr.Metric):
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


def _rows(n: int, m: int, metric: incr.Metric) -> list[list[Any]]:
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
    """Over every pair of rates: the chance of a finding, and of a held interval."""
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


def _extremes() -> dict[str, Extreme]:
    """Each figure of exact_sums, with the arm sizes and the rates where it occurs."""
    null: list[Extreme] = []
    held: list[Extreme] = []
    for n, m in SIZES:
        found, holds = _sums(n, m)
        diag = np.diag(found)
        i = int(diag.argmax())
        null.append((float(diag[i]), (n, m), (RATES[i], RATES[i])))
        a, b = np.unravel_index(int(holds.argmin()), holds.shape)
        held.append((float(holds[a, b]), (n, m), (RATES[a], RATES[b])))
    worst_null = max(null, key=lambda extreme: extreme[0])
    worst_held = min(held, key=lambda extreme: extreme[0])
    miss = (1 - worst_held[0], worst_held[1], worst_held[2])
    return {"null": worst_null, "miss": miss, "coverage": worst_held}


def _margin_chance(n: int, m: int, kind: str, margin: float) -> float:
    """The largest chance, over control rates, that a change on the margin is no worse."""
    if kind == "margin_diff":
        metric = incr.conversion("converted", role="guardrail", better="higher", margin_diff=margin)
        treatment = MARGIN_RATES - margin
    else:
        metric = incr.conversion("converted", role="guardrail", better="higher", margin_lift=margin)
        treatment = MARGIN_RATES * (1 - margin)
    passed = _grid(_rows(n, m, metric), lambda row: row.finding == "no_worse").astype(float)
    kept = treatment >= 0
    chance = np.einsum(
        "ix,xy,iy->i",
        _weights(n, MARGIN_RATES[kept]),
        passed,
        _weights(m, treatment[kept]),
    )
    return float(chance.max())


def _found_higher(x: int, y: int) -> bool:
    """Whether `analyze` reads a rise, with x of 1,000 and y of 1,000 converting."""
    return _row(1000, x, 1000, y, METRIC).finding == "higher"


def _power() -> float:
    """The exact chance that `analyze` finds a rise from 10% to 14%, 1,000 per arm."""
    control = _weights(1000, np.array([0.10]))[0]
    treatment = _weights(1000, np.array([0.14]))[0]
    power = 0.0
    # Control counts outside 58 to 146 are left out: they hold 2.6e-6 of the chance, so the sum
    # is that far below the exact power at most. The least treatment count that reads a rise is
    # found by bisection, which assumes the verdict turns to a rise once as the count grows.
    # That was checked by a full scan at control counts 60, 100 and 145, not at every count.
    for x in range(58, 147):
        least = bisect.bisect_left(range(1001), True, key=partial(_found_higher, x))
        power += control[x] * treatment[least:].sum()
    return power


@study(
    runs=1,
    figures={
        "null": Figure(
            PAGE,
            "largest chance of a finding with equal rates, "
            "over 202 rates from 0.0002 to 0.995, lift and difference",
            "5%",
            kind="at most",
            near="true null is rejected",
        ),
        "miss": Figure(
            PAGE,
            "largest chance that the interval misses the truth, "
            "over 202 rates from 0.0002 to 0.995, lift and difference",
            "7%",
            kind="at most",
            near="missed the truth in at most 7%",
        ),
        "coverage": Figure(
            PAGE,
            "smallest chance that the interval holds the truth, "
            "over 202 rates from 0.0002 to 0.995, lift and difference",
            "93%",
            kind="at least",
            near="Few conversions",
            also=((LIMITS, "control almost never converts"),),
        ),
        "null checked": Figure(CHECKED, "largest chance of a finding with equal rates", "4.98%"),
        "coverage checked": Figure(
            CHECKED, "smallest chance that the interval holds the truth", "93.1%"
        ),
    },
)
def exact_sums(_runs: int, _rng: np.random.Generator) -> dict[str, Measured]:
    """An exact sum over every table, so there is no run and no error."""
    result = {key: Measured(value) for key, (value, _, _) in _extremes().items()}
    result["null checked"] = result["null"]
    result["coverage checked"] = result["coverage"]
    return result


@study(
    runs=1,
    figures={
        "margin": Figure(
            PAGE,
            "largest chance a bad change passes the margin, "
            "over 999 rates from 0.001 to 0.999, lift and difference",
            "5%",
            kind="at most",
            near="a margin alike",
            also=(("docs/differences.md", "the exact test, at most 5%"),),
        ),
        "margin checked": Figure(CHECKED, "largest chance a bad change passes the margin", "4.93%"),
    },
)
def margins(_runs: int, _rng: np.random.Generator) -> dict[str, Measured]:
    """The worst chance over the margins of the page; the true effect is on the margin."""
    chance = max(_margin_chance(n, m, kind, margin) for n, m, kind, margin in MARGINS)
    return {"margin": Measured(chance), "margin checked": Measured(chance)}


@study(
    runs=1,
    figures={
        "power": Figure(
            PAGE,
            "chance that a rise from 10% to 14% is found, 1,000 per arm",
            "79%",
            near="A rise from 10% to 14%",
            also=(("docs/differences.md", "found in 79%"),),
        ),
    },
)
def found_power(_runs: int, _rng: np.random.Generator) -> dict[str, Measured]:
    """The chance the analysis finds the rise, summed from its own verdicts. Not the planner."""
    return {"power": Measured(_power())}
