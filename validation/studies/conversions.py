"""The exact conversion test, summed over every table of two arms.

For docs/guides/small-samples.md, docs/validation.md and the pages that repeat them.
"""

import bisect
from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import polars as pl
from scipy.stats import binom

import increment as incr
from validation._report import Figure, Measured, study

PAGE = "docs/guides/small-samples.md"
LIMITS = "docs/limitations.md"
CHECKED = "docs/validation.md"
METHOD = "docs/development/methods/conversion_exact.md"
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
POINT_SIZE = (30, 30)  # the method note's example: 30 an arm, control converting once in 1,000
POINT_RATES = (0.001, 0.31)  # control, treatment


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
    return binom.pmf(np.arange(units + 1), units, rates[:, None])


class Sums(NamedTuple):
    found: np.ndarray  # by pair of rates: the chance of a finding
    held: np.ndarray  # the chance that the interval holds the truth
    missed_diff: np.ndarray  # the chance of a miss in a row that shows a difference
    missed_lift: np.ndarray  # the chance of a miss in a row that shows a lift


def _sums(n: int, m: int) -> Sums:
    """Over every pair of rates (control, treatment): the chances of a finding and of each kind
    of miss."""
    rows = _rows(n, m, METRIC)
    found = _grid(rows, lambda row: row.finding in ("higher", "lower")).astype(float)
    low = _grid(rows, lambda row: np.nan if row.effect_lower is None else row.effect_lower)
    high = _grid(rows, lambda row: np.nan if row.effect_upper is None else row.effect_upper)
    lift = _grid(rows, lambda row: row.scale == "lift")
    weights_control, weights_treatment = _weights(n, RATES), _weights(m, RATES)
    found_sums = weights_control @ found @ weights_treatment.T
    held_sums = np.empty((len(RATES), len(RATES)))
    missed_diff = np.empty((len(RATES), len(RATES)))
    missed_lift = np.empty((len(RATES), len(RATES)))
    for i, rate_control in enumerate(RATES):
        truth_lift = RATES / rate_control - 1  # the truth of each treatment rate, by scale
        truth_diff = RATES - rate_control
        truth = np.where(lift, truth_lift[:, None, None], truth_diff[:, None, None])
        missed = ~((low <= truth) & (truth <= high))
        weights = weights_control[i]
        held_sums[i] = np.einsum("x,txy,ty->t", weights, (~missed).astype(float), weights_treatment)
        diff_missed = (missed & ~lift).astype(float)
        lift_missed = (missed & lift).astype(float)
        missed_diff[i] = np.einsum("x,txy,ty->t", weights, diff_missed, weights_treatment)
        missed_lift[i] = np.einsum("x,txy,ty->t", weights, lift_missed, weights_treatment)
    return Sums(found_sums, held_sums, missed_diff, missed_lift)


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


@study(
    runs=1,
    figures={
        "null": Figure(
            PAGE,
            "largest chance of a finding with equal rates, "
            "over 202 rates from 0.0002 to 0.995, lift and difference",
            "rejected in at most 5%",
            value=0.05,
            kind="at most",
            near="true null is rejected",
        ),
        "coverage": Figure(
            PAGE,
            "smallest chance that the interval holds the truth, "
            "over 202 rates from 0.0002 to 0.995, lift and difference",
            "93%",
            kind="at least",
            near="Few conversions",
            also=((PAGE, "The interval can hold less"), (LIMITS, "control almost never converts")),
        ),
        "miss by difference": Figure(
            PAGE,
            "largest chance that a difference interval misses the truth, "
            "over 202 rates from 0.0002 to 0.995",
            "5%",
            kind="at most",
            near="Each kind of row misses",
        ),
        "miss by lift": Figure(
            PAGE,
            "largest chance that a lift interval misses the truth, "
            "over 202 rates from 0.0002 to 0.995",
            "5%",
            kind="at most",
            near="Each kind of row misses",
        ),
        "point difference": Figure(
            METHOD,
            "chance that a difference interval misses, 30 against 30, control 0.1%, treatment 31%",
            "4.5%",
            near="Lift and difference are two intervals",
        ),
        "point lift": Figure(
            METHOD,
            "chance that a lift interval misses, the same rates",
            "2.4%",
            near="Lift and difference are two intervals",
        ),
        "point total": Figure(
            METHOD,
            "chance that the interval misses, the same rates, whichever row",
            "6.9%",
            near="Lift and difference are two intervals",
        ),
        "null checked": Figure(CHECKED, "largest chance of a finding with equal rates", "4.98%"),
        "coverage checked": Figure(
            CHECKED, "smallest chance that the interval holds the truth", "93.1%"
        ),
    },
)
def exact_sums(_runs: int, _rng: np.random.Generator) -> dict[str, Measured]:
    """An exact sum over every table, so there is no run and no error."""
    sums = [_sums(n, m) for n, m in SIZES]
    null = Measured(max(float(np.diag(s.found).max()) for s in sums))
    held = Measured(min(float(s.held.min()) for s in sums))
    missed_diff = max(float(s.missed_diff.max()) for s in sums)
    missed_lift = max(float(s.missed_lift.max()) for s in sums)
    point = sums[SIZES.index(POINT_SIZE)]
    row, col = (int(np.argmin(np.abs(RATES - rate))) for rate in POINT_RATES)
    diff_point = float(point.missed_diff[row, col])
    lift_point = float(point.missed_lift[row, col])
    return {
        "null": null,
        "coverage": held,
        "miss by difference": Measured(missed_diff),
        "miss by lift": Measured(missed_lift),
        "point difference": Measured(diff_point),
        "point lift": Measured(lift_point),
        "point total": Measured(diff_point + lift_point),
        "null checked": null,
        "coverage checked": held,
    }


@study(
    runs=1,
    figures={
        "margin": Figure(
            PAGE,
            "largest chance a bad change passes the margin, "
            "up to 999 rates from 0.001 to 0.999, lift and difference",
            "passes the margin in at most 5%",
            value=0.05,
            kind="at most",
            near="a margin alike",
        ),
        "margin, differences": Figure(
            "docs/differences.md",
            "largest chance a bad change passes the margin",
            "5%",
            kind="at most",
            near="the exact test, at most 5%",
        ),
        "margin checked": Figure(CHECKED, "largest chance a bad change passes the margin", "4.93%"),
    },
)
def margins(_runs: int, _rng: np.random.Generator) -> dict[str, Measured]:
    """The worst chance over the margins of the page; the true effect is on the margin."""
    chance = Measured(max(_margin_chance(n, m, kind, margin) for n, m, kind, margin in MARGINS))
    return {"margin": chance, "margin, differences": chance, "margin checked": chance}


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
    control, treatment = _weights(1000, np.array([0.10, 0.14]))
    power = 0.0
    # Control counts outside 58 to 146 are left out: they hold 2.6e-6 of the chance, so the sum
    # is that far below the exact power at most. The least treatment count that reads a rise is
    # found by bisection, which assumes the verdict turns to a rise once as the count grows.
    # That was checked at all 89 control counts from 58 to 146; no count broke it.
    for x in range(58, 147):
        least = bisect.bisect_left(
            range(1001),
            True,
            key=lambda y, x=x: _row(1000, x, 1000, y, METRIC).finding == "higher",
        )
        power += control[x] * treatment[least:].sum()
    return {"power": Measured(power)}
