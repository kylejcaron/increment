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
from validation._report import Figure, Measured, Section, study

PAGE = "docs/guides/small-samples.md"
CHECKED = "docs/validation.md"
SIZES = ((2, 2), (5, 5), (20, 20), (30, 30), (120, 12), (100, 100))  # control and treatment units
RATES = np.concatenate(([0.0002, 0.001, 0.0015], np.arange(0.005, 0.996, 0.005)))  # 202 rates
MARGINS = (  # control units, treatment units, the margin's kind, and its size
    (30, 30, "margin_diff", 0.1),
    (30, 30, "margin_diff", 0.05),
    (25, 50, "margin_diff", 0.1),
    (30, 30, "margin_lift", 0.5),
)
ONE_WAY = ((20, 20), (30, 30), (12, 30))  # control and treatment units of a test one way
MARGIN_RATES = np.arange(1, 1000) / 1000  # 999 control rates
METRIC = incr.conversion("converted")


def _row(n: int, x: int, m: int, y: int, metric: incr.Metric, alternative: str = "two-sided"):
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
    return incr.analyze(summary, control="control", alpha=0.05, alternative=alternative).rows[0]


def _rows(n: int, m: int, metric: incr.Metric, alternative: str = "two-sided") -> list[list[Any]]:
    """The row of every table, by control count and then treatment count."""
    return [[_row(n, x, m, y, metric, alternative) for y in range(m + 1)] for x in range(n + 1)]


def _grid(rows: list[list[Any]], value: Callable[[Any], Any]) -> np.ndarray:
    return np.array([[value(row) for row in line] for line in rows])


def _weights(units: int, rates: np.ndarray) -> np.ndarray:
    """For each rate, the binomial chance of each count of conversions among `units`."""
    return binom.pmf(np.arange(units + 1), units, rates[:, None])


class Sums(NamedTuple):
    found: np.ndarray  # by pair of rates: the chance of a finding
    held: np.ndarray  # the chance that the interval holds the truth


def _sums(n: int, m: int, rows: list[list[Any]]) -> Sums:
    """Over every pair of rates (control, treatment): the chances of a finding and that the
    interval holds the truth."""
    found = _grid(rows, lambda row: row.finding in ("higher", "lower")).astype(float)
    lift = _grid(rows, lambda row: row.scale == "lift")
    low = _grid(rows, lambda row: -np.inf if row.effect_lower is None else row.effect_lower)
    high = _grid(rows, lambda row: np.inf if row.effect_upper is None else row.effect_upper)
    weights_control, weights_treatment = _weights(n, RATES), _weights(m, RATES)
    found_sums = weights_control @ found @ weights_treatment.T
    held_sums = np.empty((len(RATES), len(RATES)))
    for i, rate_control in enumerate(RATES):
        # the truth on the row's scale: the lift where the row is on it, else the difference
        truth = np.where(
            lift, (RATES / rate_control - 1)[:, None, None], (RATES - rate_control)[:, None, None]
        )
        inside = ((low <= truth) & (truth <= high)).astype(float)
        held_sums[i] = np.einsum("x,txy,ty->t", weights_control[i], inside, weights_treatment)
    return Sums(found_sums, held_sums)


def _guardrail(kind: str, margin: float) -> incr.Metric:
    """A guardrail with a margin in points (`margin_diff`) or as a lift (`margin_lift`)."""
    if kind == "margin_diff":
        return incr.conversion("converted", role="guardrail", better="higher", margin_diff=margin)
    return incr.conversion("converted", role="guardrail", better="higher", margin_lift=margin)


def _margin_chance(n: int, m: int, kind: str, margin: float, rows: list[list[Any]]) -> float:
    """The largest chance, over control rates, that a change on the margin is no worse."""
    if kind == "margin_diff":
        treatment = MARGIN_RATES - margin
    else:
        treatment = MARGIN_RATES * (1 - margin)
    passed = _grid(rows, lambda row: row.finding == "no_worse").astype(float)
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
            "over 202 rates from 0.0002 to 0.995, on the lift",
            "rejected in at most 5%",
            value=0.05,
            kind="at most",
            near="true null is rejected",
            tried="Same rate in both arms: worst chance that a difference is reported?",
            right="5% or less",
            verdict="right",
        ),
        "coverage": Figure(
            PAGE,
            "smallest chance that the interval holds the truth, "
            "over 202 rates from 0.0002 to 0.995, on the lift",
            "at least 95%",
            value=0.95,
            kind="at least",
            near="Few conversions",
            tried="Any two rates: lowest chance that the 95% interval holds the truth?",
            right="95% or more",
            verdict="right",
        ),
        "null checked": Figure(CHECKED, "largest chance of a finding with equal rates", "4.98%"),
        "coverage checked": Figure(
            CHECKED,
            "smallest chance that the interval holds the truth",
            "95.0%",
            kind="at least",
        ),
    },
)
def exact_sums(_runs: int, _rng: np.random.Generator) -> dict[str, Measured]:
    """An exact sum over every table, so there is no run and no error."""
    sums = [_sums(n, m, _rows(n, m, METRIC)) for n, m in SIZES]
    null = Measured(max(float(np.diag(s.found).max()) for s in sums))
    held = Measured(min(float(s.held.min()) for s in sums))
    return {
        "null": null,
        "coverage": held,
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
            tried="Guardrail, true harm exactly at the allowed limit: worst chance that it passes?",
            right="5% or less",
            verdict="right",
        ),
        "margin, differences": Figure(
            "docs/differences.md",
            "largest chance a bad change passes the margin",
            "5%",
            kind="at most",
            near="the exact test, at most 5%",
        ),
        "margin checked": Figure(CHECKED, "largest chance a bad change passes the margin", "4.93%"),
        "coverage guardrail": Figure(
            PAGE,
            "smallest chance that the interval a guardrail's row shows holds the truth, "
            "over 202 rates from 0.0002 to 0.995, four margins",
            "at least 90%",
            value=0.90,
            kind="at least",
            near="Few conversions, a guardrail",
            tried="Guardrail: lowest chance that its 90% interval holds the truth?",
            right="90% or more",
            verdict="right",
        ),
        "coverage guardrail checked": Figure(
            CHECKED,
            "smallest chance that the interval a guardrail's row shows holds the truth",
            "90.1%",
            kind="at least",
            near="a guardrail's row shows",
        ),
        "coverage one way": Figure(
            PAGE,
            "smallest chance that the interval of a primary tested one way holds the truth, "
            "over 202 rates from 0.0002 to 0.995, three pairs of sizes, both sides",
            "at least 90%",
            value=0.90,
            kind="at least",
            near="Few conversions, a guardrail",
            tried="Main metric tested one way: lowest chance that its 90% interval holds the "
            "truth?",
            right="90% or more",
            verdict="right",
        ),
        "coverage one way checked": Figure(
            CHECKED,
            "smallest chance that the interval of a primary tested one way holds the truth",
            "90.1%",
            kind="at least",
            near="tested one way",
        ),
        "coverage less confidence": Figure(
            PAGE,
            "smallest chance that a guardrail's interval holds the truth, less the smallest "
            "confidence its rows show, over 202 rates from 0.0002 to 0.995, four margins",
            "which is what its `confidence` reads",
            value=0.0,
            kind="at least",
            near="which is what its `confidence` reads",
        ),
    },
)
def margins(_runs: int, _rng: np.random.Generator) -> dict[str, Measured]:
    """The worst chance that a bad change passes the margin, with the true effect on the margin.

    The coverage runs over every pair of rates, so there the true effect is anywhere: the least
    chance that a guardrail's interval holds the truth, and that chance less the smallest
    confidence its rows show. The interval of a primary tested one way is summed too.
    """
    chances, covered, gaps = [], [], []
    for n, m, kind, margin in MARGINS:
        rows = _rows(n, m, _guardrail(kind, margin))
        held = float(_sums(n, m, rows).held.min())
        shown = min(row.confidence for line in rows for row in line if row.confidence is not None)
        chances.append(_margin_chance(n, m, kind, margin, rows))
        covered.append(held)
        gaps.append(held - shown)
    one_way = min(
        float(_sums(n, m, _rows(n, m, METRIC, side)).held.min())
        for n, m in ONE_WAY
        for side in ("greater", "less")
    )
    chance = Measured(max(chances))
    return {
        "margin": chance,
        "margin, differences": chance,
        "margin checked": chance,
        "coverage guardrail": Measured(min(covered)),
        "coverage guardrail checked": Measured(min(covered)),
        "coverage one way": Measured(one_way),
        "coverage one way checked": Measured(one_way),
        "coverage less confidence": Measured(min(gaps)),
    }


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


SECTIONS = (
    Section(
        "Conversions: does the exact test keep its promise, however few users convert?",
        "Nothing is simulated: every possible result is analyzed and the chances are added up. "
        "Arms have 2 to 120 users and convert at 202 rates from 0.02% to 99.5%.",
        (exact_sums,),
    ),
    Section(
        "Conversions: can you trust a guardrail, or a test that looks one way only?",
        "Nothing is simulated: every possible result is analyzed and the chances are added "
        "up. Arms have 12 to 50 users. A guardrail is a metric that must not get worse: here "
        "by no more than 5 or 10 points, or by half.",
        (margins,),
    ),
    Section(
        "Conversions: how often is a real rise found?",
        "Nothing is simulated: with 1,000 users per arm, one converting at 10% and the other "
        "at 14%, the chances of the results are added up.",
        (found_power,),
        "The rise from 10% to 14% is found in {power} of experiments.",
    ),
)
