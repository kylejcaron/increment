"""The simulated figures of docs/development/methods/heterogeneity.md (section 3) and the pages that repeat them."""

import math
from collections import defaultdict

import numpy as np
import polars as pl
from scipy import stats

import increment as incr
from validation._report import Figure, Measured, Section, average, share, study

METHOD = "docs/development/methods/heterogeneity.md"
RELEASE = "docs/reference/release-history.md"
DIFFERENCES = "docs/differences.md"
LIMITS = "docs/limitations.md"

RELEASE_NEAR = "right more often when one arm is much smaller"
DIFFERENCES_NEAR = "the 95% range by error held the truth in"
LIMITS_NEAR = "With skewed values and 9,000 control"
SKEWED_NEAR = "with skewed values, 100 rows of 9,000 control"

SIGMA = math.sqrt(math.log(10.0))  # sd is three times the mean: sigma² = log(1 + 9)
MU = math.log(10.0) - SIGMA**2 / 2  # so that the mean is 10
SIZES = (10, 30, 100)
COUNTS = ["n_control", "n_treatment"]
SCALES = ("diff", "lift")


def _experiments(rng: np.random.Generator, rows: int, control: int, treatment: int) -> pl.DataFrame:
    """One row per experiment, both arms from one distribution: no true difference, no lift."""
    c = rng.lognormal(MU, SIGMA, (rows, control))
    t = rng.lognormal(MU, SIGMA, (rows, treatment))
    mean_c, mean_t = c.mean(axis=1), t.mean(axis=1)
    se_c = c.std(axis=1, ddof=1) / math.sqrt(control)
    se_t = t.std(axis=1, ddof=1) / math.sqrt(treatment)
    return pl.DataFrame(
        {
            "experiment": [f"e{i}" for i in range(rows)],
            "diff": mean_t - mean_c,
            "diff_se": np.hypot(se_c, se_t),
            "lift": mean_t / mean_c - 1.0,
            "log_lift_se": np.hypot(se_c / mean_c, se_t / mean_t),
            "n_control": np.full(rows, control, dtype=np.int64),
            "n_treatment": np.full(rows, treatment, dtype=np.int64),
        }
    )


def _pooled(table: pl.DataFrame, *, units: bool) -> tuple:
    """The pooled effects of a table, weighted by units if asked, else by error."""
    if not units:
        table = table.drop(COUNTS)
    return incr.heterogeneity.test(table).rows


def _hold(rows: tuple, tally: dict, key: tuple) -> None:
    """Count the pooled ranges that hold zero (a lift's, the lift zero), per scale."""
    for row in rows:
        if row.pooled_lower is None or row.pooled_upper is None:
            continue
        pair = tally[(*key, row.scale)]
        pair[0] += row.pooled_lower <= 0.0 <= row.pooled_upper
        pair[1] += 1


def _lean(row, rows: int) -> float:
    """The pooled log-lift in units of its error: the mean over the half-width of its interval."""
    half = (math.log1p(row.pooled_upper) - math.log1p(row.pooled_lower)) / 2.0
    return math.log1p(row.pooled) / (half / stats.t.ppf(0.975, rows - 1))


def _pool_figure(rows: int, weights: str, scale: str, shown: str, verdict: str, also=()) -> Figure:
    what = "differences" if scale == "diff" else "lifts"
    return Figure(
        METHOD,
        f"pooled 95% range holds the truth, {what} {weights}, {rows} rows",
        shown,
        near=f"| {rows} rows |",
        also=also,
        tried=f"{rows} rows of 9,000 control and 1,000 treated, skewed values, {weights}: "
        f"does the pooled 95% range hold the truth on {what}?",
        right="95%",
        verdict=verdict,
    )


@study(
    runs=3000,
    seed=1,
    figures={
        "diff error 10": _pool_figure(
            10,
            "by error",
            "diff",
            "87%",
            "too low",
            also=((RELEASE, RELEASE_NEAR), (LIMITS, LIMITS_NEAR)),
        ),
        "diff error 30": _pool_figure(
            30, "by error", "diff", "62%", "far too low", also=((RELEASE, RELEASE_NEAR),)
        ),
        "diff error 100": _pool_figure(
            100,
            "by error",
            "diff",
            "11%",
            "far too low",
            also=(
                (RELEASE, RELEASE_NEAR),
                (LIMITS, LIMITS_NEAR),
                (DIFFERENCES, DIFFERENCES_NEAR),
                (METHOD, SKEWED_NEAR),
            ),
        ),
        "lift error 10": _pool_figure(
            10, "by error", "lift", "90%", "too low", also=((RELEASE, RELEASE_NEAR),)
        ),
        "lift error 30": _pool_figure(
            30, "by error", "lift", "77%", "far too low", also=((RELEASE, RELEASE_NEAR),)
        ),
        "lift error 100": _pool_figure(
            100, "by error", "lift", "36%", "far too low", also=((RELEASE, RELEASE_NEAR),)
        ),
        "diff units 10": _pool_figure(
            10, "by units", "diff", "98%", "a little high", also=((RELEASE, RELEASE_NEAR),)
        ),
        "diff units 30": _pool_figure(
            30, "by units", "diff", "96%", "right", also=((RELEASE, RELEASE_NEAR),)
        ),
        "diff units 100": _pool_figure(
            100,
            "by units",
            "diff",
            "96%",
            "right",
            also=(
                (RELEASE, RELEASE_NEAR),
                (DIFFERENCES, DIFFERENCES_NEAR),
                (METHOD, SKEWED_NEAR),
            ),
        ),
        "lift units 10": _pool_figure(
            10, "by units", "lift", "98%", "a little high", also=((RELEASE, RELEASE_NEAR),)
        ),
        "lift units 30": _pool_figure(
            30, "by units", "lift", "95%", "right", also=((RELEASE, RELEASE_NEAR),)
        ),
        "lift units 100": _pool_figure(
            100, "by units", "lift", "94%", "right", also=((RELEASE, RELEASE_NEAR),)
        ),
        "lean lift units 100": Figure(
            METHOD,
            "pooled lift by units, 100 rows, in units of its error",
            "-0.41",
            near="On lifts by units",
            tried="100 rows of 9,000 control and 1,000 treated, by units: how far does the "
            "pooled lift lie from zero, in units of its error?",
            right="0",
            verdict="a little low",
        ),
    },
)
def small_arm(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """Rows of 9,000 control and 1,000 treated: sets of 10, 30 and 100, by error and by units."""
    tally = defaultdict(lambda: [0, 0])
    leans = []
    for _ in range(runs):
        table = _experiments(rng, 100, 9_000, 1_000)
        for k in SIZES:
            part = table.head(k)
            for units in (False, True):
                rows = _pooled(part, units=units)
                _hold(rows, tally, (k, "units" if units else "error"))
                if k == 100 and units:
                    leans.append(_lean(next(row for row in rows if row.scale == "lift"), k))
    figures = {}
    for k in SIZES:
        for word in ("error", "units"):
            for scale in SCALES:
                figures[f"{scale} {word} {k}"] = share(*tally[(k, word, scale)])
    figures["lean lift units 100"] = average(leans)
    return figures


def _near_limit_figure(control: int, treatment: int, shown: str, verdict: str) -> Figure:
    return Figure(
        METHOD,
        f"pooled 95% range holds the truth, differences by error, 100 rows of "
        f"{control:,} control and {treatment:,} treated",
        shown,
        near="The limit of 45%",
        tried=f"100 rows of {control:,} control and {treatment:,} treated, skewed values, by error: "
        "does the pooled 95% range hold the truth on differences?",
        right="95%",
        verdict=verdict,
    )


SHAPES = {
    "45% of 2,000": (1_100, 900),
    "45% of 10,000": (5_500, 4_500),
    "40% of 2,000": (1_200, 800),
}


@study(
    runs=3000,
    seed=2,
    figures={
        "45% of 2,000": _near_limit_figure(1_100, 900, "93%", "a little low"),
        "45% of 10,000": _near_limit_figure(5_500, 4_500, "93%", "a little low"),
        "40% of 2,000": _near_limit_figure(1_200, 800, "86%", "too low"),
    },
)
def near_limit(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """100 rows with 45% of the units treated (2,000 and 10,000 units) and 40% of 2,000, by error."""
    tally = defaultdict(lambda: [0, 0])
    for _ in range(runs):
        for key, (control, treatment) in SHAPES.items():
            table = _experiments(rng, 100, control, treatment)
            _hold(_pooled(table, units=False), tally, (key,))
    return {key: share(*tally[(key, "diff")]) for key in SHAPES}


@study(
    runs=3000,
    seed=3,
    figures={
        "held lift units 1,600": Figure(
            METHOD,
            "pooled 95% range holds the truth, lifts by units, 100 rows of 1,600 and 400 units",
            "92%",
            near="1,600 control and 400 treated",
            also=((LIMITS, "1,600 control and 400 treated"),),
            tried="100 rows of 1,600 control and 400 treated, skewed values, by units: does the "
            "pooled 95% range hold the truth on lifts?",
            right="95%",
            verdict="a little low",
        ),
        "lean lift units 1,600": Figure(
            METHOD,
            "pooled lift by units, 100 rows of 1,600 and 400 units, in units of its error",
            "-0.50",
            near="1,600 control and 400 treated",
            tried="100 rows of 1,600 control and 400 treated, by units: how far does the pooled "
            "lift lie from zero, in units of its error?",
            right="0",
            verdict="a little low",
        ),
    },
)
def lean_small(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """100 rows of 1,600 control and 400 treated, by units: the range's hold and the lean on lifts."""
    tally = defaultdict(lambda: [0, 0])
    leans = []
    for _ in range(runs):
        rows = _pooled(_experiments(rng, 100, 1_600, 400), units=True)
        _hold(rows, tally, (1_600,))
        leans.append(_lean(next(row for row in rows if row.scale == "lift"), 100))
    return {
        "held lift units 1,600": share(*tally[(1_600, "lift")]),
        "lean lift units 1,600": average(leans),
    }


@study(
    runs=3000,
    seed=4,
    figures={
        "four rows units": Figure(
            METHOD,
            "pooled 95% range holds the truth, differences by units, four rows",
            "100%",
            near="Four rows",
            tried="four rows of 9,000 control and 1,000 treated, skewed values, by units: does the "
            "pooled 95% range hold the truth on differences?",
            right="95%",
            verdict="too high",
        ),
    },
)
def four_rows(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """Four rows of 9,000 control and 1,000 treated, by units, on differences."""
    tally = defaultdict(lambda: [0, 0])
    for _ in range(runs):
        _hold(_pooled(_experiments(rng, 4, 9_000, 1_000), units=True), tally, (4,))
    return {"four rows units": share(*tally[(4, "diff")])}


SECTIONS = (
    Section(
        "Uneven arms: is the pooled effect's 95% range right when one arm is much smaller?",
        "We made up at least {runs} sets of rows per figure. Each row is an experiment with no real "
        "effect, and its values are skewed: the spread is three times the mean. A range is right "
        "when its 95% interval holds zero, or for a lift, the lift of zero.",
        (small_arm, near_limit, lean_small, four_rows),
        "Weights by units keep the range right where one arm is much smaller: {diff units 100} of "
        "sets at 100 rows, against {diff error 100} by error.",
    ),
)
