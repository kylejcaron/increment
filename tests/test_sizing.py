"""An experiment of the size that was planned, drawn and analysed, finds its effect as often as said.

Each case sizes a metric for its role, draws the data the plan describes and runs `incr.analyze` with
the same spec. The slow test counts how often the effect is found. The fast one compares the average
score of 40 p-values, and sees only a gross fault: a power of 0.80 that is really below 0.63.
"""

import math
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import polars as pl
import pytest
from scipy import special

import increment as incr

RNG = np.random.default_rng
HALVES = {"control": 0.5, "t": 0.5}
SPEND = incr.Baseline.mean(20.0, 20.0)
GOOD = {"better", "higher", "no_worse", "detected"}


class Case(NamedTuple):
    plan: incr.Plan
    spec: incr.Spec
    draw: Callable  # (rng, units, lift) -> the columns of an arm; control's lift is 0
    arm: str = "t"
    slack: float = 0.04  # how far the share of experiments that find it may lie from the power


def spec_of(*metrics: object, shares: dict = HALVES, design: type = incr.Randomized, **more):
    return incr.Spec(
        control="control", arm="arm", metrics=metrics, design=design(allocation=shares, **more)
    )


def spend(rng, n, lift):
    """Skewed values that the lift multiplies."""
    return {"y": rng.gamma(1.0, 20.0, n) * (1.0 + lift)}


def beside(rng, n, lift):
    """Spend, and a second metric that nothing moves."""
    return spend(rng, n, lift) | {"z": rng.normal(10.0, 5.0, n)}


def gaps(rng, n, lift):
    y = spend(rng, n, lift)["y"]
    return {"y": np.where(rng.random(n) < 0.5, np.nan, y)}


def events(rate):
    return lambda rng, n, lift: {"y": (rng.random(n) < rate * (1.0 + lift)).astype(int)}


def orders(rng, n, lift):
    size = rng.poisson(3.0, n) + 1.0
    return {"w": size, "y": size * rng.gamma(4.0, 2.5, n) * (1.0 + lift)}


def foreseen(rng, n, lift):
    x, noise = rng.normal(size=(2, n))
    return {"x": x, "y": (20.0 + 20.0 * (0.7 * x + math.sqrt(0.51) * noise)) * (1.0 + lift)}


def by_level(rng, n, lift):
    """Half of the variance lies between the four levels of a category."""
    level = rng.integers(0, 4, n)
    away = np.array([-1.0, -1.0, 1.0, 1.0])[level] * math.sqrt(200.0)
    y = (20.0 + away + rng.normal(0.0, math.sqrt(200.0), n)) * (1.0 + lift)
    return {"x": np.array(["a", "b", "c", "d"])[level], "y": y}


def foreseen_events(rng, n, lift):
    """A rate of 0.2 that correlates by about 0.5 with a column known before."""
    x = rng.random(n) < 0.2
    return {"x": x.astype(float), "y": (rng.random(n) < (0.1 + 0.5 * x) * (1.0 + lift)).astype(int)}


def stores(rng, n, lift):
    """Stores of ten: a tenth of the variance lies between them."""
    store = np.arange(n) // 10
    level = rng.normal(0.0, math.sqrt(40.0), store[-1] + 1)[store]
    y = (20.0 + level + rng.normal(0.0, math.sqrt(360.0), n)) * (1.0 + lift)
    return {"store": store + (10**6 if lift else 0), "y": y}


def taken_up(rng, n, lift):
    took = rng.random(n) < (0.4 if lift else 0.0)
    return {"took": took, "y": rng.normal(20.0, 10.0, n) * (1.0 + lift * took)}


def sized(baseline, spec, draw, lift, **more) -> Case:
    return Case(incr.sample_size(baseline, spec, metric="y", lift=lift), spec, draw, **more)


def alone():
    return sized(SPEND, spec_of(incr.mean("y")), spend, 0.3)


def few_in_treatment():
    shares = {"control": 0.9, "t": 0.1}
    return sized(SPEND, spec_of(incr.mean("y"), shares=shares), spend, 0.3, slack=0.07)


def half_without_a_value():
    metric = incr.mean("y", missing="skip")
    past = pl.DataFrame(gaps(RNG(1), 40_000, 0.0)).with_columns(pl.col("y").fill_nan(None))
    return sized(incr.Baseline.from_data(past, metric), spec_of(metric), gaps, 0.3)


def one_of_two_primaries_in_the_smaller_arm():
    metrics = [incr.mean(name, role="primary", better="higher") for name in "yz"]
    shares = {"control": 0.5, "s": 0.3, "t": 0.2}
    return sized(SPEND, spec_of(*metrics, shares=shares), beside, 0.3)


def a_secondary():
    return sized(SPEND, spec_of(incr.mean("y", role="secondary", better="higher")), spend, 0.3)


def a_mean_as_guardrail():
    metric = incr.mean("y", role="guardrail", better="higher", margin_lift=0.2)
    return sized(SPEND, spec_of(metric), spend, 0.0)


def a_rate_as_guardrail():
    metric = incr.conversion("y", role="guardrail", better="lower", margin_lift=0.5)
    return sized(incr.Baseline.conversion(0.05), spec_of(metric), events(0.05), 0.0)


def a_rare_event():
    return sized(incr.Baseline.conversion(0.02), spec_of(incr.conversion("y")), events(0.02), 1.0)


def a_ratio():
    baseline = incr.Baseline.ratio(
        numerator_mean=40.0,
        denominator_mean=4.0,
        numerator_sd=math.sqrt(775.0),
        denominator_sd=math.sqrt(3.0),
        correlation=30.0 / math.sqrt(775.0 * 3.0),
    )
    return sized(baseline, spec_of(incr.ratio("y", "w", name="y")), orders, 0.1)


def a_covariate():
    spec = spec_of(incr.mean("y", covariate="x"))
    return sized(incr.Baseline.mean(20.0, 20.0, rho=0.7), spec, foreseen, 0.2)


def a_category_as_covariate():
    spec = spec_of(incr.mean("y", covariate="x"))
    return sized(incr.Baseline.mean(20.0, 20.0, absorbed=0.5), spec, by_level, 0.2, slack=0.05)


def a_rate_with_a_covariate():
    spec = spec_of(incr.conversion("y", covariate="x"))
    return sized(incr.Baseline.conversion(0.2, rho=0.5), spec, foreseen_events, 0.3)


def whole_stores():
    baseline = incr.Baseline.mean(20.0, 20.0, cluster_size=10, icc=0.1)
    return sized(baseline, spec_of(incr.mean("y"), cluster="store"), stores, 0.3, slack=0.09)


def an_encouragement():
    baseline = incr.Baseline.mean(20.0, 10.0, uptake=0.4)
    spec = spec_of(incr.mean("y"), design=incr.Encouragement, uptake="took")
    return sized(baseline, spec, taken_up, 0.3, slack=0.06)


def a_median():
    """As one of two primaries, at half the level."""
    metric = incr.quantile("y", 0.5, role="primary", better="higher")
    past = pl.DataFrame(spend(RNG(2), 40_000, 0.0))
    spec = spec_of(metric, incr.mean("z", role="primary", better="higher"))
    return sized(incr.Baseline.from_data(past, metric), spec, beside, 0.4, slack=0.07)


CASES = [
    alone,
    few_in_treatment,
    half_without_a_value,
    one_of_two_primaries_in_the_smaller_arm,
    a_secondary,
    a_mean_as_guardrail,
    a_rate_as_guardrail,
    a_rare_event,
    a_ratio,
    a_covariate,
    a_category_as_covariate,
    a_rate_with_a_covariate,
    whole_stores,
    an_encouragement,
    a_median,
]


def experiments(case: Case, runs: int) -> list:
    """The metric's row of each of so many experiments of the planned size."""
    plan, found = case.plan, []
    units = {"control": plan.n_control, case.arm: plan.n_treatment, **plan.other_arms}
    for run in range(runs):
        rng = RNG([7, run])
        lifts = {"control": 0.0, **dict.fromkeys(units.keys() - {"control"}, plan.lift)}
        parts = [
            pl.DataFrame(case.draw(rng, n, lifts[arm])).with_columns(arm=pl.lit(arm))
            for arm, n in units.items()
        ]
        data = pl.concat(parts).with_columns(pl.col("y").cast(float).fill_nan(None))
        rows = incr.analyze(data, case.spec).rows
        found.append(next(row for row in rows if (row.metric, row.arm) == ("y", case.arm)))
    return found


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.__name__)
def test_the_scores_of_a_planned_experiment_are_those_planned(case):
    case = case()
    sides, rows = 2.0 if case.plan.alternative == "two-sided" else 1.0, experiments(case, 40)
    for row in rows:
        if row.finding in GOOD:  # each end of the interval that is shown spends the verdict's level
            ends = 2 - (row.lift_lower, row.lift_upper).count(None)
            assert 1.0 - row.confidence == pytest.approx(ends * case.plan.alpha / sides)
    scores = special.ndtri(1.0 - np.array([row.p_value for row in rows]) / sides)
    planned = special.ndtri(1.0 - case.plan.alpha / sides) + special.ndtri(case.plan.power)
    assert scores.mean() == pytest.approx(planned, abs=0.5)


@pytest.mark.slow
@pytest.mark.parametrize("case", CASES, ids=lambda case: case.__name__)
def test_a_planned_experiment_finds_its_effect_as_often_as_said(case):
    case, runs = case(), 1000
    found = sum(row.finding in GOOD for row in experiments(case, runs)) / runs
    assert found == pytest.approx(case.plan.power, abs=case.slack)


def segments_told_apart(runs: int) -> tuple[incr.Plan, np.ndarray]:
    """The lift in one segment is 0.5 above that in another; half of the units are in neither."""
    baseline = incr.Baseline.mean(20.0, 20.0, rho=0.7)
    pair = incr.heterogeneity.Pair(baseline, shares={"us": 0.2, "eu": 0.3})
    plan = incr.sample_size(pair, lift=0.5)
    metric = incr.mean("y", covariate="x")
    scores = []
    for run in range(runs):
        rng, parts = RNG([8, run]), []
        for arm, n in (("control", plan.n_control), ("t", plan.n_treatment)):
            where = np.array(["us", "eu", "rest"])[rng.choice(3, n, p=[0.2, 0.3, 0.5])]
            lift = np.where(where == "us", 0.5, 0.0) * (arm == "t")
            columns = foreseen(rng, n, lift) | {"where": where}
            parts.append(pl.DataFrame(columns).with_columns(arm=pl.lit(arm)))
        result = incr.analyze(
            pl.concat(parts), metrics=[metric], arm="arm", control="control", by="where"
        )
        found = incr.heterogeneity.contrast(result, "us", "eu")
        low, high = math.log1p(found.effect_lower), math.log1p(found.effect_upper)
        scores.append((low + high) / (high - low) * special.ndtri(0.975))
    return plan, np.array(scores)


def test_the_scores_of_two_segments_are_those_planned():
    plan, scores = segments_told_apart(40)
    planned = special.ndtri(0.975) + special.ndtri(plan.power)
    assert scores.mean() == pytest.approx(planned, abs=0.5)


@pytest.mark.slow
def test_two_segments_are_told_apart_as_often_as_said():
    plan, scores = segments_told_apart(1000)
    assert np.mean(scores > special.ndtri(0.975)) == pytest.approx(plan.power, abs=0.07)
