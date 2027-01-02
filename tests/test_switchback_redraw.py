"""A switchback's test over the schedules its design could have drawn, beside Student's t."""

import itertools
import math

import numpy as np
import polars as pl
import pytest
from scipy import stats

import increment as incr
from increment.switchback import Paired, draw

from .test_switchback_analysis import LAWS, METRICS, levels, panel, scheduled

HALF = Paired(
    treatment="b", probability=0.5, shared=False, washout=1, observe=3, carryover=1, burnout=1
)


def test_an_effect_is_ruled_out_where_every_order_and_students_t_rule_it_out():
    """Against SciPy: exchanging a store's two periods changes the sign of its difference."""
    less = np.array([2.1, 3.4, -0.6, 1.9, 4.2, 0.8, 6.3])
    law = Paired(shared=False, washout=0, observe=1)
    schedule = draw(law, units=list("abcdefg"), cycles=1, seed=3, control="control")
    table = schedule.to_frame("polars").sort("unit", "arm").with_columns(step=0)  # control first
    table = table.with_columns(y=pl.Series([at for one in less for at in (0.0, one)]))
    row = incr.analyze(table, design=schedule, metrics=[incr.mean("y")]).row()

    def p_value(effect: float) -> float:
        over = stats.permutation_test(
            (less - effect,),
            lambda x, axis: np.abs(x.mean(axis)) / x.std(axis, ddof=1),
            permutation_type="samples", n_resamples=np.inf, vectorized=True, alternative="greater",
        ).pvalue  # fmt: skip
        return max(over, stats.ttest_1samp(less, effect).pvalue)

    assert row.p_value == pytest.approx(p_value(0.0), rel=1e-9)
    assert p_value(0.0) > stats.ttest_1samp(less, 0.0).pvalue
    for end, away in ((row.diff_lower, -1e-6), (row.diff_upper, 1e-6)):
        assert p_value(end + away) < 0.05 <= p_value(end - away)


def test_uneven_orders_are_weighed_by_their_chance():
    """Every schedule of five stores worked out by itself, with the order drawn at 0.7."""
    law = Paired(shared=False, washout=0, observe=1, probability=0.7)
    schedule = draw(law, units=list("abcde"), cycles=1, seed=9, control="control")
    table = schedule.to_frame("polars").with_columns(step=0)
    table = table.with_columns(y=pl.Series([3.0, 7.0, 1.0, 9.0, 4.0, 2.0, 6.0, 8.5, 2.5, 5.0]))
    values = table["y"].to_numpy().reshape(5, 2)
    ran = (table["arm"] != "control").to_numpy().reshape(5, 2)[:, 1]  # whether control came first

    def statistic(y: np.ndarray, first: np.ndarray, effect: float) -> float:
        less = np.where(first, (y[:, 1] - y[:, 0]) / 1.4, (y[:, 0] - y[:, 1]) / 0.6)
        return (less.mean() - effect) / (less.std(ddof=1) / math.sqrt(5))

    def p_value(effect: float) -> float:
        treats = np.column_stack([~ran, ran])
        seen, found, every = statistic(values, ran, effect), 0.0, 0.0
        for order in itertools.product([True, False], repeat=5):
            first = np.array(order)
            y = values - effect * treats + effect * np.column_stack([~first, first])
            chance = math.prod(0.7 if one else 0.3 for one in order)
            every += chance
            found += chance * (statistic(y, first, effect) >= seen - 1e-9)
        return max(found / every, stats.t.sf(seen, 4))

    for effect in (-4.0, -1.0, 0.0):
        guard = incr.mean("y", role="guardrail", better="higher", margin_diff=max(-effect, 1e-12))
        row = incr.analyze(table, design=schedule, metrics=[guard]).row()
        assert row.p_value == pytest.approx(p_value(effect), rel=1e-6)


def test_effects_that_one_likely_order_keeps_lie_in_the_interval():
    """Every store in the likely order is 7% of all draws: that alone keeps effects down to -36.5,
    beyond a stretch that is ruled out."""
    law = Paired(shared=False, washout=0, observe=1, probability=0.8)
    schedule = draw(law, units=["n", "s", "e", "w"], cycles=3, seed=189, control="control")
    table = schedule.to_frame("polars").with_columns(step=0)
    rng, n = np.random.default_rng(189), len(table)
    values = np.where(rng.random(n) < 0.5, rng.lognormal(3, 1, n), 0.0).round(1)
    table = table.with_columns(y=pl.Series(values))

    def p_value(effect: float) -> float:
        guard = incr.mean("y", role="guardrail", better="higher", margin_diff=-effect)
        return incr.analyze(table, design=schedule, metrics=[guard]).row().p_value

    assert p_value(-36.5) >= 0.05 > max(p_value(-12.1), p_value(-36.7))
    metrics = [incr.mean("y")]
    row = incr.analyze(table, design=schedule, metrics=metrics, alternative="greater").row()
    assert -36.7 < row.diff_lower < -36.5


def test_a_design_with_more_than_a_thousand_draws_is_tested_by_students_t():
    schedule = scheduled(LAWS["paired"], cycles=300, units=("n", "s", "e", "w"))
    table = panel(schedule)
    row = incr.analyze(table, design=schedule, metrics=METRICS[:1], alpha=0.1).rows[0]
    treated, control = levels(table, schedule, "y", row.arm)
    want = stats.ttest_1samp(treated - control, 0.0)
    assert row.p_value == pytest.approx(want.pvalue, rel=1e-9)
    assert (row.diff_lower, row.diff_upper) == pytest.approx(
        tuple(want.confidence_interval(0.9)), rel=1e-9
    )


def test_amounts_with_many_decimals_are_tested_over_the_schedules_too():
    schedule = scheduled(HALF, cycles=9, units=("n", "s", "e"))
    table = panel(schedule)
    found = [
        incr.analyze(table.with_columns(y=y), design=schedule, metrics=METRICS[:1]).rows[0]
        for y in (pl.col("y"), pl.col("y").cast(pl.Decimal(38, 15)))
    ]
    assert {row.method for row in found} == {"switchback_unit_schedule"}
    assert found[1].p_value == pytest.approx(found[0].p_value, rel=1e-9)


def test_too_few_schedules_leave_the_points_and_no_interval():
    schedule = scheduled(HALF, cycles=2, units=("n", "s"))
    row = incr.analyze(panel(schedule), design=schedule, metrics=METRICS[:1], alpha=0.05).rows[0]
    assert row.reason == "too_few_schedules"
    assert row.diff is not None and row.diff_lower is None and row.diff_upper is None
    assert (row.p_value >= 0.05, row.finding) == (True, "inconclusive")


@pytest.mark.parametrize(("alternative", "better"), [("greater", "higher"), ("less", "lower")])
def test_a_one_sided_end_over_the_schedules_is_the_margin_just_passed(alternative, better):
    schedule = scheduled(HALF, cycles=9, units=("n", "s", "e"))
    table, asked = panel(schedule), {"design": schedule, "alpha": 0.1}
    row = incr.analyze(table, metrics=METRICS[:1], alternative=alternative, **asked).rows[0]
    assert row.diff_lower < row.diff < row.diff_upper
    assert row.confidence == pytest.approx(0.8)
    end, out = (row.diff_lower, -1) if alternative == "greater" else (row.diff_upper, 1)

    def passes(effect: float) -> bool:
        # Moved by 8 in both steps that count, to the side where a guardrail has its margin.
        moved = table.with_columns(y=pl.col("y") + out * 8 * pl.col("arm").ne("a"))
        guard = incr.mean("y", role="guardrail", better=better, margin_diff=abs(effect + out * 16))
        return incr.analyze(moved, metrics=[guard], **asked).rows[0].finding == "no_worse"

    assert passes(end + out * 1e-3) and not passes(end - out * 1e-3)


@pytest.mark.parametrize("apart", [0.0, 4.0])
def test_a_lift_ends_where_its_t_and_the_difference_both_rule_out_more(apart):
    """Stores far apart in level leave the lift less certain than the difference."""
    schedule = scheduled(HALF, cycles=9, units=("n", "s", "e"))
    table = panel(schedule).with_columns(y=pl.col("y") + apart * pl.col("unit").eq("n"))
    row = incr.analyze(table, design=schedule, metrics=METRICS[:1], alpha=0.1).rows[0]
    treated, control = levels(table, schedule, "y", row.arm)
    for effect, lift in ((row.diff_lower, row.lift_lower), (row.diff_upper, row.lift_upper)):
        of_effect = effect / (control.mean() + 0.5 * (row.diff - effect))
        by_t = stats.ttest_1samp(treated - (1 + lift) * control, 0.0).pvalue
        assert by_t <= 0.1 * (1 + 1e-6)
        assert abs(lift - row.lift) >= abs(of_effect - row.lift) * (1 - 1e-9)
        assert by_t == pytest.approx(0.1, rel=1e-6) or lift == pytest.approx(of_effect, rel=1e-9)
