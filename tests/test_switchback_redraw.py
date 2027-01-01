"""A switchback's test over the schedules its design could have drawn (§5), beside Student's t."""

import pytest
from scipy import stats

import increment as incr
from increment.switchback import Paired

from .test_switchback_analysis import LAWS, METRICS, levels, panel, scheduled

HALF = Paired(
    treatment="b", probability=0.5, shared=False, washout=1, observe=3, carryover=1, burnout=1
)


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


def test_too_few_schedules_leave_the_points_and_no_interval():
    schedule = scheduled(HALF, cycles=2, units=("n", "s"))
    row = incr.analyze(panel(schedule), design=schedule, metrics=METRICS[:1], alpha=0.05).rows[0]
    assert row.reason == "too_few_schedules"
    assert row.diff is not None and row.diff_lower is None and row.diff_upper is None
    assert row.p_value is None


@pytest.mark.parametrize(
    ("alternative", "open_end"), [("greater", "diff_upper"), ("less", "diff_lower")]
)
def test_a_one_sided_redrawn_test_needs_only_its_own_end(alternative, open_end):
    schedule = scheduled(HALF, cycles=9, units=("n", "s", "e"))
    row = incr.analyze(
        panel(schedule), design=schedule, metrics=METRICS[:1], alpha=0.1, alternative=alternative
    ).rows[0]
    assert row.reason is None
    assert getattr(row, open_end) is None
    kept = "diff_lower" if open_end == "diff_upper" else "diff_upper"
    assert getattr(row, kept) is not None


def test_a_redrawn_lift_end_is_the_effect_over_the_control_level_it_implies():
    schedule = scheduled(HALF, cycles=9, units=("n", "s", "e"))
    table = panel(schedule)
    row = incr.analyze(table, design=schedule, metrics=METRICS[:1], alpha=0.1).rows[0]
    _, control = levels(table, schedule, "y", row.arm)
    level = control.mean()
    for effect, lift in ((row.diff_lower, row.lift_lower), (row.diff_upper, row.lift_upper)):
        assert lift == pytest.approx(effect / (level + 0.5 * (row.diff - effect)), rel=1e-9)
