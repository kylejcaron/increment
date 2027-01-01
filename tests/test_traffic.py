"""Days from traffic: how many days a plan takes to enter its units, and how many units weeks bring."""

from datetime import date

import polars as pl
import pytest

import increment as incr
from increment.errors import IncrementError
from increment.planning import Baseline
from increment.switchback import Baseline as SwitchbackBaseline
from increment.switchback import Coin
from increment.traffic import Traffic, days_for, units_in

SPEND = Baseline.mean(20.0, 20.0)
CLUSTERS = Baseline.mean(20.0, 20.0, cluster_size=10, icc=0.1, cluster_size_cv=0.5)


def test_a_shared_schedule_switchback_takes_no_days():
    # A shared schedule leaves out `units` and `cycles`; the refusal must still see the switchback.
    roster = SwitchbackBaseline.windows(
        Coin(probability=0.5, shared=True, washout=0, observe=1), 2.0
    )
    with pytest.raises(IncrementError) as refused:
        incr.sample_size(roster, lift=0.1, traffic=Traffic.weekly(70))
    assert refused.value.code == "unsupported"


def test_units_enter_a_day_at_a_time_from_a_typed_weekly_rate():
    # 70 a week is 10 a day: 200 units are in on day 20, which is 3 whole weeks with no wait.
    assert days_for(Traffic.weekly(70), 200, wait=0) == {"days": 21, "entry_days": 21}
    # A 10-day wait adds 10 days: 30 days, which round up to 5 weeks.
    assert days_for(Traffic.weekly(70), 200, wait=10) == {"days": 35, "entry_days": 25}


def test_weeks_bring_the_units_that_enter_before_the_last_window():
    # 3 weeks with no wait: 21 days of entry at 10 a day.
    assert units_in(Traffic.weekly(70), weeks=3, wait=0, least=2) == 210
    # The same 3 weeks with a 10-day wait: 11 days of entry.
    assert units_in(Traffic.weekly(70), weeks=3, wait=10, least=2) == 110


def test_too_few_weeks_for_the_smallest_sizes_is_refused_with_the_fewest():
    with pytest.raises(IncrementError) as refused:
        units_in(Traffic.weekly(70), weeks=1, wait=10, least=2)
    assert refused.value.code == "out_of_range"
    assert "weeks=2" in str(refused.value)


def test_a_table_counts_each_unit_on_the_first_day_it_appears():
    # Day 1: two units, day 3: one unit, day 10 has one more (the table ends that day).
    rows = pl.DataFrame(
        {
            "unit": ["a", "a", "b", "c", "d"],
            "date": [
                date(2024, 1, 1),
                date(2024, 1, 5),
                date(2024, 1, 1),
                date(2024, 1, 3),
                date(2024, 1, 10),
            ],
        }
    )
    traffic = Traffic.from_data(rows, unit="unit", date="date")
    assert traffic.days == 10
    # The first 3 units are in by day 3 of the table: one week, the first week of the plan.
    assert days_for(traffic, 3, wait=0) == {"days": 7, "entry_days": 7}


def test_a_plan_from_weeks_gives_the_units_of_the_whole_experiment():
    plan = incr.power(SPEND, lift=0.1, weeks=3, traffic=Traffic.weekly(70))
    assert plan.n_total == 210
    assert plan.days == 21


def test_a_sized_plan_says_the_days_its_units_take():
    plan = incr.sample_size(SPEND, lift=0.1, traffic=Traffic.weekly(70))
    entry = -(-7 * plan.n_total // 70)  # whole days to enter, rounded up
    assert plan.days == 7 * -(-entry // 7)


def _ten_day_table():
    # Units a, b on day 1, c on day 3, d on day 10: the table has 10 days.
    rows = pl.DataFrame(
        {
            "unit": ["a", "b", "c", "d"],
            "date": [date(2024, 1, 1), date(2024, 1, 1), date(2024, 1, 3), date(2024, 1, 10)],
        }
    )
    return Traffic.from_data(rows, unit="unit", date="date")


def test_a_table_that_cannot_hold_the_weeks_refuses_on_the_table_once():
    # Four units come in by day 10 with no wait: two weeks are needed, and the table holds one.
    traffic = _ten_day_table()
    for weeks in (1, 2):
        with pytest.raises(IncrementError) as refused:
            units_in(traffic, weeks=weeks, wait=0, least=4)
        assert refused.value.code == "out_of_range"
        assert "weeks=" not in str(refused.value)


def test_weeks_past_the_table_refuse_on_weeks_with_a_route_that_works():
    # Three units are in by day 3: one week fits the table's 10 days, two weeks do not.
    traffic = _ten_day_table()
    with pytest.raises(IncrementError) as refused:
        units_in(traffic, weeks=2, wait=0, least=3)
    assert refused.value.code == "out_of_range"
    assert "weeks=1" in str(refused.value)
    assert units_in(traffic, weeks=1, wait=0, least=3) == 3


def test_weeks_size_every_arm_of_a_three_arm_test():
    # 70 units a week split 0.5, 0.2, 0.3: the smallest arm gets 14, and 6 units need a week.
    design = incr.Randomized(allocation={"c": 0.5, "s": 0.2, "t": 0.3})
    spec = incr.Spec(control="c", design=design, metrics=[incr.mean("y", role="primary")])
    plan = incr.power(SPEND, spec, lift=0.1, weeks=1, traffic=Traffic.weekly(70))
    assert (plan.n_total, plan.n_control, plan.n_treatment, plan.other_arms) == (
        70,
        35,
        14,
        {"t": 21},
    )
    with pytest.raises(IncrementError) as refused:
        incr.power(SPEND, spec, lift=0.1, weeks=0, traffic=Traffic.weekly(70))
    assert refused.value.code == "out_of_range"
    assert "weeks=1" in str(refused.value)


def test_weeks_without_traffic_is_refused():
    with pytest.raises(IncrementError) as refused:
        incr.power(SPEND, weeks=3)
    assert refused.value.code == "missing_option"


def test_traffic_is_refused_for_clusters():
    with pytest.raises(IncrementError) as refused:
        incr.sample_size(CLUSTERS, lift=0.1, traffic=Traffic.weekly(70))
    assert refused.value.code == "unsupported"
