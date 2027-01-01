"""Days from traffic: how many days a plan takes to enter its units, and how many units weeks bring."""

import math
from datetime import date, datetime

import ibis
import polars as pl
import pytest

import increment as incr
from increment.errors import IncrementError
from increment.planning import Baseline
from increment.switchback import Baseline as SwitchbackBaseline
from increment.switchback import Coin
from increment.traffic import Traffic, days_for, units_in

from .warehouse_support import ZONE, connect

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
    assert days_for(Traffic.weekly(70), 200, wait=0) == {
        "days": 21,
        "entry_days": 21,
        "days_expected": None,
    }
    # A 10-day wait adds 10 days: 30 days, which round up to 5 weeks.
    assert days_for(Traffic.weekly(70), 200, wait=10) == {
        "days": 35,
        "entry_days": 25,
        "days_expected": None,
    }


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
    assert days_for(traffic, 3, wait=0) == {"days": 7, "entry_days": 7, "days_expected": None}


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


# Unit 1 comes a second before midnight and again two days later; unit 2 at the next midnight;
# unit 3's earlier row comes later in the table; a row without a unit or a time counts for
# nothing, not even as a day read.
ROWS = [
    (1, "2025-03-01 23:59:59"),
    (3, "2025-03-02 12:00:00"),
    (2, "2025-03-02 00:00:00"),
    (1, "2025-03-03 10:00:00"),
    (3, "2025-03-01 08:00:00"),
    (4, "2025-03-05 00:00:01"),
    (None, "2025-03-06 09:00:00"),
    (5, None),
]
NEW = (2, 1, 0, 0, 1)  # by hand: units 1 and 3 on 1 March, 2 on the 2nd, none, none, 4 on the 5th


def visits(kind):
    """The rows as text, naive times, dates, or times in Kolkata of the same UTC instants."""
    text = pl.DataFrame({"user": [one for one, _ in ROWS], "at": [at for _, at in ROWS]})
    times = text.with_columns(pl.col("at").str.to_datetime())
    zoned = pl.col("at").dt.replace_time_zone("UTC").dt.convert_time_zone("Asia/Kolkata")
    return {
        "text": text,
        "times": times,
        "dates": times.with_columns(pl.col("at").dt.date()),
        "zoned": times.with_columns(zoned),
    }[kind]


@pytest.mark.parametrize("kind", ["text", "times", "dates", "zoned"])
def test_each_unit_counts_on_the_first_day_it_came(kind, library):
    traffic = Traffic.from_data(library(visits(kind)), unit="user", date="at")
    assert (traffic.days, traffic.new) == (5, NEW)
    halved = Traffic.from_data(visits(kind), unit="user", date="at", holds=0.5)
    assert halved.new == tuple(2 * n for n in NEW)  # a table of half the traffic counts twice


@pytest.mark.integration
@pytest.mark.parametrize("kind", ["times", "dates", "zoned"])
def test_a_warehouse_table_gives_the_traffic_of_the_same_rows_in_memory(kind):
    frame = visits(kind)
    if kind == "zoned":  # the zone a warehouse can hold; the instants are those of the times
        frame = frame.with_columns(pl.col("at").dt.convert_time_zone(ZONE))
    table = connect().create_table("visits", frame.to_arrow())
    stored = Traffic.from_data(table, unit="user", date="at")
    assert (stored.days, stored.new) == (5, NEW)
    halved = Traffic.from_data(table, unit="user", date="at", holds=0.5)
    assert halved.new == tuple(2 * n for n in NEW)


@pytest.mark.integration
def test_a_warehouse_counts_no_unit_for_a_row_whose_id_is_nan():
    at = [datetime(2025, 3, day) for day in (1, 2, 3)]
    rows = pl.DataFrame({"user": [1.0, float("nan"), 2.0], "at": at})
    table = connect().create_table("visits", rows.to_arrow())
    for data in (rows, table):
        assert Traffic.from_data(data, unit="user", date="at").new == (1, 0, 1)


@pytest.mark.integration
@pytest.mark.parametrize("beyond", ["infinity", "-infinity"])
def test_a_warehouse_refuses_a_time_that_is_on_no_day(beyond):
    rows = connect().create_table("visits", visits("times")[:2].to_arrow())
    endless = ibis.literal(beyond).cast("timestamp")
    table = rows.mutate(at=ibis.ifelse(rows.user == 1, endless, rows.at))
    with pytest.raises(IncrementError) as refused:
        Traffic.from_data(table, unit="user", date="at")
    assert refused.value.field == "date"
    assert "'at'" in refused.value.route
    finite = table.filter(table.user != 1)
    assert Traffic.from_data(finite, unit="user", date="at").new == (1,)


@pytest.mark.integration
def test_exposures_are_read_through_their_table():
    log = connect().create_table("log", visits("times").with_columns(arm=pl.lit("a")).to_arrow())
    exposures = incr.Exposures(
        log, unit="user", arm="arm", exposed="at", start="2025-03-01", observed_through="2025-03-06"
    )
    with pytest.raises(IncrementError) as refused:
        Traffic.from_data(exposures, unit="user", date="at")
    assert (refused.value.code, refused.value.field) == ("unsupported", "data")
    assert "from 2025-03-01" in refused.value.route and "date='at'" in refused.value.route
    since = log.filter(log.at >= datetime(2025, 3, 1))  # the rows the route names
    assert Traffic.from_data(since, unit="user", date="at").new == NEW


SUMMARY = incr.summarize(
    pl.DataFrame({"arm": ["a", "b"] * 5, "y": [1.0] * 10}),
    metrics=[incr.mean("y")],
    arm="arm",
    control="a",
)
RAISED = {"enrolled": {1: 0.05, 8: 0.5}}


def read(data=None, **given):
    data = visits("times") if data is None else data
    return Traffic.from_data(data, **({"unit": "user", "date": "at"} | given))


@pytest.mark.parametrize(
    ("make", "given", "code", "field", "route", "mended"),
    [
        (read, {"data": SUMMARY}, "unsupported", "data", "incr.Traffic.weekly(", {"data": None}),
        (read, {"data": visits("times")[6:]}, "out_of_range", "data", "data=", {"data": None}),
        (read, {"unit": "id"}, "unknown_column", "unit", "the table's columns", {"unit": "user"}),
        (read, {"date": "when"}, "unknown_column", "date", "the table's columns", {"date": "at"}),
        (read, {"holds": 0.0}, "out_of_range", "holds", "holds=", {"holds": 0.1}),
        (read, {"enrolled": 0.0}, "out_of_range", "enrolled", "at most 1", {"enrolled": 0.5}),
        (read, {"enrolled": 1.5}, "out_of_range", "enrolled", "at most 1", {"enrolled": 1.0}),
        (read, {"enrolled": "half"}, "invalid_option", "enrolled", "at most 1", {"enrolled": 0.5}),
        (read, {"enrolled": {1: 0.5, 8: 0.2}}, "out_of_range", "enrolled", "never fall", RAISED),
        (read, {"enrolled": {8: 0.5}}, "out_of_range", "enrolled", "{1: ", RAISED),
        (read, {"enrolled": {0: 0.5}}, "invalid_option", "enrolled", "{1: 0.05, 8: 0.5}", RAISED),
        (Traffic.weekly, {"units": 0}, "out_of_range", "units", "units=", {"units": 1}),
        (Traffic.weekly, {"units": 1e-320}, "out_of_range", "units", "units=", {"units": 1}),
    ],
)
def test_a_refusal_of_traffic_names_its_field_and_a_route_that_answers(
    make, given, code, field, route, mended
):
    with pytest.raises(IncrementError) as raised:
        make(**given)
    assert (raised.value.code, raised.value.field, route in raised.value.route) == (
        code,
        field,
        True,
    )
    assert isinstance(make(**given | mended), Traffic)


def test_traffic_can_be_a_key():
    typed = Traffic.weekly(70, enrolled={1: 0.5, 8: 1.0})
    assert len({typed, Traffic.weekly(70, enrolled={1: 0.5, 8: 1.0}), read(), read()}) == 2


def test_a_typed_enrolment_share_sets_the_days_closed_form():
    # Half of 70 a week is 5 a day from day 1; the other half joins on day 8. By day d, 10d - 35
    # units are in, so 60 units are in on day 10 and the plan takes 2 weeks.
    typed = Traffic.weekly(70, enrolled={1: 0.5, 8: 1.0})
    assert days_for(typed, 60, wait=0) == {"days": 14, "entry_days": 14, "days_expected": None}
    assert units_in(typed, weeks=2, wait=0, least=1) == 105  # 10 * 14 - 35


def test_a_bare_enrolment_share_is_the_share_from_day_one():
    # 5 a day from day 1: 100 units are in on day 20, which is 3 weeks.
    shared = Traffic.weekly(70, enrolled=0.5)
    assert days_for(shared, 100, wait=0) == {"days": 21, "entry_days": 21, "days_expected": None}


def test_a_look_is_on_the_day_that_brings_exactly_its_units():
    traffic = Traffic(new=(1_000,) * 27 + (0,) * 60 + (1_000,) * 15)
    # 9/14 of 42,000 is 27,000, which is in on day 27, though the product is a bit above it.
    assert days_for(traffic, 42_000, wait=0, stops=[(9 / 14, 1.0)])["days_expected"] == 27


def test_looks_expect_the_days_their_stops_take_weighted_by_chance():
    # 200 units at 10 a day, with a 5-day wait: the half-way look is on day 10 and the full one
    # on day 20. 0.2 * (10 + 5) + 0.8 * (20 + 5) = 23.
    expected = days_for(Traffic.weekly(70), 200, wait=5, stops=[(0.5, 0.2), (1.0, 0.8)])
    assert expected["days_expected"] == 23


def test_a_plan_with_looks_takes_its_days_from_the_traffic():
    spec = incr.Spec(
        control="control",
        metrics=[incr.mean("spend", role="primary", better="higher")],
        sequential=incr.Sequential(method="asymptotic", looks=4),
        design=incr.Randomized(allocation={"control": 0.5, "treatment": 0.5}),
    )
    plan = incr.sample_size(SPEND, spec, metric="spend", lift=0.1, traffic=Traffic.weekly(70))
    # 10 new users a day and no wait: the days are the users over 10, rounded up, and the average
    # is the expected users over 10, within a day of each look's rounding.
    assert plan.days == math.ceil(plan.n_total / 10)
    assert plan.days_expected == pytest.approx(plan.n_expected / 10, abs=1)
