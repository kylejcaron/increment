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
from increment.traffic import Traffic

from .warehouse_support import ZONE, connect

SPEND = Baseline.mean(20.0, 20.0)
CLUSTERS = Baseline.mean(20.0, 20.0, cluster_size=10, icc=0.1, cluster_size_cv=0.5)
TEN = pl.DataFrame(  # a, b on day 1; c, d on day 3; e on day 10: a table of 10 days
    {
        "unit": ["a", "b", "c", "d", "e"],
        "date": [date(2024, 1, 1)] * 2 + [date(2024, 1, 3)] * 2 + [date(2024, 1, 10)],
    }
)


def test_units_enter_at_a_typed_weekly_rate_and_days_round_up_to_weeks():
    # 70 a week is 10 a day: 200 units are in on day 20, which rounds up to 3 weeks.
    assert incr.power(SPEND, lift=0.1, n_total=200, traffic=Traffic.weekly(70)).days == 21


def test_the_wait_of_a_window_comes_after_the_last_unit_enters():
    # The outcome is read for 11 days from entry, so the last window ends 10 days after entry.
    spec = incr.Spec(control="c", metrics=[incr.mean("spend", role="primary", days=11)])
    plan = incr.power(SPEND, spec, lift=0.1, n_total=200, traffic=Traffic.weekly(70))
    assert plan.days == 35  # day 20 plus the 10-day wait is day 30, which is 5 weeks


def test_a_returning_unit_is_new_only_on_its_first_day():
    # a comes back on day 5: that is not a new unit, so the table never holds 5 of them.
    rows = pl.DataFrame(
        {
            "unit": ["a", "b", "c", "a", "d"],
            "date": [
                date(2024, 1, 1),
                date(2024, 1, 1),
                date(2024, 1, 3),
                date(2024, 1, 5),
                date(2024, 1, 5),
            ],
        }
    )
    traffic = Traffic.from_data(rows, unit="unit", date="date")
    assert incr.power(SPEND, lift=0.1, n_total=4, traffic=traffic).days == 7
    with pytest.raises(IncrementError) as refused:
        incr.power(SPEND, lift=0.1, n_total=5, traffic=traffic)
    assert refused.value.code == "out_of_range"


def test_holds_count_each_unit_as_many_times_as_the_share_of_traffic_it_stands_for():
    # Half the traffic: each table unit stands for two, so 5 units are in by day 3, not day 10.
    held = Traffic.from_data(TEN, unit="unit", date="date", holds=0.5)
    assert incr.power(SPEND, lift=0.1, n_total=5, traffic=held).days == 7
    assert (
        incr.power(
            SPEND, lift=0.1, n_total=5, traffic=Traffic.from_data(TEN, unit="unit", date="date")
        ).days
        == 14
    )


def test_an_enrolment_share_from_day_one_and_a_share_raised_on_day_eight():
    # Half of 70 a week is 5 a day from day 1: 100 units are in on day 20, which is 3 weeks.
    shared = Traffic.weekly(70, enrolled=0.5)
    assert incr.power(SPEND, lift=0.1, n_total=100, traffic=shared).days == 21
    # Raised to all traffic on day 8: 65 units by day 10, which is 2 weeks; 105 by day 14.
    typed = Traffic.weekly(70, enrolled={1: 0.5, 8: 1.0})
    assert incr.power(SPEND, lift=0.1, n_total=60, traffic=typed).days == 14
    assert incr.power(SPEND, lift=0.1, weeks=2, traffic=typed).n_total == 105


def test_weeks_give_the_units_of_the_whole_experiment():
    assert incr.power(SPEND, lift=0.1, weeks=3, traffic=Traffic.weekly(70)).n_total == 210
    plan = incr.mde(SPEND, weeks=2, traffic=Traffic.weekly(70))
    assert (plan.n_total, plan.days) == (140, 14)


def test_weeks_size_every_arm_of_a_three_arm_test():
    # 70 units a week split 0.5, 0.2, 0.3: the smallest arm gets 14 and the third gets 21.
    design = incr.Randomized(allocation={"c": 0.5, "s": 0.2, "t": 0.3})
    spec = incr.Spec(control="c", design=design, metrics=[incr.mean("y", role="primary")])
    plan = incr.power(SPEND, spec, lift=0.1, weeks=1, traffic=Traffic.weekly(70))
    assert (plan.n_total, plan.n_control, plan.n_treatment, plan.other_arms) == (
        70,
        35,
        14,
        {"t": 21},
    )


def test_looks_give_the_days_of_the_last_unit_and_of_the_expected_units():
    # At 10 a day, with no wait: days are the units over 10, rounded up, with no week rounding.
    spec = incr.Spec(
        control="control",
        metrics=[incr.mean("spend", role="primary", better="higher")],
        sequential=incr.Sequential(method="asymptotic", looks=4),
        design=incr.Randomized(allocation={"control": 0.5, "treatment": 0.5}),
    )
    plan = incr.sample_size(SPEND, spec, metric="spend", lift=0.1, traffic=Traffic.weekly(70))
    assert plan.days == math.ceil(plan.n_total / 10)
    assert plan.days_expected == math.ceil(plan.n_expected / 10)


ROWS = [  # unit 1 comes a second before midnight, unit 2 at the next midnight, and so on
    (1, "2025-03-01 23:59:59"),
    (3, "2025-03-02 12:00:00"),
    (2, "2025-03-02 00:00:00"),
    (1, "2025-03-03 10:00:00"),
    (3, "2025-03-01 08:00:00"),
    (4, "2025-03-05 00:00:01"),
    (None, "2025-03-06 09:00:00"),  # a row with no unit counts for nothing
    (5, None),  # nor does a row with no time
]
NEW = (2, 1, 0, 0, 1)  # by hand: units 1 and 3 on 1 March, 2 on the 2nd, 4 on the 5th


def visits(kind):
    """The rows as text, naive times, dates, or times in Kolkata of the same instants."""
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
def test_a_dataframe_counts_each_unit_on_the_first_day_it_came(kind, library):
    traffic = Traffic.from_data(library(visits(kind)), unit="user", date="at")
    assert traffic.new == NEW


@pytest.mark.integration
@pytest.mark.parametrize("kind", ["times", "dates", "zoned"])
def test_a_warehouse_table_gives_the_traffic_of_the_same_rows_in_memory(kind):
    frame = visits(kind)
    if kind == "zoned":  # the zone a warehouse can hold; the instants are those of the times
        frame = frame.with_columns(pl.col("at").dt.convert_time_zone(ZONE))
    table = connect().create_table("visits", frame.to_arrow())
    stored = Traffic.from_data(table, unit="user", date="at")
    assert stored.new == NEW


@pytest.mark.integration
def test_a_warehouse_counts_no_unit_for_a_row_whose_id_is_nan():
    at = [datetime(2025, 3, day) for day in (1, 2, 3)]
    rows = pl.DataFrame({"user": [1.0, float("nan"), 2.0], "at": at})
    table = connect().create_table("visits", rows.to_arrow())
    for data in (rows, table):
        assert Traffic.from_data(data, unit="user", date="at").new == (1, 0, 1)


SHARED = SwitchbackBaseline.windows(Coin(probability=0.5, shared=True, washout=0, observe=1), 2.0)
PAIR = incr.heterogeneity.Pair(SPEND, shares={"us": 0.2, "eu": 0.3})
TEN_DAYS = Traffic.from_data(TEN, unit="unit", date="date")


@pytest.mark.parametrize(
    ("call", "code", "field", "route"),
    [
        (
            lambda: incr.power(SPEND, lift=0.1, n_total=6, traffic=TEN_DAYS),
            "out_of_range",
            "traffic",
            "a table of more days",
        ),
        (
            lambda: incr.power(SPEND, lift=0.1, weeks=2, traffic=TEN_DAYS),
            "out_of_range",
            "weeks",
            "weeks=1",
        ),
        (
            lambda: incr.power(SPEND, lift=0.1, weeks=0, traffic=Traffic.weekly(70)),
            "out_of_range",
            "weeks",
            "weeks=1",
        ),
        (
            lambda: incr.power(SPEND, lift=0.1, weeks=2, n_total=100, traffic=Traffic.weekly(70)),
            "conflicting_option",
            "weeks",
            "n_total=",
        ),
        (
            lambda: incr.sample_size(CLUSTERS, lift=0.1, traffic=Traffic.weekly(70)),
            "unsupported",
            "traffic",
            "without traffic=",
        ),
        (
            lambda: incr.sample_size(SHARED, lift=0.1, traffic=Traffic.weekly(70)),
            "unsupported",
            "traffic",
            "without traffic=",
        ),
        (
            lambda: incr.sample_size(PAIR, lift=0.1, traffic=Traffic.weekly(70)),
            "unsupported",
            "traffic",
            "without traffic=",
        ),
        (lambda: Traffic.weekly(70, enrolled="half"), "invalid_option", "enrolled", "enrolled="),
        (lambda: Traffic.weekly(70, enrolled=1.5), "invalid_option", "enrolled", "enrolled="),
        (
            lambda: Traffic.weekly(70, enrolled={1: 0.5, 8: 0.2}),
            "invalid_option",
            "enrolled",
            "enrolled=",
        ),
    ],
)
def test_a_refusal_names_its_code_field_and_a_route_that_answers(call, code, field, route):
    with pytest.raises(IncrementError) as refused:
        call()
    assert (refused.value.code, refused.value.field) == (code, field)
    assert route in refused.value.route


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
    assert "data=<its table>" in refused.value.route and "date='at'" in refused.value.route
