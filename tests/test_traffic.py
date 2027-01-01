"""Traffic: the units new to an experiment on each day, read from entry events or typed."""

from datetime import datetime

import ibis
import polars as pl
import pytest

import increment as incr
from increment.errors import InvalidArgument, OutOfRange, Unsupported
from increment.traffic import days_for

from .warehouse_support import ZONE, connect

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
    traffic = incr.Traffic.from_data(library(visits(kind)), unit="user", date="at")
    assert (traffic.days, traffic.new) == (5, NEW)
    halved = incr.Traffic.from_data(visits(kind), unit="user", date="at", holds=0.5)
    assert halved.new == tuple(2 * n for n in NEW)  # a table of half the traffic counts twice


@pytest.mark.integration
@pytest.mark.parametrize("kind", ["times", "dates", "zoned"])
def test_a_warehouse_table_gives_the_traffic_of_the_same_rows_in_memory(kind):
    frame = visits(kind)
    if kind == "zoned":  # the zone a warehouse can hold; the instants are those of the times
        frame = frame.with_columns(pl.col("at").dt.convert_time_zone(ZONE))
    table = connect().create_table("visits", frame.to_arrow())
    stored = incr.Traffic.from_data(table, unit="user", date="at")
    assert (stored.days, stored.new) == (5, NEW)
    halved = incr.Traffic.from_data(table, unit="user", date="at", holds=0.5)
    assert halved.new == tuple(2 * n for n in NEW)


@pytest.mark.integration
def test_a_warehouse_counts_no_unit_for_a_row_whose_id_is_nan():
    at = [datetime(2025, 3, day) for day in (1, 2, 3)]
    rows = pl.DataFrame({"user": [1.0, float("nan"), 2.0], "at": at})
    table = connect().create_table("visits", rows.to_arrow())
    for data in (rows, table):
        assert incr.Traffic.from_data(data, unit="user", date="at").new == (1, 0, 1)


@pytest.mark.integration
@pytest.mark.parametrize("beyond", ["infinity", "-infinity"])
def test_a_warehouse_refuses_a_time_that_is_on_no_day(beyond):
    con = connect()
    rows = con.create_table("visits", visits("times")[:2].to_arrow())
    endless = ibis.literal(beyond).cast("timestamp")
    table = rows.mutate(at=ibis.ifelse(rows.user == 1, endless, rows.at))
    with pytest.raises(InvalidArgument) as refused:
        incr.Traffic.from_data(table, unit="user", date="at")
    assert (refused.value.field, "'at'" in refused.value.route) == ("date", True)
    finite = table.filter(table.user != 1)
    assert incr.Traffic.from_data(finite, unit="user", date="at").new == (1,)


@pytest.mark.integration
def test_exposures_are_read_through_their_table():
    log = connect().create_table("log", visits("times").with_columns(arm=pl.lit("a")).to_arrow())
    exposures = incr.Exposures(
        log, unit="user", arm="arm", exposed="at", start="2025-03-01", observed_through="2025-03-06"
    )
    with pytest.raises(Unsupported) as refused:
        incr.Traffic.from_data(exposures, unit="user", date="at")
    route = refused.value.route
    assert refused.value.field == "data"
    assert "from 2025-03-01" in route and "date='at'" in route
    since = log.filter(log.at >= datetime(2025, 3, 1))  # the rows the route names
    assert incr.Traffic.from_data(since, unit="user", date="at").new == NEW


SUMMARY = incr.summarize(
    pl.DataFrame({"arm": ["a", "b"] * 5, "y": [1.0] * 10}),
    metrics=[incr.mean("y")],
    arm="arm",
    control="a",
)
RAISED = {"enrolled": {1: 0.05, 8: 0.5}}
WEEKLY = incr.Traffic.weekly


def read(data=None, **given):
    data = visits("times") if data is None else data
    return incr.Traffic.from_data(data, **({"unit": "user", "date": "at"} | given))


@pytest.mark.parametrize(
    ("make", "given", "error", "field", "route", "mended"),
    [
        (read, {"data": SUMMARY}, Unsupported, "data", "incr.Traffic.weekly(", {"data": None}),
        (read, {"data": visits("times")[6:]}, OutOfRange, "data", "data=", {"data": None}),
        (read, {"unit": "id"}, InvalidArgument, "unit", "the table's columns", {"unit": "user"}),
        (read, {"date": "when"}, InvalidArgument, "date", "the table's columns", {"date": "at"}),
        (read, {"holds": 0.0}, OutOfRange, "holds", "holds=", {"holds": 0.1}),
        (read, {"enrolled": 0.0}, OutOfRange, "enrolled", "at most 1", {"enrolled": 0.5}),
        (read, {"enrolled": 1.5}, OutOfRange, "enrolled", "at most 1", {"enrolled": 1.0}),
        (read, {"enrolled": "half"}, InvalidArgument, "enrolled", "at most 1", {"enrolled": 0.5}),
        (read, {"enrolled": {1: 0.5, 8: 0.2}}, OutOfRange, "enrolled", "never fall", RAISED),
        (read, {"enrolled": {8: 0.5}}, OutOfRange, "enrolled", "{1: ", RAISED),
        (read, {"enrolled": {0: 0.5}}, InvalidArgument, "enrolled", "{1: 0.05, 8: 0.5}", RAISED),
        (WEEKLY, {"units": 0}, OutOfRange, "units", "units=", {"units": 1}),
        (WEEKLY, {"units": 1e-320}, OutOfRange, "units", "units=", {"units": 1}),
        (incr.Traffic, {}, InvalidArgument, "per_week", "incr.Traffic.weekly(", {"per_week": 1}),
        (incr.Traffic, {"new": 35_000}, InvalidArgument, "new", "from_data(", {"new": (1.0,)}),
        (incr.Traffic, {"new": (-5.0, 1.0)}, OutOfRange, "new", "from_data(", {"new": (5.0, 1.0)}),
        (
            incr.Traffic,
            {"new": (1.0,), "per_week": 7},
            InvalidArgument,
            "new",
            "weekly(",
            {"new": ()},
        ),
    ],
)
def test_a_refusal_of_traffic_names_its_field_and_a_route_that_answers(
    make, given, error, field, route, mended
):
    with pytest.raises(error) as raised:
        make(**given)
    assert (raised.value.field, route in raised.value.route) == (field, True)
    assert isinstance(make(**given | mended), incr.Traffic)


def test_traffic_can_be_a_key():
    typed = incr.Traffic.weekly(7, enrolled={1: 0.5, 8: 1.0})
    assert len({typed, incr.Traffic.weekly(7, enrolled={1: 0.5, 8: 1.0}), read(), read()}) == 2


def test_a_look_is_on_the_day_that_brings_exactly_its_units():
    traffic = incr.Traffic(new=(1_000,) * 27 + (0,) * 60 + (1_000,) * 15)
    # 9/14 of 42,000 is 27,000, which is in on day 27, though the product is a bit above it.
    assert days_for(traffic, 42_000, 0, [(9 / 14, 1.0)])["days_expected"] == 27
