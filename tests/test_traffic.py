"""Traffic: the units new to an experiment on each day, read from entry events or typed."""

import polars as pl
import pytest

import increment as incr
from increment.errors import InvalidArgument, OutOfRange, Unsupported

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


SUMMARY = incr.summarize(
    pl.DataFrame({"arm": ["a", "b"] * 5, "y": [1.0] * 10}),
    metrics=[incr.mean("y")],
    arm="arm",
    control="a",
)
RAISED = {1: 0.05, 8: 0.5}


def read(**given):
    return incr.Traffic.from_data(visits("times"), **({"unit": "user", "date": "at"} | given))


@pytest.mark.parametrize(
    ("refused", "error", "field", "route", "followed"),
    [
        (
            lambda: incr.Traffic.from_data(SUMMARY, unit="user", date="at"),
            Unsupported,
            "data",
            "incr.Traffic.weekly(",
            lambda: incr.Traffic.weekly(35_000),
        ),
        (
            lambda: incr.Traffic.weekly(0),
            OutOfRange,
            "units",
            "units=",
            lambda: incr.Traffic.weekly(1),
        ),
        (
            lambda: read(enrolled=0.0),
            OutOfRange,
            "enrolled",
            "at most 1",
            lambda: read(enrolled=0.5),
        ),
        (
            lambda: read(enrolled=1.5),
            OutOfRange,
            "enrolled",
            "at most 1",
            lambda: read(enrolled=1.0),
        ),
        (
            lambda: read(enrolled="half"),
            InvalidArgument,
            "enrolled",
            "enrolled=0.5",
            lambda: read(enrolled=0.5),
        ),
        (
            lambda: read(enrolled={1: 0.5, 8: 0.2}),
            OutOfRange,
            "enrolled",
            "never fall",
            lambda: read(enrolled=RAISED),
        ),
        (
            lambda: read(enrolled={8: 0.5}),
            OutOfRange,
            "enrolled",
            "{1: ",
            lambda: read(enrolled=RAISED),
        ),
        (
            lambda: read(enrolled={0: 0.5}),
            InvalidArgument,
            "enrolled",
            "{1: 0.05, 8: 0.5}",
            lambda: read(enrolled=RAISED),
        ),
        (lambda: read(holds=0.0), OutOfRange, "holds", "holds=", lambda: read(holds=0.1)),
        (lambda: read(holds=1.2), OutOfRange, "holds", "holds=", lambda: read(holds=1.0)),
        (lambda: read(unit="id"), InvalidArgument, "unit", "one of the table's columns", read),
        (lambda: read(date="when"), InvalidArgument, "date", "one of the table's columns", read),
        (
            lambda: incr.Traffic.from_data(visits("times")[6:], unit="user", date="at"),
            OutOfRange,
            "data",
            "data=",
            read,
        ),
    ],
)
def test_a_refusal_of_traffic_names_its_field_and_a_route_that_answers(
    refused, error, field, route, followed
):
    with pytest.raises(error) as raised:
        refused()
    assert (raised.value.field, route in raised.value.route) == (field, True)
    assert isinstance(followed(), incr.Traffic)
