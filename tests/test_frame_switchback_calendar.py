from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import narwhals as nw
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

from increment._frame_switchback_calendar import EventHorizon, place_events
from increment.errors import InvalidRequestError
from increment.semantics.assignment import (
    IndependentBernoulliOrder,
    SwitchbackAssignment,
    SwitchbackCalendar,
    SwitchbackWindow,
)

START = datetime(2026, 3, 2, 8, tzinfo=UTC)  # 2026-03-02T00:00-08:00
US = timedelta(microseconds=1)


def _assignment(start=START, step=timedelta(hours=1), washout=1, observation=2):
    return SwitchbackAssignment(
        sequence=IndependentBernoulliOrder(),
        window=SwitchbackWindow(washout_steps=washout, observation_steps=observation),
        calendar=SwitchbackCalendar(start=start, step=step),
    )


def _place_frame(native, assignment=None, cycles=2):
    frame = nw.from_native(native, eager_only=True)
    placed, horizon = place_events(
        frame,
        timestamp="at",
        assignment=assignment or _assignment(),
        cycles=cycles,
        cycle="cycle",
        period="period",
        step="step",
    )
    return sorted(placed.select("cycle", "period", "step").iter_rows()), horizon


def _place(times, assignment=None, cycles=2):
    native = pl.DataFrame({"store": ["a"] * len(times), "at": times, "orders": [1] * len(times)})
    return _place_frame(native, assignment=assignment, cycles=cycles)


def test_boundary_event_belongs_to_the_later_step():
    # L = 3 steps per period, K = 2 periods, 1-hour steps; horizon end = START + 12h.
    rows, horizon = _place(
        [
            START,
            START + timedelta(hours=3) - US,
            START + timedelta(hours=3),
            START + timedelta(hours=7, minutes=30),
            START + timedelta(hours=12) - US,
        ]
    )
    assert rows == [(0, 0, 0), (0, 0, 2), (0, 1, 0), (1, 0, 1), (1, 1, 2)]
    assert horizon == EventHorizon(before_start=0, inside=5, after_end=0)


def test_events_outside_the_horizon_are_counted_and_dropped():
    rows, horizon = _place(
        [START - US, START, START + timedelta(hours=12), START + timedelta(days=3)]
    )
    assert rows == [(0, 0, 0)]
    assert horizon == EventHorizon(before_start=1, inside=1, after_end=2)


def test_naive_event_time_is_read_as_utc():
    rows, _ = _place([datetime(2026, 3, 2, 8, 0)])
    assert rows == [(0, 0, 0)]


def test_steps_are_elapsed_time_across_a_clock_change():
    # 24-hour steps from 2026-03-07T00:00-08:00; US clocks change 2026-03-08 02:00 local.
    # Index 2 starts at 2026-03-09T08:00Z = 01:00 PDT, so 00:30 PDT is still index 1.
    la = ZoneInfo("America/Los_Angeles")
    assignment = _assignment(
        start=datetime(2026, 3, 7, tzinfo=la),
        step=timedelta(days=1),
        washout=0,
        observation=1,
    )
    rows, _ = _place(
        [datetime(2026, 3, 9, 0, 30, tzinfo=la), datetime(2026, 3, 9, 1, 0, tzinfo=la)],
        assignment=assignment,
    )
    assert rows == [(0, 1, 0), (1, 0, 0)]


def _backend_frame(native_name):
    instant = START + timedelta(hours=3)
    la = ZoneInfo("America/Los_Angeles")
    if native_name == "polars_aware":
        return pl.DataFrame({"at": [instant]})
    if native_name == "pandas_aware":
        return pd.DataFrame(
            {
                "at": pd.Series(
                    [pd.Timestamp(instant).tz_convert(la)],
                    dtype="datetime64[ns, America/Los_Angeles]",
                )
            }
        )
    if native_name == "pyarrow_aware":
        return pa.table({"at": pa.array([instant], type=pa.timestamp("us", tz="UTC"))})
    if native_name == "pandas_naive":
        return pd.DataFrame({"at": pd.Series([datetime(2026, 3, 2, 11)], dtype="datetime64[ns]")})
    if native_name == "pandas_arrow_utc":
        return pd.DataFrame(
            {"at": pd.Series([instant], dtype=pd.ArrowDtype(pa.timestamp("us", tz="UTC")))}
        )
    if native_name == "pandas_arrow_la":
        return pd.DataFrame(
            {
                "at": pd.Series(
                    [instant],
                    dtype=pd.ArrowDtype(pa.timestamp("us", tz="America/Los_Angeles")),
                )
            }
        )
    raise AssertionError(native_name)


@pytest.mark.parametrize(
    "native",
    [
        "polars_aware",
        "pandas_aware",
        "pyarrow_aware",
        "pandas_naive",
        "pandas_arrow_utc",
        "pandas_arrow_la",
    ],
)
def test_every_backend_places_the_same_instant_in_the_same_step(native):
    # One instant, START + 3h, spelled per backend; expected (0, 1, 0).
    rows, horizon = _place_frame(_backend_frame(native))
    assert rows == [(0, 1, 0)]
    assert horizon == EventHorizon(before_start=0, inside=1, after_end=0)


@pytest.mark.parametrize(
    ("column", "reason"),
    [
        (pl.Series("at", [date(2026, 3, 2)]), "not_a_timestamp"),
        (pl.Series("at", ["2026-03-02T08:00:00Z"]), "not_a_timestamp"),
        (pl.Series("at", [START, None]), "null_timestamp"),
    ],
)
def test_unplaceable_event_times_refuse_with_one_code(column, reason):
    with pytest.raises(InvalidRequestError) as raised:
        _place_frame(pl.DataFrame({"at": column}))
    assert raised.value.code == "source.frame.switchback.calendar"
    assert raised.value.context["reason"] == reason


def test_pandas_object_times_refuse_as_not_a_timestamp():
    native = pd.DataFrame({"at": pd.Series([START], dtype=object)})
    with pytest.raises(InvalidRequestError) as raised:
        _place_frame(native)
    assert raised.value.code == "source.frame.switchback.calendar"
    assert raised.value.context["reason"] == "not_a_timestamp"


def test_events_all_outside_the_horizon_refuse():
    with pytest.raises(InvalidRequestError) as raised:
        _place([START - timedelta(days=1), START + timedelta(days=1)])
    assert raised.value.code == "source.frame.switchback.calendar"
    assert raised.value.context["reason"] == "no_events_in_horizon"
    assert (
        raised.value.context["events_before_start"],
        raised.value.context["events_after_end"],
    ) == (1, 1)
    assert raised.value.context["horizon_start"] == "2026-03-02T08:00:00Z"
    assert raised.value.context["horizon_end"] == "2026-03-02T20:00:00Z"


def test_missing_timestamp_column_refuses_with_available_columns():
    with pytest.raises(InvalidRequestError) as raised:
        _place_frame(pl.DataFrame({"store": ["a"], "when": [START]}))
    assert raised.value.code == "source.frame.switchback.columns"
    assert raised.value.context["reason"] == "missing_column"
    assert raised.value.context["available"] == ("store", "when")


def test_empty_event_table_places_nothing_and_is_accepted():
    native = pl.DataFrame({"at": pl.Series([], dtype=pl.Datetime("us", "UTC"))})
    rows, horizon = _place_frame(native)
    assert rows == []
    assert horizon == EventHorizon(before_start=0, inside=0, after_end=0)
