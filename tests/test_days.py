"""Results from a table with a row per unit and day: which days count, day by day, and retention."""

import copy
import math
import pickle
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

import increment as incr

from .warehouse_support import connect

FIRST = date(2025, 3, 1)
KEYS = {"arm": "arm", "control": "c", "unit": "unit", "date": "day", "exposed": "seen"}
# arm, exposure and value on days 1 to 4; None is a day without a row. Each unit is there twice.
UNITS = [
    ("c", 1, (1, 2, 3, 4)),
    ("c", 2, (100, 5, 6, 7)),  # what came before the exposure never counts
    ("t", 1, (2, 4, 6, None)),
    ("t", 3, (None, 100, 8, 10)),
]


def day(number: int) -> date:
    return FIRST + timedelta(days=number - 1)


def table(units=UNITS, copies=2) -> pl.DataFrame:
    rows = [
        (f"u{at}-{twin}", arm, day(seen), day(number), float(value))
        for at, (arm, seen, values) in enumerate(units)
        for twin in range(copies)
        for number, value in enumerate(values, 1)
        if value is not None
    ]
    return pl.DataFrame(rows, schema=["unit", "arm", "seen", "day", "y"], orient="row")


def random_table(seed=0, units=240, days=8) -> pl.DataFrame:
    g = np.random.default_rng(seed)
    unit, number = np.repeat(np.arange(units), days), np.tile(np.arange(days), units)
    one = np.timedelta64(1, "D")
    return pl.DataFrame(
        {
            "unit": unit,
            "arm": np.array(["c", "t"])[unit % 2],
            "place": np.array(["eu", "us", "zz"])[unit // 2 % 3],
            "seen": np.datetime64(FIRST) + np.repeat(g.integers(0, 4, units), days) * one,
            "day": np.datetime64(FIRST) + number * one,
            "y": g.normal(5, 1, len(unit)),
            "w": g.poisson(3, len(unit)) + 1.0,
            "act": g.random(len(unit)) < 0.4,
        }
    )


def arms(result) -> list[tuple]:
    """Each row's units and values, control first."""
    return [(r.n_control, r.control, r.n_treatment, r.treatment) for r in result.rows]


ROW = pl.int_range(pl.len())
SECOND = ROW == 1  # the second row of the first unit, on its second day

DAY_BY_DAY = [
    ("daily", {}, [(2, 1, 2, 2), (4, 3.5, 2, 4), (4, 4.5, 4, 7), (4, 5.5, 4, 5)]),
    ("daily", {"days": 2}, [(2, 1, 2, 2), (4, 3.5, 2, 4), (2, 6, 2, 8), (0, None, 2, 10)]),
    ("daily", {"band": (0, 2)}, [(2, 1, 2, 2), (4, 3.5, 2, 4), (2, 6, 2, 8), (0, None, 2, 10)]),
    ("cumulative", {}, [(2, 1, 2, 2), (4, 4, 2, 6), (4, 8.5, 4, 10), (4, 14, 4, 15)]),
    ("cumulative", {"days": 2}, [(2, 1, 2, 2), (4, 4, 2, 6), (4, 7, 4, 7), (4, 7, 4, 12)]),
    # Days 1 and 2 after entry: a unit counts from its first.
    ("cumulative", {"band": (1, 3)}, [(0, None, 0, None), (2, 2, 2, 4), (4, 5.5, 2, 10), (4, 9, 4, 10)]),
    ("completed", {"days": 2}, [(0, None, 0, None), (0, None, 0, None), (2, 3, 2, 6), (4, 7, 2, 6)]),
    ("completed", {"band": (1, 3)}, [(0, None, 0, None), (0, None, 0, None), (0, None, 0, None), (2, 5, 2, 10)]),
]  # fmt: skip


@pytest.mark.parametrize(("trend", "window", "expected"), DAY_BY_DAY)
def test_each_day_counts_the_units_and_days_by_hand(trend, window, expected):
    result = incr.analyze(table(), metrics=[incr.mean("y", **window)], trend=trend, **KEYS)
    assert [row.date for row in result.rows] == [day(n) for n in (1, 2, 3, 4)]
    assert arms(result) == expected


def levels(treatment, control) -> dict:
    """A custom metric's arms: each arm's mean."""
    means = {"control": control.mean(), "treatment": treatment.mean()}
    return {"estimate": means["treatment"] - means["control"], **means}


WHOLE = [
    (incr.mean("y"), (4, 14, 4, 15)),
    (incr.mean("y", days=2), (4, 7, 4, 12)),
    (incr.mean("y", days=3), (4, 12, 2, 12)),  # the last arrival would need a day 5
    (incr.mean("y", band=(1, 3)), (4, 9, 2, 10)),  # days 1 and 2 after entry
    (incr.ratio("y", "one", band=(1, 3)), (4, 4.5, 2, 5)),  # the same over its 2 days
    (incr.custom("y", levels, band=(1, 3)), (4, 9, 2, 10)),
    (incr.retention("back", (1, 3)), (4, 0.5, 2, 1)),  # the one or two days after exposure
    (incr.retention("back", 2), (4, 1, 2, 1)),  # any day from the second after it on
]


@pytest.mark.parametrize(
    ("metric", "expected"),
    WHOLE,
    ids=["all", "two days", "three", "later", "ratio", "custom", "band", "ever"],
)
def test_a_window_counts_units_whose_days_are_over(metric, expected):
    data = table().with_columns(back=pl.col("y") >= 4, one=pl.lit(1.0))
    assert arms(incr.analyze(data, metrics=[metric], **KEYS)) == [expected]


def test_a_window_is_over_by_the_last_day_with_a_value():
    metric = incr.mean("y", days=2, missing="zero")

    def seen(until: int) -> pl.DataFrame:
        return table().with_columns(y=pl.when(pl.col("day") <= day(until)).then("y"))

    assert arms(incr.analyze(seen(3), metrics=[metric], **KEYS)) == [(4, 7, 2, 6)]
    completed = incr.analyze(seen(2), metrics=[metric], trend="completed", **KEYS)
    assert arms(completed)[-1] == (2, 3, 2, 6)


# Whole-number days -3 to 0, exposures from -3; y ends a day before w, `act` has gaps, and exposures lie within a day.
UNEVEN = [
    ("c", 0.5, (4, 6, 6, None), (2, 3, 2, 1), (None, 0, 0, 0)),
    ("c", 0.5, (8, 4, 1, None), (1, 3, 1, 1), (0, 1, 0, 0)),
    ("c", 2.5, (9, 9, 9, None), (9, 9, 2, 3), (1, 1, 0, None)),
    ("c", 9.5, (9, 9, 9, None), (9, 9, 9, 9), (1, 1, 1, 1)),  # after the table ends
    ("t", 0.5, (3, 5, 2, None), (2, 2, 1, 1), (None, 0, 1, 0)),
    ("t", 0.5, (7, 2, 2, None), (3, 2, 1, 1), (0, None, 0, 0)),
    ("t", 2.5, (9, 9, 9, None), (9, 9, 4, 1), (1, 1, 0, 0)),
]


def test_gaps_late_exposures_and_columns_that_end_early_by_hand():
    rows = [
        (at, arm, seen - 3, number - 3, *cells)
        for at, (arm, seen, *columns) in enumerate(UNEVEN)
        for number, cells in enumerate(zip(*columns, strict=True))
    ]
    data = pl.DataFrame(rows, schema=["unit", "arm", "seen", "day", "y", "w", "act"], orient="row")
    given = {"missing": "zero"}
    metrics = [
        incr.mean("w", **given),
        incr.conversion("act", **given),
        incr.ratio("y", "w", days=2, **given),
        incr.ratio("w", "y", days=2, **given),
    ]
    third = pytest.approx(1 / 3)
    whole = incr.analyze(data, metrics=metrics, **KEYS)
    assert arms(whole) == [
        (3, pytest.approx(19 / 3), 3, 6),
        (3, third, 3, third),
        (
            2,
            pytest.approx(22 / 9),
            2,
            pytest.approx(17 / 9),
        ),  # who entered on day -1 lacks a day of y
        (2, pytest.approx(9 / 22), 2, pytest.approx(9 / 17)),
    ]
    last = incr.analyze(data, metrics=metrics, trend="completed", **KEYS).row(metric="y/w", date=0)
    # Control's totals are 10 over 5 and 12 over 4: residuals of 20/9 about a ratio of 22/9.
    far = math.exp(1.959963984540054 * (20 / 9) / 11)
    assert last.control_lower == pytest.approx(22 / 9 / far)
    assert last.control_upper == pytest.approx(22 / 9 * far)


def test_a_units_total_is_exact():
    units = [(arm, 1, days) for arm in "ct" for days in ((2**53, 1, 1), (0, 0, 2))]
    row = incr.analyze(table(units, 1), metrics=[incr.mean("y")], **KEYS).rows[0]
    assert row.control == 2**52 + 2


def test_a_conversion_on_two_days_is_one_conversion():
    units = [("c", 1, (1, 1, 0, 0)), ("c", 1, (0, 0, 0, 0)), ("t", 1, (0, 1, 1, 1))]
    metric = incr.conversion("y")
    whole = incr.analyze(table(units), metrics=[metric], **KEYS)
    assert (whole.rows[0].successes_control, whole.rows[0].successes_treatment) == (2, 2)
    daily = incr.analyze(table(units), metrics=[metric], trend="daily", **KEYS)
    assert [row.successes_treatment for row in daily.rows] == [0, 2, 2, 2]


def test_retention_enters_when_its_band_begins():
    result = incr.analyze(
        random_table(), metrics=[incr.retention("act", (3, 5))], trend="cumulative", **KEYS
    )
    counts = [row.n_control + row.n_treatment for row in result.rows]
    assert counts[:3] == [0, 0, 0] and 0 < counts[3] < counts[6] == counts[7] == 240
    assert {row.reason for row in result.rows[:3]} == {"no_units"}


# What a day's row must equal: the same comparison of a table made by hand for that day

METRICS = [
    incr.mean("y", role="primary", better="higher"),
    incr.ratio("y", "w", name="ratio"),
    incr.conversion("act", method="exact"),
]
NUMBERS = (
    "control treatment lift lift_lower lift_upper diff diff_lower diff_upper p_value n_control"
)


def same(one, other):
    for name in NUMBERS.split():
        assert getattr(one, name) == pytest.approx(getattr(other, name), rel=1e-12, abs=1e-12), name


@pytest.mark.parametrize(("trend", "by"), [("daily", "place"), ("cumulative", None)])
def test_a_day_is_the_plain_comparison_of_that_days_units(trend, by):
    data = random_table()
    metrics = [METRICS[0], METRICS[1], incr.conversion("act", method="exact")]
    result = incr.analyze(data, metrics=metrics, trend=trend, by=by, **KEYS)
    seen = data.filter(pl.col("day") >= pl.col("seen"))
    for at in (2, 5, 8):
        reach = pl.col("day") == day(at) if trend == "daily" else pl.col("day") <= day(at)
        there = data.filter(pl.col("seen") <= day(at)).select("unit", "arm", "place").unique()
        sums = seen.filter(reach).group_by("unit").agg(pl.sum("y", "w"), pl.max("act"))
        units = there.join(sums, on="unit")
        plain = [m if m.role is None else incr.mean("y") for m in metrics]
        for place in ("eu", "zz") if by else (None,):
            part = units if by is None else units.filter(pl.col("place") == place)
            expected = incr.analyze(part, metrics=plain, arm="arm", control="c")
            for metric in expected.rows:
                same(result.row(metric=metric.metric, date=day(at), segment=place), metric)


def test_each_segments_days_are_read_as_one_series():
    metrics = [incr.mean("y"), incr.conversion("act")]
    result = incr.analyze(random_table(), metrics=metrics, by="place", trend="daily", **KEYS)
    assert [(row.metric, row.segment, row.date) for row in result.rows] == [
        (metric, place, day(number))
        for metric in ("y", "act")
        for place in ("eu", "us", "zz")
        for number in range(1, 9)
    ]


def test_the_last_cumulative_day_is_the_whole_window():
    metrics = [incr.mean("y", days=3), incr.retention("act", (1, 4)), incr.ratio("y", "w", days=2)]
    whole = incr.analyze(random_table(), metrics=metrics, **KEYS)
    for trend in ("cumulative", "completed"):
        days = incr.analyze(random_table(), metrics=metrics, trend=trend, **KEYS)
        for row in whole.rows:
            same(days.row(metric=row.metric, date=day(8)), row)


def at_midnight(df: pl.DataFrame, zone: str) -> pl.DataFrame:
    """The days as times that begin them on the clock of a zone."""
    return df.with_columns(pl.col("day", "seen").cast(pl.Datetime).dt.replace_time_zone(zone))


@pytest.mark.parametrize(
    ("change", "trend"),
    [
        (lambda df: df.sample(fraction=1.0, shuffle=True, seed=3), "completed"),
        (lambda df: df.to_pandas(), None),
        (lambda df: df.to_arrow(), "completed"),
        (lambda df: df.with_columns(pl.col("day", "seen").dt.to_string()), "daily"),
        (lambda df: df.with_columns(pl.col("day", "seen").cast(pl.Datetime("ns"))), "completed"),
        (lambda df: at_midnight(df, "UTC"), "daily"),
        (lambda df: at_midnight(df, "Europe/Berlin"), "completed"),
        (lambda df: at_midnight(df, "UTC").to_pandas().astype({"day": object}), "daily"),
        (lambda df: df.with_columns(seen=pl.col("seen") + pl.duration(hours=17)), "daily"),
        (lambda df: df.with_columns(unit=pl.format("user {}", "unit")), None),
    ],
    ids=["order", "pandas", "pyarrow", "text", "timestamps", "midnight in UTC", "in Berlin"]
    + ["in UTC as objects", "exposed at a time of day", "ids"],
)
def test_how_the_table_is_written_does_not_show(change, trend):
    metrics = [incr.mean("y", days=3), incr.conversion("act")]
    one, other = (
        incr.analyze(data, metrics=metrics, trend=trend, **KEYS)
        for data in (random_table(), change(random_table()))
    )
    assert one.rows == other.rows and one.notes == other.notes


@pytest.mark.parametrize(
    ("write", "shown"),
    [
        (lambda n: n + 99_993, 99_993),  # the last of them is 100,000
        (lambda n: n.cast(pl.Float64), 0.0),
        (lambda n: n.cast(pl.UInt8), 0),
        (lambda n: pl.format("d{}", n + 9), "d9"),  # d10 comes after d9
    ],
    ids=["large", "floats", "small", "labels"],
)
def test_days_may_be_numbers_or_labels(write, shown, tmp_path):
    number = [(pl.col(name) - FIRST).dt.total_days().alias(name) for name in ("day", "seen")]
    data = random_table().with_columns(number)
    data = data.with_columns(write(pl.col("day")).alias("day"), write(pl.col("seen")).alias("seen"))
    metrics = [incr.mean("y", days=3)]
    for trend in ("cumulative", "completed", None):
        found = incr.analyze(data, metrics=metrics, trend=trend, **KEYS)
        dates = incr.analyze(random_table(), metrics=metrics, trend=trend, **KEYS)
        assert arms(found) == arms(dates)
        if trend:
            assert found.rows[0].date == found.to_frame()["date"][0] == shown
            found.save(tmp_path / "days")
            assert incr.load(tmp_path / "days").rows == found.rows
    with pytest.raises(incr.InvalidArgument) as refused:
        incr.analyze(data, metrics=metrics, trend="daily", **KEYS)
    assert refused.value.field == "date"


TEXTS = {  # a day as people write it -> whether that could be another day too
    # These two are read as they stand: midnight on the clock of the text.
    "%Y-%m-%dT%H:%M:%SZ": None,
    "%Y-%m-%dT%H:%M:%S+05:00": None,
    "%m/%d/%Y": False,
    "%d.%m.%Y": False,
    "%Y/%m/%d": False,
    "%d/%m/%y": False,
    "%b %d, %Y": False,
    "%m/%d/%Y %I:%M %p": False,
    "%Y%m%d": False,
    "%Y-%m-%dT06:30:00Z": False,
    "%Y-%m-%dT06:30:00+05:00": False,
    "%Y-%m-%d 06:30:00": False,
    "%d-%m-%Y": True,
}


@pytest.mark.parametrize("form", TEXTS)
def test_a_day_as_text_is_read_or_quoted_with_the_line_that_parses_it(library, form):
    """A line that could mean another day says which other form fits."""
    data = random_table()
    if TEXTS[form] is False:  # days past the twelfth, which are no months
        data = data.with_columns(pl.col("day", "seen") + pl.duration(days=11))
    given = {"metrics": [incr.mean("y", days=3)], "trend": "daily", **KEYS}
    wanted = incr.analyze(data, **given).rows
    written = library(data.with_columns(pl.col("day", "seen").cast(pl.Datetime).dt.strftime(form)))
    for column in ("date", "exposed") if TEXTS[form] is not None else ():
        with pytest.raises(incr.InvalidArgument) as refused:
            incr.analyze(written, **given)
        error = refused.value
        assert (error.code, error.field) == ("invalid_option", column)
        texts = data[error.value].cast(pl.Datetime).dt.strftime(form)
        assert error.details["value"] in texts.to_list() and error.details["value"] in str(error)
        assert (
            "'%m-%d-%Y'" in error.details["mend"] and "'%d-%m-%Y'" in error.details["mend"]
        ) == (TEXTS[form])
        zoned = form.endswith(("Z", "+05:00"))
        assert ("time zone" in str(error), "time of day" in str(error)) == (zoned, " 06:30" in form)
        line = error.details["mend"]
        if "+05:00" in form:
            line = line.replace("'UTC'", "'Asia/Karachi'")
        if TEXTS[form]:
            line = line.replace("format='%m-%d-%Y'", "format='%d-%m-%Y'")
        exec(line, names := {"data": written})
        written = names["data"]
    assert incr.analyze(written, **given).rows == wanted


@pytest.mark.parametrize("text", ["soon", "13/13/2025", ""])
def test_text_that_is_no_day_is_quoted_and_not_parsed(text):
    data = random_table().with_columns(
        day=pl.when(SECOND).then(pl.lit(text)).otherwise(pl.col("day").cast(pl.String))
    )
    with pytest.raises(incr.InvalidArgument) as refused:
        incr.analyze(data, metrics=[incr.mean("y")], **KEYS)
    assert (refused.value.field, refused.value.details) == ("date", {"value": text or "''"})


def test_text_of_which_only_some_names_a_zone_gets_no_line_to_paste():
    """What it gives would depend on the zone of the machine that runs it."""
    text = pl.col("day").cast(pl.String) + "T06:30:00"
    data = random_table().with_columns(day=pl.when(SECOND).then(text + "Z").otherwise(text))
    with pytest.raises(incr.InvalidArgument) as no:
        incr.analyze(data, metrics=[incr.mean("y")], **KEYS)
    assert no.value.field == "date" and set(no.value.details) == {"value"}


def test_a_missing_row_is_a_zero_and_a_large_offset_loses_nothing():
    data = random_table().with_columns(y=pl.when(pl.col("w") > 3).then(pl.col("y")).otherwise(0.0))
    sparse = data.filter((pl.col("y") != 0) | (pl.col("unit") < 2))
    metrics = [incr.mean("y")]
    for trend in ("daily", "cumulative", None):
        one, other = (incr.analyze(d, metrics=metrics, trend=trend, **KEYS) for d in (data, sparse))
        assert one.rows == other.rows
    moved = random_table().with_columns(pl.col("y").round(6) + 2.0**30)
    for row, plain in zip(
        incr.analyze(moved, metrics=metrics, trend="daily", **KEYS).rows,
        incr.analyze(random_table(), metrics=metrics, trend="daily", **KEYS).rows,
        strict=True,
    ):
        assert row.diff == pytest.approx(plain.diff, abs=1e-6)
        assert row.diff_upper == pytest.approx(plain.diff_upper, abs=1e-6)


# What a row of a day says


def test_a_primary_shares_alpha_between_the_arms_present_that_day():
    late = [("d", 3, (None, None, 5, 9)), ("d", 3, (None, None, 8, 2))]
    metrics = [incr.mean("y", role="primary", better="higher")]
    result = incr.analyze(table([*UNITS, *late]), metrics=metrics, trend="cumulative", **KEYS)
    shown = {(row.date, row.arm): row.confidence for row in result.rows}
    assert shown[day(2), "t"] == 0.95 and shown[day(2), "d"] is None
    assert shown[day(4), "t"] == shown[day(4), "d"] == 0.975
    assert {row.finding for row in result.rows} == {"monitoring"}
    assert result.decision.verdict == "not_evaluated"


def test_each_arms_value_has_an_interval_at_the_calls_level():
    row = incr.analyze(table(), metrics=[incr.mean("y")], trend="daily", alpha=0.1, **KEYS).row(
        date=day(3)
    )
    log_se = np.std([3, 3, 6, 6], ddof=1) / 2 / 4.5
    assert row.control_lower == pytest.approx(4.5 * math.exp(-1.6448536269514722 * log_se))
    assert row.control_upper == pytest.approx(4.5 * math.exp(1.6448536269514722 * log_se))


def test_a_day_with_a_mean_of_zero_shows_the_difference_and_no_lift():
    units = [("c", 1, (1, 0)), ("c", 1, (2, 0)), ("t", 1, (3, 4)), ("t", 1, (2, 5))]
    guard = incr.mean("y", role="guardrail", better="higher", margin_diff=1.0)
    row = incr.analyze(table(units), metrics=[guard], trend="daily", **KEYS).row(date=day(2))
    assert (row.reason, row.lift, row.diff, row.scale) == ("nonpositive_mean", None, 4.5, "diff")
    assert (row.n_control, row.n_treatment, row.treatment) == (4, 4, 4.5)


def test_notes_say_what_is_thin_and_what_is_left_out():
    def noted(late: int) -> list:
        units = [("ct"[at % 2], 4 if at < late else 1, (1 + at, 2, 3, 4)) for at in range(100)]
        found = incr.analyze(table(units, 1), metrics=[incr.mean("y", days=2)], **KEYS)
        return [note for note in found.notes if note.code == "window_not_over"]

    fifty = table([("ct"[at % 2], 1, (at, 2)) for at in range(100)], 1)
    assert not incr.analyze(fifty, metrics=[incr.mean("y")], trend="daily", **KEYS).notes
    assert not noted(10)
    assert noted(11)[0].details["left_out"] == {"c": 6, "t": 5}
    thin = incr.analyze(random_table(), metrics=[incr.mean("y")], trend="daily", **KEYS).notes
    assert [(note.code, note.details["days"]) for note in thin] == [
        ("small_days", [FIRST.isoformat()])
    ]


@pytest.mark.parametrize("window", [{"days": 6}, {"band": (4, 6)}], ids=["days", "band"])
def test_a_look_counts_the_units_waiting_for_any_metric_once(window):
    # 200 units, 20 entering on each of days 1 to 10, half of each day in each arm; data to day 11.
    rows = [
        (f"u{at}", "ct"[at // 10 % 2], day(1 + at % 10), day(number), 1.0 + number)
        for at in range(200)
        for number in range(1 + at % 10, 12)
    ]
    data = pl.DataFrame(rows, schema=["unit", "arm", "seen", "day", "y"], orient="row")
    metrics = [incr.mean("y", days=4, name="short"), incr.mean("y", name="long", **window)]
    design = incr.Randomized(allocation={"c": 1, "t": 1})
    sequential = incr.Sequential(method="asymptotic", expected_units=200)
    found = incr.analyze(data, metrics=metrics, design=design, sequential=sequential, **KEYS).notes
    (waiting,) = [note for note in found if note.code == "window_not_over"]
    assert waiting.metric == "long"  # the longest window: the units it waits for are all of them
    assert waiting.details == {"left_out": {"c": 40, "t": 40}, "units": {"c": 100, "t": 100}}


def test_a_look_counts_the_units_waiting_for_any_metric_once_when_a_column_ends_sooner():
    # As above, but "z" is null after day 8: its 4-day window waits for units entering from day 6,
    # the 6-day window of "y" from day 7. The note counts the union, days 6 to 10.
    rows = [
        (
            f"u{at}", "ct"[at // 10 % 2], day(1 + at % 10), day(number),
            1.0 + number, 1.0 + number if number <= 8 else None,
        )
        for at in range(200)
        for number in range(1 + at % 10, 12)
    ]  # fmt: skip
    data = pl.DataFrame(rows, schema=["unit", "arm", "seen", "day", "y", "z"], orient="row")
    metrics = [
        incr.mean("z", days=4, name="short", missing="zero"),
        incr.mean("y", days=6, name="long"),
    ]
    design = incr.Randomized(allocation={"c": 1, "t": 1})
    sequential = incr.Sequential(method="asymptotic", expected_units=200)
    found = incr.analyze(data, metrics=metrics, design=design, sequential=sequential, **KEYS).notes
    (waiting,) = [note for note in found if note.code == "window_not_over"]
    assert waiting.metric == "long"
    assert waiting.details == {"left_out": {"c": 50, "t": 50}, "units": {"c": 100, "t": 100}}


def test_a_look_counts_the_users_who_can_still_take_up():
    # 200 units, 20 entering on each of days 1 to 10, half of each day in each arm; data to day 11.
    # 3 days of "y" are over for who entered by day 9, 6 days of taking up only by day 6.
    rows = [
        (
            f"u{at}",
            "ct"[at // 10 % 2],
            day(1 + at % 10),
            day(number),
            1.0 + number,
            int(at % 3 == 0),
        )
        for at in range(200)
        for number in range(1 + at % 10, 12)
    ]
    data = pl.DataFrame(rows, schema=["unit", "arm", "seen", "day", "y", "took"], orient="row")
    design = incr.Encouragement(uptake="took", uptake_days=6, allocation={"c": 1, "t": 1})
    sequential = incr.Sequential(method="asymptotic", expected_units=200)
    given = {"metrics": [incr.mean("y", days=3)], "design": design, "sequential": sequential}
    found = incr.analyze(data, **given, **KEYS).notes
    (waiting,) = [note for note in found if note.code == "window_not_over"]
    assert waiting.details == {"left_out": {"c": 40, "t": 40}, "units": {"c": 100, "t": 100}}


def test_a_metric_without_a_window_has_no_window_to_wait_for():
    # a fifth of the units entered after the table's last day
    rows = [
        (f"u{at}", "ct"[at % 2], day(9 if at % 5 == 0 else 1), day(2), 1.0) for at in range(200)
    ]
    data = pl.DataFrame(rows, schema=["unit", "arm", "seen", "day", "y"], orient="row")
    notes = incr.analyze(data, metrics=[incr.mean("y")], **KEYS).notes
    assert "window_not_over" not in {note.code for note in notes}


@pytest.mark.parametrize("few", ["c", "t"])
def test_a_day_is_thin_when_either_arm_is(few):
    units = [(few if at < 49 else {"c": "t", "t": "c"}[few], 1, (at, 2)) for at in range(120)]
    given = {"metrics": [incr.mean("y")], "trend": "daily"}
    notes = incr.analyze(table(units, 1), **given, **KEYS).notes
    assert [(note.code, note.details["days"]) for note in notes] == [
        ("small_days", [FIRST.isoformat()])  # nothing varies on the second day
    ]
    split = incr.analyze(random_table(), **given, by="place", **KEYS).notes
    assert {note.code for note in split} == {"small_days"}


def test_units_who_entered_before_the_table_begins_are_noted():
    metrics = [incr.mean("y"), incr.mean("y", days=2, name="two"), incr.retention("act", (3, 5))]
    cut = random_table().filter(pl.col("day") >= day(3))
    before = random_table().filter(pl.col("seen") < day(3)).unique("unit")["arm"].value_counts()
    before = {arm: before.filter(pl.col("arm") == arm)["count"].item() for arm in "ct"}

    def noted(result) -> dict:
        found = [note for note in result.notes if note.code == "table_starts_late"]
        return {note.metric: note.details for note in found}

    for trend in (None, "cumulative", "completed"):
        said = noted(incr.analyze(cut, metrics=metrics, trend=trend, **KEYS))
        # Days 3 and 4 after exposure are all there for retention.
        assert said.keys() == {"y", "two"}
        assert said["y"] == {"entered_before": before, "units": {"c": 120, "t": 120}}
        assert not noted(incr.analyze(random_table(), metrics=metrics, trend=trend, **KEYS))
    # Of eight days only the first arrivals' are over; a cumulative row counts the others too.
    for trend, count in ((None, sum(random_table()["seen"] == FIRST) / 8), ("cumulative", None)):
        said = noted(incr.analyze(cut, metrics=[incr.mean("y", days=8)], trend=trend, **KEYS))
        assert sum(said["y"]["entered_before"].values()) == (count or sum(before.values()))
    assert not noted(incr.analyze(cut, metrics=metrics[:2], trend="daily", **KEYS))
    summary = incr.summarize(cut, metrics=metrics, **KEYS)
    assert noted(incr.analyze(summary, control="c")).keys() == {"y", "two"}


def test_an_arm_no_float_holds_does_not_stop_the_other_rows():
    huge = [(arm, 1, (value,)) for arm in "ct" for value in (1.0, -1.0, 1e-310)]
    wide = [(arm, 1, (value,)) for arm in "ct" for value in (1.0, -0.999999)]
    plain = [(arm, 1, (value,)) for arm in "ct" for value in (4, 5, 7)]
    parts = [
        table(units, 1).with_columns(place=pl.lit(place), unit=place + pl.col("unit"))
        for place, units in {"huge": huge, "wide": wide, "plain": plain}.items()
    ]
    metrics = [incr.mean("y")]
    result = incr.analyze(pl.concat(parts), metrics=metrics, by="place", trend="daily", **KEYS)
    wide, plain = (result.row(segment=place) for place in ("wide", "plain"))
    assert wide.control == pytest.approx(5e-7) and wide.control_lower is None
    assert plain.lift == 0 and plain.control_lower < 16 / 3 < plain.control_upper


def test_a_window_longer_than_any_number_of_days_is_over_for_nobody():
    row = incr.analyze(table(), metrics=[incr.mean("y", days=2**70)], **KEYS).rows[0]
    assert row.reason == "no_values"


def test_a_summary_holds_whole_windows_of_a_table_of_days():
    metrics, days = [incr.mean("y", days=3)], {k: v for k, v in KEYS.items() if k != "control"}
    summary = incr.summarize(random_table(), metrics=metrics, by=["place"], **days, control="c")
    for by in (None, "place"):
        found = incr.analyze(summary, control="c", by=by)
        assert found.rows == incr.analyze(random_table(), metrics=metrics, by=by, **KEYS).rows
    for call in (
        lambda: summary + summary,
        lambda: incr.analyze(summary, trend="daily", control="c"),
    ):
        with pytest.raises(incr.Unsupported):
            call()


# Refusals


def changed(**columns):
    return lambda df: df.with_columns(**columns)


def as_number(name: str) -> pl.Expr:
    return pl.col(name).dt.to_string("%Y%m%d").cast(pl.Int64)


def in_the_morning(df: pl.DataFrame) -> pl.DataFrame:
    """At a time of the day with a zone."""
    return at_midnight(df, "UTC").with_columns(pl.col("day") + pl.duration(hours=6))


REFUSED = [
    ("duplicate_units", "unit", changed(day=pl.lit(FIRST)), {}),
    (  # two rows a day, at two times of it
        "duplicate_units",
        "unit",
        changed(day=pl.lit(FIRST).cast(pl.Datetime) + pl.duration(hours=ROW % 8)),
        {},
    ),
    ("varying_unit", "arm", changed(arm=pl.when(SECOND).then(pl.lit("t")).otherwise("arm")), {}),
    ("varying_unit", "exposed", changed(seen=pl.when(SECOND).then("day").otherwise("seen")), {}),
    ("varying_unit", "by", changed(place=ROW % 2), {"by": "place"}),
    (
        "varying_unit",
        "covariate",
        changed(x=ROW * 1.0),
        {"metrics": [incr.mean("y", covariate="x")]},
    ),
    ("missing_values", "date", changed(day=pl.when(~SECOND).then("day")), {}),
    ("missing_values", "exposed", changed(seen=pl.when(~SECOND).then("seen")), {}),
    (
        *("missing_values", "date"),
        changed(day=pl.when(SECOND).then(math.inf).otherwise(ROW), seen=pl.lit(0)),
        {},
    ),
    ("missing_values", "metrics", changed(y=pl.when(~SECOND).then("y")), {}),
    ("invalid_option", "date", changed(day=pl.lit("Monday")), {}),
    ("invalid_option", "date", in_the_morning, {}),
    (  # the same, as pandas holds it beside a missing value: in a column of objects
        *("invalid_option", "date"),
        lambda df: in_the_morning(df).to_pandas().astype({"day": object}),
        {},
    ),
    (
        "invalid_option",
        "date",
        changed(day=pl.when(SECOND).then(pl.lit("d01")).otherwise(pl.lit("d1"))),
        {},
    ),
    ("invalid_option", "date", changed(day=pl.format("{}T06:00", "day")), {}),
    (
        "invalid_option",
        "date",
        changed(day=pl.when(SECOND).then(pl.lit("week1")).otherwise(pl.format("d{}", ROW))),
        {},
    ),
    ("invalid_option", "date", changed(day=pl.lit(2**63, pl.UInt64)), {}),
    ("invalid_option", "date", changed(day=pl.col("day").dt.epoch("s")), {}),
    ("invalid_option", "date", changed(day=pl.lit(100_001)), {}),
    ("invalid_option", "date", changed(day=pl.lit(-(2**63))), {}),
    ("invalid_option", "date", changed(day=as_number("day")), {}),
    ("invalid_option", "date", changed(day=as_number("day").cast(pl.Float64)), {}),
    ("invalid_option", "date", changed(day=pl.format("day{}", as_number("day"))), {}),
    ("invalid_option", "exposed", changed(day=ROW, seen=as_number("seen")), {}),
    ("invalid_option", "exposed", changed(seen=pl.lit(3)), {}),
    ("missing_option", "exposed", None, {"exposed": None, "trend": "daily"}),
    (
        "unsupported",
        "trend",
        None,
        {"metrics": [incr.retention("y", (1, 2))], "trend": "daily"},
    ),
    ("unsupported", "trend", None, {"metrics": [incr.mean("y", band=(1, 3))], "trend": "daily"}),
    (
        "unsupported",
        "covariate",
        None,
        {"metrics": [incr.mean("y", covariate="w")], "trend": "cumulative"},
    ),
]


@pytest.mark.parametrize(("code", "field", "change", "given"), REFUSED)
def test_what_cannot_be_read_by_day_is_refused_with_a_route(code, field, change, given):
    data = random_table() if change is None else change(random_table())
    with pytest.raises(incr.IncrementError) as refused:
        incr.analyze(data, **{"metrics": [incr.mean("y")], **KEYS, **given})
    error = refused.value
    assert (error.code, error.field) == (code, field) and error.route
    for copied in (copy.deepcopy(error), pickle.loads(pickle.dumps(error))):
        assert (type(copied), copied.code, str(copied)) == (type(error), code, str(error))


@pytest.mark.parametrize("call", ["analyze", "from_data"])
def test_whole_clusters_of_a_table_of_days_are_sent_to_one_row_per_unit(call):
    place = pl.col("unit").rank("dense").over("arm") // 4
    days = random_table().with_columns(shop=pl.format("{}-{}", "arm", place))
    given = {"arm": "arm", "control": "c", "unit": "unit"}
    given["design"] = incr.Randomized(cluster="shop", allocation={"c": 0.5, "t": 0.5})

    def ask(data, metrics, **keys):
        if call == "analyze":
            return incr.analyze(data, metrics=metrics, **keys)
        return incr.Baseline.from_data(data, *metrics, **keys)

    dated = given | {"date": "day", "exposed": "seen"}
    with pytest.raises(incr.Unsupported) as refused:
        ask(days, metrics=[incr.mean("y", days=7)], **dated)
    assert "one row per unit" in refused.value.route
    assert "without date= and days=" in refused.value.route
    summed = (
        days.filter((pl.col("day") - pl.col("seen")).dt.total_days().is_between(0, 6))
        .group_by("unit", "arm", "shop", maintain_order=True)
        .agg(pl.col("y").sum())
    )
    assert ask(summed, metrics=[incr.mean("y")], **given)
    # Without date= and days= the table of days itself is not offered date= again.
    with pytest.raises(incr.InvalidData) as again:
        ask(days, metrics=[incr.mean("y")], **given)
    assert "date=" not in again.value.route.replace("without date=", "")


@pytest.mark.integration
def test_a_warehouse_table_of_days_under_clusters_is_not_offered_date():
    place = pl.col("unit").rank("dense").over("arm") // 4
    days = random_table().with_columns(shop=pl.format("{}-{}", "arm", place))
    table = connect().create_table("days", days)
    design = incr.Randomized(cluster="shop", allocation={"c": 0.5, "t": 0.5})
    given = {"arm": "arm", "control": "c", "unit": "unit", "design": design}
    with pytest.raises(incr.InvalidData) as refused:
        incr.analyze(table, metrics=[incr.mean("y")], **given)
    assert refused.value.code == "duplicate_units"
    assert "date=" not in refused.value.route


@pytest.mark.parametrize(
    "metric",
    [incr.mean("y", band=(1, 4)), incr.retention("y", band=(1, 4))],
    ids=["mean", "retention"],
)
def test_whole_clusters_with_a_band_are_told_to_add_up_the_days_of_the_window(metric):
    days = random_table().with_columns(shop=pl.col("unit"))
    design = incr.Randomized(cluster="shop", allocation={"c": 0.5, "t": 0.5})
    with pytest.raises(incr.Unsupported) as refused:
        incr.analyze(days, design=design, metrics=[metric], **KEYS)
    assert "without date= and band=" in refused.value.route
    assert "in the window added up" in refused.value.route
    # A retention has no band to drop: it is read as a conversion over those days.
    assert ("incr.conversion" in refused.value.route) == (metric.kind == "conversion")
