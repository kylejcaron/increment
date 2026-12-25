"""The warehouse path on in-process DuckDB: experiments, plain tables, refusals and time zones."""

import datetime as dt
import math
from functools import partial

import duckdb
import ibis
import incr
import polars as pl
import pytest

START, HOUR, UNITS = dt.datetime(2025, 1, 1), dt.timedelta(hours=1), range(48)
# Unit i sees arm "abc"[i % 3] in country i % 2 on day i % 12, then buys every 20 hours.
SEEN = {i: START + (i % 12) * 24 * HOUR + (i % 5) * HOUR for i in UNITS}
# Then: unit 0 again, 100 in two arms, 101 with a null arm, no unit, no time, before the start.
EXPOSURES = pl.DataFrame(
    {
        "user": [*UNITS, 0, 100, 100, 101, 101, None, 102, 103],
        "variant": [*("abc"[i % 3] for i in UNITS), "a", "a", "b", "c", None, "a", "b", "a"],
        "country": [*(("us", "de")[i % 2] for i in UNITS), *["fr"] * 8],
        "at": [*SEEN.values(), SEEN[0] + HOUR, *[START] * 5, None, START - HOUR],
    }
)
# One purchase lands on the exposure instant; units 0, 7, 14, ... and the unexposed 999 differ.
BUYS = [(i, k) for i in [*UNITS, 100, 999] for k in range(12) if (i + k) % 4 and i % 7]
PURCHASES = pl.DataFrame(
    {
        "user": [i for i, _ in BUYS],
        "amount": [float((7 * i + 13 * k) % 19) for i, k in BUYS],
        "at": [SEEN[i % 48] + (k - 3) * 20 * HOUR for i, k in BUYS],
    }
)
VISITS = pl.DataFrame(
    [{"user": i, "seen": SEEN[i] + j * 30 * HOUR} for i in UNITS for j in range(1 + i % 4)]
)
METRICS = [
    incr.mean("revenue", covariate="before"),
    incr.ratio("revenue", "orders"),
    incr.conversion("bought"),
    incr.mean("visits"),
]
COLUMNS = ["user", "variant", "country", "exposed_at", "exposure_day"]
COLUMNS += ["revenue", "before", "orders", "bought", "visits", "late"]


def load(zone=None, later=0):
    """The tables on a new connection, days later; with a zone, aware under that session zone."""
    con, moved = ibis.duckdb.connect(), pl.selectors.datetime().dt.offset_by(f"{later}d")
    if zone:
        con.raw_sql(f"SET TimeZone = '{zone}'")
        moved = moved.dt.replace_time_zone("UTC")
    frames = {"exposures": EXPOSURES, "purchases": PURCHASES, "visits": VISITS}
    return [con.create_table(name, frame.with_columns(moved)) for name, frame in frames.items()]


EXPOSED, BOUGHT, VISITED = load()


def declare(tables=(EXPOSED, BOUGHT, VISITED), **changes):
    """The reference experiment on three tables, with any argument changed."""
    exposures, purchases, visits = tables
    measures = {
        "revenue": incr.total(purchases, "amount", time="at", days=7),
        "before": incr.total(purchases, "amount", time="at", pre_days=7),
        "orders": incr.count(purchases, time="at", days=3),
        "bought": incr.occurred(purchases, time="at", days=3),
        "visits": incr.count(visits, time="seen"),
        "late": incr.total(purchases, "amount", time="at", days=60),
    }
    declared = {"unit": "user", "arm": "variant", "time": "at", "start": "2025-01-01"}
    declared |= {"end": dt.date(2025, 1, 12), "observed_through": "2025-01-15"}
    return incr.Experiment(**{"exposures": exposures, "measures": measures} | declared | changes)


EXPERIMENT = declare()
PER_UNIT = EXPERIMENT.units("country").to_polars()
FRAME = PER_UNIT.drop_nulls(["revenue"]).drop("late")
TABLE = ibis.duckdb.connect().create_table("units", FRAME)


def approx(rows):
    """Rows of to_dicts() to compare to 1e-9 relative."""
    close = pytest.approx
    return [{k: close(v, rel=1e-9) if type(v) is float else v for k, v in r.items()} for r in rows]


@pytest.mark.parametrize("by", [None, "country"])
def test_experiment_is_its_units_table_without_censored_units(by):
    options = {"control": "b", "metrics": METRICS, "by": by, "alternative": "less"}
    rows = incr.analyze(EXPERIMENT, **options).to_dicts("full")
    assert len(rows) == (16 if by else 8) and all(row["reason"] is None for row in rows)
    for metric in METRICS:
        complete = PER_UNIT.drop_nulls(metric.columns)
        want = incr.analyze(complete, arm="variant", **options | {"metrics": [metric]})
        got = [row for row in rows if row["metric"] == metric.name]
        assert got == approx(want.to_dicts("full"))


def test_units_table_columns_and_censoring():
    assert PER_UNIT.columns == COLUMNS
    assert list(EXPERIMENT.units().columns) == COLUMNS[:2] + COLUMNS[3:]
    assert named("self").units().columns[-1] == "self"
    assert PER_UNIT["user"].sort().to_list() == list(UNITS)
    assert PER_UNIT["revenue"].null_count() == 12 and PER_UNIT["late"].null_count() == 48
    assert PER_UNIT.select(pl.exclude("revenue", "late")).null_count().sum_horizontal().item() == 0


def test_enrolled_and_conflicting():
    summary = incr.summarize(EXPERIMENT, metrics=METRICS, by="country")
    assert summary.arms == ("a", "b", "c") and summary.segments == ("de", "us")
    assert summary.enrolled == {(s, a): 8 for s in ("de", "us") for a in "abc"}
    assert summary.conflicting == 2
    complete = [moments.n for key, moments in summary.moments.items() if key[0] == "revenue"]
    assert complete == [4, 8, 4, 8, 4, 8] and len(summary.moments) == 24
    overall = incr.summarize(EXPERIMENT, metrics=METRICS[2:])
    assert overall.enrolled == {(None, a): 16 for a in "abc"} and overall.conflicting == 2
    for data in (TABLE, PER_UNIT):
        plain = incr.summarize(data, arm="variant", metrics=METRICS[2:])
        assert plain.enrolled is None and plain.conflicting is None


def test_metric_with_every_unit_censored():
    result = incr.analyze(EXPERIMENT, control="a", metrics=[incr.mean("late"), METRICS[2]])
    rows = [(row.metric, row.n_control, row.n_treatment, row.reason) for row in result]
    assert rows == [("late", 0, 0, "too_few_units")] * 2 + [("bought", 16, 16, None)] * 2


def test_memtable_exposures_with_warehouse_events():
    mixed = declare([ibis.memtable(EXPOSURES), BOUGHT, VISITED])
    want = incr.analyze(EXPERIMENT, control="a", metrics=METRICS).to_dicts("full")
    assert incr.analyze(mixed, control="a", metrics=METRICS).to_dicts("full") == approx(want)


def test_warehouse_error_is_not_a_refusal():
    tables = load()
    experiment = declare(tables)
    tables[1].get_backend().drop_table("purchases")
    with pytest.raises(duckdb.Error):
        incr.summarize(experiment, metrics=METRICS)


@pytest.mark.parametrize("later", [0, 182])  # January, then July
@pytest.mark.parametrize("zone", ["Asia/Kolkata", "America/Los_Angeles", "Europe/London"])
def test_aware_columns_under_a_session_zone_are_their_naive_utc_twins(zone, later):
    days = {"start": "2024-12-31", "end": "2025-01-11", "observed_through": "2025-01-15"}
    days = {key: dt.date.fromisoformat(day) + later * 24 * HOUR for key, day in days.items()}
    naive, aware = (
        declare(load(z, later), utc_offset=-9.5, **days).units("country").to_polars()
        for z in (None, zone)
    )
    assert naive.sort("user").equals(aware.sort("user")) and len(naive) == 49
    assert naive.schema["exposed_at"] == pl.Datetime("us")
    assert naive["exposure_day"].min() == days["start"]


def changed(column, value, frame=FRAME):
    """The complete units with one column's first value replaced."""
    return frame.with_columns(pl.Series(column, [value, *frame[column][1:]], strict=False))


ONE, FAR = {"metrics": METRICS[:1]}, FRAME.with_columns(pl.col("revenue") + 1e9)
LARGE = (pl.col("country") == "us") | (pl.col("variant") == "c")  # one segment, and one arm
WIDE = FRAME.with_columns(pl.col("revenue") * pl.when(LARGE).then(1e7).otherwise(1.0))
TABLES = [
    # the per-unit data, then the arguments
    (FAR, {"metrics": METRICS, "by": "country", "unit": "user"}),
    (WIDE, {"metrics": METRICS[:2], "by": "country"}),
    (FRAME, ONE | {"unit": 0}),
    (FRAME, {"metrics": [incr.mean("absent")]}),
    (FRAME, ONE | {"arm": "absent"}),
    (FRAME, ONE | {"by": "absent"}),
    (FRAME, ONE | {"unit": "absent"}),
    (FRAME, ONE | {"by": "variant"}),
    (FRAME, ONE | {"arm": None}),
    (FRAME, {"metrics": [incr.mean("country")]}),
    (changed("revenue", None), ONE),
    (changed("before", math.nan), ONE),
    (changed("revenue", math.inf), ONE),
    (changed("variant", None, FRAME.filter(variant="a")), ONE),
    (changed("country", None), ONE | {"by": "country"}),
    (changed("before", math.nan), {"metrics": METRICS[2:], "by": "before"}),
    (FRAME, {"metrics": [incr.conversion("orders")]}),
    (changed("user", 1), ONE | {"unit": "user"}),
    (changed("user", None), ONE | {"unit": "user"}),
    (FRAME.filter(variant="a"), ONE),
    (FRAME.clear(), ONE),
]


def outcome(data, arguments):
    """The rows of an analysis, or the class, code and field of its refusal."""
    try:
        return incr.analyze(data, **{"arm": "variant", "control": "a"} | arguments).to_dicts("full")
    except incr.IncrError as refusal:
        return type(refusal), refusal.code, refusal.field


@pytest.mark.parametrize("frame, arguments", TABLES)
def test_table_is_the_same_data_as_a_dataframe(frame, arguments):
    want = outcome(frame, arguments)
    got = outcome(ibis.duckdb.connect().create_table("units", frame), arguments)
    assert got == (approx(want) if isinstance(want, list) else want)


count = partial(incr.count, time="at")
summarize = partial(incr.summarize, EXPERIMENT, metrics=METRICS)
UNBOUND = [ibis.table(table.schema(), name="nowhere") for table in (EXPOSED, BOUGHT, VISITED)]
ELSEWHERE, DAYS, EVE = [EXPOSED, *load()[1:]], EXPOSED.rename(exposure_day="country"), "2024-12-31"
KINDS = {"unsupported": incr.Unsupported, "out_of_range": incr.OutOfRange}
KINDS |= {"not_numeric": incr.InvalidData}


def named(name, events=BOUGHT):
    """The reference experiment with one measure, of this name."""
    return declare(measures={name: count(events)})


REFUSALS = [
    # code, field, call
    ("unsupported", "exposures", lambda: declare(exposures=EXPOSURES)),
    ("unsupported", "events", lambda: count(PURCHASES)),
    (
        "unsupported",
        "data",
        lambda: incr.summarize(declare(UNBOUND), metrics=METRICS),
    ),
    ("unknown_column", "unit", lambda: declare(unit="absent")),
    ("unknown_column", "arm", lambda: declare(arm="absent")),
    ("unknown_column", "time", lambda: declare(time="absent")),
    ("unknown_column", "time", lambda: count(BOUGHT, time="absent")),
    ("unknown_column", "column", lambda: incr.total(BOUGHT, "absent", time="at")),
    ("unknown_column", "unit", lambda: declare(unit="country")),
    ("unknown_column", "by", lambda: EXPERIMENT.units("absent")),
    ("unknown_column", "metrics", lambda: summarize(metrics=[incr.mean("amount")])),
    ("invalid_option", "column", lambda: incr.total(BOUGHT, BOUGHT.amount, time="at")),
    ("invalid_option", "unit", lambda: declare(unit=EXPOSED.user)),
    ("invalid_option", "by", lambda: summarize(by=EXPOSED.country)),
    ("invalid_option", "by", lambda: EXPERIMENT.units("user")),
    ("invalid_option", "by", lambda: declare(exposures=DAYS).units("exposure_day")),
    ("invalid_option", "arm", lambda: declare(arm="user")),
    ("invalid_option", "measures", lambda: declare(ELSEWHERE)),
    ("invalid_option", "time", lambda: declare(time="country")),
    ("invalid_option", "time", lambda: count(BOUGHT, time="amount")),
    ("invalid_option", "days", lambda: count(BOUGHT, days=1.5)),
    ("invalid_option", "days", lambda: count(BOUGHT, days=True)),
    ("invalid_option", "days", lambda: count(BOUGHT, days=2**70)),
    ("invalid_option", "pre_days", lambda: count(BOUGHT, pre_days=0)),
    ("invalid_option", "pre_days", lambda: count(BOUGHT, days=1, pre_days=1)),
    ("invalid_option", "end", lambda: declare(end=EVE)),
    ("invalid_option", "observed_through", lambda: declare(observed_through=EVE, end=None)),
    ("invalid_option", "start", lambda: declare(start=START)),
    ("invalid_option", "end", lambda: declare(end="12/01/2025")),
    ("invalid_option", "utc_offset", lambda: declare(utc_offset=0.1)),
    ("invalid_option", "utc_offset", lambda: declare(utc_offset=True)),
    ("invalid_option", "start", lambda: declare(start="20250101")),
    ("out_of_range", "utc_offset", lambda: declare(utc_offset=14.25)),
    ("invalid_option", "measures", lambda: declare(measures={})),
    ("invalid_option", "measures", lambda: named("user")),
    ("invalid_option", "measures", lambda: named("variant")),
    ("invalid_option", "measures", lambda: named("exposed_at")),
    ("invalid_option", "measures", lambda: named("exposure_day")),
    ("invalid_option", "measures", lambda: named("n", BOUGHT.cast({"user": "string"}))),
    ("invalid_option", "by", lambda: named("country").units("country")),
    ("invalid_option", "by", lambda: summarize(by="variant")),
    ("invalid_option", "arm", lambda: summarize(arm="variant")),
    ("invalid_option", "unit", lambda: summarize(unit="user")),
    ("invalid_option", "arm", lambda: incr.summarize(TABLE, metrics=METRICS)),
    ("invalid_option", "metrics", lambda: summarize(metrics=["revenue"])),
    ("duplicate_metric_name", "metrics", lambda: summarize(metrics=METRICS * 2)),
    ("not_numeric", "country", lambda: incr.total(EXPOSED, "country", time="at")),
]


@pytest.mark.parametrize("code, field, call", REFUSALS)
def test_declaration_refusal(code, field, call):
    with pytest.raises(incr.IncrError) as refusal:
        call()
    error = refusal.value
    assert (type(error), error.code) == (KINDS.get(code, incr.InvalidArgument), code)
    assert error.field == field and error.route and error.reason and error.allowed
    assert (code, field) != ("unknown_column", "metrics") or list(error.allowed) == COLUMNS[5:]
