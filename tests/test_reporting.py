"""MetricTrends facade: calendar metric trends from definitions. DuckDB in-memory."""

import datetime as dt
import math
from decimal import Decimal
from fractions import Fraction
from typing import Any, cast

import ibis
import pyarrow as pa
import pytest
import yaml
from pydantic import ValidationError

import increment
from increment.errors import InvalidRequestError
from increment.estimators import CapabilityError, MetricTrends
from increment.semantics.models import Definitions
from tests._unit_boundary import backend_fixture

DEFS = {
    "fact_sources": [
        {
            "name": "events",
            "sql": "SELECT * FROM raw_events",
            "timestamp_column": "ts",
            "entities": ["user_id"],
            "facts": [
                {"name": "page_view", "column": None},
                {"name": "purchase", "column": "revenue"},
                {"name": "refund", "column": "revenue"},  # never occurs in ROWS
            ],
            "properties": [{"name": "country", "column": "country_code", "dtype": "string"}],
        },
        {
            "name": "orders_only",
            "sql": "SELECT * FROM raw_orders",
            "timestamp_column": "ts",
            "entities": ["user_id"],
            "facts": [{"name": "order", "column": "amount"}],
            "properties": [{"name": "channel", "column": "channel", "dtype": "string"}],
        },
    ],
    "metrics": [
        {"type": "conversion", "name": "purchase_rate", "entity": "user_id", "fact": "purchase"},
        {
            "type": "mean",
            "name": "revenue",
            "entity": "user_id",
            "fact": "purchase",
            "aggregation": "sum",
        },
        {"type": "total", "name": "total_revenue", "fact": "purchase", "aggregation": "sum"},
        {"type": "total", "name": "refund_total", "fact": "refund", "aggregation": "sum"},
        {"type": "active", "name": "wau", "entity": "user_id", "fact": "page_view"},
        {
            "type": "retention",
            "name": "d7",
            "entity": "user_id",
            "fact": "page_view",
            "threshold_days": [7, 14],
        },
        {"type": "conversion", "name": "order_rate", "entity": "user_id", "fact": "order"},
        {
            "type": "conversion",
            "name": "web_order_rate",
            "entity": "user_id",
            "fact": "order",
            "filters": [{"property": "channel", "op": "equals", "values": ["web"]}],
        },
        {
            "type": "ratio",
            "name": "rev_per_order",
            "entity": "user_id",
            "numerator": {"fact": "purchase", "aggregation": "sum"},
            "denominator": {"fact": "order", "aggregation": "count"},
        },
        {
            "type": "ratio",
            "name": "refund_ratio",
            "entity": "user_id",
            "numerator": {"fact": "refund", "aggregation": "sum"},
            "denominator": {"fact": "purchase", "aggregation": "count"},
        },
    ],
}

ROWS = [
    {
        "user_id": "u1",
        "ts": dt.datetime(2026, 1, 5, 10),
        "event": "purchase",
        "revenue": 10.0,
        "country_code": "US",
    },
    {
        "user_id": "u1",
        "ts": dt.datetime(2026, 1, 6, 11),
        "event": "page_view",
        "revenue": None,
        "country_code": "US",
    },
    {
        "user_id": "u2",
        "ts": dt.datetime(2026, 1, 7, 9),
        "event": "page_view",
        "revenue": None,
        "country_code": "DE",
    },
    {
        "user_id": "u2",
        "ts": dt.datetime(2026, 1, 13, 9),
        "event": "purchase",
        "revenue": 4.0,
        "country_code": "DE",
    },
]

# Orders lag: latest order event is Jan 11 - one week behind the events
# source. u3 orders but never purchases (cross-source population case).
ORDER_ROWS = [
    {
        "user_id": "u1",
        "ts": dt.datetime(2026, 1, 5, 10),
        "event": "order",
        "amount": 10.0,
        "channel": "web",
    },
    {
        "user_id": "u3",
        "ts": dt.datetime(2026, 1, 11, 9),
        "event": "order",
        "amount": 3.0,
        "channel": "store",
    },
]


@backend_fixture()
def report():
    con = ibis.duckdb.connect()
    con.create_table("raw_events", ibis.memtable(ROWS))
    con.create_table("raw_orders", ibis.memtable(ORDER_ROWS))
    return MetricTrends.from_definitions(Definitions.model_validate(DEFS), con)


def _gap_trends(rows: list[dict[str, Any]]) -> MetricTrends:
    con = ibis.duckdb.connect()
    con.create_table("raw_events", ibis.memtable(rows))
    con.create_table("raw_orders", ibis.memtable(ORDER_ROWS))
    return MetricTrends.from_definitions(Definitions.model_validate(DEFS), con)


def _purchase(ts: dt.datetime, revenue: float | None, *, user: str = "u1") -> dict[str, Any]:
    return {
        "user_id": user,
        "ts": ts,
        "event": "purchase",
        "revenue": revenue,
        "country_code": "US",
    }


@pytest.mark.integration
def test_metric_trends_is_the_root_trend_entry_point(report):
    frame = report.metric("purchase_rate", **KW).to_frame(backend="pandas")
    week = frame[frame.period == dt.date(2026, 1, 5)].iloc[0]

    assert isinstance(report, MetricTrends)
    assert week.n == 2
    assert week.value == pytest.approx(0.5)
    assert hasattr(increment, "Report") is False


@backend_fixture()
def recorded_report(monkeypatch):
    con = ibis.duckdb.connect()
    con.create_table("raw_events", ibis.memtable(ROWS))
    con.create_table("raw_orders", ibis.memtable(ORDER_ROWS))
    report = MetricTrends.from_definitions(Definitions.model_validate(DEFS), con)
    executed = []
    original_execute = con.execute

    def record_execute(expression, *args, **kwargs):
        executed.append(ibis.to_sql(expression))
        return original_execute(expression, *args, **kwargs)

    monkeypatch.setattr(con, "execute", record_execute)
    return report, executed


@pytest.mark.integration
@pytest.mark.parametrize("source_order", [("profile", "events"), ("events", "profile")])
def test_report_fact_resolution_ignores_property_source_order(source_order):
    sources = {
        "profile": {
            "name": "profile",
            "sql": "SELECT * FROM raw_profile",
            "timestamp_column": "ts",
            "entities": ["user_id"],
            "facts": [{"name": "profile_event", "column": None}],
            "properties": [{"name": "purchase", "column": "purchase", "as_of": "static"}],
        },
        "events": {
            "name": "events",
            "sql": "SELECT * FROM raw_purchase_events",
            "timestamp_column": "ts",
            "entities": ["user_id"],
            "facts": [
                {"name": "page_view", "column": None},
                {"name": "purchase", "column": None},
            ],
        },
    }
    definitions = Definitions.model_validate(
        {
            "fact_sources": [sources[name] for name in source_order],
            "metrics": [
                {
                    "type": "conversion",
                    "name": "purchase_rate",
                    "entity": "user_id",
                    "fact": "purchase",
                }
            ],
        }
    )
    con = ibis.duckdb.connect()
    try:
        con.create_table(
            "raw_profile",
            ibis.memtable(
                [
                    {"user_id": "u1", "ts": dt.datetime(2026, 1, 5), "purchase": "profile"},
                ]
            ),
        )
        con.create_table(
            "raw_purchase_events",
            ibis.memtable(
                [
                    {"user_id": "u1", "ts": dt.datetime(2026, 1, 5), "event": "purchase"},
                    {"user_id": "u2", "ts": dt.datetime(2026, 1, 6), "event": "page_view"},
                ]
            ),
        )
        frame = (
            MetricTrends.from_definitions(definitions, con)
            .metric("purchase_rate", **KW)
            .to_frame(backend="pandas")
        )
        week = frame[frame.period == dt.date(2026, 1, 5)].iloc[0]
        assert week.n == 2
        assert week.value == pytest.approx(0.5)
    finally:
        con.disconnect()


@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO t VALUES (1)",
        "WITH changed AS (INSERT INTO t VALUES (1) RETURNING *) SELECT * FROM changed",
    ],
)
def test_programmatic_definitions_reject_writes_before_query(sql: str):
    con = _SpyConnection()
    defs = Definitions.model_validate(
        {
            **DEFS,
            "fact_sources": [{**DEFS["fact_sources"][0], "sql": sql}, *DEFS["fact_sources"][1:]],
        }
    )

    with pytest.raises(InvalidRequestError) as raised:
        MetricTrends.from_definitions(defs, con)  # ty: ignore[invalid-argument-type]
    assert raised.value.code == "definition.sql.not_read_only"
    assert con.sql_calls == []


def test_direct_metric_trends_rejects_write_fact_source_before_query():
    con = _SpyConnection()
    defs = Definitions.model_validate(
        {
            **DEFS,
            "fact_sources": [
                {**DEFS["fact_sources"][0], "sql": "INSERT INTO t VALUES (1)"},
                *DEFS["fact_sources"][1:],
            ],
        }
    )

    with pytest.raises(InvalidRequestError) as raised:
        MetricTrends(defs, con)  # ty: ignore[invalid-argument-type]
    assert raised.value.code == "definition.sql.not_read_only"
    assert con.sql_calls == []


class _RecordingConnection:
    name = "duckdb"

    def __init__(self, con):
        self.connection = con
        self.sql_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def sql(self, *args: object, **kwargs: object):
        self.sql_calls.append((args, kwargs))
        return self.connection.sql(*args, **kwargs)


@pytest.mark.integration
def test_report_uses_definitions_snapshot_after_caller_mutation():
    con = ibis.duckdb.connect()
    con.create_table("raw_events", ibis.memtable(ROWS))
    con.create_table("raw_orders", ibis.memtable(ORDER_ROWS))
    recording_con = _RecordingConnection(con)
    defs = Definitions.model_validate(DEFS)
    report = MetricTrends(defs, recording_con)  # ty: ignore[invalid-argument-type]

    # The declaration layer is frozen, so a caller cannot rewrite the SQL it
    # already handed over -- a stronger guarantee than snapshotting a mutable
    # object. The report must still be unaffected either way.
    with pytest.raises(ValidationError):
        defs.fact_sources[0].sql = "INSERT INTO raw_events VALUES (1)"  # ty: ignore[invalid-assignment]

    trend = report.metric("purchase_rate", **KW)
    assert len(trend.to_frame()) == 2
    assert defs.fact_sources[0].sql == DEFS["fact_sources"][0]["sql"]
    assert all("INSERT" not in str(args[0]).upper() for args, _ in recording_con.sql_calls)


@pytest.mark.integration
def test_programmatic_select_definitions_execute():
    con = ibis.duckdb.connect()
    con.create_table("raw_events", ibis.memtable(ROWS))
    con.create_table("raw_orders", ibis.memtable(ORDER_ROWS))

    trend = MetricTrends.from_definitions(Definitions.model_validate(DEFS), con).metric(
        "purchase_rate", **KW
    )
    assert len(trend.to_frame()) == 2


@pytest.mark.integration
def test_report_snapshots_immutable_allocation_definitions():
    from copy import deepcopy

    raw: dict[str, Any] = deepcopy(DEFS)
    raw["exposures"] = [{"name": "assignment", "sql": "SELECT 1"}]
    raw["experiments"] = [
        {
            "name": "pilot",
            "exposure": "assignment",
            "unit": "user_id",
            "start": "2026-01-01",
            "control_group": "C",
            "allocation": {"C": 1, "T": 1},
            "plan": {},
        }
    ]
    definitions = Definitions.model_validate(raw)
    con = ibis.duckdb.connect()
    try:
        con.create_table("raw_events", ibis.memtable(ROWS))
        con.create_table("raw_orders", ibis.memtable(ORDER_ROWS))
        report = MetricTrends.from_definitions(definitions, con)
        expected = (
            report.metric("total_revenue", **KW).to_frame(backend="pandas").sort_values("period")
        )

        raw["experiments"][0]["allocation"]["T"] = 9
        raw["fact_sources"][0]["sql"] = "SELECT * FROM nonexistent_events"
        raw["metrics"][2]["aggregation"] = "count"
        actual = (
            report.metric("total_revenue", **KW).to_frame(backend="pandas").sort_values("period")
        )
        assert actual["value"].tolist() == expected["value"].tolist()
        assert actual["value"].tolist() == pytest.approx([10.0, 4.0])
        allocation = definitions.experiments[0].allocation
        assert allocation is not None
        with pytest.raises(TypeError):
            allocation["T"] = 9  # ty: ignore[invalid-assignment]
    finally:
        con.disconnect()


@pytest.mark.integration
@pytest.mark.filterwarnings(
    r"ignore:metric .* has window_days=None \(variable per-unit window\); specify window_days if a fixed window is intended:UserWarning"
)
def test_file_definitions_still_load_and_execute(tmp_path):
    path = tmp_path / "definitions.yaml"
    path.write_text(yaml.safe_dump(DEFS))
    con = ibis.duckdb.connect()
    con.create_table("raw_events", ibis.memtable(ROWS))
    con.create_table("raw_orders", ibis.memtable(ORDER_ROWS))

    trend = MetricTrends.from_definitions(path, con).metric("purchase_rate", **KW)
    assert len(trend.to_frame()) == 2


class _SpyConnection:
    name = "snowflake"

    def __init__(self):
        self.sql_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def sql(self, *args: object, **kwargs: object):
        self.sql_calls.append((args, kwargs))
        return object()


@pytest.mark.integration
@pytest.mark.parametrize(
    ("population", "expected_code"),
    [
        ("SELECT 1; DROP TABLE victim", "definition.sql.statement_count"),
        ("DELETE FROM victim", "definition.sql.not_read_only"),
        ("INSERT INTO victim VALUES (1)", "definition.sql.not_read_only"),
        ("UPDATE victim SET value = 1", "definition.sql.not_read_only"),
        ("CREATE TABLE victim (value INTEGER)", "definition.sql.not_read_only"),
        ("ALTER TABLE victim ADD COLUMN value INTEGER", "definition.sql.not_read_only"),
        ("DROP TABLE victim", "definition.sql.not_read_only"),
        ("SELECT * INTO victim FROM source", "definition.sql.not_read_only"),
        ("SELECT * FROM source FOR UPDATE", "definition.sql.not_read_only"),
        ("SELECT * FROM source WITH (UPDLOCK)", "definition.sql.not_read_only"),
    ],
)
def test_report_rejects_population_before_con_sql(population: str, expected_code: str):
    con = ibis.duckdb.connect()
    con.create_table("raw_events", ibis.memtable(ROWS))
    con.create_table("raw_orders", ibis.memtable(ORDER_ROWS))
    recording = _RecordingConnection(con)
    report = MetricTrends(Definitions.model_validate(DEFS), recording)  # ty: ignore[invalid-argument-type]

    with pytest.raises(InvalidRequestError) as raised:
        report.metric("purchase_rate", population=population, **KW)
    assert raised.value.code == expected_code
    # The refused population never reached the warehouse at all.
    assert all(str(args[0]) != population for args, _ in recording.sql_calls)


class _DialectStandInConnection:
    """A snowflake-named connection that stands in for the population query."""

    name = "snowflake"

    def __init__(self, con, population: str) -> None:
        self.inner = con
        self._population = population
        self.sql_calls: list[str] = []

    def sql(self, query: str, *args: object, **kwargs: object):
        self.sql_calls.append(query)
        if query == self._population:
            return ibis.memtable({"unit_id": ["u1", "u2"]})
        return self.inner.sql(query, *args, **kwargs)


@pytest.mark.integration
def test_report_population_validation_uses_backend_dialect():
    con = ibis.duckdb.connect()
    con.create_table("raw_events", ibis.memtable(ROWS))
    con.create_table("raw_orders", ibis.memtable(ORDER_ROWS))
    population = "SELECT payload:user.id::string AS uid FROM raw_events"

    defs = Definitions.model_validate(DEFS)
    snowflake = _DialectStandInConnection(con, population)
    scoped = MetricTrends(defs, snowflake).metric(  # ty: ignore[invalid-argument-type]
        "purchase_rate", population=population, **KW
    )
    assert scoped.denominator == "population"
    assert population in snowflake.sql_calls

    # The same population is refused where no declared dialect can parse it.
    elsewhere = MetricTrends(defs, _RecordingConnection(con))  # ty: ignore[invalid-argument-type]
    with pytest.raises(InvalidRequestError) as raised:
        elsewhere.metric("purchase_rate", population=population, **KW)
    assert raised.value.code == "definition.sql.parse"


@pytest.mark.integration
def test_completeness_horizon_scoped_to_metrics_own_fact():
    # A fresher sibling fact on the same source (page_view, Jan 20) must not
    # mask the metric's own fact (purchase, last event Jan 13) still being incomplete.
    lagging_rows = [
        *ROWS,
        {
            "user_id": "u1",
            "ts": dt.datetime(2026, 1, 20, 9),
            "event": "page_view",
            "revenue": None,
            "country_code": "US",
        },
    ]
    con = ibis.duckdb.connect()
    con.create_table("raw_events", ibis.memtable(lagging_rows))
    con.create_table("raw_orders", ibis.memtable(ORDER_ROWS))
    report = MetricTrends.from_definitions(Definitions.model_validate(DEFS), con)
    frame = report.metric(
        "revenue", grain="week", start=dt.date(2026, 1, 5), end=dt.date(2026, 1, 25)
    ).to_frame(backend="pandas")
    # Week 1 (Jan 5-11): fully within purchase's horizon (Jan 13) - complete.
    wk1 = frame[frame.period == dt.date(2026, 1, 5)].iloc[0]
    assert bool(wk1.period_complete)
    # Week 2 (Jan 12-18): purchase's own horizon (Jan 13) doesn't cover the
    # full week - must be incomplete, regardless of the fresher page_view.
    wk2 = frame[frame.period == dt.date(2026, 1, 12)].iloc[0]
    assert not bool(wk2.period_complete)


@pytest.mark.integration
def test_report_bucketing_is_session_timezone_independent():
    """A TIMESTAMPTZ event must bucket to the same calendar day and the
    same completeness horizon regardless of the warehouse session
    timezone - the declared day boundary decides the day, never `SET
    TimeZone`. Mirrors test_total_period_values_tz_aware_is_session_
    timezone_independent (tests/query/test_report_builders.py) but
    exercises the full MetricTrends facade, including MetricTrends._build's own
    ts.max() horizon computation - the report/calendar path's other
    session-dependent cast site."""
    defs = {
        "fact_sources": [
            {
                "name": "tz_source",
                "sql": "SELECT * FROM tz_events",
                "timestamp_column": "ts",
                "entities": ["unit_id"],
                "facts": [{"name": "purchase", "column": "revenue"}],
            },
        ],
        "metrics": [
            {"type": "total", "name": "rev", "fact": "purchase", "aggregation": "sum"},
        ],
    }
    results = {}
    for session_tz in ("UTC", "America/Los_Angeles"):
        con = ibis.duckdb.connect()
        con.raw_sql(f"SET TimeZone='{session_tz}'")
        con.raw_sql(
            "CREATE TABLE tz_events (unit_id VARCHAR, ts TIMESTAMPTZ, "
            "event VARCHAR, revenue DOUBLE)"
        )
        con.raw_sql(
            "INSERT INTO tz_events VALUES ('u1', '2025-01-02 00:30:00+00', 'purchase', 10.0)"
        )
        tz_report = MetricTrends.from_definitions(Definitions.model_validate(defs), con)
        # No explicit end=: the completeness horizon falls back to
        # tbl.ts.max() - the exact bug site. A session-dependent bucketing
        # there changes which periods the dense spine even covers.
        frame = tz_report.metric("rev", grain="day", start=dt.date(2025, 1, 1)).to_frame(
            backend="pandas"
        )
        results[session_tz] = dict(zip(frame.period, frame.value, strict=True))
    assert results["UTC"] == results["America/Los_Angeles"]
    assert results["UTC"][dt.date(2025, 1, 2)] == 10.0


@pytest.mark.integration
def test_report_buckets_by_the_declared_day_boundary_not_utc():
    """A definitions-level ``day_boundary`` must decide the calendar day on the
    report/calendar path. The sibling session-timezone test runs at the default
    UTC boundary, so every ``day_boundary_offset`` argument could be deleted and
    it would still pass; this one fails if the offset stops being threaded.

    The event is 2025-01-02 00:30 UTC, which is 2025-01-01 19:30 at UTC-05:00 --
    a different calendar day, so the two boundaries cannot agree."""
    defs = {
        "day_boundary": "UTC-05:00",
        "fact_sources": [
            {
                "name": "tz_source",
                "sql": "SELECT * FROM tz_events",
                "timestamp_column": "ts",
                "entities": ["unit_id"],
                "facts": [{"name": "purchase", "column": "revenue"}],
            },
        ],
        "metrics": [
            {"type": "total", "name": "rev", "fact": "purchase", "aggregation": "sum"},
        ],
    }
    con = ibis.duckdb.connect()
    con.raw_sql(
        "CREATE TABLE tz_events (unit_id VARCHAR, ts TIMESTAMPTZ, event VARCHAR, revenue DOUBLE)"
    )
    con.raw_sql("INSERT INTO tz_events VALUES ('u1', '2025-01-02 00:30:00+00', 'purchase', 10.0)")
    report = MetricTrends.from_definitions(Definitions.model_validate(defs), con)
    frame = report.metric("rev", grain="day", start=dt.date(2025, 1, 1)).to_frame(backend="pandas")
    values = dict(zip(frame.period, frame.value, strict=True))
    assert values[dt.date(2025, 1, 1)] == 10.0
    assert max(values) == dt.date(2025, 1, 1)
    assert values.get(dt.date(2025, 1, 2), 0.0) == 0.0


@pytest.mark.integration
def test_zero_row_fact_horizon_with_explicit_end_never_complete(report):
    # 'refund' has zero rows anywhere; its fact-scoped max(ts) is SQL NULL.
    # With an explicit end=, every period must be incomplete, never NULL/crash.
    frame = report.metric(
        "refund_total", grain="week", start=dt.date(2026, 1, 5), end=dt.date(2026, 1, 18)
    ).to_frame(backend="pandas")
    assert len(frame) > 0
    assert (frame.period_complete == False).all()  # noqa: E712 - not NULL/NaN
    assert (frame.value == 0.0).all()  # zero-fill: no refund events anywhere


@pytest.mark.integration
def test_zero_row_fact_horizon_with_default_end_empty_frame(report):
    # No end= given: edge falls back to horizon. A zero-row fact's sentinel
    # horizon (start - 1 day) precedes the spine entirely -> clean empty frame.
    frame = report.metric("refund_total", grain="week", start=dt.date(2026, 1, 5)).to_frame(
        backend="pandas"
    )
    assert len(frame) == 0


@pytest.mark.integration
@pytest.mark.parametrize("grain", ["day", "week", "month"])
@pytest.mark.parametrize("span", [3652, 3653, 3654])
def test_default_report_horizon_capacity(grain, span):
    start = dt.date(2000, 1, 1)
    last = start + dt.timedelta(days=span - 1)
    definitions = Definitions.model_validate(
        {
            "fact_sources": [
                {
                    "name": "events",
                    "sql": "SELECT * FROM horizon_events",
                    "timestamp_column": "ts",
                    "entities": ["unit_id"],
                    "facts": [{"name": "purchase", "column": "amount"}],
                }
            ],
            "metrics": [
                {"type": "total", "name": "revenue", "fact": "purchase", "aggregation": "sum"},
                {
                    "type": "mean",
                    "name": "calendar_average",
                    "entity": "unit_id",
                    "fact": "purchase",
                    "aggregation": "avg_calendar_day",
                },
            ],
        }
    )
    con = ibis.duckdb.connect()
    try:
        con.create_table(
            "horizon_events",
            ibis.memtable(
                [
                    {
                        "unit_id": "u1",
                        "ts": dt.datetime.combine(start, dt.time(12)),
                        "event": "purchase",
                        "amount": 2.0,
                    },
                    {
                        "unit_id": "u2",
                        "ts": dt.datetime.combine(last, dt.time(12)),
                        "event": "purchase",
                        "amount": 7.0,
                    },
                ]
            ),
        )
        report = MetricTrends.from_definitions(definitions, con)
        if span > 3653:
            with pytest.raises(CapabilityError) as raised:
                report.metric("revenue", grain=grain, start=start).to_table().execute()
            assert raised.value.code == "query.calendar.range"
            assert dict(raised.value.context) == {
                "start": start,
                "end_edge": last,
                "span": span,
            }
            with pytest.raises(TypeError):
                cast(dict[str, object], raised.value.context)["span"] = 1
        else:
            default_trend = report.metric("revenue", grain=grain, start=start)
            assert default_trend.end is None
            assert default_trend.sql()
            default = default_trend.to_frame()
            assert len(default_trend.to_table().execute()) == len(default)
            assert len(default_trend.to_frame("polars")) == len(default)
            assert default_trend.to_frame("pyarrow").num_rows == len(default)
            explicit = report.metric("revenue", grain=grain, start=start, end=last).to_frame(
                backend="pandas"
            )
            columns = ["period", "period_complete", "n", "value", "ci_lb", "ci_ub"]
            from pandas.testing import assert_frame_equal

            assert_frame_equal(
                default.sort_values("period")[columns].reset_index(drop=True),
                explicit.sort_values("period")[columns].reset_index(drop=True),
                check_exact=False,
                rtol=1e-12,
                atol=1e-12,
            )
            assert default["value"].sum() == pytest.approx(9.0)
            con.create_table("report_units", ibis.memtable({"unit_id": ["u1", "u2"]}))
            population = con.table("report_units")
            average = report.metric(
                "calendar_average", grain=grain, start=start, population=population
            ).to_frame(backend="pandas")
            for row in average.itertuples():
                period = row.period.date() if isinstance(row.period, dt.datetime) else row.period
                if grain == "day":
                    period_end = period
                elif grain == "week":
                    period_end = period + dt.timedelta(days=6)
                else:
                    next_month = (period.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
                    period_end = next_month - dt.timedelta(days=1)
                low, high = max(period, start), min(period_end, last)
                days = (high - low).days + 1
                amount = 2.0 if low <= start <= high else 0.0
                amount += 7.0 if low <= last <= high else 0.0
                assert row.n == 2
                assert row.value == pytest.approx(amount / (2 * days), rel=1e-12, abs=1e-12)
    finally:
        con.disconnect()


@pytest.mark.integration
def test_default_horizons_are_selected_per_metric_and_frozen():
    start = dt.date(2000, 1, 1)
    definitions = Definitions.model_validate(
        {
            "fact_sources": [
                {
                    "name": "events",
                    "sql": "SELECT * FROM scoped_horizon_events",
                    "timestamp_column": "ts",
                    "entities": ["unit_id"],
                    "facts": [
                        {"name": name, "column": "amount"}
                        for name in ("purchase", "numerator", "denominator", "unrelated")
                    ],
                }
            ],
            "metrics": [
                {"type": "total", "name": "fresh", "fact": "purchase", "aggregation": "sum"},
                {
                    "type": "ratio",
                    "name": "ratio",
                    "entity": "unit_id",
                    "numerator": {"fact": "numerator", "aggregation": "sum"},
                    "denominator": {"fact": "denominator", "aggregation": "sum"},
                },
            ],
        }
    )
    con = ibis.duckdb.connect()
    try:
        con.create_table(
            "scoped_horizon_events",
            ibis.memtable(
                [
                    {
                        "unit_id": "u1",
                        "ts": dt.datetime(2000, 1, 10, 12),
                        "event": "purchase",
                        "amount": 5.0,
                    },
                    {
                        "unit_id": "u1",
                        "ts": dt.datetime(2000, 1, 15, 12),
                        "event": "numerator",
                        "amount": 8.0,
                    },
                    {
                        "unit_id": "u1",
                        "ts": dt.datetime(2000, 2, 1, 12),
                        "event": "numerator",
                        "amount": 8.0,
                    },
                    {
                        "unit_id": "u1",
                        "ts": dt.datetime(2000, 1, 15, 12),
                        "event": "denominator",
                        "amount": 4.0,
                    },
                    {
                        "unit_id": "u1",
                        "ts": dt.datetime(2020, 1, 1, 12),
                        "event": "unrelated",
                        "amount": 100.0,
                    },
                ]
            ),
        )
        report = MetricTrends.from_definitions(definitions, con)
        trends = report.metrics(["fresh", "ratio"], grain="day", start=start)
        assert trends["fresh"].end is None
        assert trends["ratio"].end is None
        fresh = trends["fresh"].to_frame(backend="pandas")
        ratio = trends["ratio"].to_frame(backend="pandas")
        assert max(fresh["period"]) == dt.date(2000, 1, 10)
        assert max(ratio["period"]) == dt.date(2000, 1, 15)
        assert ratio.loc[ratio.period == dt.date(2000, 1, 15), "value"].iloc[0] == pytest.approx(
            2.0
        )

        con.raw_sql(
            "INSERT INTO scoped_horizon_events VALUES "
            "('u1', TIMESTAMP '2020-01-02 12:00:00', 'purchase', 9.0)"
        )
        assert max(trends["fresh"].to_frame(backend="pandas")["period"]) == dt.date(2000, 1, 10)
    finally:
        con.disconnect()


@pytest.mark.integration
def test_omitted_end_executes_bound_horizon_aggregate(recorded_report):
    report, executed = recorded_report
    trend = report.metric("revenue", grain="day", start=dt.date(2026, 1, 5))
    assert trend.end is None
    assert len(executed) == 1
    assert "raw_events" in executed[0]
    assert "VALUES" not in executed[0].upper()


@pytest.mark.integration
def test_omitted_end_ratio_aggregates_bound_component_relations(recorded_report):
    report, executed = recorded_report
    trend = report.metric("rev_per_order", grain="day", start=dt.date(2026, 1, 5))
    assert trend.end is None
    assert len(executed) == 1
    assert "raw_events" in executed[0] and "raw_orders" in executed[0]
    assert "VALUES" not in executed[0].upper()


@pytest.mark.integration
def test_omitted_end_population_admission_precedes_data_execution(recorded_report):
    report, executions = recorded_report
    for invalid_sql in ("SELEC FROM raw_events", "DELETE FROM raw_events"):
        with pytest.raises(InvalidRequestError):
            report.metric(
                "revenue",
                grain="day",
                start=dt.date(2026, 1, 5),
                population=invalid_sql,
            )
        assert executions == []

    with pytest.raises(InvalidRequestError) as raised:
        report.metric(
            "revenue",
            grain="day",
            start=dt.date(2026, 1, 5),
            population=ibis.memtable({"not_unit_id": ["u1"]}),
        )
    assert raised.value.code == "query.calendar.population_unit_id"
    assert executions == []


@pytest.mark.integration
def test_omitted_end_rejects_unknown_grain_before_horizon_execution(recorded_report):
    report, executions = recorded_report

    with pytest.raises(InvalidRequestError) as raised:
        report.metric("revenue", grain="fortnight", start=dt.date(2026, 1, 5))

    assert raised.value.code == "query.calendar.period_start_unknown_grain"
    assert executions == []


@pytest.mark.integration
def test_range_beyond_capacity_refused_through_facade(report):
    with pytest.raises(CapabilityError) as raised:
        report.metric(
            "total_revenue", grain="week", start=dt.date(2026, 1, 1), end=dt.date(2036, 2, 1)
        )
    assert raised.value.code == "query.calendar.range"
    assert dict(raised.value.context) == {
        "start": dt.date(2026, 1, 1),
        "end_edge": dt.date(2036, 2, 1),
        "span": (dt.date(2036, 2, 1) - dt.date(2026, 1, 1)).days + 1,
    }


@pytest.mark.integration
def test_zero_row_fact_ratio_numerator_horizon_never_complete(report):
    # Ratio branch's ibis.least(num_horizon, den_horizon) ignores NULLs in
    # DuckDB, so an unguarded zero-row numerator would let the populated denominator alone drive completeness; the sentinel coalesce fixes this.
    frame = report.metric(
        "refund_ratio", grain="week", start=dt.date(2026, 1, 5), end=dt.date(2026, 1, 18)
    ).to_frame(backend="pandas")
    assert len(frame) > 0
    assert (frame.period_complete == False).all()  # noqa: E712 - not NULL/NaN


@pytest.mark.integration
def test_zero_row_fact_ratio_numerator_default_end_empty_frame(report):
    frame = report.metric("refund_ratio", grain="week", start=dt.date(2026, 1, 5)).to_frame(
        backend="pandas"
    )
    assert len(frame) == 0


KW: dict[str, Any] = {"grain": "week", "start": dt.date(2026, 1, 5), "end": dt.date(2026, 1, 18)}


@pytest.mark.integration
def test_conversion_trend_shape_and_wilson_ci(report):
    frame = report.metric("purchase_rate", **KW).to_frame(backend="pandas")
    assert set(frame.columns) == {
        "metric",
        "grain",
        "window",
        "period",
        "period_complete",
        "n",
        "value",
        "ci_lb",
        "ci_ub",
    }
    wk1 = frame[frame.period == dt.date(2026, 1, 5)].iloc[0]
    # Active-in-source: u1 (purchased), u2 (page_view only) -> 1/2.
    assert wk1.n == 2
    assert wk1.value == pytest.approx(0.5)
    assert wk1.metric == "purchase_rate"
    assert wk1.grain == "week"
    # Wilson: bounded to [0, 1] and non-degenerate even at tiny n
    # (Wald at n=2, p=0.5 would give [-0.19, 1.19]).
    assert 0.0 <= wk1.ci_lb < wk1.value < wk1.ci_ub <= 1.0


@pytest.mark.integration
def test_wilson_ci_finite_at_tiny_alpha(report):
    """norm.ppf(1 - alpha/2) rounds the complement to exactly 1.0 once
    alpha is small enough, returning z=inf and poisoning both CI bounds
    to NaN. The survival-form critical value (isf(alpha/2)) stays finite
    at this alpha."""
    frame = report.metric("purchase_rate", **KW, alpha=1e-16).to_frame(backend="pandas")
    wk1 = frame[frame.period == dt.date(2026, 1, 5)].iloc[0]
    assert math.isfinite(wk1.ci_lb)
    assert math.isfinite(wk1.ci_ub)


@pytest.mark.integration
def test_wilson_ci_not_zero_width_at_extreme_rate(report):
    pop = ibis.memtable([{"unit_id": "u1"}])
    frame = report.metric("order_rate", population=pop, **KW).to_frame(backend="pandas")
    wk1 = frame[frame.period == dt.date(2026, 1, 5)].iloc[0]
    assert wk1.value == pytest.approx(1.0)  # p-hat == 1
    assert wk1.ci_lb < 1.0  # Wald would collapse to zero width here
    assert wk1.ci_ub <= 1.0


@pytest.mark.integration
def test_mean_trend_normal_ci_and_n_equals_one_edge_case(report):
    frame = report.metric("revenue", **KW).to_frame(backend="pandas")
    wk1 = frame[frame.period == dt.date(2026, 1, 5)].iloc[0]
    # Week 1 active-in-source: u1(purchase=10), u2(page_view->0). n=2, mean=5.0,
    # var=(100-10**2/2)/(2-1)=50.0, se=sqrt(50/2)=5.0.
    assert wk1.n == 2
    assert wk1.value == pytest.approx(5.0)
    z = 1.9599639845400545  # norm.ppf(0.975), alpha=0.05 default
    se = (50.0 / 2) ** 0.5
    assert wk1.ci_lb == pytest.approx(5.0 - z * se)
    assert wk1.ci_ub == pytest.approx(5.0 + z * se)

    wk2 = frame[frame.period == dt.date(2026, 1, 12)].iloc[0]
    # Week 2 active-in-source: only u2(purchase=4), n=1. Sample variance's
    # (n-1) denominator is guarded (nullif(0)): CI must be NULL, not a crash.
    assert wk2.n == 1
    assert wk2.value == pytest.approx(4.0)
    assert wk2.ci_lb != wk2.ci_lb or wk2.ci_lb is None  # NaN or None
    assert wk2.ci_ub != wk2.ci_ub or wk2.ci_ub is None


@pytest.mark.integration
def test_mean_trend_variance_survives_extreme_mean():
    """The trend CI comes from the producer-centered moments, so its SE
    stays exact-grade when the mean dwarfs the spread. The raw-sum
    reduction this path used to run - (sum_y2 - sum_y**2/n)/(n-1) -
    loses the ENTIRE variance signal in float64 by mu ~ 1e9 (mirrors
    tests/estimation/test_moment_conditioning.py; the exact-rational
    reference is over the float64 values actually stored). The looser SE
    tolerance at mu=1e9 is the ulp of the reported CI ENDPOINT
    (mean-scale), not of the variance path under test.
    """
    z = 1.9599639845400545  # norm.ppf(0.975), alpha=0.05 default
    for mu, se_rel, raw_floor in ((1.0, 1e-12, None), (1e9, 1e-6, 1e-2)):
        y = [mu - 1.0, mu, mu + 1.0]  # every value exact in float64 at both scales
        rows = [
            {
                "user_id": f"u{i}",
                "ts": dt.datetime(2026, 1, 5 + i, 10),
                "event": "purchase",
                "revenue": v,
                "country_code": "US",
            }
            for i, v in enumerate(y)
        ]
        con = ibis.duckdb.connect()
        con.create_table("raw_events", ibis.memtable(rows))
        con.create_table("raw_orders", ibis.memtable(ORDER_ROWS))
        report = MetricTrends.from_definitions(Definitions.model_validate(DEFS), con)
        frame = report.metric(
            "revenue", grain="week", start=dt.date(2026, 1, 5), end=dt.date(2026, 1, 11)
        ).to_frame(backend="pandas")
        wk = frame[frame.period == dt.date(2026, 1, 5)].iloc[0]
        assert wk.n == 3

        f = [Fraction(v) for v in y]
        m = sum(f, Fraction(0)) / 3
        exact_var = sum(((t - m) ** 2 for t in f), Fraction(0)) / 2
        exact_se = math.sqrt(float(exact_var) / 3)
        assert wk.value == pytest.approx(float(m), rel=1e-15)
        assert (wk.ci_ub - wk.value) / z == pytest.approx(exact_se, rel=se_rel)

        if raw_floor is not None:
            # The retired formula, on these exact same floats: measurably wrong.
            sum_y, sum_y2 = math.fsum(y), math.fsum(v * v for v in y)
            raw_var = (sum_y2 - sum_y * sum_y / 3) / 2
            assert abs(raw_var - float(exact_var)) / float(exact_var) > raw_floor


@pytest.mark.integration
def test_mean_trend_constant_period_has_zero_variance_not_nan():
    """Every unit at the non-representable 0.1: the centered sum of
    squares is ~1e-17 noise of unpredictable sign, and an unclamped
    ddof=1 form can go negative -> NaN SE poisoning the period's CI.
    The clamp (mirroring ArmStats._ddof1_var) pins var to exactly 0."""
    rows = [
        {
            "user_id": f"u{i}",
            "ts": dt.datetime(2026, 1, 5 + i, 10),
            "event": "purchase",
            "revenue": 0.1,
            "country_code": "US",
        }
        for i in range(3)
    ]
    con = ibis.duckdb.connect()
    con.create_table("raw_events", ibis.memtable(rows))
    con.create_table("raw_orders", ibis.memtable(ORDER_ROWS))
    report = MetricTrends.from_definitions(Definitions.model_validate(DEFS), con)
    frame = report.metric(
        "revenue", grain="week", start=dt.date(2026, 1, 5), end=dt.date(2026, 1, 11)
    ).to_frame(backend="pandas")
    wk = frame[frame.period == dt.date(2026, 1, 5)].iloc[0]
    assert wk.n == 3
    assert wk.value == pytest.approx(0.1, rel=1e-15)
    assert wk.ci_lb == wk.ci_lb and wk.ci_ub == wk.ci_ub  # not NaN
    assert wk.ci_lb == pytest.approx(0.1, rel=1e-12)
    assert wk.ci_ub == pytest.approx(0.1, rel=1e-12)


@pytest.mark.integration
def test_total_and_active_have_null_n_and_ci(report):
    frame = report.metric("wau", **KW).to_frame(backend="pandas")
    assert frame.n.isna().all()
    assert frame.ci_lb.isna().all()
    wk1 = frame[frame.period == dt.date(2026, 1, 5)].iloc[0]
    assert wk1.value == 2


@pytest.mark.integration
def test_dimensioned_trend_carries_dim_column(report):
    frame = report.metric("total_revenue", by=["country"], **KW).to_frame(backend="pandas")
    assert "country" in frame.columns
    wk1 = frame[(frame.period == dt.date(2026, 1, 5))]
    # Dimensioned totals are sparse: exactly the segments with events.
    assert dict(zip(wk1.country, wk1.value, strict=True)) == {"US": 10.0}


@pytest.mark.integration
@pytest.mark.parametrize(("literal_outcome", "null_outcome"), [(90.0, 10.0), (2.0, 10.0)])
@pytest.mark.parametrize("reverse", [False, True])
def test_dimensioned_mean_keeps_literal_and_null_segments_apart(
    literal_outcome, null_outcome, reverse
):
    # Four units with one purchase each in the week of Jan 5: a literal
    # "<missing>" label, a true NULL, an ordinary label and an escaped literal.
    # Pooling the literal and NULL units would report n=2 with one interval.
    units = [
        ("u1", "<missing>", literal_outcome),
        ("u2", None, null_outcome),
        ("u3", "known", 5.0),
        ("u4", "\\<missing>", 7.0),
    ]
    rows = [
        {
            "user_id": user,
            "ts": dt.datetime(2026, 1, 5, 10),
            "event": "purchase",
            "revenue": revenue,
            "country_code": country,
        }
        for user, country, revenue in units
    ]
    con = ibis.duckdb.connect()
    con.create_table("raw_events", ibis.memtable(rows[::-1] if reverse else rows))
    con.create_table("raw_orders", ibis.memtable(ORDER_ROWS))
    report = MetricTrends.from_definitions(Definitions.model_validate(DEFS), con)
    table = (
        report.metric(
            "revenue",
            by=["country"],
            grain="week",
            start=dt.date(2026, 1, 5),
            end=dt.date(2026, 1, 25),
        )
        .to_frame(backend="pyarrow")
        .to_pylist()
    )
    week1 = [r for r in table if r["period"] == dt.date(2026, 1, 5)]
    assert {r["country"]: (r["n"], r["value"], r["ci_lb"], r["ci_ub"]) for r in week1} == {
        "<missing>": (1, literal_outcome, None, None),
        None: (1, null_outcome, None, None),
        "known": (1, 5.0, None, None),
        "\\<missing>": (1, 7.0, None, None),
    }
    assert len(week1) == 4
    # The dense empty week keeps one row with no segment: n=0, NULL moments.
    empty_week = [r for r in table if r["period"] == dt.date(2026, 1, 19)]
    assert [(r["country"], r["n"], r["value"]) for r in empty_week] == [(None, 0, None)]


@pytest.mark.integration
def test_sql_returns_string(report):
    sql = report.metric("purchase_rate", **KW).sql()
    assert isinstance(sql, str) and "SELECT" in sql.upper()


@pytest.mark.integration
def test_retention_refused(report):
    with pytest.raises(CapabilityError) as raised:
        report.metric("d7", **KW)
    assert raised.value.code == "report.metric.unsupported"


@pytest.mark.integration
def test_ratio_with_dims_refused(report):
    with pytest.raises(CapabilityError) as raised:
        report.metric("rev_per_order", by=["country"], **KW)
    assert raised.value.code == "report.metric.unsupported"


@pytest.mark.integration
def test_degenerate_default_denominator_refused(report):
    # 'order' is the only fact on orders_only and order_rate is filterless:
    # active default == converters.
    with pytest.raises(CapabilityError) as raised:
        report.metric("order_rate", **KW)
    assert raised.value.code == "report.metric.unsupported"


@pytest.mark.integration
def test_filtered_conversion_on_single_fact_source_allowed(report):
    # Filtered conversion is NOT degenerate: denominator = all active units,
    # numerator = filtered subset.
    frame = report.metric("web_order_rate", **KW).to_frame(backend="pandas")
    wk1 = frame[frame.period == dt.date(2026, 1, 5)].iloc[0]
    # Active on orders_only in wk1: u1 (web), u3 (store) -> 1/2 web.
    assert wk1.n == 2
    assert wk1.value == pytest.approx(0.5)


@pytest.mark.integration
def test_degenerate_denominator_ok_with_population(report):
    pop = ibis.memtable([{"unit_id": u} for u in ["u1", "u2", "u3"]])
    frame = report.metric("order_rate", population=pop, **KW).to_frame(backend="pandas")
    wk1 = frame[frame.period == dt.date(2026, 1, 5)].iloc[0]
    assert wk1.n == 3
    assert wk1.value == pytest.approx(2 / 3)  # u1 and u3 ordered in wk1


@pytest.mark.integration
def test_cross_source_ratio_population_and_horizon(report):
    frame = report.metric("rev_per_order", **KW).to_frame(backend="pandas")
    wk1 = frame[frame.period == dt.date(2026, 1, 5)].iloc[0]
    # Population = active on either source (u1,u2,u3); revenue wk1=10 (u1),
    # orders wk1=2 (u1,u3) -> 5.0. Dropping denominator-only u3 would wrongly give 10.0.
    assert wk1.value == pytest.approx(5.0)
    assert frame.ci_lb.isna().all()  # ratio is point-only in v1
    # Orders source horizon is Jan 11 < events' Jan 13: week 1 (ends Jan 11)
    # is complete, week 2 is NOT, even though end=Jan 18 was requested.
    assert bool(wk1.period_complete)
    wk2 = frame[frame.period == dt.date(2026, 1, 12)].iloc[0]
    assert not bool(wk2.period_complete)


@pytest.mark.integration
def test_dimensioned_conversion_end_to_end_by_country(report):
    # Entity-scoped dims are as-of-period-end, unit-level: u1 (US) purchased
    # -> converted; u2 (DE, page_view only) -> not converted.
    frame = report.metric("purchase_rate", by=["country"], **KW).to_frame(backend="pandas")
    assert "country" in frame.columns
    wk1 = frame[frame.period == dt.date(2026, 1, 5)]
    by_country = {row.country: (row.n, row.value) for row in wk1.itertuples()}
    assert by_country["US"] == (1, pytest.approx(1.0))
    assert by_country["DE"] == (1, pytest.approx(0.0))


@pytest.mark.integration
def test_metrics_batch_validates_upfront(report):
    """One batch call reports every offender it was handed, once each."""
    with pytest.raises(CapabilityError) as raised:
        report.metrics(["purchase_rate", "d7", "nope", "purchase_rate"], **KW)

    error = raised.value
    assert error.code == "report.metric.unsupported"
    errors = cast("tuple[str, ...]", error.context["errors"])
    assert len(errors) == 3
    for offender in ("d7", "nope", "purchase_rate"):
        assert sum(offender in message for message in errors) == 1


@pytest.mark.integration
def test_metrics_batch_returns_dict(report):
    out = report.metrics(["purchase_rate", "wau"], **KW)
    assert set(out) == {"purchase_rate", "wau"}


@pytest.mark.integration
@pytest.mark.parametrize("alpha", [math.nan, math.inf, -math.inf, 0.0, 1.0, -0.1, 1.1])
@pytest.mark.parametrize("batch", [False, True])
def test_invalid_alpha_rejected_before_build(report, alpha, batch):
    method = report.metrics if batch else report.metric
    names = ["purchase_rate"] if batch else "purchase_rate"

    with pytest.raises(InvalidRequestError) as exc_info:
        method(names, alpha=alpha, **KW)
    assert exc_info.value.code == "reporting.alpha_finite"


@pytest.mark.integration
@pytest.mark.parametrize("week_start", ["tuesday", ""])
@pytest.mark.parametrize("batch", [False, True])
def test_invalid_week_start_rejected_before_build(report, week_start, batch):
    method = report.metrics if batch else report.metric
    names = ["purchase_rate"] if batch else "purchase_rate"

    with pytest.raises(InvalidRequestError) as exc_info:
        method(names, week_start=week_start, **KW)
    assert exc_info.value.code == "reporting.week_start_monday"
    assert exc_info.value.context["week_start"] == week_start


@pytest.mark.integration
def test_to_frame_refuses_an_unknown_backend(report):
    from increment.errors import InvalidRequestError

    trend = report.metric("purchase_rate", **KW)
    with pytest.raises(InvalidRequestError) as exc_info:
        trend.to_frame(backend="spark")
    assert exc_info.value.code == "reporting.metric_trend.unknown_backend"
    assert exc_info.value.context["backend"] == "spark"


@pytest.mark.integration
def test_unknown_dim_refused_before_query(report):
    with pytest.raises(CapabilityError) as raised:
        report.metric("purchase_rate", by=["no_such_dim"], **KW)
    assert raised.value.code == "report.metric.unsupported"


@pytest.mark.integration
def test_metadata(report):
    t = report.metric("purchase_rate", by=["country"], **KW)
    assert (t.metric, t.grain, t.week_start, t.denominator) == (
        "purchase_rate",
        "week",
        "monday",
        "active",
    )
    assert (t.start, t.end, t.by, t.alpha) == (
        dt.date(2026, 1, 5),
        dt.date(2026, 1, 18),
        ("country",),
        0.05,
    )


@pytest.mark.integration
def test_week_start_defaults_from_definitions():
    con = ibis.duckdb.connect()
    con.create_table("raw_events", ibis.memtable(ROWS))
    con.create_table("raw_orders", ibis.memtable(ORDER_ROWS))
    defs = Definitions.model_validate({**DEFS, "week_start": "sunday"})
    t = MetricTrends.from_definitions(defs, con).metric("purchase_rate", **KW)
    assert t.week_start == "sunday"  # governed default, no per-call arg
    # Sunday weeks covering Mon Jan 5 - Sun Jan 18 2026: Sun Jan 4, Sun Jan 11, Sun Jan 18.
    periods = sorted(t.to_frame(backend="pandas").period)
    assert periods == [dt.date(2026, 1, 4), dt.date(2026, 1, 11), dt.date(2026, 1, 18)]


@pytest.mark.integration
def test_rolling_mau(report):
    t = report.metric(
        "wau", grain="day", window=7, start=dt.date(2026, 1, 10), end=dt.date(2026, 1, 16)
    )
    frame = t.to_frame(backend="pandas")
    # page_views: u1 Jan6, u2 Jan7. Trailing-7d actives: Jan10-12 see both
    # (leading events count); Jan13 sees only u2; Jan14-16 see neither -> 0.
    assert list(frame.sort_values("period").value) == [2, 2, 2, 1, 0, 0, 0]
    assert (frame.window == 7).all()
    assert t.window == 7


@pytest.mark.integration
def test_rolling_total_revenue(report):
    # Confirms the facade routes TotalMetric (not just ActiveMetric) to
    # rolling_total_values when window= is set.
    t = report.metric(
        "total_revenue", grain="day", window=7, start=dt.date(2026, 1, 10), end=dt.date(2026, 1, 16)
    )
    frame = t.to_frame(backend="pandas")
    # purchase revenue: u1 Jan5=10.0, u2 Jan13=4.0. Trailing-7d sum sees
    # only Jan5 on Jan10-11, neither on Jan12, only Jan13 on Jan13-16.
    assert list(frame.sort_values("period").value) == [10.0, 10.0, 0.0, 4.0, 4.0, 4.0, 4.0]
    assert (frame.window == 7).all()


@pytest.mark.integration
def test_weekly_rolling_total_reads_only_its_emitted_window():
    # Jan 6-12 2025 is one Monday-start week. A one-day trailing window emits only the
    # Sunday, so the Wednesday NULL is never read, and the value matches a direct Sunday read.
    trends = _gap_trends(
        [_purchase(dt.datetime(2025, 1, 8, 10), None), _purchase(dt.datetime(2025, 1, 12, 10), 1.0)]
    )
    weekly = trends.metric(
        "total_revenue",
        grain="week",
        window=1,
        start=dt.date(2025, 1, 6),
        end=dt.date(2025, 1, 12),
    )
    assert list(weekly.to_frame(backend="pandas").value) == [1.0]
    assert list(weekly.to_table().execute().value) == [1.0]
    direct = trends.metric(
        "total_revenue",
        grain="day",
        window=1,
        start=dt.date(2025, 1, 12),
        end=dt.date(2025, 1, 12),
    )
    assert list(direct.to_frame(backend="pandas").value) == [1.0]


@pytest.mark.integration
def test_monthly_rolling_total_reads_only_month_end_windows():
    # A two-day trailing window emits Jan 30-31 and Feb 27-28 only, so the mid-month NULLs
    # are never read.
    trends = _gap_trends(
        [
            _purchase(dt.datetime(2025, 1, 15, 10), None),
            _purchase(dt.datetime(2025, 1, 31, 10), 1.0),
            _purchase(dt.datetime(2025, 2, 14, 10), None),
            _purchase(dt.datetime(2025, 2, 28, 10), 2.0),
        ]
    )
    monthly = trends.metric(
        "total_revenue",
        grain="month",
        window=2,
        start=dt.date(2025, 1, 1),
        end=dt.date(2025, 2, 28),
    )
    assert list(monthly.to_frame(backend="pandas").sort_values("period").value) == [1.0, 2.0]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("rows", "kwargs", "null_rows"),
    [
        # Control: a NULL inside the Sunday window still refuses, with its exact count.
        (
            [
                _purchase(dt.datetime(2025, 1, 8, 10), 1.0),
                _purchase(dt.datetime(2025, 1, 12, 10), None),
            ],
            {
                "grain": "week",
                "window": 1,
                "start": dt.date(2025, 1, 6),
                "end": dt.date(2025, 1, 12),
            },
            1,
        ),
        # Control: a pre-start lookback NULL is inside the first daily window and refuses.
        (
            [
                _purchase(dt.datetime(2025, 1, 6, 10), None),
                _purchase(dt.datetime(2025, 1, 12, 10), 1.0),
            ],
            {
                "grain": "day",
                "window": 7,
                "start": dt.date(2025, 1, 12),
                "end": dt.date(2025, 1, 12),
            },
            1,
        ),
        # Control: a NULL in the first month-end window refuses in the gapped monthly read.
        (
            [
                _purchase(dt.datetime(2025, 1, 30, 10), None),
                _purchase(dt.datetime(2025, 1, 31, 10), 1.0),
                _purchase(dt.datetime(2025, 2, 28, 10), 2.0),
            ],
            {
                "grain": "month",
                "window": 2,
                "start": dt.date(2025, 1, 1),
                "end": dt.date(2025, 2, 28),
            },
            1,
        ),
        # Control: one NULL shared by three overlapping daily windows counts once.
        (
            [
                _purchase(dt.datetime(2025, 1, 8, 10), None),
                _purchase(dt.datetime(2025, 1, 9, 10), 1.0),
            ],
            {
                "grain": "day",
                "window": 3,
                "start": dt.date(2025, 1, 8),
                "end": dt.date(2025, 1, 10),
            },
            1,
        ),
        # Control: two physical NULL rows on one day count twice, as duplicates are kept.
        (
            [
                _purchase(dt.datetime(2025, 1, 8, 10), None, user="u1"),
                _purchase(dt.datetime(2025, 1, 8, 11), None, user="u2"),
                _purchase(dt.datetime(2025, 1, 9, 10), 1.0),
            ],
            {
                "grain": "day",
                "window": 3,
                "start": dt.date(2025, 1, 8),
                "end": dt.date(2025, 1, 10),
            },
            2,
        ),
    ],
)
def test_rolling_null_refusal_counts_rows_in_emitted_windows(rows, kwargs, null_rows):
    trend = _gap_trends(rows).metric("total_revenue", **kwargs)
    reads = {
        "frame": lambda: trend.to_frame(backend="pandas"),
        "table": trend.to_table,
        "sql": trend.sql,
    }
    for read in reads.values():
        with pytest.raises(InvalidRequestError) as refused:
            read()
        assert refused.value.code == "source.native.fact_null_values"
        assert dict(refused.value.context) == {
            "fact": "purchase",
            "column": "revenue",
            "null_rows": null_rows,
        }


@pytest.mark.integration
def test_window_null_for_calendar_buckets(report):
    frame = report.metric("wau", **KW).to_frame(backend="pandas")
    assert frame.window.isna().all()


@pytest.mark.integration
def test_rolling_refused_on_entity_scoped_metrics(report):
    with pytest.raises(CapabilityError) as raised:
        report.metric("purchase_rate", window=28, **KW)
    assert raised.value.code == "report.metric.unsupported"


@pytest.mark.integration
def test_nonpositive_window_refused(report):
    with pytest.raises(CapabilityError) as raised:
        report.metric("wau", window=0, **KW)
    assert raised.value.code == "report.metric.unsupported"


@pytest.mark.integration
def test_report_population_is_not_silently_dropped_for_total_metrics():
    """A total metric must honor population= or refuse it, and the read-only
    SQL admission must run on the argument before anything else."""
    import datetime as dt

    import ibis
    import pytest

    from increment.estimators import CapabilityError, MetricTrends
    from increment.semantics.models import Definitions

    defs = {
        "fact_sources": [
            {
                "name": "events",
                "sql": "SELECT * FROM raw_events",
                "timestamp_column": "ts",
                "entities": ["user_id"],
                "facts": [{"name": "purchase", "column": "revenue"}],
            }
        ],
        "metrics": [
            {"type": "total", "name": "total_revenue", "fact": "purchase", "aggregation": "sum"}
        ],
    }
    rows = [
        {"user_id": "u1", "ts": dt.datetime(2026, 1, 5, 10), "event": "purchase", "revenue": 10.0},
        {"user_id": "u2", "ts": dt.datetime(2026, 1, 13, 9), "event": "purchase", "revenue": 4.0},
    ]
    con = ibis.duckdb.connect()
    con.create_table("raw_events", ibis.memtable(rows))
    report = MetricTrends.from_definitions(Definitions.model_validate(defs), con)
    kwargs = {"grain": "week", "start": dt.date(2026, 1, 1)}
    baseline = sorted(
        report.metric("total_revenue", **kwargs)  # ty: ignore[invalid-argument-type]
        .to_frame(backend="pandas")["value"]
        .tolist()
    )

    with pytest.raises((ValueError, CapabilityError)):
        report.metric(
            "total_revenue",
            population="DELETE FROM raw_events",
            **kwargs,  # ty: ignore[invalid-argument-type]
        )

    try:
        scoped = report.metric(
            "total_revenue",
            population="SELECT user_id FROM raw_events WHERE 1 = 0",
            **kwargs,  # ty: ignore[invalid-argument-type]
        ).to_frame(backend="pandas")
    except (ValueError, CapabilityError):
        return  # refusing the unsupported selector outright is also correct
    assert sorted(scoped["value"].tolist()) != baseline


@pytest.mark.integration
def test_report_to_frame_default_works_without_pandas():
    import subprocess
    import sys

    code = """
import sys
import ibis
import polars as pl
from increment.estimators import MetricTrends
from increment.semantics.models import Definitions
from tests.test_reporting import DEFS, KW, ORDER_ROWS, ROWS
con = ibis.duckdb.connect()
con.create_table("raw_events", ibis.memtable(ROWS))
con.create_table("raw_orders", ibis.memtable(ORDER_ROWS))
report = MetricTrends.from_definitions(Definitions.model_validate(DEFS), con)
sys.modules["pandas"] = None
result = report.metric("purchase_rate", **KW).to_frame()
assert isinstance(result, pl.DataFrame)
print(f"{type(result).__module__}.{type(result).__name__}")
"""
    completed = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "polars.dataframe.frame.DataFrame"


CAP_ROWS = [
    # Unit u1 totals 2; unit u2 totals 100, formed by two same-day events (40 + 60).
    {
        "user_id": "u1",
        "ts": dt.datetime(2026, 1, 5, 10),
        "event": "purchase",
        "revenue": 2.0,
        "country_code": "US",
    },
    {
        "user_id": "u2",
        "ts": dt.datetime(2026, 1, 5, 9),
        "event": "purchase",
        "revenue": 40.0,
        "country_code": "DE",
    },
    {
        "user_id": "u2",
        "ts": dt.datetime(2026, 1, 5, 15),
        "event": "purchase",
        "revenue": 60.0,
        "country_code": "DE",
    },
]


def _mean_metric(name: str, winsorization: dict[str, float] | None = None) -> dict[str, Any]:
    metric: dict[str, Any] = {
        "type": "mean",
        "name": name,
        "entity": "user_id",
        "fact": "purchase",
        "aggregation": "sum",
    }
    if winsorization is not None:
        metric["winsorization"] = winsorization
    return metric


def _record_executions(monkeypatch: pytest.MonkeyPatch, con) -> list[str]:
    executed: list[str] = []
    original_execute = con.execute

    def record_execute(expression, *args, **kwargs):
        executed.append(ibis.to_sql(expression))
        return original_execute(expression, *args, **kwargs)

    monkeypatch.setattr(con, "execute", record_execute)
    return executed


def _capped_report(metrics: list[dict[str, Any]], con=None) -> MetricTrends:
    con = con or ibis.duckdb.connect()
    con.create_table("raw_events", ibis.memtable(CAP_ROWS))
    con.create_table("raw_orders", ibis.memtable(ORDER_ROWS))
    return MetricTrends.from_definitions(
        Definitions.model_validate({**DEFS, "metrics": metrics}), con
    )


@pytest.mark.integration
def test_uncapped_mean_over_multi_event_unit_keeps_raw_totals():
    report = _capped_report([_mean_metric("revenue")])
    frame = report.metric("revenue", **KW).to_frame(backend="pandas")
    wk = frame[frame.period == dt.date(2026, 1, 5)].iloc[0]
    # Unit totals 2 and 100: mean 51, sample variance 4802, se = sqrt(4802 / 2) = 49.
    assert wk.n == 2
    assert wk.value == pytest.approx(51.0)
    z = 1.9599639845400545  # norm.ppf(0.975), alpha=0.05 default
    assert wk.ci_lb == pytest.approx(51.0 - z * 49.0)
    assert wk.ci_ub == pytest.approx(51.0 + z * 49.0)


@pytest.mark.integration
@pytest.mark.parametrize(
    "winsorization",
    [
        {"upper_value": 10.0},
        {"lower_value": 1.0},
        {"lower_value": 1.0, "upper_value": 10.0},
        {"upper_percentile": 0.9},
        {"lower_percentile": 0.1, "upper_percentile": 0.9},
    ],
)
def test_capped_mean_metric_is_refused_before_any_read(
    winsorization: dict[str, float], monkeypatch: pytest.MonkeyPatch
):
    con = ibis.duckdb.connect()
    executed = _record_executions(monkeypatch, con)
    report = _capped_report([_mean_metric("revenue_capped", winsorization)], con=con)

    with pytest.raises(CapabilityError) as raised:
        report.metric("revenue_capped", **KW)
    assert raised.value.code == "report.metric.unsupported"
    errors = cast("tuple[str, ...]", raised.value.context["errors"])
    assert len(errors) == 1
    assert "revenue_capped" in errors[0]
    assert executed == []


@pytest.mark.integration
def test_capped_metric_in_batch_refuses_before_horizon_execution(monkeypatch: pytest.MonkeyPatch):
    con = ibis.duckdb.connect()
    executed = _record_executions(monkeypatch, con)
    report = _capped_report(
        [_mean_metric("revenue"), _mean_metric("revenue_capped", {"upper_value": 10.0})], con=con
    )

    with pytest.raises(CapabilityError) as raised:
        report.metrics(
            ["nope", "revenue", "revenue_capped"], grain="day", start=dt.date(2026, 1, 5)
        )
    assert raised.value.code == "report.metric.unsupported"
    errors = cast("tuple[str, ...]", raised.value.context["errors"])
    assert len(errors) == 2
    assert sum("nope" in message for message in errors) == 1
    assert sum("revenue_capped" in message for message in errors) == 1
    assert executed == []


# Raw values per unit and day: u1 [1, 2] on Jan 5 and [3] on Jan 6; u2 [4, 5] and [9].
DISTINCT_ROWS = [
    {
        "user_id": "u1",
        "ts": dt.datetime(2026, 1, 5, 10),
        "event": "purchase",
        "revenue": 1.0,
        "country_code": "US",
    },
    {
        "user_id": "u1",
        "ts": dt.datetime(2026, 1, 5, 11),
        "event": "purchase",
        "revenue": 2.0,
        "country_code": "US",
    },
    {
        "user_id": "u1",
        "ts": dt.datetime(2026, 1, 6, 10),
        "event": "purchase",
        "revenue": 3.0,
        "country_code": "US",
    },
    {
        "user_id": "u2",
        "ts": dt.datetime(2026, 1, 5, 10),
        "event": "purchase",
        "revenue": 4.0,
        "country_code": "US",
    },
    {
        "user_id": "u2",
        "ts": dt.datetime(2026, 1, 5, 11),
        "event": "purchase",
        "revenue": 5.0,
        "country_code": "US",
    },
    {
        "user_id": "u2",
        "ts": dt.datetime(2026, 1, 6, 10),
        "event": "purchase",
        "revenue": 9.0,
        "country_code": "US",
    },
]
# 2**53 and 2**53 + 1 are distinct int64 values that float64 rounds to one value.
INT_ROWS = [
    {
        "user_id": "u1",
        "ts": dt.datetime(2026, 1, 5, 10),
        "event": "purchase",
        "revenue": 9007199254740992,
        "country_code": "US",
    },
    {
        "user_id": "u1",
        "ts": dt.datetime(2026, 1, 6, 10),
        "event": "purchase",
        "revenue": 9007199254740993,
        "country_code": "US",
    },
    {
        "user_id": "u2",
        "ts": dt.datetime(2026, 1, 7, 10),
        "event": "purchase",
        "revenue": 9007199254740992,
        "country_code": "US",
    },
    {
        "user_id": "u2",
        "ts": dt.datetime(2026, 1, 13, 10),
        "event": "purchase",
        "revenue": 9007199254740993,
        "country_code": "US",
    },
]
INT_SCHEMA = {
    "user_id": "string",
    "ts": "timestamp",
    "event": "string",
    "revenue": "int64",
    "country_code": "string",
}


def _total_distinct(name: str) -> dict[str, Any]:
    return {"type": "total", "name": name, "fact": "purchase", "aggregation": "count_distinct"}


def _mean_distinct(name: str) -> dict[str, Any]:
    return {
        "type": "mean",
        "name": name,
        "entity": "user_id",
        "fact": "purchase",
        "aggregation": "count_distinct",
    }


def _ratio_distinct(name: str) -> dict[str, Any]:
    return {
        "type": "ratio",
        "name": name,
        "entity": "user_id",
        "numerator": {"fact": "purchase", "aggregation": "count_distinct"},
        "denominator": {"fact": "purchase", "aggregation": "count"},
    }


def _mean_agg(name: str, aggregation: str) -> dict[str, Any]:
    return {
        "type": "mean",
        "name": name,
        "entity": "user_id",
        "fact": "purchase",
        "aggregation": aggregation,
    }


def _distinct_report(
    metrics: list[dict[str, Any]],
    *,
    con,
    rows: list[dict[str, Any]] = DISTINCT_ROWS,
    schema: dict[str, str] | None = None,
    missing: str | None = None,
) -> MetricTrends:
    if schema is None:
        raw = ibis.memtable(rows)
    else:
        # Arrow keeps the declared types: a None in a plain list goes through float64.
        raw = ibis.memtable(pa.Table.from_pylist(rows, schema=ibis.schema(schema).to_pyarrow()))
    con.create_table("raw_events", raw)
    con.create_table("raw_orders", ibis.memtable(ORDER_ROWS))
    purchase: dict[str, Any] = {"name": "purchase", "column": "revenue"}
    if missing is not None:
        purchase["missing"] = missing
    events = {
        **DEFS["fact_sources"][0],
        "facts": [
            {"name": "page_view", "column": None},
            purchase,
            {"name": "refund", "column": "revenue"},
        ],
    }
    defs = {**DEFS, "fact_sources": [events, DEFS["fact_sources"][1]], "metrics": metrics}
    return MetricTrends.from_definitions(Definitions.model_validate(defs), con)


@pytest.mark.integration
def test_mean_count_distinct_is_refused_before_any_read(
    monkeypatch: pytest.MonkeyPatch,
):
    con = ibis.duckdb.connect()
    executed = _record_executions(monkeypatch, con)
    report = _distinct_report([_mean_distinct("unit_distinct")], con=con)

    with pytest.raises(CapabilityError) as raised:
        report.metric("unit_distinct", **KW)
    assert raised.value.code == "report.metric.unsupported"
    errors = cast("tuple[str, ...]", raised.value.context["errors"])
    assert len(errors) == 1
    assert "unit_distinct" in errors[0]
    assert executed == []


@pytest.mark.integration
def test_mean_count_distinct_in_batch_refuses_before_horizon_execution(
    monkeypatch: pytest.MonkeyPatch,
):
    con = ibis.duckdb.connect()
    executed = _record_executions(monkeypatch, con)
    report = _distinct_report(
        [_total_distinct("total_distinct"), _mean_distinct("unit_distinct")], con=con
    )

    with pytest.raises(CapabilityError) as raised:
        report.metrics(["total_distinct", "unit_distinct"], grain="week", start=dt.date(2026, 1, 5))
    assert raised.value.code == "report.metric.unsupported"
    errors = cast("tuple[str, ...]", raised.value.context["errors"])
    assert len(errors) == 1
    assert "unit_distinct" in errors[0]
    assert executed == []


@pytest.mark.integration
def test_ratio_count_distinct_part_is_refused_before_any_read(
    monkeypatch: pytest.MonkeyPatch,
):
    con = ibis.duckdb.connect()
    executed = _record_executions(monkeypatch, con)
    report = _distinct_report([_ratio_distinct("ratio_distinct")], con=con)

    with pytest.raises(CapabilityError) as raised:
        report.metric("ratio_distinct", **KW)
    assert raised.value.code == "report.metric.unsupported"
    errors = cast("tuple[str, ...]", raised.value.context["errors"])
    assert len(errors) == 1
    assert "ratio_distinct" in errors[0]
    assert executed == []


@pytest.mark.integration
def test_total_count_distinct_counts_raw_values_across_days():
    # Control for the refusal: the same data counts 6 distinct raw values in week 1.
    report = _distinct_report([_total_distinct("total_distinct")], con=ibis.duckdb.connect())
    frame = report.metric("total_distinct", **KW).to_frame(backend="pandas")
    wk = frame[frame.period == dt.date(2026, 1, 5)].iloc[0]
    assert wk.value == pytest.approx(6.0)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("aggregation", "expected"),
    [
        ("sum", 12.0),
        ("count", 3.0),
        ("avg_event", 4.0),
        ("avg_calendar_day", 12.0 / 7.0),  # inclusive 7-day week: (6/7 + 18/7) / 2
        ("min", 2.5),
        ("max", 6.0),
    ],
)
def test_mean_controls_on_distinct_fixture_are_unchanged(aggregation: str, expected: float):
    report = _distinct_report([_mean_agg("unit_mean", aggregation)], con=ibis.duckdb.connect())
    frame = report.metric("unit_mean", **KW).to_frame(backend="pandas")
    wk = frame[frame.period == dt.date(2026, 1, 5)].iloc[0]
    assert wk.value == pytest.approx(expected)


@pytest.mark.integration
def test_total_count_distinct_exact_int64_ordinary_and_rolling():
    report = _distinct_report(
        [_total_distinct("total_distinct")],
        con=ibis.duckdb.connect(),
        rows=INT_ROWS,
        schema=INT_SCHEMA,
    )
    frame = report.metric("total_distinct", **KW).to_frame(backend="pandas")
    wk = frame[frame.period == dt.date(2026, 1, 5)].iloc[0]
    assert wk.value == pytest.approx(2.0)

    rolling = report.metric(
        "total_distinct",
        grain="day",
        window=7,
        start=dt.date(2026, 1, 11),
        end=dt.date(2026, 1, 13),
    ).to_frame(backend="pandas")
    assert list(rolling.sort_values("period").value) == [2.0, 2.0, 2.0]


@pytest.mark.integration
@pytest.mark.parametrize(("missing", "expected"), [("skip", 2.0), ("zero", 3.0)])
def test_total_count_distinct_null_policy_controls(missing: str, expected: float):
    # The NULL row sits in week 1. skip drops it; zero reads it as 0, which makes 3.
    rows = [
        *INT_ROWS[:2],
        {
            "user_id": "u2",
            "ts": dt.datetime(2026, 1, 6, 11),
            "event": "purchase",
            "revenue": None,
            "country_code": "US",
        },
    ]
    report = _distinct_report(
        [_total_distinct("total_distinct")],
        con=ibis.duckdb.connect(),
        rows=rows,
        schema=INT_SCHEMA,
        missing=missing,
    )
    frame = report.metric("total_distinct", **KW).to_frame(backend="pandas")
    wk = frame[frame.period == dt.date(2026, 1, 5)].iloc[0]
    assert wk.value == pytest.approx(expected)


@pytest.mark.integration
def test_total_count_distinct_error_policy_refuses_null_value():
    rows = [
        *INT_ROWS[:2],
        {
            "user_id": "u2",
            "ts": dt.datetime(2026, 1, 6, 11),
            "event": "purchase",
            "revenue": None,
            "country_code": "US",
        },
    ]
    report = _distinct_report(
        [_total_distinct("total_distinct")],
        con=ibis.duckdb.connect(),
        rows=rows,
        schema=INT_SCHEMA,
        missing="error",
    )
    with pytest.raises(InvalidRequestError) as raised:
        report.metric("total_distinct", **KW).to_frame(backend="pandas")
    assert raised.value.code == "source.native.fact_null_values"
    assert raised.value.context["null_rows"] == 1


@pytest.mark.integration
def test_total_count_distinct_exact_decimal_ordinary():
    rows = [
        {
            "user_id": "u1",
            "ts": dt.datetime(2026, 1, 5, 10),
            "event": "purchase",
            "revenue": Decimal("1.000000000000000000"),
            "country_code": "US",
        },
        {
            "user_id": "u1",
            "ts": dt.datetime(2026, 1, 6, 10),
            "event": "purchase",
            "revenue": Decimal("1.000000000000000001"),
            "country_code": "US",
        },
    ]
    report = _distinct_report(
        [_total_distinct("total_distinct")],
        con=ibis.duckdb.connect(),
        rows=rows,
        schema={**INT_SCHEMA, "revenue": "decimal(38,18)"},
    )
    frame = report.metric("total_distinct", **KW).to_frame(backend="pandas")
    wk = frame[frame.period == dt.date(2026, 1, 5)].iloc[0]
    assert wk.value == pytest.approx(2.0)


SESSION_ROWS = [
    {
        "session_id": "s1",
        "user_id": "u1",
        "ts": dt.datetime(2026, 1, 5, 10),
        "event": "purchase",
        "amount": 10.0,
    },
    {
        "session_id": "s2",
        "user_id": "u1",
        "ts": dt.datetime(2026, 1, 5, 11),
        "event": "purchase",
        "amount": 20.0,
    },
]


def _session_defs(entities: list[str]) -> dict[str, Any]:
    return {
        "fact_sources": [
            {
                "name": "sessions",
                "sql": "SELECT * FROM raw_sessions",
                "timestamp_column": "ts",
                "entities": entities,
                "facts": [
                    {"name": "purchase", "column": "amount"},
                    {"name": "page_view", "column": None},
                ],
            }
        ],
        "metrics": [
            {
                "type": "mean",
                "name": "spend_per_user",
                "entity": "user_id",
                "fact": "purchase",
                "aggregation": "sum",
            },
            {"type": "active", "name": "buyers", "entity": "user_id", "fact": "purchase"},
            {"type": "conversion", "name": "buy_rate", "entity": "user_id", "fact": "purchase"},
            {"type": "total", "name": "spend_total", "fact": "purchase", "aggregation": "sum"},
        ],
    }


def _session_report(entities: list[str], con=None) -> MetricTrends:
    con = con or ibis.duckdb.connect()
    con.create_table("raw_sessions", ibis.memtable(SESSION_ROWS))
    return MetricTrends.from_definitions(Definitions.model_validate(_session_defs(entities)), con)


@pytest.mark.integration
@pytest.mark.parametrize("metric", ["spend_per_user", "buyers", "buy_rate"])
def test_entity_not_declared_by_source_is_refused(metric: str, monkeypatch: pytest.MonkeyPatch):
    con = ibis.duckdb.connect()
    executed = _record_executions(monkeypatch, con)
    report = _session_report(["session_id"], con=con)

    with pytest.raises(CapabilityError) as raised:
        report.metric(metric, **KW)
    assert raised.value.code == "report.metric.unsupported"
    errors = cast("tuple[str, ...]", raised.value.context["errors"])
    assert len(errors) == 1
    assert metric in errors[0] and "sessions" in errors[0] and "user_id" in errors[0]
    assert executed == []


@pytest.mark.integration
@pytest.mark.parametrize("entities", [["session_id", "user_id"], ["user_id", "session_id"]])
def test_declared_user_entity_reports_user_grain(entities: list[str]):
    report = _session_report(entities)
    frame = report.metric("spend_per_user", **KW).to_frame(backend="pandas")
    wk = frame[frame.period == dt.date(2026, 1, 5)].iloc[0]
    assert wk.n == 1
    assert wk.value == pytest.approx(30.0)

    buyers = report.metric("buyers", **KW).to_frame(backend="pandas")
    assert buyers[buyers.period == dt.date(2026, 1, 5)].iloc[0].value == pytest.approx(1.0)

    rate = report.metric("buy_rate", **KW).to_frame(backend="pandas")
    assert rate[rate.period == dt.date(2026, 1, 5)].iloc[0].value == pytest.approx(1.0)


@pytest.mark.integration
def test_entity_less_total_still_uses_first_source_entity():
    report = _session_report(["session_id"])
    frame = report.metric("spend_total", **KW).to_frame(backend="pandas")
    assert frame[frame.period == dt.date(2026, 1, 5)].iloc[0].value == pytest.approx(30.0)


@pytest.mark.integration
def test_batch_collects_every_undeclared_entity_before_execution(monkeypatch: pytest.MonkeyPatch):
    con = ibis.duckdb.connect()
    con.create_table("raw_sessions", ibis.memtable(SESSION_ROWS))
    executed = _record_executions(monkeypatch, con)
    report = MetricTrends.from_definitions(
        Definitions.model_validate(_session_defs(["session_id"])), con
    )

    with pytest.raises(CapabilityError) as raised:
        report.metrics(
            ["spend_total", "spend_per_user", "buyers"], grain="day", start=dt.date(2026, 1, 5)
        )
    assert raised.value.code == "report.metric.unsupported"
    errors = cast("tuple[str, ...]", raised.value.context["errors"])
    assert len(errors) == 2
    assert executed == []


RATIO_PURCHASE_ROWS = [
    {"user_id": "u1", "ts": dt.datetime(2026, 1, 5, 10), "event": "purchase", "amount": 10.0},
    {"user_id": "u1", "ts": dt.datetime(2026, 1, 5, 12), "event": "purchase", "amount": 20.0},
]
RATIO_SESSION_ROWS = [
    {
        "session_id": "s1",
        "user_id": "u1",
        "ts": dt.datetime(2026, 1, 5, 9),
        "event": "session_start",
    },
    {
        "session_id": "s2",
        "user_id": "u1",
        "ts": dt.datetime(2026, 1, 5, 11),
        "event": "session_start",
    },
]


def _ratio_defs(session_entities: list[str], numerator: str, denominator: str) -> dict[str, Any]:
    return {
        "fact_sources": [
            {
                "name": "purchases",
                "sql": "SELECT * FROM raw_purchases",
                "timestamp_column": "ts",
                "entities": ["user_id"],
                "facts": [{"name": "purchase", "column": "amount"}],
            },
            {
                "name": "sessions",
                "sql": "SELECT * FROM raw_sessions",
                "timestamp_column": "ts",
                "entities": session_entities,
                "facts": [{"name": "session_start", "column": None}],
            },
        ],
        "metrics": [
            {
                "type": "ratio",
                "name": "purchases_per_session",
                "entity": "user_id",
                "numerator": {"fact": numerator, "aggregation": "count"},
                "denominator": {"fact": denominator, "aggregation": "count"},
            }
        ],
    }


@pytest.mark.integration
@pytest.mark.parametrize(
    ("numerator", "denominator", "operand"),
    [("purchase", "session_start", "denominator"), ("session_start", "purchase", "numerator")],
)
def test_ratio_operand_missing_entity_is_refused(
    numerator: str, denominator: str, operand: str, monkeypatch: pytest.MonkeyPatch
):
    con = ibis.duckdb.connect()
    con.create_table("raw_purchases", ibis.memtable(RATIO_PURCHASE_ROWS))
    con.create_table("raw_sessions", ibis.memtable(RATIO_SESSION_ROWS))
    executed = _record_executions(monkeypatch, con)
    report = MetricTrends.from_definitions(
        Definitions.model_validate(_ratio_defs(["session_id"], numerator, denominator)), con
    )

    with pytest.raises(CapabilityError) as raised:
        report.metric("purchases_per_session", **KW)
    assert raised.value.code == "report.metric.unsupported"
    errors = cast("tuple[str, ...]", raised.value.context["errors"])
    assert len(errors) == 1
    assert operand in errors[0] and "sessions" in errors[0]
    assert executed == []


@pytest.mark.integration
def test_ratio_with_both_operands_declaring_entity_reports():
    con = ibis.duckdb.connect()
    con.create_table("raw_purchases", ibis.memtable(RATIO_PURCHASE_ROWS))
    con.create_table("raw_sessions", ibis.memtable(RATIO_SESSION_ROWS))
    report = MetricTrends.from_definitions(
        Definitions.model_validate(
            _ratio_defs(["session_id", "user_id"], "purchase", "session_start")
        ),
        con,
    )
    frame = report.metric("purchases_per_session", **KW).to_frame(backend="pandas")
    wk = frame[frame.period == dt.date(2026, 1, 5)].iloc[0]
    assert wk.n == 1
    assert wk.value == pytest.approx(1.0)  # 2 purchases / 2 session starts
