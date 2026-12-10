"""Daily and as-of views over definitions-built experiments."""

from __future__ import annotations

import math
import shutil
import warnings
from datetime import UTC, date, datetime
from typing import Any, cast

import numpy as np
import pytest

from increment import View, from_definitions, from_unit_day_artifact, workflows
from increment.artifacts import publish_unit_day_artifact
from increment.breakout.estimates import DailyLiftEstimate, DailyMetricValue
from increment.errors import IncrementWarning, InvalidRequestError, UnsupportedRequestError
from increment.evidence import BreakoutIdentity
from increment.semantics.models import (
    AnalysisPlan,
    Definitions,
    MeanMetric,
    MultiplicitySpec,
    RetentionMetric,
)
from increment.workflows import breakout_summaries, experiment_definition
from tests._unit_boundary import backend_fixture
from tests.analysis_factory import (
    bound_source,
    make_binding,
    make_binding_like,
    view_readout,
)
from tests.warning_codes import warning_codes


@backend_fixture(scope="module")
def retention_cuped_con():
    """Seed enough first-cohort units for every retention lift slice to estimate."""
    import ibis

    from examples._seed import seed_event_log

    con = ibis.duckdb.connect()
    seed_event_log(con, n_units=50_000, with_pre_period=True)
    return con


def _analysis_with_country_breakout(con) -> tuple[Any, Any]:
    """Build an ``(experiment, resolver)`` pair with one MeanMetric and a single
    ``country`` breakout (US/CA, deliberately different control-arm means
    so a cross-segment mixup would flip a lift's sign) - bypasses
    ``load()``'s YAML-file requirement the same way
    ``tests/query/test_builders.py``'s ``_analysis_with_cross_source_breakouts``
    does, since the builder's only file-reading step is
    ``load(definitions_path)``.
    """
    if "breakout_run_events" not in con.list_tables():
        # Exposure: 2 control + 2 treatment units per country.
        exposure_groups = {
            "US": {"control": ["bu1", "bu2"], "treatment": ["bu3", "bu4"]},
            "CA": {"control": ["bu5", "bu6"], "treatment": ["bu7", "bu8"]},
        }
        country_by_unit = {
            uid: country
            for country, groups in exposure_groups.items()
            for units in groups.values()
            for uid in units
        }
        exposure_rows = [
            {
                "user_id": uid,
                "ts": datetime(2025, 6, 1, 9, 0, 0),
                "event": "page_view",
                "group_id": group_id,
                "country_code": country,
                "revenue": None,
                # first_exposures' dedup semi-joins on (unit_id, experiment_id): a NULL experiment_id never matches itself (SQL NULL = NULL is not true), so every row needs the real experiment name.
                "experiment_id": "breakout_run_exp",
            }
            for country, groups in exposure_groups.items()
            for group_id, units in groups.items()
            for uid in units
        ]
        # Revenue (mean-metric fact), one purchase per unit: US control mean=10, US treatment mean=15 (+50% lift); CA control mean=20, CA treatment mean=15 (-25% lift) - opposite-signed so cross-segment contamination flips a sign.
        revenue_by_unit = {
            "bu1": 9.0,
            "bu2": 11.0,
            "bu3": 14.0,
            "bu4": 16.0,
            "bu5": 19.0,
            "bu6": 21.0,
            "bu7": 14.0,
            "bu8": 16.0,
        }
        purchase_rows = [
            {
                "user_id": uid,
                "ts": datetime(2025, 6, 2, 9, 0, 0),
                "event": "purchase",
                "group_id": None,
                "country_code": country_by_unit[uid],
                "revenue": amount,
                "experiment_id": None,
            }
            for uid, amount in revenue_by_unit.items()
        ]
        con.create_table("breakout_run_events", obj=exposure_rows + purchase_rows)

    defs = Definitions.model_validate(
        {
            "dialect": "duckdb",
            "fact_sources": [
                {
                    "name": "events",
                    "sql": "SELECT * FROM breakout_run_events",
                    "timestamp_column": "ts",
                    "entities": ["user_id"],
                    "facts": [
                        {"name": "page_view", "column": None},
                        {"name": "purchase", "column": "revenue"},
                    ],
                    "properties": [
                        {
                            "name": "country",
                            "column": "country_code",
                            "dtype": "string",
                            "as_of": "static",
                        }
                    ],
                }
            ],
            "exposures": [{"name": "e", "fact": "page_view"}],
            "metrics": [
                {
                    "type": "mean",
                    "name": "revenue",
                    "entity": "user_id",
                    "fact": "purchase",
                    "aggregation": "sum",
                }
            ],
            "experiments": [
                {
                    "name": "breakout_run_exp",
                    "exposure": "e",
                    "unit": "user_id",
                    "start": "2025-06-01",
                    "control_group": "control",
                    "plan": {"secondaries": ["revenue"]},
                    "breakouts": [{"property": "country", "source": "events"}],
                }
            ],
        }
    )

    return make_binding(con, defs)


@pytest.fixture(scope="module")
def country_daily_lift_by_segment(con):
    """Plain ``run_daily_lift(dimension="country")`` on the country fixture,
    computed once and shared the same way."""
    return view_readout(
        *_analysis_with_country_breakout(con),
        View(view="daily", grain="daily", segment=BreakoutIdentity("country", None)),
    )


def _analysis_with_daily_events(con) -> tuple[Any, Any]:
    """Build an ``(experiment, resolver)`` pair (no breakout) whose revenue events
    span 2 distinct calendar days with deliberately different per-day arm
    means (day 1: treatment > control; day 2: treatment < control) - the
    time-axis analogue of ``_analysis_with_country_breakout``'s
    opposite-signed-lift design, so a bug that mixed two days' moments
    into one ``estimate_lift`` call would show up as a wrong sign, not
    just a slightly-off number.
    """
    if "daily_run_events" not in con.list_tables():
        exposure_rows = [
            {
                "user_id": uid,
                "ts": datetime(2025, 6, 1, 9, 0, 0),
                "event": "page_view",
                "group_id": group_id,
                "revenue": None,
                "experiment_id": "daily_run_exp",
            }
            for group_id, units in {
                "control": ["du1", "du2"],
                "treatment": ["du3", "du4"],
            }.items()
            for uid in units
        ]
        # Day 1: control mean=10, treatment mean=14 (+lift). Day 2: control mean=20, treatment mean=14 (-lift) - opposite-signed lift per day, so cross-day contamination shows as a wrong sign.
        purchases = {
            (datetime(2025, 6, 1, 10, 0, 0), "du1"): 9.0,
            (datetime(2025, 6, 1, 10, 0, 0), "du2"): 11.0,
            (datetime(2025, 6, 1, 10, 0, 0), "du3"): 13.0,
            (datetime(2025, 6, 1, 10, 0, 0), "du4"): 15.0,
            (datetime(2025, 6, 2, 10, 0, 0), "du1"): 19.0,
            (datetime(2025, 6, 2, 10, 0, 0), "du2"): 21.0,
            (datetime(2025, 6, 2, 10, 0, 0), "du3"): 13.0,
            (datetime(2025, 6, 2, 10, 0, 0), "du4"): 15.0,
        }
        purchase_rows = [
            {
                "user_id": uid,
                "ts": ts,
                "event": "purchase",
                "group_id": None,
                "revenue": amount,
                "experiment_id": None,
            }
            for (ts, uid), amount in purchases.items()
        ]
        con.create_table("daily_run_events", obj=exposure_rows + purchase_rows)

    defs = Definitions.model_validate(
        {
            "dialect": "duckdb",
            "fact_sources": [
                {
                    "name": "events",
                    "sql": "SELECT * FROM daily_run_events",
                    "timestamp_column": "ts",
                    "entities": ["user_id"],
                    "facts": [
                        {"name": "page_view", "column": None},
                        {"name": "purchase", "column": "revenue"},
                    ],
                }
            ],
            "exposures": [{"name": "e", "fact": "page_view"}],
            "metrics": [
                {
                    "type": "mean",
                    "name": "revenue",
                    "entity": "user_id",
                    "fact": "purchase",
                    "aggregation": "sum",
                }
            ],
            "experiments": [
                {
                    "name": "daily_run_exp",
                    "exposure": "e",
                    "unit": "user_id",
                    "start": "2025-06-01",
                    "end": "2025-06-02",
                    "control_group": "control",
                    "plan": {"secondaries": ["revenue"]},
                }
            ],
        }
    )

    return make_binding(con, defs)


def _forbid_database_reads(monkeypatch, con):
    def fail(*args, **kwargs):
        raise AssertionError("readout performed a warehouse query before refusing")

    monkeypatch.setattr(con, "raw_sql", fail)
    monkeypatch.setattr(con, "execute", fail)
    monkeypatch.setattr(con, "to_pyarrow", fail)


@pytest.fixture(scope="module")
def daily_events_daily_values(con):
    """Plain ``run_daily()`` on the daily fixture, computed once - the
    tests below assert different facets of one deterministic readout."""
    return view_readout(
        *_analysis_with_daily_events(con), View(view="daily", grain="daily", values=True)
    )


@pytest.fixture(scope="module")
def daily_events_daily_lifts(con):
    """Plain ``run_daily_lift()`` on the daily fixture, computed once and
    shared the same way."""
    return view_readout(*_analysis_with_daily_events(con), View(view="daily", grain="daily"))


def test_run_daily_returns_per_day_metric_values(daily_events_daily_values):
    """The daily values view wires daily_group_summary (no
    breakout dimension) into run_daily and returns one DailyMetricValue
    per (day x arm), with per-day absolute means matching the day's
    actual purchase amounts."""
    results = daily_events_daily_values

    assert len(results) == 4  # 1 metric x 2 days x 2 arms
    for r in results:
        assert isinstance(r, DailyMetricValue)
        assert r.metric == "revenue"
        assert r.n == 2
        assert r.value.lb is not None and r.value.ub is not None
        assert r.value.lb < r.value.value < r.value.ub

    by_key = {(r.ds, r.group_id): r for r in results}
    assert set(by_key) == {
        (date(2025, 6, 1), "control"),
        (date(2025, 6, 1), "treatment"),
        (date(2025, 6, 2), "control"),
        (date(2025, 6, 2), "treatment"),
    }
    assert by_key[(date(2025, 6, 1), "control")].value.value == pytest.approx(10.0)
    assert by_key[(date(2025, 6, 1), "treatment")].value.value == pytest.approx(14.0)
    assert by_key[(date(2025, 6, 2), "control")].value.value == pytest.approx(20.0)
    assert by_key[(date(2025, 6, 2), "treatment")].value.value == pytest.approx(14.0)


def test_run_daily_lift_returns_per_day_lift_estimates(daily_events_daily_lifts):
    """The daily lift view wires daily_group_summary
    into run_daily_lift and returns one DailyLiftEstimate per (day x
    method x treatment arm), correctly isolated per day (day 1: positive
    lift, day 2: negative lift - opposite signs, not cross-contaminated
    across days)."""
    results = daily_events_daily_lifts

    assert len(results) == 2  # 1 metric x 1 method x 1 treatment arm x 2 days
    for r in results:
        assert isinstance(r, DailyLiftEstimate)
        assert r.metric == "revenue"
        assert r.group_id == "treatment"

    by_day = {r.ds: r for r in results}
    assert set(by_day) == {date(2025, 6, 1), date(2025, 6, 2)}
    assert by_day[date(2025, 6, 1)].require_lift().value > 0, (
        "day 1 treatment (14) > control (10) -- expected positive lift"
    )
    assert by_day[date(2025, 6, 2)].require_lift().value < 0, (
        "day 2 treatment (14) < control (20) -- expected negative lift"
    )


def test_run_daily_lift_inherits_declared_plan_alpha(con):
    """The daily lift view must use the declared plan's ``alpha``
    instead of a hardcoded 0.05: a plan declared with alpha=0.1 (a 90%
    interval) must produce visibly narrower confidence intervals than
    the same fixture's default (alpha=0.05, 95% interval) readout, and
    each estimate's own ``lift.alpha`` must reflect the declared value."""
    base_experiment, base_resolver = _analysis_with_daily_events(con)
    narrow_alpha_experiment, narrow_alpha_resolver = make_binding_like(
        base_resolver, plan=AnalysisPlan(alpha=0.1, secondaries=["revenue"])
    )

    default_results = view_readout(
        base_experiment, base_resolver, View(view="daily", grain="daily")
    )
    narrow_results = view_readout(
        narrow_alpha_experiment, narrow_alpha_resolver, View(view="daily", grain="daily")
    )

    assert len(default_results) == len(narrow_results) == 2
    for r in default_results:
        assert r.lift is not None
        assert r.require_lift().alpha == pytest.approx(0.05)
    for r in narrow_results:
        assert r.lift is not None
        assert r.require_lift().alpha == pytest.approx(0.1)

    default_by_day = {r.ds: r for r in default_results}
    narrow_by_day = {r.ds: r for r in narrow_results}
    for ds in default_by_day:
        default_lift = default_by_day[ds].lift
        narrow_lift = narrow_by_day[ds].lift
        assert (
            default_lift is not None and default_lift.lb is not None and default_lift.ub is not None
        )
        assert narrow_lift is not None and narrow_lift.lb is not None and narrow_lift.ub is not None
        default_width = default_lift.ub - default_lift.lb
        narrow_width = narrow_lift.ub - narrow_lift.lb
        assert narrow_width < default_width, (
            f"alpha=0.1 (90% CI) must be narrower than alpha=0.05 (95% CI) on {ds}"
        )


def test_run_daily_and_run_daily_lift_empty_when_no_metrics(con):
    """Both un-broken-out daily methods return [] when the experiment
    declares no metrics - mirrors run_breakout's own empty-input
    contract (there: no breakouts; here: no metrics)."""
    analysis = _analysis_with_daily_events(con)
    analysis = make_binding_like(analysis[1], [], plan=AnalysisPlan())

    assert view_readout(*analysis, View(view="daily", grain="daily", values=True)) == []
    assert view_readout(*analysis, View(view="daily", grain="daily")) == []


_DAY_AXIS_SCOPES = (
    View(view="daily", grain="daily", values=True),
    View(view="asof", grain="asof", values=True),
    View(view="daily", grain="daily"),
    View(view="asof", grain="asof"),
)


@pytest.mark.integration
def test_empty_day_axis_selections_do_not_capture_or_read(con, monkeypatch):
    experiment, resolver = _analysis_with_daily_events(con)
    create_table = con.create_table

    def deny_snapshot(name, expr, **kwargs):
        if kwargs.get("temp"):
            pytest.fail("empty day-axis selection attempted a TEMP capture")
        return create_table(name, expr, **kwargs)

    monkeypatch.setattr(con, "create_table", deny_snapshot)
    _forbid_database_reads(monkeypatch, con)
    for scope in _DAY_AXIS_SCOPES:
        assert list(view_readout(experiment, resolver, scope, metrics=[])) == []


@pytest.mark.integration
def test_empty_asof_lift_keeps_implicit_compliance_capture(con, monkeypatch):
    experiment, resolver = _analysis_with_asof_encouragement_events(con)
    create_table = con.create_table
    captured = []

    def record_snapshot(name, expr, **kwargs):
        if kwargs.get("temp"):
            captured.append(name)
        return create_table(name, expr, **kwargs)

    monkeypatch.setattr(con, "create_table", record_snapshot)
    rows = view_readout(experiment, resolver, View(view="asof", grain="asof"), metrics=[])

    assert rows
    assert {row.estimand for row in rows} == {"compliance"}
    assert captured
    assert rows.metadata is not None
    assert rows.metadata.coherence == "captured"
    assert set(rows.metadata.effective_modes.values()) == {"captured"}


@pytest.mark.integration
def test_day_axis_live_coherence_works_without_temp_privileges(con, monkeypatch):
    experiment, resolver = _analysis_with_daily_events(con)
    create_table = con.create_table

    def deny_snapshot(name, expr, **kwargs):
        if kwargs.get("temp"):
            raise PermissionError("TEMP creation denied")
        return create_table(name, expr, **kwargs)

    monkeypatch.setattr(con, "create_table", deny_snapshot)
    for scope in _DAY_AXIS_SCOPES:
        rows = view_readout(experiment, resolver, scope, coherence="live")
        assert rows


def test_run_daily_raises_when_experiment_has_retention_metric(con):
    """The daily values view raises naming a
    RetentionMetric present in the experiment's metrics/guardrails,
    checked up front, before any query runs (see run_daily's own
    ``Raises`` docstring entry)."""
    analysis = _analysis_with_daily_events(con)
    analysis = make_binding_like(
        analysis[1],
        [
            *workflows.metrics(*analysis),
            RetentionMetric(
                name="d7_retention", entity="user_id", fact="page_view", threshold_days=7
            ),
        ],
    )

    with pytest.raises(InvalidRequestError) as raised:
        view_readout(*analysis, View(view="daily", grain="daily", values=True))
    assert raised.value.code == "breakout.retention.unbounded"
    assert raised.value.context["names"] == ("d7_retention",)


def test_run_daily_lift_raises_when_experiment_has_retention_metric(con):
    """The daily lift view raises naming a
    RetentionMetric present in the experiment's metrics/guardrails -
    same up-front check as run_daily, never a partial-then-crash loop."""
    analysis = _analysis_with_daily_events(con)
    analysis = make_binding_like(
        analysis[1],
        [
            *workflows.metrics(*analysis),
            RetentionMetric(
                name="d7_retention", entity="user_id", fact="page_view", threshold_days=7
            ),
        ],
    )

    with pytest.raises(InvalidRequestError) as raised:
        view_readout(*analysis, View(view="daily", grain="daily"))
    assert raised.value.code == "breakout.retention.unbounded"
    assert raised.value.context["names"] == ("d7_retention",)


def test_run_daily_lift_raises_for_encouragement_design_before_any_query_runs(con, monkeypatch):
    """Daily inference is refused for an Encouragement design before any
    query. The public warehouse connection is guarded to prove ordering."""
    experiment, resolver = _analysis_with_asof_encouragement_events(con)
    _forbid_database_reads(monkeypatch, con)

    with pytest.raises(InvalidRequestError) as raised:
        view_readout(experiment, resolver, View(view="daily", grain="daily"))
    assert raised.value.code == "facade.analysis.encouragement_daily_late"


def test_run_daily_and_run_daily_lift_unaffected_without_retention_metric(
    daily_events_daily_values, daily_events_daily_lifts
):
    """Neither method's new guard fires for an experiment whose declared
    metrics/guardrails contain no RetentionMetric - both still return
    their normal per-day results."""
    assert daily_events_daily_values != []
    assert daily_events_daily_lifts != []


def test_run_daily_metrics_override_excludes_retention_metric(con):
    """Passing `metrics=` lets a caller scope the call to the
    non-Retention subset even though the experiment's full declared list still
    contains a RetentionMetric.
    """
    analysis = _analysis_with_daily_events(con)
    retention = RetentionMetric(
        name="d7_retention", entity="user_id", fact="page_view", threshold_days=7
    )
    analysis = make_binding_like(analysis[1], [*workflows.metrics(*analysis), retention])
    non_retention = [m for m in workflows.metrics(*analysis) if not isinstance(m, RetentionMetric)]

    assert (
        view_readout(
            *analysis, View(view="daily", grain="daily", values=True), metrics=non_retention
        )
        != []
    )
    assert view_readout(*analysis, View(view="daily", grain="daily"), metrics=non_retention) != []


@pytest.fixture(scope="module")
def cohort_daily_values(con, tmp_path_factory):
    """``run_daily`` over the mean metrics plus a bounded retention metric on
    new_onboarding_v2, computed once - shared by the cohort-series tests."""
    definitions = tmp_path_factory.mktemp("cohort") / "example-definitions"
    shutil.copytree("examples/definitions", definitions)
    experiment, resolver = from_definitions(definitions, con, experiment_name="new_onboarding_v2")
    bounded = next(
        m for m in workflows.metrics(experiment, resolver) if m.name == "d7_retention"
    ).model_copy(update={"threshold_days": (7, 14)})
    mean_metrics = [
        m for m in workflows.metrics(experiment, resolver) if not isinstance(m, RetentionMetric)
    ]
    return view_readout(
        experiment,
        resolver,
        View(view="daily", grain="daily", values=True),
        metrics=[*mean_metrics, bounded],
    )


def test_run_daily_returns_cohort_indexed_retention_rows(cohort_daily_values):
    """Retention rows carry ds_basis='cohort'; other metrics stay 'calendar'.

    new_onboarding_v2's u1-u4 are all exposed 2025-01-20; d7_retention
    (band [7, 14)) matures for all four on 2025-02-03.
    """
    results = cohort_daily_values

    retention_rows = [r for r in results if r.metric == "d7_retention"]
    other_rows = [r for r in results if r.metric != "d7_retention"]
    assert retention_rows, "retention must produce a cohort series"
    assert other_rows, "other metrics must keep their activity series"
    assert all(r.ds_basis == "cohort" for r in retention_rows)
    assert all(r.ds_basis == "calendar" for r in other_rows)
    assert retention_rows[0].ds == date(2025, 1, 20), "cohort ds is the exposure date"
    # Regression pin: the band migration must not move the cohort series' numbers. One cohort (2025-01-20), band [7,14): control={u1 (day7->y=1), u2 (day6, before band->y=0)}->mean 0.5; treatment={u3 (day8), u4 (day9)}->mean 1.0.
    by_arm = {r.group_id: r for r in retention_rows}
    assert set(by_arm) == {"control", "treatment"}
    assert by_arm["control"].value.value == pytest.approx(0.5)
    assert by_arm["treatment"].value.value == pytest.approx(1.0)
    assert by_arm["control"].n == 2 and by_arm["treatment"].n == 2


def test_run_daily_lift_returns_cohort_indexed_retention_rows(con, example_definitions):
    experiment, resolver = from_definitions(
        example_definitions, con, experiment_name="new_onboarding_v2"
    )
    bounded = next(
        m for m in workflows.metrics(experiment, resolver) if m.name == "d7_retention"
    ).model_copy(update={"threshold_days": (7, 14)})
    estimates = view_readout(
        experiment, resolver, View(view="daily", grain="daily"), metrics=[bounded]
    )
    assert estimates
    assert all(e.ds_basis == "cohort" for e in estimates)


def test_run_daily_still_rejects_unbounded_retention_metric(con, example_definitions):
    """Both cohort-view entry points refuse an unbounded band, and the
    error routes the caller to the as-of view: on the cohort axis an
    unbounded band's slope would measure observation time, not retention
    (newer cohorts have simply been watched less, and elapsed observation
    time is perfectly collinear with the cohort axis)."""
    experiment, resolver = from_definitions(
        example_definitions, con, experiment_name="new_onboarding_v2"
    )
    unbounded = RetentionMetric(
        name="d7_retention", entity="user_id", fact="page_view", threshold_days=7
    )
    with pytest.raises(InvalidRequestError) as raised:
        view_readout(
            experiment,
            resolver,
            View(view="daily", grain="daily", values=True),
            metrics=[unbounded],
        )
    assert raised.value.code == "breakout.retention.unbounded"
    assert raised.value.context["names"] == ("d7_retention",)
    with pytest.raises(InvalidRequestError) as raised_lift:
        view_readout(experiment, resolver, View(view="daily", grain="daily"), metrics=[unbounded])
    assert raised_lift.value.code == "breakout.retention.unbounded"


def test_run_daily_cohort_series_ends_before_the_activity_series(cohort_daily_values):
    """The lagged fill is visible: retention's last cohort precedes the cutoff."""
    results = cohort_daily_values
    last_retention = max(r.ds for r in results if r.metric == "d7_retention")
    last_other = max(r.ds for r in results if r.metric != "d7_retention")
    assert last_retention < last_other


def _analysis_with_stale_retention_data(con) -> tuple[Any, Any]:
    """Build an ``(experiment, resolver)`` pair (no breakout) with one bounded
    RetentionMetric where the fact source's real data stops well before
    the cohort's maturity date, but ``observation_end`` is declared far
    enough out that - WITHOUT the ``data_as_of`` cap threaded from the
    real fact table - the cohort would wrongly be treated as matured.

    4 units all exposed 2025-08-01 (2 per arm). c1/t1 return via an
    ``app_open`` event on 2025-08-02 (a real, already-loaded event); c2/t2
    have no ``app_open`` row at all - indistinguishable, in the raw
    event data, between "did not return" and "data for that unit hasn't
    loaded yet". The fact source's freshness bound comes from the metric's
    own fact (``app_open``, filtered via ``event == fact`` - see
    the source's ``data_as_of``), whose last event is
    2025-08-02, long before the cohort's maturity date (exposure + window_days=10 =
    2025-08-11). ``observation_end=2025-12-01`` is declared far past that
    maturity date, so only the ``data_as_of`` cap can prevent the cohort
    from being (wrongly) admitted.
    """
    if "stale_retention_events" not in con.list_tables():
        exposure_rows = [
            {
                "unit_id": uid,
                "ts": datetime(2025, 8, 1, 9, 0, 0),
                "event": "page_view",
                "group_id": group_id,
                "experiment_id": "stale_retention_exp",
            }
            for group_id, units in {
                "control": ["c1", "c2"],
                "treatment": ["t1", "t2"],
            }.items()
            for uid in units
        ]
        return_rows = [
            {
                "unit_id": uid,
                "ts": datetime(2025, 8, 2, 10, 0, 0),
                "event": "app_open",
                "group_id": None,
                "experiment_id": None,
            }
            for uid in ["c1", "t1"]
        ]
        con.create_table("stale_retention_events", obj=exposure_rows + return_rows)

    defs = Definitions.model_validate(
        {
            "dialect": "duckdb",
            "fact_sources": [
                {
                    "name": "events",
                    "sql": "SELECT * FROM stale_retention_events",
                    "timestamp_column": "ts",
                    "entities": ["unit_id"],
                    "facts": [
                        {"name": "page_view", "column": None},
                        {"name": "app_open", "column": None},
                    ],
                }
            ],
            "exposures": [{"name": "e", "fact": "page_view"}],
            "metrics": [
                {
                    "type": "retention",
                    "name": "returned",
                    "entity": "unit_id",
                    "fact": "app_open",
                    "threshold_days": [1, 10],
                }
            ],
            "experiments": [
                {
                    "name": "stale_retention_exp",
                    "exposure": "e",
                    "unit": "unit_id",
                    "start": "2025-08-01",
                    "end": "2025-08-01",
                    "observation_end": "2025-12-01",
                    "control_group": "control",
                    "plan": {"secondaries": ["returned"]},
                }
            ],
        }
    )

    return make_binding(con, defs)


def test_run_daily_retention_cohort_censored_by_real_fact_table_data_as_of(con):
    """``_data_as_of`` must reach a real censoring decision through
    the daily values view, not just through the builder
    functions directly (Step 3's unit test already covers the builder
    level in isolation).

    Without the fix, the sole 2025-08-01 cohort would be admitted (its
    maturity date 2025-08-11 is well within the declared
    observation_end=2025-12-01), scoring c2/t2 as "not returned" for a
    period the data pipeline has not even loaded through yet. With
    ``_data_as_of`` correctly threaded from the real ``events`` fact
    table (whose last row is 2025-08-02), the cohort is censored -
    dropped entirely, not scored - so run_daily returns no rows at all.
    """
    experiment, resolver = _analysis_with_stale_retention_data(con)
    with pytest.warns(IncrementWarning) as rec:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"fetch_arrow_table\(\) is deprecated, use to_arrow_table\(\) instead\.",
                category=DeprecationWarning,
                module=r"ibis\.backends\.duckdb",
            )
            results = view_readout(
                experiment, resolver, View(view="daily", grain="daily", values=True)
            )
    assert "frame.censoring.dropped_units" in warning_codes(rec)
    assert results == [], (
        "the only cohort (2025-08-01) matures 2025-08-11, well past the "
        "fact table's real data (2025-08-02) -- data_as_of must censor it, "
        "not the declared observation_end=2025-12-01 alone"
    )


def _analysis_with_boundary_sensitive_freshness(con, day_boundary) -> tuple[Any, Any]:
    """Build an ``(experiment, resolver)`` pair whose censoring decision hinges on WHICH
    calendar ``_data_as_of`` buckets the last loaded fact into.

    One cohort exposed 2025-08-01 09:00 UTC (04:00 local under UTC-05:00
    - Aug 1 in both calendars) with a day-1 retention band
    (``threshold_days: [1, 2]``), so the last day the cohort's outcome
    depends on is day 1, 2025-08-02. c1/t1 return on day 0 and day 1.
    The metric's fact (``app_open``) last loaded 2025-08-02 03:10 UTC -
    UTC day Aug 2, but local day Aug 1 (22:10) under
    ``day_boundary="UTC-05:00"``. Under UTC the cohort is exactly mature
    (final day Aug 2 <= data_as_of Aug 2) and gets scored; under the
    declared boundary the pipeline has NOT loaded through local Aug 2,
    so the same instants must censor the cohort. ``observation_end`` is
    declared far out so only the ``data_as_of`` cap can censor.
    """
    if "boundary_freshness_events" not in con.list_tables():
        exposure_rows = [
            {
                "unit_id": uid,
                "ts": datetime(2025, 8, 1, 9, 0, 0),
                "event": "page_view",
                "group_id": group_id,
                "experiment_id": "boundary_freshness_exp",
            }
            for group_id, units in {
                "control": ["c1", "c2"],
                "treatment": ["t1", "t2"],
            }.items()
            for uid in units
        ]
        return_rows = [
            {
                "unit_id": uid,
                "ts": ts,
                "event": "app_open",
                "group_id": None,
                "experiment_id": None,
            }
            for uid in ["c1", "t1"]
            # A day-0 return plus a day-1 return that doubles as the freshness row: the 2025-08-02 03:10 UTC max is what _data_as_of buckets (UTC day Aug 2, local day Aug 1).
            for ts in [datetime(2025, 8, 1, 12, 0, 0), datetime(2025, 8, 2, 3, 10, 0)]
        ]
        con.create_table("boundary_freshness_events", obj=exposure_rows + return_rows)

    defs = Definitions.model_validate(
        {
            "dialect": "duckdb",
            "fact_sources": [
                {
                    "name": "events",
                    "sql": "SELECT * FROM boundary_freshness_events",
                    "timestamp_column": "ts",
                    "entities": ["unit_id"],
                    "facts": [
                        {"name": "page_view", "column": None},
                        {"name": "app_open", "column": None},
                    ],
                }
            ],
            "exposures": [{"name": "e", "fact": "page_view"}],
            "metrics": [
                {
                    "type": "retention",
                    "name": "returned",
                    "entity": "unit_id",
                    "fact": "app_open",
                    "threshold_days": [1, 2],
                }
            ],
            "experiments": [
                {
                    "name": "boundary_freshness_exp",
                    "exposure": "e",
                    "unit": "unit_id",
                    "start": "2025-08-01",
                    "end": "2025-08-01",
                    "observation_end": "2025-12-01",
                    "control_group": "control",
                    "plan": {"secondaries": ["returned"]},
                    "day_boundary": day_boundary,
                }
            ],
        }
    )

    return make_binding(con, defs)


def test_run_daily_censors_on_the_local_data_as_of_day(con):
    """The censoring CONSEQUENCE of the localized freshness day: the same
    instants admit the exactly-mature Aug 1 cohort under UTC (data_as_of
    Aug 2) but censor it under ``UTC-05:00`` (data_as_of local Aug 1 -
    the pipeline has not loaded through the band's final day)."""
    utc_experiment, utc_resolver = _analysis_with_boundary_sensitive_freshness(con, "UTC")
    assert (
        view_readout(utc_experiment, utc_resolver, View(view="daily", grain="daily", values=True))
        != []
    ), "under UTC the cohort matures exactly on data_as_of (2025-08-02) and must be scored"

    localized_experiment, localized_resolver = _analysis_with_boundary_sensitive_freshness(
        con, "UTC-05:00"
    )
    with pytest.warns(IncrementWarning) as rec:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"fetch_arrow_table\(\) is deprecated, use to_arrow_table\(\) instead\.",
                category=DeprecationWarning,
                module=r"ibis\.backends\.duckdb",
            )
            localized_results = view_readout(
                localized_experiment,
                localized_resolver,
                View(view="daily", grain="daily", values=True),
            )
    assert "frame.censoring.dropped_units" in warning_codes(rec)
    assert localized_results == [], (
        "under UTC-05:00 the last app_open row is local 2025-08-01 -- the "
        "band's final day (2025-08-02) is past the pipeline's local "
        "freshness and must be censored"
    )


def _analysis_with_boundary_sensitive_horizon(con, day_boundary) -> tuple[Any, Any]:
    """Build a RUNNING-experiment ``(experiment, resolver)`` pair (no ``end``, no
    ``observation_end``) whose spine right edge can only come from the
    source-provided union event horizon.

    With ``observation_horizon`` unset, ``panel_spine`` falls back to the
    ``end_date`` the facade threads in - ``union_event_horizon(...,
    self._experiment)``. One cohort exposed 2025-08-01 09:00 UTC (04:00
    local under UTC-05:00 - Aug 1 in both calendars) with a plain count
    metric (no ``window_days``). The latest ``app_open`` lands 2025-08-05
    02:00 UTC - UTC day Aug 5, but local day Aug 4 (21:00) under
    ``UTC-05:00`` - so the spine's right edge, and with it the last
    ``ds`` the daily values view reports, must be Aug 5 under UTC
    but Aug 4 under the declared boundary.
    """
    if "boundary_horizon_events" not in con.list_tables():
        exposure_rows = [
            {
                "unit_id": uid,
                "ts": datetime(2025, 8, 1, 9, 0, 0),
                "event": "page_view",
                "group_id": group_id,
                "experiment_id": "boundary_horizon_exp",
            }
            for group_id, units in {
                "control": ["c1", "c2"],
                "treatment": ["t1", "t2"],
            }.items()
            for uid in units
        ]
        return_rows = [
            {
                "unit_id": uid,
                "ts": ts,
                "event": "app_open",
                "group_id": None,
                "experiment_id": None,
            }
            for uid, ts in [
                ("c1", datetime(2025, 8, 1, 12, 0, 0)),
                ("t1", datetime(2025, 8, 1, 12, 0, 0)),
                # The horizon-defining row: 2025-08-05 02:00 UTC is UTC
                # day Aug 5, local day Aug 4 under UTC-05:00.
                ("c1", datetime(2025, 8, 5, 2, 0, 0)),
            ]
        ]
        con.create_table("boundary_horizon_events", obj=exposure_rows + return_rows)

    defs = Definitions.model_validate(
        {
            "dialect": "duckdb",
            "fact_sources": [
                {
                    "name": "events",
                    "sql": "SELECT * FROM boundary_horizon_events",
                    "timestamp_column": "ts",
                    "entities": ["unit_id"],
                    "facts": [
                        {"name": "page_view", "column": None},
                        {"name": "app_open", "column": None},
                    ],
                }
            ],
            "exposures": [{"name": "e", "fact": "page_view"}],
            "metrics": [
                {
                    "type": "mean",
                    "name": "opens",
                    "entity": "unit_id",
                    "fact": "app_open",
                    "aggregation": "count",
                }
            ],
            "experiments": [
                {
                    "name": "boundary_horizon_exp",
                    "exposure": "e",
                    "unit": "unit_id",
                    "start": "2025-08-01",
                    # Deliberately no end / observation_end: a running experiment, so panel_spine's right edge is the union_event_horizon fallback under test here.
                    "control_group": "control",
                    "plan": {"secondaries": ["opens"]},
                    "day_boundary": day_boundary,
                }
            ],
        }
    )

    return make_binding(con, defs)


def test_running_experiment_daily_series_ends_on_the_localized_horizon(con):
    """A running experiment's spine right edge is the union event horizon
    bucketed into the experiment's own calendar: the same 2025-08-05
    02:00 UTC event closes the daily series on Aug 5 under UTC but on
    Aug 4 under ``UTC-05:00``. Guards the union event horizon
    passing ``self._experiment`` into ``union_event_horizon`` - an
    un-localized horizon would leave a phantom local-Aug-5 day on the
    UTC-05:00 spine."""
    utc_experiment, utc_resolver = _analysis_with_boundary_sensitive_horizon(con, "UTC")
    assert max(
        r.ds
        for r in view_readout(
            utc_experiment, utc_resolver, View(view="daily", grain="daily", values=True)
        )
    ) == date(2025, 8, 5)

    localized_experiment, localized_resolver = _analysis_with_boundary_sensitive_horizon(
        con, "UTC-05:00"
    )
    assert max(
        r.ds
        for r in view_readout(
            localized_experiment,
            localized_resolver,
            View(view="daily", grain="daily", values=True),
        )
    ) == date(2025, 8, 4), (
        "the last app_open (2025-08-05 02:00 UTC) is local 2025-08-04 under "
        "UTC-05:00 -- the spine must not extend past the localized horizon"
    )


def _analysis_with_boundary_sensitive_denominator(con, day_boundary) -> tuple[Any, Any]:
    """Build an ``(experiment, resolver)`` pair whose only metric is a :class:`RatioMetric`
    (``revenue_per_session`` = sum(purchase.revenue) / count(session_end),
    ``numerator.window_days=1`` - canonical for the denominator's
    scoping too) where ONE denominator event is inside the day-0-only
    window ``[Aug 1, Aug 2)`` only when bucketed into the local calendar.

    Exposure 2025-08-01 09:00 UTC (04:00 local under UTC-05:00 - Aug 1
    in both calendars). Day-0 purchases: control 14 + 16, treatment
    34 + 36 (unequal within each arm, but with a tight spread: identical
    units trip infer_lift's degenerate-arm guard, and a wide spread at
    n=2/arm trips its combined log-scale SE ceiling). Every unit
    has one day-0 session (Aug 1 13:00 UTC); t1 has
    an EXTRA session at 2025-08-02 03:10 UTC - UTC day Aug 2 (day 1,
    outside the window) but local day Aug 1 (22:10, day 0, inside) under
    ``UTC-05:00``. Hand-computed group ratios:

      UTC:       control 30/2 = 15, treatment 70/2 = 35
      UTC-05:00: control 30/2 = 15, treatment 70/3 = 23.33

    An unexposed ``anchor`` unit carries one purchase and one session at
    2025-08-03 12:00 UTC (Aug 3 in BOTH calendars), so the ratio's
    ``least(num, den)`` data_as_of is calendar-invariant (Aug 3) and the
    Aug-1 cohort (mature Aug 2) is never censored - the ONLY thing that
    may differ between the two fixtures is the denominator's day bucket.
    """
    if "boundary_denominator_events" not in con.list_tables():
        exposure_rows = [
            {
                "unit_id": uid,
                "ts": datetime(2025, 8, 1, 9, 0, 0),
                "event": "page_view",
                "revenue": None,
                "group_id": group_id,
                "experiment_id": "boundary_denominator_exp",
            }
            for group_id, units in {
                "control": ["c1", "c2"],
                "treatment": ["t1", "t2"],
            }.items()
            for uid in units
        ]
        purchase_rows = [
            {
                "unit_id": uid,
                "ts": datetime(2025, 8, 1, 12, 0, 0),
                "event": "purchase",
                "revenue": revenue,
                "group_id": None,
                "experiment_id": None,
            }
            for uid, revenue in [("c1", 14.0), ("c2", 16.0), ("t1", 34.0), ("t2", 36.0)]
        ]
        session_rows = [
            {
                "unit_id": uid,
                "ts": ts,
                "event": "session_end",
                "revenue": None,
                "group_id": None,
                "experiment_id": None,
            }
            for uid, ts in [
                ("c1", datetime(2025, 8, 1, 13, 0, 0)),
                ("c2", datetime(2025, 8, 1, 13, 0, 0)),
                ("t1", datetime(2025, 8, 1, 13, 0, 0)),
                ("t2", datetime(2025, 8, 1, 13, 0, 0)),
                # The boundary-straddling denominator event: UTC day
                # Aug 2 (outside window_days=1), local day Aug 1 (inside).
                ("t1", datetime(2025, 8, 2, 3, 10, 0)),
            ]
        ]
        anchor_rows = [
            {
                "unit_id": "anchor",
                "ts": datetime(2025, 8, 3, 12, 0, 0),
                "event": event,
                "revenue": 0.0 if event == "purchase" else None,
                "group_id": None,
                "experiment_id": None,
            }
            for event in ["purchase", "session_end"]
        ]
        con.create_table(
            "boundary_denominator_events",
            obj=exposure_rows + purchase_rows + session_rows + anchor_rows,
        )

    defs = Definitions.model_validate(
        {
            "dialect": "duckdb",
            "fact_sources": [
                {
                    "name": "events",
                    "sql": "SELECT * FROM boundary_denominator_events",
                    "timestamp_column": "ts",
                    "entities": ["unit_id"],
                    "facts": [
                        {"name": "page_view", "column": None},
                        {"name": "purchase", "column": "revenue"},
                        {"name": "session_end", "column": None},
                    ],
                }
            ],
            "exposures": [{"name": "e", "fact": "page_view"}],
            "metrics": [
                {
                    "type": "ratio",
                    "name": "revenue_per_session",
                    "entity": "unit_id",
                    "numerator": {"fact": "purchase", "aggregation": "sum", "window_days": 1},
                    "denominator": {
                        "fact": "session_end",
                        "aggregation": "count",
                        "window_days": 1,
                    },
                }
            ],
            "experiments": [
                {
                    "name": "boundary_denominator_exp",
                    "exposure": "e",
                    "unit": "unit_id",
                    "start": "2025-08-01",
                    "end": "2025-08-01",
                    "observation_end": "2025-08-10",
                    "control_group": "control",
                    "plan": {"secondaries": ["revenue_per_session"]},
                    "day_boundary": day_boundary,
                }
            ],
        }
    )

    return make_binding(con, defs)


def test_run_ratio_denominator_buckets_events_into_the_local_day(con):
    """The ratio denominator's window scoping follows the experiment's
    own calendar: t1's 2025-08-02 03:10 UTC session is day 1 (outside
    ``window_days=1``) under UTC but day 0 (inside) under ``UTC-05:00``,
    so the treatment ratio drops from 70/2=35 to 70/3=23.33 while control
    stays at 15. Guards the denominator's ``post_exposure_stats`` call
    receiving the experiment on the whole-window run's path
    - a UTC-bucketed denominator would make the two fixtures agree."""
    utc_experiment, utc_resolver = _analysis_with_boundary_sensitive_denominator(con, "UTC")
    utc_treatment = next(
        r
        for r in view_readout(utc_experiment, utc_resolver)
        if r.metric == "revenue_per_session" and r.group_id == "treatment"
    )
    # abs_diff is the raw arm-mean difference: 35 - 15.
    assert utc_treatment.abs_diff == pytest.approx(20.0)

    localized_experiment, localized_resolver = _analysis_with_boundary_sensitive_denominator(
        con, "UTC-05:00"
    )
    localized_treatment = next(
        r
        for r in view_readout(localized_experiment, localized_resolver)
        if r.metric == "revenue_per_session" and r.group_id == "treatment"
    )
    # Local bucketing admits t1's extra session into the day-0 window:
    # treatment 70/3 = 23.33, so the raw difference shrinks to 70/3 - 15.
    assert localized_treatment.abs_diff == pytest.approx(70.0 / 3.0 - 15.0), (
        "the 2025-08-02 03:10 UTC session is local 2025-08-01 (day 0) under "
        "UTC-05:00 and must be counted in the treatment denominator"
    )
    assert localized_treatment.require_lift().value < utc_treatment.require_lift().value


def _analysis_with_fact_scoped_freshness(con) -> tuple[Any, Any]:
    """Build an ``(experiment, resolver)`` pair (no breakout) with one shared fact
    source backing THREE facts with deliberately different real-world
    freshness: ``page_view`` (exposure), ``app_open`` (the metric's own
    fact - STALE, real data only through 2025-08-03), and ``heartbeat``
    (a SIBLING fact on the same source that is FRESH through
    2025-08-20, but that no declared metric depends on).

    Proves ``_data_as_of`` is scoped to the metric's own fact: taking the
    shared source's unfiltered max ts would read ``heartbeat``'s
    freshness (2025-08-20) and wrongly treat the ``app_open``-backed
    retention metric as observable all the way out there, when the data
    that actually matters to THIS metric stops 2025-08-03.
    """
    if "fact_scoped_freshness_events" not in con.list_tables():
        exposure_rows = [
            {
                "unit_id": uid,
                "ts": datetime(2025, 8, 1, 9, 0, 0),
                "event": "page_view",
                "group_id": group_id,
                "experiment_id": "fact_scoped_freshness_exp",
            }
            for group_id, units in {
                "control": ["fc1", "fc2"],
                "treatment": ["ft1", "ft2"],
            }.items()
            for uid in units
        ]
        # fact B (app_open, the metric's own fact): stale, stops 2025-08-03.
        stale_return_rows = [
            {
                "unit_id": uid,
                "ts": datetime(2025, 8, 3, 10, 0, 0),
                "event": "app_open",
                "group_id": None,
                "experiment_id": None,
            }
            for uid in ["fc1", "ft1"]
        ]
        # fact A (heartbeat, a sibling fact no metric depends on): fresh, runs through 2025-08-20 - must not leak into app_open's freshness bound.
        fresh_sibling_rows = [
            {
                "unit_id": "fc1",
                "ts": datetime(2025, 8, 20, 8, 0, 0),
                "event": "heartbeat",
                "group_id": None,
                "experiment_id": None,
            }
        ]
        con.create_table(
            "fact_scoped_freshness_events",
            obj=exposure_rows + stale_return_rows + fresh_sibling_rows,
        )

    defs = Definitions.model_validate(
        {
            "dialect": "duckdb",
            "fact_sources": [
                {
                    "name": "events",
                    "sql": "SELECT * FROM fact_scoped_freshness_events",
                    "timestamp_column": "ts",
                    "entities": ["unit_id"],
                    "facts": [
                        {"name": "page_view", "column": None},
                        {"name": "app_open", "column": None},
                        {"name": "heartbeat", "column": None},
                    ],
                }
            ],
            "exposures": [{"name": "e", "fact": "page_view"}],
            "metrics": [
                {
                    "type": "retention",
                    "name": "returned",
                    "entity": "unit_id",
                    "fact": "app_open",
                    "threshold_days": [1, 10],
                }
            ],
            "experiments": [
                {
                    "name": "fact_scoped_freshness_exp",
                    "exposure": "e",
                    "unit": "unit_id",
                    "start": "2025-08-01",
                    "end": "2025-08-01",
                    "observation_end": "2025-12-01",
                    "control_group": "control",
                    "plan": {"secondaries": ["returned"]},
                }
            ],
        }
    )

    return make_binding(con, defs)


def test_data_as_of_scoped_to_metrics_own_fact_not_masked_by_fresher_sibling_fact(con):
    """``_data_as_of`` must read the freshness of the metric's OWN fact,
    not the unfiltered max of every fact sharing that fact source.

    ``app_open`` (the metric's fact) is stale, real data stopping
    2025-08-03; ``heartbeat`` (an unrelated sibling fact on the SAME
    source) is fresh through 2025-08-20. The cohort's maturity date is
    2025-08-11. If ``_data_as_of`` were scoped to the whole source (the
    bug), ``heartbeat``'s freshness would mask ``app_open``'s staleness
    and wrongly admit the cohort (2025-08-11 <= 2025-08-20). Scoped
    correctly to ``app_open`` alone, the cohort remains censored
    (2025-08-11 > 2025-08-03).
    """
    experiment, resolver = _analysis_with_fact_scoped_freshness(con)
    with pytest.warns(IncrementWarning) as rec:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"fetch_arrow_table\(\) is deprecated, use to_arrow_table\(\) instead\.",
                category=DeprecationWarning,
                module=r"ibis\.backends\.duckdb",
            )
            results = view_readout(
                experiment, resolver, View(view="daily", grain="daily", values=True)
            )
    assert "frame.censoring.dropped_units" in warning_codes(rec)
    assert results == [], (
        "the cohort must stay censored on app_open's own freshness "
        "(2025-08-03), not get admitted via the fresher sibling fact "
        "heartbeat (2025-08-20) that shares the same fact source"
    )


def test_run_daily_dimension_returns_per_day_per_segment_values(con):
    """The daily values view segmented by ``country`` reuses
    breakout_summaries's already-computed daily_group_summary table and
    returns one DailyMetricValue per (day x arm x country), with
    dimension/dimension_value/source populated and matching
    breakout_summaries's own segment values - the day-axis counterpart
    to test_run_breakout_returns_per_segment_estimates, on the exact
    same fixture."""
    experiment, resolver = _analysis_with_country_breakout(con)

    results = view_readout(
        experiment,
        resolver,
        View(view="daily", grain="daily", values=True, segment=BreakoutIdentity("country", None)),
    )

    assert len(results) == 8  # 1 metric x 2 days x 2 arms x 2 countries
    for r in results:
        assert isinstance(r, DailyMetricValue)
        assert r.metric == "revenue"
        assert r.dimension == "country"
        assert r.source == "events"  # the resolved FactSource name
        assert r.n == 2

    by_key = {(r.ds, r.dimension_value, r.group_id): r for r in results}
    assert set(by_key) == {
        (day, dimension_value, group_id)
        for day in (date(2025, 6, 1), date(2025, 6, 2))
        for dimension_value in ("US", "CA")
        for group_id in ("control", "treatment")
    }
    # Exposure day (2025-06-01) has no purchases yet - a NaN row, not a
    # dropped one.
    for dimension_value in ("US", "CA"):
        for group_id in ("control", "treatment"):
            assert by_key[(date(2025, 6, 1), dimension_value, group_id)].value is None
    # Purchase day (2025-06-02) matches breakout_summaries' own group_summary values exactly (same 8 units).
    assert by_key[(date(2025, 6, 2), "US", "control")].value.value == pytest.approx(10.0)
    assert by_key[(date(2025, 6, 2), "US", "treatment")].value.value == pytest.approx(15.0)
    assert by_key[(date(2025, 6, 2), "CA", "control")].value.value == pytest.approx(20.0)
    assert by_key[(date(2025, 6, 2), "CA", "treatment")].value.value == pytest.approx(15.0)


def test_run_daily_without_dimension_unaffected_by_declared_breakout(con):
    """The daily values view (no segment) on an experiment that DOES
    declare a `country` breakout is completely unaffected by that
    breakout's existence - dimension/dimension_value/source stay None
    on every result, and the reported means collapse across country
    exactly like this method's pre-existing (pre-dimension-parameter)
    behavior did - a direct regression guard for the strict
    backward-compatibility requirement on the un-dimensioned call."""
    experiment, resolver = _analysis_with_country_breakout(con)

    results = view_readout(experiment, resolver, View(view="daily", grain="daily", values=True))

    assert len(results) == 4  # 1 metric x 2 days x 2 arms, collapsed across country
    for r in results:
        assert r.dimension is None
        assert r.dimension_value is None
        assert r.source is None
        assert r.n == 4  # both countries pooled

    by_day_arm = {(r.ds, r.group_id): r for r in results}
    assert set(by_day_arm) == {
        (date(2025, 6, 1), "control"),
        (date(2025, 6, 1), "treatment"),
        (date(2025, 6, 2), "control"),
        (date(2025, 6, 2), "treatment"),
    }
    # Exposure day (2025-06-01) has no purchases yet - a NaN row, not a
    # dropped one.
    assert by_day_arm[(date(2025, 6, 1), "control")].value is None
    assert by_day_arm[(date(2025, 6, 1), "treatment")].value is None
    # Collapsed across both countries (2 units each): control mean =
    # mean(9, 11, 19, 21) = 15; treatment mean = mean(14, 16, 14, 16) = 15.
    assert by_day_arm[(date(2025, 6, 2), "control")].value.value == pytest.approx(15.0)
    assert by_day_arm[(date(2025, 6, 2), "treatment")].value.value == pytest.approx(15.0)


def test_run_daily_dimension_metrics_override_excludes_retention_metric(con):
    """Passing `metrics=` alongside `dimension=` scopes the per-segment
    call to the non-Retention subset even though the experiment's declared
    metrics still contain a RetentionMetric.
    """
    analysis = _analysis_with_country_breakout(con)
    retention = RetentionMetric(
        name="d7_retention", entity="user_id", fact="page_view", threshold_days=7
    )
    analysis = make_binding_like(analysis[1], [*workflows.metrics(*analysis), retention])
    non_retention = [m for m in workflows.metrics(*analysis) if not isinstance(m, RetentionMetric)]

    results = view_readout(
        *analysis,
        View(view="daily", grain="daily", values=True, segment=BreakoutIdentity("country", None)),
        metrics=non_retention,
    )

    assert results != []
    assert all(r.metric == "revenue" for r in results)


def test_run_daily_dimension_raises_when_experiment_has_retention_metric(con):
    """The segmented daily values view raises
    naming a RetentionMetric present in the experiment's metrics/
    guardrails - same up-front check as the un-dimensioned path."""
    analysis = _analysis_with_country_breakout(con)
    analysis = make_binding_like(
        analysis[1],
        [
            *workflows.metrics(*analysis),
            RetentionMetric(
                name="d7_retention", entity="user_id", fact="page_view", threshold_days=7
            ),
        ],
    )

    with pytest.raises(InvalidRequestError) as raised:
        view_readout(
            *analysis,
            View(
                view="daily", grain="daily", values=True, segment=BreakoutIdentity("country", None)
            ),
        )
    assert raised.value.code == "breakout.retention.unbounded"
    assert raised.value.context["names"] == ("d7_retention",)


def test_run_daily_dimension_raises_before_breakout_summaries_runs(con, monkeypatch):
    """The RetentionMetric guard runs before any warehouse query.

    The public connection is instrumented to fail on a read, proving the
    refusal is raised before daily-group evidence is acquired."""
    analysis = _analysis_with_country_breakout(con)
    analysis = make_binding_like(
        analysis[1],
        [
            *workflows.metrics(*analysis),
            RetentionMetric(
                name="d7_retention", entity="user_id", fact="page_view", threshold_days=7
            ),
        ],
    )

    _forbid_database_reads(monkeypatch, con)

    with pytest.raises(InvalidRequestError) as raised:
        view_readout(
            *analysis,
            View(
                view="daily", grain="daily", values=True, segment=BreakoutIdentity("country", None)
            ),
        )
    assert raised.value.code == "breakout.retention.unbounded"


def test_run_daily_unknown_dimension_raises_naming_declared_properties(con, monkeypatch):
    """A `dimension` that doesn't match any declared breakout's `property`
    is treated as a caller error (most likely a typo), not a legitimate
    empty result - raises ValueError naming the experiment's actual
    declared breakout properties."""
    experiment, resolver = _analysis_with_country_breakout(con)
    _forbid_database_reads(monkeypatch, con)

    with pytest.raises(InvalidRequestError) as raised:
        view_readout(
            experiment,
            resolver,
            View(
                view="daily", grain="daily", values=True, segment=BreakoutIdentity("platform", None)
            ),
        )
    assert raised.value.code == "facade.analysis.unknown_dimension"
    assert raised.value.context == {
        "method": "run_daily",
        "dimension": "platform",
        "declared": ("country",),
    }


def test_run_daily_dimension_raises_for_metric_not_declared_on_experiment(con):
    """Regression: `run_daily(con, dimension=..., metrics=[...])` reuses
    `breakout_summaries`'s precomputed tables are only built for declared
    metrics. A `metrics=` entry that is not among those must raise rather
    than silently return an empty result.
    guard, `run_daily(con, metrics=[undeclared])` (no dimension, builds
    a fresh panel) would return real rows for `undeclared` while
    `run_daily(con, dimension=..., metrics=[undeclared])` would silently
    return `[]` - a divergence between the two call shapes with no
    error at all."""
    experiment, resolver = _analysis_with_country_breakout(con)
    undeclared_metric = MeanMetric(
        name="not_declared_on_this_experiment",
        entity="user_id",
        fact="purchase",
        aggregation="sum",
    )

    with pytest.raises(InvalidRequestError) as raised:
        view_readout(
            experiment,
            resolver,
            View(
                view="daily", grain="daily", values=True, segment=BreakoutIdentity("country", None)
            ),
            metrics=[undeclared_metric],
        )
    assert raised.value.code == "facade.analysis.undeclared_metric_for_dimension"
    assert raised.value.context == {
        "method": "run_daily",
        "dimension": "country",
        "undeclared": ("not_declared_on_this_experiment",),
    }


def test_run_daily_unknown_dimension_raises_when_no_breakouts_declared(con, monkeypatch):
    """An experiment with NO declared breakouts at all still raises for
    any `dimension` value, naming an empty list of declared properties,
    rather than silently returning []."""
    experiment, resolver = _analysis_with_daily_events(con)
    assert experiment_definition(experiment, resolver).breakouts == ()

    _forbid_database_reads(monkeypatch, con)
    with pytest.raises(InvalidRequestError) as raised:
        view_readout(
            experiment,
            resolver,
            View(
                view="daily", grain="daily", values=True, segment=BreakoutIdentity("country", None)
            ),
        )
    assert raised.value.code == "facade.analysis.unknown_dimension"
    assert raised.value.context == {
        "method": "run_daily",
        "dimension": "country",
        "declared": (),
    }


def test_run_daily_dimension_accepts_bounded_retention_metric(con, example_definitions):
    """The per-segment daily path takes retention too, cohort-indexed.

    Named to match the declared d7_retention guardrail: run_daily's
    dimensioned path (unlike run_asof's) rejects any metrics= entry not
    already declared on the experiment, since it reuses
    breakout_summaries's precomputed per-declared-metric tables.
    """
    experiment, resolver = from_definitions(
        example_definitions, con, experiment_name="new_onboarding_v2"
    )
    bounded = RetentionMetric(
        name="d7_retention",
        entity="user_id",
        fact="page_view",
        threshold_days=(7, 14),
    )
    results = view_readout(
        experiment,
        resolver,
        View(view="daily", grain="daily", values=True, segment=BreakoutIdentity("country", None)),
        metrics=[bounded],
    )
    assert results
    assert {r.dimension for r in results} == {"country"}
    assert all(r.ds_basis == "cohort" for r in results)


@pytest.mark.parametrize("has_breakouts", [True, False])
@pytest.mark.parametrize("request_kind", ["unknown_name", "unknown_object", "changed_definition"])
def test_breakout_summaries_rejects_invalid_subset(con, has_breakouts, request_kind):
    from increment.errors import InvalidRequestError

    analysis = _analysis_with_country_breakout(con)
    if not has_breakouts:
        analysis = make_binding_like(
            analysis[1],
            experiment=experiment_definition(*analysis).model_copy(update={"breakouts": ()}),
        )
    declared = workflows.metrics(*analysis)[0]
    if request_kind == "changed_definition":
        requested = [declared.model_copy(update={"window_days": 999})]
        code = "facade.analysis_config.metric_definition_mismatch"
        field, name = "mismatched_names", declared.name
    else:
        name = "not_a_declared_metric"
        requested = (
            [name]
            if request_kind == "unknown_name"
            else [declared.model_copy(update={"name": name})]
        )
        code = "facade.analysis_config.unknown_metric_declared"
        field = "unknown_names"
    with pytest.raises(InvalidRequestError) as raised:
        breakout_summaries(*analysis, metrics=requested)
    assert raised.value.code == code
    assert raised.value.context[field] == (name,)
    assert raised.value.context["caller"] == "breakout_summaries"


@pytest.mark.parametrize("by_name", [False, True])
def test_breakout_summaries_accepts_declared_definition_values(con, by_name):
    experiment, resolver = _analysis_with_country_breakout(con)
    declared = workflows.metrics(experiment, resolver)[0]
    expected = breakout_summaries(experiment, resolver, metrics=[declared])
    requested = declared.name if by_name else declared.model_copy()
    actual = breakout_summaries(experiment, resolver, metrics=[requested])
    assert set(actual) == {"revenue:country:events"}
    for key, tables in actual.items():
        for grain, table in tables.items():
            sort_keys = [(name, "ascending") for name in table.column_names]
            assert table.sort_by(sort_keys).equals(expected[key][grain].sort_by(sort_keys))


def test_breakout_summaries_metrics_filter_skips_excluded_panel(con):
    """The summaries reduction returns only the requested metric's panel."""
    analysis = _analysis_with_country_breakout(con)
    second_metric = MeanMetric(
        name="page_views", entity="user_id", fact="page_view", aggregation="count"
    )
    analysis = make_binding_like(analysis[1], [*workflows.metrics(*analysis), second_metric])

    results = breakout_summaries(*analysis, metrics=[second_metric])

    assert set(results) == {"page_views:country:events"}


def test_run_daily_dimension_metrics_filter_returns_only_requested_metric(con):
    """The public daily interface returns only the requested metric."""
    analysis = _analysis_with_country_breakout(con)
    second_metric = MeanMetric(
        name="page_views", entity="user_id", fact="page_view", aggregation="count"
    )
    analysis = make_binding_like(analysis[1], [*workflows.metrics(*analysis), second_metric])

    results = view_readout(
        *analysis,
        View(view="daily", grain="daily", values=True, segment=BreakoutIdentity("country", None)),
        metrics=[second_metric],
    )

    assert results
    assert {r.metric for r in results} == {"page_views"}


def test_run_daily_lift_dimension_returns_per_day_per_segment_estimates(
    country_daily_lift_by_segment,
):
    """The daily lift view segmented by ``country`` reuses
    breakout_summaries's already-computed daily_group_summary tables and
    returns one DailyLiftEstimate per (day x segment x metric x method x
    non-control arm), with dimension/dimension_value/source populated -
    the lift counterpart to
    test_run_daily_dimension_returns_per_day_per_segment_values, on the
    exact same fixture."""
    results = country_daily_lift_by_segment

    # 1 metric x 1 method x 1 treatment arm x 2 countries x 2 days: 2025-06-01 has no purchases, so every arm's row is dropped and each segment comes back as a NaN row that day; 2025-06-02 estimates normally for both.
    assert len(results) == 4
    for r in results:
        assert isinstance(r, DailyLiftEstimate)
        assert r.metric == "revenue"
        assert r.group_id == "treatment"
        assert r.dimension == "country"
        assert r.source == "events"  # the resolved FactSource name

    assert {r.dimension_value for r in results} == {"US", "CA"}
    by_key = {(r.ds, r.dimension_value): r for r in results}
    assert by_key[(date(2025, 6, 1), "US")].lift is None
    assert by_key[(date(2025, 6, 1), "CA")].lift is None
    assert by_key[(date(2025, 6, 2), "US")].lift is not None
    assert by_key[(date(2025, 6, 2), "CA")].lift is not None


def test_rich_daily_lift_repr_retains_segment_and_unavailable_fields(
    country_daily_lift_by_segment,
):
    from rich.pretty import pretty_repr

    sparse = next(
        row
        for row in country_daily_lift_by_segment
        if row.ds == date(2025, 6, 1) and row.dimension_value == "US"
    ).model_copy(update={"unavailable": "few_units"})
    display = pretty_repr(sparse)

    assert "dimension='country'" in display
    assert "dimension_value='US'" in display
    assert "value_scale='relative'" in display
    assert "unavailable='few_units'" in display


def test_run_daily_lift_dimension_isolates_segments(country_daily_lift_by_segment):
    """Each (day x segment) lift is attributed to the right segment, not
    cross-contaminated: US treatment (15) beats US control (10) while CA
    treatment (15) trails CA control (20), so a bug that partitioned the
    combined table by `ds` ALONE - pooling both countries' control rows
    into one estimate_lift call for the day - would flip a sign here.
    The integration-level counterpart to
    ``TestRunDailyLiftSegmentIsolation`` in tests/breakout/test_daily.py,
    and the day-axis counterpart to
    test_run_breakout_returns_per_segment_estimates."""
    results = country_daily_lift_by_segment

    # 2025-06-01 has no purchases and comes back as a NaN row for both segments; scope to the one usable day so this test isolates per-segment attribution, not the NaN-row mechanism.
    by_segment = {r.dimension_value: r for r in results if r.ds == date(2025, 6, 2)}
    assert set(by_segment) == {"US", "CA"}
    assert by_segment["US"].require_lift().value > 0, (
        "US treatment (15) > control (10) -- expected positive lift"
    )
    assert by_segment["CA"].require_lift().value < 0, (
        "CA treatment (15) < control (20) -- expected negative lift"
    )
    # Per-segment relative lifts (exp(x)-1 scale): US 15/10-1=+0.5, CA 15/20-1=-0.25. A day-only partition would compare both countries' treatment arms against whichever control row it iterated last, yielding the wrong pairing.
    assert by_segment["US"].require_lift().value == pytest.approx(0.5, abs=0.01)
    assert by_segment["CA"].require_lift().value == pytest.approx(-0.25, abs=0.01)


def test_run_daily_lift_without_dimension_unaffected_by_declared_breakout(con):
    """The daily lift view (no segment) on an experiment that
    DOES declare a `country` breakout is completely unaffected by that
    breakout's existence - dimension/dimension_value/source stay None on
    every result, and the estimate collapses across country exactly like
    this method's pre-existing (pre-dimension-parameter) behavior did:
    control mean(9, 11, 19, 21) = 15 vs treatment mean(14, 16, 14, 16) =
    15, the same collapsed values
    test_run_daily_without_dimension_unaffected_by_declared_breakout
    establishes for run_daily on this fixture - i.e. no lift at all,
    which is precisely what the dimensioned view above recovers."""
    experiment, resolver = _analysis_with_country_breakout(con)

    results = view_readout(experiment, resolver, View(view="daily", grain="daily"))

    assert len(results) == 2  # 1 metric x 1 method x 1 treatment arm x 2 days
    for r in results:
        assert r.dimension is None
        assert r.dimension_value is None
        assert r.source is None
        assert r.metric == "revenue"
        assert r.group_id == "treatment"

    by_day = {r.ds: r for r in results}
    # 2025-06-01 (exposure day) has no purchases at all - a NaN row, not
    # a dropped one, matching run_daily's own convention on this fixture.
    assert by_day[date(2025, 6, 1)].lift is None
    # Both collapsed arm means are exactly 15, so the relative lift is
    # zero up to the delta method's small second-order correction.
    assert by_day[date(2025, 6, 2)].require_lift().value == pytest.approx(0.0, abs=0.01)


def test_run_daily_lift_dimension_metrics_override_excludes_retention_metric(con):
    """Passing `metrics=` alongside `dimension=` scopes the per-segment
    call to the non-Retention subset even though declared metrics still
    contain a RetentionMetric."""
    analysis = _analysis_with_country_breakout(con)
    retention = RetentionMetric(
        name="d7_retention", entity="user_id", fact="page_view", threshold_days=7
    )
    analysis = make_binding_like(analysis[1], [*workflows.metrics(*analysis), retention])
    non_retention = [m for m in workflows.metrics(*analysis) if not isinstance(m, RetentionMetric)]

    results = view_readout(
        *analysis,
        View(view="daily", grain="daily", segment=BreakoutIdentity("country", None)),
        metrics=non_retention,
    )

    assert results != []
    assert all(r.metric == "revenue" for r in results)


def test_run_daily_lift_dimension_raises_when_experiment_has_retention_metric(con):
    """The segmented daily lift view raises
    ValueError naming a RetentionMetric present in the experiment's
    metrics/guardrails - same up-front check as the un-dimensioned
    path."""
    analysis = _analysis_with_country_breakout(con)
    analysis = make_binding_like(
        analysis[1],
        [
            *workflows.metrics(*analysis),
            RetentionMetric(
                name="d7_retention", entity="user_id", fact="page_view", threshold_days=7
            ),
        ],
    )

    with pytest.raises(InvalidRequestError) as raised:
        view_readout(
            *analysis, View(view="daily", grain="daily", segment=BreakoutIdentity("country", None))
        )
    assert raised.value.code == "breakout.retention.unbounded"
    assert raised.value.context["names"] == ("d7_retention",)


def test_run_daily_lift_dimension_raises_before_breakout_summaries_runs(con, monkeypatch):
    """The RetentionMetric guard runs before any warehouse query.

    The public connection is instrumented to fail on a read, proving the
    refusal is raised before daily-group evidence is acquired."""
    analysis = _analysis_with_country_breakout(con)
    analysis = make_binding_like(
        analysis[1],
        [
            *workflows.metrics(*analysis),
            RetentionMetric(
                name="d7_retention", entity="user_id", fact="page_view", threshold_days=7
            ),
        ],
    )

    _forbid_database_reads(monkeypatch, con)

    with pytest.raises(InvalidRequestError) as raised:
        view_readout(
            *analysis, View(view="daily", grain="daily", segment=BreakoutIdentity("country", None))
        )
    assert raised.value.code == "breakout.retention.unbounded"


def test_run_daily_lift_unknown_dimension_raises_naming_declared_properties(con, monkeypatch):
    """A `dimension` that doesn't match any declared breakout's `property`
    is a caller error (most likely a typo), not a legitimate empty result
    - raises ValueError naming the experiment's actual declared breakout
    properties, exactly as run_daily does."""
    experiment, resolver = _analysis_with_country_breakout(con)

    _forbid_database_reads(monkeypatch, con)
    with pytest.raises(InvalidRequestError) as raised:
        view_readout(
            experiment,
            resolver,
            View(view="daily", grain="daily", segment=BreakoutIdentity("platform", None)),
        )
    assert raised.value.code == "facade.analysis.unknown_dimension"
    assert raised.value.context["declared"] == ("country",)


def test_run_daily_lift_unknown_dimension_raises_when_no_breakouts_declared(con, monkeypatch):
    """An experiment with NO declared breakouts at all still raises for
    any `dimension` value, naming an empty list of declared properties,
    rather than silently returning []."""
    experiment, resolver = _analysis_with_daily_events(con)
    assert experiment_definition(experiment, resolver).breakouts == ()

    _forbid_database_reads(monkeypatch, con)
    with pytest.raises(InvalidRequestError) as raised:
        view_readout(
            experiment,
            resolver,
            View(view="daily", grain="daily", segment=BreakoutIdentity("country", None)),
        )
    assert raised.value.code == "facade.analysis.unknown_dimension"
    assert raised.value.context["declared"] == ()


def test_run_daily_lift_dimension_raises_for_metric_not_declared_on_experiment(con):
    """`run_daily_lift(con, dimension=..., metrics=[...])` reuses
    `breakout_summaries`'s precomputed tables are only built for declared
    metrics. A `metrics=` entry that is not among those can never have a
    matching key and must raise rather than silently drop that metric."""
    experiment, resolver = _analysis_with_country_breakout(con)
    undeclared_metric = MeanMetric(
        name="not_declared_on_this_experiment",
        entity="user_id",
        fact="purchase",
        aggregation="sum",
    )

    with pytest.raises(InvalidRequestError) as raised:
        view_readout(
            experiment,
            resolver,
            View(view="daily", grain="daily", segment=BreakoutIdentity("country", None)),
            metrics=[undeclared_metric],
        )
    assert raised.value.code == "facade.analysis.undeclared_metric_for_dimension"
    assert raised.value.context["undeclared"] == ("not_declared_on_this_experiment",)


def test_day_axis_lift_compiles_call_time_metric_as_unassigned(con):
    experiment, resolver = _analysis_with_daily_events(con)
    metric = MeanMetric(
        name="extra_revenue",
        entity="user_id",
        fact="purchase",
        aggregation="sum",
    )

    for results in (
        view_readout(experiment, resolver, View(view="daily", grain="daily"), metrics=[metric]),
        view_readout(experiment, resolver, View(view="asof", grain="asof"), metrics=[metric]),
    ):
        assert results
        assert {row.metric for row in results} == {"extra_revenue"}
        assert {row.role for row in results} == {"unassigned"}


def test_run_daily_lift_dimension_metrics_filter_skips_excluded_panel(con):
    """The public daily-lift reduction returns only the requested panel."""
    analysis = _analysis_with_country_breakout(con)
    second_metric = MeanMetric(
        name="page_views", entity="user_id", fact="page_view", aggregation="count"
    )
    analysis = make_binding_like(analysis[1], [*workflows.metrics(*analysis), second_metric])

    results = view_readout(
        *analysis,
        View(view="daily", grain="daily", segment=BreakoutIdentity("country", None)),
        metrics=[second_metric],
    )

    assert results
    assert {r.metric for r in results} == {"page_views"}


@pytest.mark.slow
def test_run_daily_lift_dimension_returns_cohort_indexed_retention_rows(con, example_definitions):
    """Same segment path for run_daily_lift, split from any activity metrics
    sharing the call - both metric kinds must survive in one result with
    their own ds_basis and shared dimension/dimension_value/source stamping.

    Named to match the declared d7_retention guardrail - see
    test_run_daily_dimension_accepts_bounded_retention_metric for why.
    """
    experiment, resolver = from_definitions(
        example_definitions, con, experiment_name="new_onboarding_v2"
    )
    bounded = RetentionMetric(
        name="d7_retention",
        entity="user_id",
        fact="page_view",
        threshold_days=(7, 14),
    )
    activity_metrics = [
        m for m in workflows.metrics(experiment, resolver) if not isinstance(m, RetentionMetric)
    ]
    estimates = view_readout(
        experiment,
        resolver,
        View(view="daily", grain="daily", segment=BreakoutIdentity("country", None)),
        metrics=[*activity_metrics, bounded],
    )
    retention_estimates = [e for e in estimates if e.ds_basis == "cohort"]
    other_estimates = [e for e in estimates if e.ds_basis != "cohort"]
    assert retention_estimates, "retention must produce a cohort-indexed segment series"
    assert other_estimates, "activity metrics must keep their calendar-indexed series"
    assert all(e.dimension == "country" for e in retention_estimates)
    assert all(e.ds_basis == "cohort" for e in retention_estimates)
    assert all(e.ds_basis == "calendar" for e in other_estimates)


def _analysis_with_asof_encouragement_events(con) -> tuple[Any, Any]:
    """Build a native (DuckDB, ``from_definitions``-shape)
    ``(experiment, resolver)`` pair with a real :class:`Encouragement` design and uptake
    fact, exercised end to end through the as-of lift view -
    mirrors ``_analysis_with_asof_events``'s own idempotent-table
    construction for a native encouragement fixture.

    30 control units and 30 treatment units are exposed on day 0
    (2025-02-01). 24 of the 30 treatment units eventually click
    "clicked" (the uptake fact, one-sided: control never clicks) - 12
    on day 0, 12 more on day 1 - so the as-of first stage grows from
    12/30 (day 0) to 24/30 (day 1 onward, frozen thereafter). Every
    unit's revenue is realized in a single day-0 purchase (noisy but
    with a real, fixed per-unit gap between clickers and non-clickers),
    so the numerator of the Wald ratio (treatment mean - control mean)
    stays constant across days while the first stage grows - the LATE
    estimate is expected to roughly HALVE from day 0 to day 1 as the
    complier population identified so far grows, then freeze, the same
    "day-over-day trend, then freeze" shape :meth:`run_asof_lift`'s
    other tests exercise for ITT.
    """
    if "asof_late_events" not in con.list_tables():
        rng = np.random.default_rng(42)
        control_units = [f"c{i}" for i in range(1, 31)]
        early_clickers = [f"t{i}" for i in range(1, 13)]
        late_clickers = [f"t{i}" for i in range(13, 25)]
        never_clickers = [f"t{i}" for i in range(25, 31)]
        treat_units = early_clickers + late_clickers + never_clickers

        control_rev = {u: float(10.0 + rng.normal(0, 2.0)) for u in control_units}
        clicker_rev = {u: float(16.0 + rng.normal(0, 2.0)) for u in early_clickers + late_clickers}
        never_rev = {u: float(10.0 + rng.normal(0, 2.0)) for u in never_clickers}
        treat_rev = {**clicker_rev, **never_rev}

        exposure_rows = [
            {
                "user_id": u,
                "ts": datetime(2025, 2, 1, 9, 0, 0),
                "event": "exposed",
                "group_id": "control",
                "revenue": None,
                "experiment_id": "asof_late_exp",
            }
            for u in control_units
        ] + [
            {
                "user_id": u,
                "ts": datetime(2025, 2, 1, 9, 0, 0),
                "event": "exposed",
                "group_id": "treatment",
                "revenue": None,
                "experiment_id": "asof_late_exp",
            }
            for u in treat_units
        ]
        click_rows = [
            {
                "user_id": u,
                "ts": datetime(2025, 2, 1, 12, 0, 0),
                "event": "clicked",
                "group_id": None,
                "revenue": None,
                "experiment_id": None,
            }
            for u in early_clickers
        ] + [
            {
                "user_id": u,
                "ts": datetime(2025, 2, 2, 12, 0, 0),
                "event": "clicked",
                "group_id": None,
                "revenue": None,
                "experiment_id": None,
            }
            for u in late_clickers
        ]
        purchase_rows = [
            {
                "user_id": u,
                "ts": datetime(2025, 2, 1, 13, 0, 0),
                "event": "purchase",
                "group_id": None,
                "revenue": control_rev[u],
                "experiment_id": None,
            }
            for u in control_units
        ] + [
            {
                "user_id": u,
                "ts": datetime(2025, 2, 1, 13, 0, 0),
                "event": "purchase",
                "group_id": None,
                "revenue": treat_rev[u],
                "experiment_id": None,
            }
            for u in treat_units
        ]
        con.create_table("asof_late_events", obj=exposure_rows + click_rows + purchase_rows)

    defs = Definitions.model_validate(
        {
            "dialect": "duckdb",
            "fact_sources": [
                {
                    "name": "events",
                    "sql": "SELECT * FROM asof_late_events",
                    "timestamp_column": "ts",
                    "entities": ["user_id"],
                    "facts": [
                        {"name": "exposed", "column": None},
                        {"name": "clicked", "column": None},
                        {"name": "purchase", "column": "revenue"},
                    ],
                }
            ],
            "exposures": [{"name": "e", "fact": "exposed"}],
            "metrics": [
                {
                    "type": "mean",
                    "name": "revenue",
                    "entity": "user_id",
                    "fact": "purchase",
                    "aggregation": "sum",
                }
            ],
            "experiments": [
                {
                    "name": "asof_late_exp",
                    "exposure": "e",
                    "unit": "user_id",
                    "start": "2025-02-01",
                    "end": "2025-02-03",
                    "control_group": "control",
                    "plan": {"secondaries": ["revenue"]},
                }
            ],
        }
    )

    from increment.semantics.design import Encouragement, ExclusionRestriction, UptakeSpec

    return make_binding(
        con,
        defs,
        design=Encouragement(
            control_group="control",
            uptake=UptakeSpec(fact="clicked"),
            exclusion_restriction=ExclusionRestriction(justification="button gates revenue"),
            one_sided=True,
        ),
    )


def test_native_daily_lift_supports_cuped(seeded_pre_period_con, example_definitions):
    from increment import Method

    experiment, resolver = from_definitions(
        example_definitions, seeded_pre_period_con, experiment_name="new_onboarding_v2"
    )
    rows = view_readout(
        experiment,
        resolver,
        View(view="daily", grain="daily"),
        decision_method=Method(name="cuped", variance_reduction="cuped"),
        metrics=["purchase_rate"],
    )
    assert rows
    assert {row.method for row in rows} == {"cuped"}
    assert any(row.lift is not None and math.isfinite(row.require_lift().value) for row in rows)


def test_native_dimensioned_daily_lift_supports_cuped(seeded_pre_period_con, example_definitions):
    from increment import Method

    experiment, resolver = from_definitions(
        example_definitions, seeded_pre_period_con, experiment_name="new_onboarding_v2"
    )
    rows = view_readout(
        experiment,
        resolver,
        View(view="daily", grain="daily", segment=BreakoutIdentity("country", None)),
        decision_method=Method(name="cuped", variance_reduction="cuped"),
        metrics=["purchase_rate"],
    )
    assert rows
    assert {row.method for row in rows} == {"cuped"}
    assert any(row.lift is not None and math.isfinite(row.require_lift().value) for row in rows)


@pytest.mark.slow
def test_native_daily_retention_lift_supports_cuped(retention_cuped_con, example_definitions):
    from increment import Method

    experiment, resolver = from_definitions(
        example_definitions, retention_cuped_con, experiment_name="new_onboarding_v2"
    )
    rows = view_readout(
        experiment,
        resolver,
        View(view="daily", grain="daily"),
        decision_method=Method(name="cuped", variance_reduction="cuped"),
        metrics=["d7_retention"],
    )
    assert rows
    assert {row.method for row in rows} == {"cuped"}
    assert all(row.ds_basis == "cohort" for row in rows)
    assert all(row.lift is not None and math.isfinite(row.require_lift().value) for row in rows)


@pytest.mark.slow
def test_native_dimensioned_daily_retention_lift_supports_cuped(
    retention_cuped_con, example_definitions
):
    from increment import Method

    _, base_resolver = from_definitions(
        example_definitions, retention_cuped_con, experiment_name="new_onboarding_v2"
    )
    analysis = make_binding_like(
        base_resolver, plan=AnalysisPlan(view_multiplicity=MultiplicitySpec(correction="none"))
    )
    rows = view_readout(
        *analysis,
        View(view="daily", grain="daily", segment=BreakoutIdentity("country", None)),
        decision_method=Method(name="cuped", variance_reduction="cuped"),
        metrics=["d7_retention"],
    )
    assert rows
    assert {row.method for row in rows} == {"cuped"}
    assert {row.dimension for row in rows} == {"country"}
    assert all(row.ds_basis == "cohort" for row in rows)
    assert all(row.lift is not None and math.isfinite(row.require_lift().value) for row in rows)


def test_native_daily_lift_refuses_sequential_before_moments(
    seeded_pre_period_con, example_definitions
):
    """Daily/cohort slices refuse sequential plans through the public facade."""
    from tests.sequential_cases import registered_native

    original = from_definitions(
        example_definitions, seeded_pre_period_con, experiment_name="new_onboarding_v2"
    )
    metrics = [m for m in workflows.metrics(*original) if m.name == "purchase_rate"]
    experiment, resolver = registered_native(original, metrics=metrics)

    with pytest.raises(UnsupportedRequestError) as raised:
        view_readout(
            experiment, resolver, View(view="daily", grain="daily"), metrics=["purchase_rate"]
        )
    assert raised.value.code == "readout.inference.disjoint_slices"


@pytest.mark.parametrize(
    ("metric", "source_fixture"),
    [
        pytest.param("avg_session_duration", "seeded_pre_period_con", id="mean"),
        pytest.param("purchase_rate", "seeded_pre_period_con", id="conversion"),
        pytest.param(
            "d7_retention",
            "retention_cuped_con",
            id="retention",
            marks=pytest.mark.slow,
        ),
    ],
)
def test_native_daily_lift_mixed_methods_preserves_matrix(
    request, metric, source_fixture, example_definitions
):
    from increment import Method

    con = request.getfixturevalue(source_fixture)
    experiment, resolver = from_definitions(
        example_definitions, con, experiment_name="new_onboarding_v2"
    )
    methods = [Method(name="unadjusted"), Method(name="cuped", variance_reduction="cuped")]
    rows = view_readout(
        experiment,
        resolver,
        View(view="daily", grain="daily"),
        decision_method=methods[0],
        sensitivity_methods=tuple(methods[1:]),
        metrics=[metric],
    )
    assert rows

    methods_by_slice: dict[tuple[date, str], set[str]] = {}
    for row in rows:
        assert isinstance(row.ds, date)
        methods_by_slice.setdefault((row.ds, row.group_id), set()).add(row.method)
    assert methods_by_slice
    assert all(methods == {"unadjusted", "cuped"} for methods in methods_by_slice.values())


def test_daily_covariate_imbalance_advisory_stays_on_the_cuped_cells(example_definitions):
    """Every treatment unit gains a long pre-period web session, so each day's CUPED
    contrast is flagged; the unadjusted cells estimated beside it carry no advisory."""
    import ibis

    from examples._seed import seed_event_log
    from increment import Method, run
    from tests.analysis_factory import declare_views

    con = ibis.duckdb.connect()
    seed_event_log(con, with_pre_period=True)
    con.raw_sql(
        """
        INSERT INTO analytics.event_log BY NAME
        SELECT event_at - INTERVAL 2 DAY AS event_at, user_id, session_id || '-pre' AS session_id,
               'session_end' AS event, 5000.0 AS duration_s, country_code,
               'web' AS device_type, plan
        FROM analytics.event_log
        WHERE event = 'page_view' AND experiment_id IS NOT NULL AND group_id = 'treatment'
        """
    )
    experiment, resolver = from_definitions(
        example_definitions, con, experiment_name="new_onboarding_v2"
    )
    view = View(view="daily", grain="daily")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = run(
                declare_views(experiment, view),
                resolver,
                views=(view,),
                decision_method=Method(name="cuped", variance_reduction="cuped"),
                sensitivity_methods=(Method(name="unadjusted"),),
                metrics=["avg_session_duration"],
            )
    finally:
        resolver.close()
        con.disconnect()
    metadata = result.readout(view).metadata
    assert metadata is not None
    assert {record.cell.method for record in metadata.cells} == {"cuped", "unadjusted"}
    flagged = {
        record.cell.method
        for record in metadata.cells
        for advisory in record.advisories
        if advisory.code == "estimation.cuped.covariate_imbalance"
    }
    assert flagged == {"cuped"}


# Daily and as-of sweeps over a conversion metric, each inverting an exact
# binomial interval per day and arm.
@pytest.mark.slow
def test_native_daily_and_asof_lift_inherit_configured_method_for_metric_object(
    seeded_pre_period_con, example_definitions
):
    """A caller-provided metric object keeps the source's configured decision method."""
    from increment.semantics.models import ExperimentMetric, MethodSpec

    analysis = from_definitions(
        example_definitions, seeded_pre_period_con, experiment_name="new_onboarding_v2"
    )
    configured = ExperimentMetric(
        metric="purchase_rate",
        decision_method=MethodSpec(name="configured"),
    )
    experiment = experiment_definition(*analysis).model_copy(
        update={"plan": AnalysisPlan(secondaries=(configured,))}
    )
    analysis = make_binding_like(analysis[1], experiment=experiment)
    metric = next(
        item for item in workflows.metrics(*analysis) if item.name == "purchase_rate"
    ).model_copy(update={"description": "caller-supplied metric object"})

    for estimates in (
        view_readout(*analysis, View(view="daily", grain="daily"), metrics=[metric]),
        view_readout(*analysis, View(view="asof", grain="asof"), metrics=[metric]),
    ):
        assert estimates
        assert {row.method for row in estimates} == {"configured"}
        assert {row.method_role for row in estimates} == {"decision"}


# A dimensioned daily sweep over a conversion metric, inverting an exact
# binomial interval per day, arm and dimension value.
@pytest.mark.slow
@pytest.mark.integration
def test_artifact_dimensioned_daily_lift_preserves_estimator_warning_contract(monkeypatch):
    """Artifact-backed daily lift keeps estimator warnings live and exact."""
    from tests.test_unit_day_artifact_facade import _extensions, _native

    _con, (experiment, resolver), context, store = _native()
    ref = publish_unit_day_artifact(
        experiment, resolver, store, extensions=_extensions(context, "breakout_dimension")
    )
    analysis = from_unit_day_artifact(store, ref, expected_context=context)

    source_type = cast(Any, type(bound_source(analysis[1])))
    original = source_type._dimensioned_moments

    def add_guarded_arm(self, *args, **kwargs):
        rows = original(self, *args, **kwargs)
        augmented = list(rows)
        for row in rows:
            if (
                row["group_id"] != "treatment"
                or row["ref_y"] <= 0
                or row["ds"] != date(2025, 2, 2)
                or row["country"] != "US"
            ):
                continue
            bad = dict(row)
            bad["group_id"] = "treatment_bad"
            bad["cy2"] = float(row["cy2"]) + 1.0e9
            augmented.append(bad)
            break
        return augmented

    monkeypatch.setattr(source_type, "_dimensioned_moments", add_guarded_arm)

    from increment.breakout import estimates as breakout_estimates

    getattr(breakout_estimates, "__warningregistry__", {}).clear()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        estimates = view_readout(
            *analysis,
            View(view="daily", grain="daily", segment=BreakoutIdentity("country", None)),
            metrics=["purchase_rate"],
        )

    assert estimates
    estimator_warnings = [
        warning
        for warning in caught
        if isinstance(warning.message, IncrementWarning)
        and warning.message.code == "breakout.estimates.daily_partial_guarded_arms"
    ]
    assert len(estimator_warnings) == 1, [
        (str(warning.message), warning.category, warning.filename, warning.lineno)
        for warning in caught
    ]
    assert estimator_warnings[0].category is IncrementWarning

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        with pytest.raises(UserWarning, match="retained estimable arms"):
            view_readout(
                *analysis,
                View(view="daily", grain="daily", segment=BreakoutIdentity("country", None)),
                metrics=["purchase_rate"],
            )


def test_native_daily_lift_cuped_without_pre_period_refuses_without_fallback(
    seeded_con, example_definitions
):
    from increment import Method

    experiment, resolver = from_definitions(
        example_definitions, seeded_con, experiment_name="new_onboarding_v2"
    )
    with pytest.raises(InvalidRequestError) as raised:
        view_readout(
            experiment,
            resolver,
            View(view="daily", grain="daily"),
            decision_method=Method(name="cuped", variance_reduction="cuped"),
            metrics=["purchase_rate"],
        )
    assert raised.value.code == "estimation.cuped.covariate_zero_variance"


_TRIGGERED_RATIO_DEFS = """
dialect: duckdb
fact_sources:
  - name: events
    sql: SELECT * FROM events
    timestamp_column: ts
    entities: [user_id]
    facts:
      - {name: revenue, column: value}
      - {name: session, column: null}
      - {name: enrolled, column: null}
      - {name: saw_surface, column: null}
exposures:
  - {name: assignment, fact: enrolled}
  - {name: saw_surface, fact: saw_surface}
metrics:
  - name: rps
    type: ratio
    entity: user_id
    numerator: {fact: revenue, aggregation: sum, window_days: 7}
    denominator: {fact: session, aggregation: count, window_days: 7}
experiments:
  - name: exp
    exposure: assignment
    trigger: saw_surface
    unit: user_id
    start: 2024-01-01T00:00:00
    control_group: C
    plan: {secondaries: [rps]}
"""


def test_advisory_attaches_only_to_its_own_day_and_population(tmp_path):
    import ibis
    import pyarrow as pa

    from increment import render, run
    from increment.artifacts import SourceSnapshotEvidence
    from increment.result_envelope import AnalysisEnvelope
    from tests.analysis_factory import declare_views

    first, second = datetime(2024, 1, 3, 12), datetime(2024, 1, 4, 12)
    events = []
    for arm in ("C", "T"):
        for index in range(20):
            user = f"{arm}{index}"
            triggered = index % 2 == 0
            event = {"user_id": user, "group_id": arm, "experiment_id": "exp", "value": 0.0}
            events.append({**event, "event": "enrolled", "ts": datetime(2024, 1, 2)})
            if triggered:
                events.append({**event, "event": "saw_surface", "ts": datetime(2024, 1, 2)})
            for day in (first, second):
                steady = 19 if index % 4 < 2 else 21
                # Only the untriggered units' first-day session counts swing
                # (1 or 80), so only the assigned first-day cell has a denominator
                # mean too noisy to resolve.
                sessions = steady if triggered or day == second else (1 if index % 4 < 2 else 80)
                events.extend({**event, "event": "session", "ts": day} for _ in range(sessions))
                events.append({**event, "event": "revenue", "ts": day, "value": 10.0 + index % 3})
    con = ibis.duckdb.connect()
    con.create_table("events", obj=pa.Table.from_pylist(events))
    path = tmp_path / "defs.yml"
    path.write_text(_TRIGGERED_RATIO_DEFS)
    cutoff = datetime(2024, 1, 6, tzinfo=UTC)
    experiment, resolver = from_definitions(
        path,
        con,
        experiment_name="exp",
        source_snapshot_evidence=SourceSnapshotEvidence(cutoff, {"events": cutoff}),
    )
    views = (
        View(view="daily", grain="daily"),
        View(view="daily", grain="daily", population="triggered"),
    )
    code = "estimation.engine.ratio_denominator_precision"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = run(declare_views(experiment, *views), resolver, views=views)
    finally:
        resolver.close()
        con.disconnect()
    restored = AnalysisEnvelope.from_payload(result.envelope.to_payload())
    for metadatas in (
        [result.readout(view).metadata for view in views],
        [restored.metadata],
    ):
        flagged = {
            (record.cell.ds, record.cell.analysis_population): advisory.context
            for metadata in metadatas
            for record in cast(Any, metadata).cells
            for advisory in record.advisories
            if advisory.code == code
        }
        assert set(flagged) == {(date(2024, 1, 3), "assigned")}
        assert set(flagged[(date(2024, 1, 3), "assigned")]["relative_standard_errors"]) == {
            "C",
            "T",
        }
    assert code in render(result, "full")


def _daily_revenue_run(*, days=3, treatment_from=0, zero_on=None, values=True, unobserved=()):
    """Run daily lift (and values) views on 80 units per arm with declared exposure dates.

    Treatment units are exposed from day ``treatment_from``; ``zero_on`` zeroes their revenue.
    The design also declares each arm in ``unobserved``, which has no units.
    """
    import polars as pl

    from increment import MetricSpec, Randomized, from_frame, run

    rng = np.random.default_rng(3)
    axis = [date(2026, 2, day) for day in range(1, days + 1)]
    arms = ("control", "treatment", *unobserved)
    rows = [
        {
            "user_id": f"{arm[0]}{unit}",
            "variant": arm,
            "day": day,
            "exposed": axis[start],
            "revenue": 0.0
            if arm == "treatment" and day == zero_on
            else float(5 + (arm == "treatment") * 0.5 + rng.normal(0, 1)),
        }
        for arm, start in (("control", 0), ("treatment", treatment_from))
        for unit in range(80)
        for day in axis[start:]
    ]
    experiment, reader = from_frame(
        pl.DataFrame(rows),
        shape="panel",
        unit="user_id",
        group="variant",
        date="day",
        exposure_date="exposed",
        design=Randomized(
            control_group="control",
            allocation=dict.fromkeys(arms, 1 / len(arms)),
            allocation_scheme="independent",
        ),
        metrics=[MetricSpec(name="revenue")],
        plan=AnalysisPlan(primary="revenue"),
    )
    views = (View.daily(), View.daily(values=True)) if values else (View.daily(),)
    with reader:
        return run(experiment.with_views(*views), reader), views


def test_readout_unavailable_line_names_the_cell():
    from tests.test_result_envelope import _missing_and_constant_metric_run

    readout = str(_missing_and_constant_metric_run().readout()).splitlines()
    assert not any('{"' in line for line in readout)

    result, (lift, _values) = _daily_revenue_run(zero_on=date(2026, 2, 2))
    (line,) = (
        line for line in str(result.readout(lift)).splitlines() if line.startswith("Unavailable ")
    )
    assert "2026-02-02" in line
    assert "treatment" in line


def test_daily_lift_keeps_days_without_treatment_units():
    result, (lift, _values) = _daily_revenue_run(days=5, treatment_from=2)
    rows = result.readout(lift)
    treatment = [row for row in rows if row.group_id == "treatment"]
    assert len(treatment) == 5
    missing = [row for row in treatment if row.lift is None]
    assert [row.ds for row in missing] == [date(2026, 2, 1), date(2026, 2, 2)]
    assert {row.unavailable for row in missing} == {"no_treatment_arm"}
    counts = rows.to_frame(backend="polars").select(
        ["required_cell_count", "available_cell_count", "unavailable_cell_count"]
    )
    assert set(counts.iter_rows()) == {(5, 3, 2)}


def test_daily_lift_lists_each_declared_arm_on_every_day():
    result, (lift,) = _daily_revenue_run(values=False, unobserved=("treatment_b",))
    rows = result.readout(lift)
    absent = [row for row in rows if row.group_id == "treatment_b"]
    assert [row.ds for row in absent] == [date(2026, 2, day) for day in (1, 2, 3)]
    assert all(row.lift is None for row in absent)
    assert {row.unavailable for row in absent} == {"no_treatment_arm"}
    counts = rows.to_frame(backend="polars").select(
        ["group_id", "required_cell_count", "available_cell_count", "unavailable_cell_count"]
    )
    assert set(counts.iter_rows()) == {("treatment", 3, 3, 0), ("treatment_b", 3, 0, 3)}


def test_daily_values_pickled_without_value_scale_load_as_absolute():
    """A values collection pickled before ``value_scale`` was a field has rows with no entry
    for it and metadata keying their cells with no scale; it loads on the absolute scale every
    daily value is on."""
    import io
    import pickle

    from increment.breakout.estimates import DailyMetricValues
    from increment.declarations import CellKey
    from increment.estimation.readout_types import ReadoutMetadata

    result, (_lift, values_view) = _daily_revenue_run()
    values = result.readout(values_view)
    assert values.metadata is not None
    earlier_metadata = ReadoutMetadata.model_validate_json(
        values.metadata.model_dump_json().replace('"value_scale":"absolute"', '"value_scale":null')
    )

    class EarlierRelease(pickle.Pickler):
        """Writes what a release before ``value_scale`` wrote for the same collection."""

        def reducer_override(self, obj):
            if isinstance(obj, DailyMetricValue):
                restore, arguments, state, *rest = obj.__reduce_ex__(pickle.DEFAULT_PROTOCOL)
                fields = {k: v for k, v in state["__dict__"].items() if k != "value_scale"}
                fields_set = state["__pydantic_fields_set__"] - {"value_scale"}
                earlier = {**state, "__dict__": fields, "__pydantic_fields_set__": fields_set}
                return restore, arguments, earlier, *rest
            if isinstance(obj, DailyMetricValues):
                restore, (kind, rows, _metadata, *rest) = obj.__reduce_ex__(pickle.DEFAULT_PROTOCOL)
                return restore, (kind, rows, earlier_metadata, *rest)
            return NotImplemented

    saved = io.BytesIO()
    EarlierRelease(saved).dump(values)
    restored = pickle.loads(saved.getvalue())
    assert [CellKey.from_row(row).value_scale for row in restored] == ["absolute"] * len(values)
    assert restored.metadata == values.metadata
    assert restored.to_frame(backend="polars").equals(values.to_frame(backend="polars"))


def _unrepresentable_interval_run(*, overall: bool):
    """One day, two metrics. Control ``rev`` has mean 0.001 with spread wide enough that
    its log-scale interval leaves float range; ``healthy`` is the same ``[4..9]`` in both arms.
    Returns the result and the experiment's views (overall first when requested)."""
    import dataclasses

    import polars as pl

    from increment import MetricSpec, Randomized, from_frame, run

    day = date(2026, 2, 1)
    control_rev = [-1.0, 1.002] * 3
    treatment = [4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
    rows = [
        {
            "user_id": f"{arm[0]}{unit}",
            "variant": arm,
            "day": day,
            "exposed": day,
            "rev": rev,
            "healthy": healthy,
        }
        for arm, revs in (("control", control_rev), ("treatment", treatment))
        for unit, (rev, healthy) in enumerate(zip(revs, treatment, strict=True))
    ]
    experiment, reader = from_frame(
        pl.DataFrame(rows),
        shape="panel",
        unit="user_id",
        group="variant",
        date="day",
        exposure_date="exposed",
        design=Randomized(
            control_group="control",
            allocation=dict.fromkeys(("control", "treatment"), 0.5),
            allocation_scheme="independent",
        ),
        metrics=[MetricSpec(name="rev"), MetricSpec(name="healthy")],
        plan=AnalysisPlan(primary="rev"),
    )
    values_view = View.daily(values=True)
    if overall:
        experiment = experiment.with_views(values_view)
    else:
        experiment = dataclasses.replace(experiment, views=(values_view,))
    with reader:
        result = run(experiment, reader)
    return result, experiment.views


def test_unrepresentable_log_interval_envelope_reports_sampling_unavailable():
    """The envelope reports sampling unavailable with the same code and reason as the readout."""
    result, _ = _unrepresentable_interval_run(overall=False)
    unavailable = [
        cell
        for cell in result.envelope.cells
        if cell.components["sampling"][0].code == "readout.cell.interval_not_representable"
    ]
    assert len(unavailable) == 1
    sampling = unavailable[0].components["sampling"][0]
    assert sampling.state == "unavailable"
    assert sampling.reason


def test_unrepresentable_log_interval_keeps_point_and_nulls_interval():
    result, (values_view,) = _unrepresentable_interval_run(overall=False)
    by_key = {(row.metric, row.group_id): row for row in result.readout(values_view)}

    control = by_key[("rev", "control")]
    assert control.value.value == pytest.approx(0.001)
    assert control.value.lb is None and control.value.ub is None
    assert control.interval_unavailable_reason == "readout.cell.interval_not_representable"
    assert "interval unavailable: its bounds are too extreme to represent" in str(
        result.readout(values_view)
    )

    from increment.tables import estimates_to_readout

    rows = {
        (row["metric"], row["group_id"]): row
        for row in estimates_to_readout(list(result.readout(values_view)))
    }
    assert rows[("rev", "control")]["sampling_available"] is False
    assert (
        rows[("rev", "control")]["sampling_reason_code"]
        == "readout.cell.interval_not_representable"
    )
    assert rows[("healthy", "control")]["sampling_reason_code"] is None
    flags = {
        (metric, group): available
        for metric, group, available in (
            result.readout(values_view)
            .to_frame(backend="polars")
            .select(["metric", "group_id", "sampling_available"])
            .iter_rows()
        )
    }
    assert flags[("rev", "control")] is False
    assert flags[("healthy", "control")] is True
    failures = {
        (metric, group): (code, message)
        for metric, group, code, message in (
            result.readout(values_view)
            .to_frame(backend="polars")
            .select(["metric", "group_id", "failure_code", "failure_message"])
            .iter_rows()
        )
    }
    code, message = failures[("rev", "control")]
    assert code == "readout.cell.interval_not_representable"
    assert message is not None and "reason unavailable" not in message

    healthy = by_key[("healthy", "control")]
    assert healthy.value.lb is not None and healthy.value.ub is not None
    assert healthy.interval_unavailable_reason is None


def test_combined_run_with_unrepresentable_log_interval_completes():
    """The overall additive net is the arm-mean difference 6.5 - 0.001 = 6.499 and is
    unaffected by the daily log interval, which the combined run still emits."""
    result, (overall_view, values_view) = _unrepresentable_interval_run(overall=True)
    by_key = {(row.metric, row.group_id): row for row in result.readout(values_view)}
    assert by_key[("rev", "control")].value.value == pytest.approx(0.001)
    assert by_key[("rev", "control")].value.lb is None
    overall = next(
        row
        for row in result.readout(overall_view)
        if row.metric == "rev" and row.group_id == "treatment"
    )
    assert overall.abs_diff == pytest.approx(6.5 - 0.001)


def _gap_row_binding(con) -> tuple[Any, Any]:
    """Control is first exposed on day 2, where its mean has an unrepresentable interval, so
    control has no day-1 observations. Day 1 is a missing-observation gap filled from the day-2
    template. The experiment's observation horizon spans both days."""
    if "gap_row_events" not in con.list_tables():
        control_revenue = [-1.0, 1.002] * 3
        treatment_revenue = [4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
        day1, day2 = datetime(2026, 2, 1, 9), datetime(2026, 2, 2, 9)
        rows: list[dict[str, Any]] = []
        for unit, amount in enumerate(control_revenue):
            rows.append(
                {
                    "user_id": f"c{unit}",
                    "ts": day2,
                    "event": "page_view",
                    "group_id": "control",
                    "revenue": None,
                    "experiment_id": "gap_row_exp",
                }
            )
            rows += [
                {
                    "user_id": f"c{unit}",
                    "ts": datetime(ts.year, ts.month, ts.day, 10),
                    "event": "purchase",
                    "group_id": None,
                    "revenue": amount,
                    "experiment_id": None,
                }
                for ts in (datetime(2026, 2, 2), datetime(2026, 2, 3))
            ]
        for unit in range(len(treatment_revenue)):
            rows.append(
                {
                    "user_id": f"t{unit}",
                    "ts": day1,
                    "event": "page_view",
                    "group_id": "treatment",
                    "revenue": None,
                    "experiment_id": "gap_row_exp",
                }
            )
            for ts in (datetime(2026, 2, 1, 10), datetime(2026, 2, 2, 10)):
                rows.append(
                    {
                        "user_id": f"t{unit}",
                        "ts": ts,
                        "event": "purchase",
                        "group_id": None,
                        "revenue": treatment_revenue[unit],
                        "experiment_id": None,
                    }
                )
        con.create_table("gap_row_events", obj=rows)

    defs = Definitions.model_validate(
        {
            "dialect": "duckdb",
            "fact_sources": [
                {
                    "name": "events",
                    "sql": "SELECT * FROM gap_row_events",
                    "timestamp_column": "ts",
                    "entities": ["user_id"],
                    "facts": [
                        {"name": "page_view", "column": None},
                        {"name": "purchase", "column": "revenue"},
                    ],
                }
            ],
            "exposures": [{"name": "e", "fact": "page_view"}],
            "metrics": [
                {
                    "type": "mean",
                    "name": "revenue",
                    "entity": "user_id",
                    "fact": "purchase",
                    "aggregation": "sum",
                }
            ],
            "experiments": [
                {
                    "name": "gap_row_exp",
                    "exposure": "e",
                    "unit": "user_id",
                    "start": "2026-02-01",
                    "end": "2026-02-03",
                    "observation_end": "2026-02-03",
                    "control_group": "control",
                    "plan": {"primary": "revenue"},
                }
            ],
        }
    )
    return make_binding(con, defs)


def test_gap_row_for_an_arm_without_observations_carries_no_interval_reason(con):
    """Day 1 is a missing-observation gap for control, filled from control's unrepresentable
    day-2 template. The gap must not inherit the day-2 reason, and must survive a JSON round trip."""
    experiment, resolver = _gap_row_binding(con)
    rows = view_readout(experiment, resolver, View.daily(values=True))
    values = [row for row in rows if isinstance(row, DailyMetricValue)]

    gap = next(
        row
        for row in values
        if row.metric == "revenue" and row.group_id == "control" and row.ds == date(2026, 2, 1)
    )
    assert gap.value is None
    assert gap.unavailable == "missing_metric_observations"
    assert gap.interval_unavailable_reason is None

    affected = next(
        row
        for row in values
        if row.metric == "revenue" and row.group_id == "control" and row.ds == date(2026, 2, 2)
    )
    assert affected.interval_unavailable_reason == "readout.cell.interval_not_representable"

    restored = DailyMetricValue.model_validate_json(gap.model_dump_json())
    assert restored.interval_unavailable_reason is None


pytestmark = pytest.mark.integration
