"""Exposure-building correctness on `DefinitionsMomentSource`:

- yxca: a fact-based exposure's declared `filters` must narrow enrollment.
- 43m8: a present-but-NULL `experiment_id` column must coalesce to the
  experiment name before filtering, matching the missing-column contract,
  on a fact-based and a SQL exposure; a key that matches no row refuses.
- 7319: a query-based (sql) exposure missing the canonical unit_id/ts/
  group_id columns must refuse cleanly, not crash deep inside
  `first_exposures`.
- jkvr (native-source side): a `RatioMetric`'s whole-site windowed sum
  must coalesce an empty window to 0.0, not surface SQL NULL and crash
  `sitewide_evidence`.
"""

from __future__ import annotations

import datetime as dt
import warnings
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from statistics import fmean
from typing import Any, Literal, cast

import ibis
import pyarrow as pa
import pytest

from increment import (
    CupedCovariate,
    Method,
    MetricSpec,
    View,
    from_definitions,
    from_frame,
    from_unit_day_artifact,
    run,
)
from increment._dashboard_capture import dashboard_group_data
from increment.artifacts import SourceSnapshotEvidence, artifact_context, publish_unit_day_artifact
from increment.errors import CapabilityError, InvalidRequestError
from increment.estimators import estimate_cate
from increment.query.fact_resolution import NullValueCount, null_value_count
from increment.query.session import WarehouseArtifactStore
from increment.results import LiftEstimate
from increment.semantics.design import Encouragement, ExclusionRestriction, UptakeSpec
from increment.semantics.models import Fact
from increment.workflows import allocation_history, metrics
from tests._evidence_requests import _moments
from tests.analysis_factory import bound_source, held_source, view_readout
from tests.source_conformance import _captured_source_session
from tests.warning_codes import warning_codes, warning_context

pytestmark = pytest.mark.integration


def _write_defs(tmp_path, yaml: str):
    defs_path = tmp_path / "defs.yaml"
    defs_path.write_text(yaml)
    return defs_path


def _enrolled_by_arm(analysis: tuple[Any, Any]) -> dict[str, int]:
    """Per-arm enrolled unit counts from the public allocation history."""
    history = allocation_history(*analysis)
    return dict(
        zip(history["group_id"].to_pylist(), history["n_cumulative"].to_pylist(), strict=True)
    )


def test_fact_based_exposure_applies_declared_filters(tmp_path):
    """VERIFIED repro (yxca): an exposure with filters=[platform == 'web']
    over a web row and an ios row must enrol only the web unit; before the
    fix, Exposure.filters was dropped entirely and both units enrolled.
    """
    yaml = """
fact_sources:
  - name: events
    sql: SELECT * FROM events
    timestamp_column: ts
    entities: [user_id]
    facts:
      - name: enrolled
        column: null
    properties:
      - name: platform
        column: platform
        dtype: string
exposures:
  - name: enrolled_exposure
    fact: enrolled
    filters:
      - property: platform
        op: equals
        values: [web]
metrics:
  - name: converted
    type: conversion
    entity: user_id
    fact: enrolled
    window_days: 7
experiments:
  - name: exp
    exposure: enrolled_exposure
    unit: user_id
    start: 2025-01-01T00:00:00
    control_group: control
    plan: {secondaries: [converted]}
"""
    con = ibis.duckdb.connect()
    con.create_table(
        "events",
        obj=[
            {
                "user_id": "u_web",
                "ts": dt.datetime(2025, 1, 1, 9, 0, 0),
                "event": "enrolled",
                "experiment_id": "exp",
                "group_id": "control",
                "platform": "web",
            },
            {
                "user_id": "u_ios",
                "ts": dt.datetime(2025, 1, 1, 9, 0, 0),
                "event": "enrolled",
                "experiment_id": "exp",
                "group_id": "control",
                "platform": "ios",
            },
        ],
    )
    defs_path = _write_defs(tmp_path, yaml)
    analysis = from_definitions(defs_path, con, experiment_name="exp")
    assert _enrolled_by_arm(analysis) == {"control": 1}


def test_fact_based_exposure_coalesces_null_experiment_id_before_filtering(tmp_path):
    """VERIFIED repro (43m8): a present `experiment_id` column that is
    NULL on every row must still enrol, exactly like the missing-column
    path already does via first_exposures's own coalesce; before the fix
    the early `experiment_id == name` filter dropped the NULL row first.
    """
    yaml = """
fact_sources:
  - name: events
    sql: >
      SELECT user_id, ts, event, group_id, CAST(NULL AS VARCHAR) AS experiment_id
      FROM events
    timestamp_column: ts
    entities: [user_id]
    facts:
      - name: enrolled
        column: null
exposures:
  - name: enrolled_exposure
    fact: enrolled
metrics:
  - name: converted
    type: conversion
    entity: user_id
    fact: enrolled
    window_days: 7
experiments:
  - name: exp
    exposure: enrolled_exposure
    unit: user_id
    start: 2025-01-01T00:00:00
    control_group: control
    plan: {secondaries: [converted]}
"""
    con = ibis.duckdb.connect()
    con.create_table(
        "events",
        obj=[
            {
                "user_id": "u1",
                "ts": dt.datetime(2025, 1, 1, 9, 0, 0),
                "event": "enrolled",
                "group_id": "control",
            },
        ],
    )
    defs_path = _write_defs(tmp_path, yaml)
    analysis = from_definitions(defs_path, con, experiment_name="exp")
    assert _enrolled_by_arm(analysis) == {"control": 1}


def test_sql_exposure_missing_canonical_columns_refuses_cleanly(tmp_path):
    """VERIFIED repro (7319): the documented `(entity_id, first_exposure_ts)`
    query-exposure shape from docs/guides/data-model.md is missing `ts`
    and `group_id`; before the fix this crashed deep inside
    first_exposures with an opaque AttributeError instead of refusing.
    """
    yaml = """
fact_sources:
  - name: purchases
    sql: SELECT * FROM purchase_events
    timestamp_column: ts
    entities: [user_id]
    facts:
      - name: purchase
        column: value
exposures:
  - name: enrollment_sql
    sql: SELECT user_id, first_exposure_ts FROM enrollment_q
metrics:
  - name: revenue
    type: mean
    entity: user_id
    fact: purchase
    aggregation: sum
    window_days: 7
experiments:
  - name: exp
    exposure: enrollment_sql
    unit: user_id
    start: 2025-01-01T00:00:00
    control_group: control
    plan: {secondaries: [revenue]}
"""
    con = ibis.duckdb.connect()
    con.create_table(
        "purchase_events",
        obj=[
            {"user_id": "u1", "ts": dt.datetime(2025, 1, 2, 9, 0, 0), "value": 10.0},
        ],
    )
    con.create_table(
        "enrollment_q",
        obj=[
            {"user_id": "u1", "first_exposure_ts": dt.datetime(2025, 1, 1, 9, 0, 0)},
        ],
    )
    defs_path = _write_defs(tmp_path, yaml)
    experiment, resolver = from_definitions(defs_path, con, experiment_name="exp")
    with pytest.raises(CapabilityError) as exc_info:
        allocation_history(experiment, resolver)
    assert exc_info.value.code == "evidence.operation_unavailable"


@pytest.mark.integration
def test_captured_exposure_and_dimension_sharing_sql_preserves_coordinates(tmp_path):
    yaml = """
fact_sources:
  - name: outcomes
    sql: SELECT * FROM outcome_events
    timestamp_column: ts
    entities: [unit_id]
    dims: [regions]
    facts:
      - name: purchase
        column: value
dim_sources:
  - name: regions
    sql: SELECT unit_id, ts, group_id, region FROM shared_stream
    entity: unit_id
    properties:
      - {name: region, column: region, dtype: string, as_of: static}
exposures:
  - name: enrollment
    sql: SELECT unit_id, ts, group_id, region FROM shared_stream
metrics:
  - name: revenue
    type: mean
    entity: unit_id
    fact: purchase
    aggregation: sum
    window_days: 7
experiments:
  - name: exp
    exposure: enrollment
    unit: unit_id
    start: 2025-01-01T00:00:00
    end: 2025-01-08T00:00:00
    control_group: control
    plan: {secondaries: [revenue]}
"""
    con = ibis.duckdb.connect()
    con.create_table(
        "shared_stream",
        obj=[
            {
                "unit_id": unit,
                "ts": dt.datetime(2025, 1, 1, 9, 0),
                "group_id": group,
                "region": "north" if group == "control" else "south",
            }
            for unit, group in (
                ("c1", "control"),
                ("c2", "control"),
                ("t1", "treatment"),
                ("t2", "treatment"),
            )
        ],
    )
    con.create_table(
        "outcome_events",
        obj=[
            {
                "unit_id": unit,
                "ts": dt.datetime(2025, 1, 2, 9, 0),
                "event": "purchase",
                "value": value,
            }
            for unit, value in (("c1", 9.0), ("c2", 11.0), ("t1", 24.0), ("t2", 28.0))
        ]
        + [
            {
                "unit_id": "c1",
                "ts": dt.datetime(2025, 1, 10, 9, 0),
                "event": "purchase",
                "value": 0.0,
            }
        ],
    )
    experiment, resolver = from_definitions(_write_defs(tmp_path, yaml), con, experiment_name="exp")
    try:
        captured = view_readout(experiment, resolver)
        live = view_readout(experiment, resolver, coherence="live")
        assert captured[0].require_lift().value == pytest.approx(1.6)
        assert live[0].require_lift().value == pytest.approx(1.6)
        assert captured.metadata is not None and captured.metadata.coherence == "captured"
        assert live.metadata is not None and live.metadata.coherence == "live"
    finally:
        cast(Any, resolver).close()
        con.disconnect()


@pytest.mark.integration
@pytest.mark.filterwarnings("ignore:fact 'impressions' has no loaded rows")
def test_sitewide_evidence_ratio_metric_coalesces_empty_window_to_zero(tmp_path):
    """VERIFIED repro pattern (jkvr, native-source side): a RatioMetric's
    denominator fact has zero rows in the experiment window, so the
    windowed sum is SQL NULL unless coalesced; before the fix
    `_windowed_metric_sum` (native_source.py's own duplicate of
    `site_volume`'s windowed-sum closure) had no coalesce and
    `sitewide_evidence`'s `float(row["y_den"])` crashed with a TypeError.
    """
    yaml = """
fact_sources:
  - name: events
    sql: SELECT * FROM events
    timestamp_column: ts
    entities: [user_id]
    facts:
      - name: enrolled
        column: null
      - name: clicks
        column: value
      - name: impressions
        column: value
exposures:
  - name: enrolled_exposure
    fact: enrolled
metrics:
  - name: ctr
    type: ratio
    entity: user_id
    numerator:
      fact: clicks
      aggregation: sum
      window_days: 2
    denominator:
      fact: impressions
      aggregation: sum
      window_days: 2
experiments:
  - name: exp
    exposure: enrolled_exposure
    unit: user_id
    start: 2025-01-01T00:00:00
    end: 2025-01-10T00:00:00
    control_group: control
    plan: {secondaries: [ctr]}
"""
    con = ibis.duckdb.connect()
    con.create_table(
        "events",
        obj=[
            {
                "user_id": "u1",
                "ts": dt.datetime(2025, 1, 1, 9, 0, 0),
                "event": "enrolled",
                "experiment_id": "exp",
                "group_id": "control",
                "value": None,
            },
            {
                "user_id": "u1",
                "ts": dt.datetime(2025, 1, 2, 9, 0, 0),
                "event": "clicks",
                "experiment_id": None,
                "group_id": None,
                "value": 3.0,
            },
            # No "impressions" rows at all -- the denominator's windowed
            # sum has nothing to aggregate.
        ],
    )
    defs_path = _write_defs(tmp_path, yaml)
    experiment, resolver = from_definitions(defs_path, con, experiment_name="exp")
    metric = metrics(experiment, resolver)[0]
    evidence = bound_source(resolver).sitewide_evidence(metric, include_ratio=True)
    assert evidence.site_total == pytest.approx(3.0)
    assert evidence.site_total_denominator == pytest.approx(0.0)


@pytest.mark.parametrize(
    "exposure_sql",
    [
        "SELECT unit_id, ts, group_id FROM enrollments",
        "SELECT unit_id, ts, group_id, CAST(NULL AS VARCHAR) AS experiment_id FROM enrollments",
    ],
    ids=["key_omitted", "key_all_null"],
)
def test_sql_exposure_all_null_key_enrolls_everyone(tmp_path, exposure_sql):
    """The guide calls `experiment_id` optional, so a query returning exactly
    `unit_id`, `ts` and `group_id` must enrol rather than crash: downstream
    reductions read `experiment_id` unconditionally, so it is synthesized from
    the experiment name when the query omits it. An all-NULL column carries no
    key either, so it enrols the same units, as on a fact-based exposure.
    """
    yaml = f"""
fact_sources:
  - name: purchases
    sql: SELECT * FROM purchase_events
    timestamp_column: ts
    entities: [user_id]
    facts:
      - name: purchase
        column: value
exposures:
  - name: sql_enrolled
    sql: {exposure_sql}
metrics:
  - name: revenue
    type: mean
    entity: user_id
    fact: purchase
    window_days: 7
experiments:
  - name: exp
    exposure: sql_enrolled
    unit: user_id
    start: 2025-01-01T00:00:00
    control_group: control
    plan: {{secondaries: [revenue]}}
"""
    con = ibis.duckdb.connect()
    con.create_table(
        "enrollments",
        obj=[
            {"unit_id": "u1", "ts": dt.datetime(2025, 1, 1, 9, 0, 0), "group_id": "control"},
            {"unit_id": "u2", "ts": dt.datetime(2025, 1, 1, 9, 0, 0), "group_id": "treatment"},
        ],
    )
    con.create_table(
        "purchase_events",
        obj=[
            {"user_id": "u1", "ts": dt.datetime(2025, 1, 2, 9, 0, 0), "value": 10.0},
            {"user_id": "u2", "ts": dt.datetime(2025, 1, 2, 9, 0, 0), "value": 12.0},
        ],
    )
    defs_path = _write_defs(tmp_path, yaml)
    analysis = from_definitions(defs_path, con, experiment_name="exp")

    assert _enrolled_by_arm(analysis) == {"control": 1, "treatment": 1}


def _feed_defs(
    tmp_path, *, exposure: str = "{name: enrolled, fact: page_view}", allocation: str = ""
):
    return _write_defs(
        tmp_path,
        f"""
fact_sources:
  - {{name: events, sql: SELECT * FROM events, timestamp_column: ts, entities: [user_id],
     facts: [{{name: page_view, column: null}}, {{name: purchase, column: revenue}}]}}
exposures: [{exposure}]
metrics:
  - {{name: converted, type: conversion, entity: user_id, fact: purchase, window_days: 3}}
experiments:
  - {{name: exp, exposure: enrolled, unit: user_id, start: 2025-01-01, end: 2025-01-01,
     n_pre_periods: 3, observation_end: 2025-01-06, control_group: control, {allocation}
     plan: {{primary: converted}}}}
""",
    )


def _feed_events(
    *, key: str = "exp", label: str = "purchase", bought: dt.datetime = dt.datetime(2025, 1, 2)
) -> pa.Table:
    """Two units per arm exposed at 2025-01-01 08:00 carrying *key*, each buying once."""
    units = {"c1": "control", "c2": "control", "t1": "treatment", "t2": "treatment"}
    exposed = [
        (unit, dt.datetime(2025, 1, 1, 8), "page_view", key, arm) for unit, arm in units.items()
    ]
    purchases = [(unit, bought, label, None, None) for unit in units]
    rows = exposed + purchases
    return pa.table(
        {
            "user_id": [row[0] for row in rows],
            "ts": [row[1] for row in rows],
            "event": [row[2] for row in rows],
            "revenue": [None] * len(exposed) + [5.0] * len(purchases),
            "experiment_id": [row[3] for row in rows],
            "group_id": [row[4] for row in rows],
        }
    )


def test_experiment_key_mismatch_refuses_before_estimation(tmp_path):
    """Exposure rows keyed `exp-42` enrol nobody in experiment `exp`: the run refuses
    with the keys the rows carry rather than reading outcomes for an empty roster."""
    con = ibis.duckdb.connect()
    con.create_table("events", _feed_events(key="exp-42"))
    experiment, reader = from_definitions(_feed_defs(tmp_path), con, experiment_name="exp")
    with pytest.raises(InvalidRequestError) as refused:
        run(experiment, reader)
    assert refused.value.code == "source.native.experiment_key_unmatched"
    assert dict(refused.value.context) == {"experiment": "exp", "observed_keys": ("exp-42",)}


@pytest.mark.parametrize(
    ("feed", "expected", "absent"),
    [
        ({"label": "Purchase"}, "source.native.fact_no_rows", "frame.censoring.dropped_units"),
        (
            {"bought": dt.datetime(2024, 12, 30)},
            "frame.censoring.dropped_units",
            "source.native.fact_no_rows",
        ),
        (
            {"bought": dt.datetime(2024, 12, 25)},
            "frame.censoring.dropped_units",
            "source.native.fact_no_rows",
        ),
    ],
    ids=["label_mismatch", "stale_feed", "history_before_window"],
)
def test_fact_with_no_rows_warns(tmp_path, feed, expected, absent):
    """A fact whose label matches no loaded row warns with the labels the source does
    carry and still runs; a feed loaded only before launch is censored as before."""
    con = ibis.duckdb.connect()
    con.create_table("events", _feed_events(**feed))
    defs_path = _feed_defs(tmp_path)
    defs_path.write_text(
        defs_path.read_text()
        .replace(
            "experiments:\n",
            "  - {name: converted_copy, type: conversion, entity: user_id, fact: purchase, window_days: 3}\nexperiments:\n",
        )
        .replace(
            "plan: {primary: converted}",
            "plan: {primary: converted, secondaries: [converted_copy]}",
        )
    )
    experiment, reader = from_definitions(defs_path, con, experiment_name="exp")
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        run(experiment, reader)
    codes = warning_codes(record)
    assert expected in codes
    assert absent not in codes
    if expected == "source.native.fact_no_rows":
        assert codes.count(expected) == 1
        context = warning_context(record, expected)
        assert (context["fact"], context["fact_source"]) == ("purchase", "events")
        assert "Purchase" in cast("tuple[str, ...]", context["observed_events"])


def test_pre_launch_feed_on_separate_source_is_censored_not_unloaded(tmp_path):
    """A purchase source loaded only before launch falls outside the capture window, so its
    outcome stream is empty. Its freshness still reads the loaded feed, so the run censors
    the units as history instead of reporting the feed as never loaded."""
    con = ibis.duckdb.connect()
    con.create_table("events", _feed_events())
    con.create_table(
        "orders",
        pa.table(
            {
                "user_id": ["c1", "c2", "t1", "t2"],
                "ts": [dt.datetime(2024, 12, 25)] * 4,
                "event": ["purchase"] * 4,
                "revenue": [5.0] * 4,
            }
        ),
    )
    defs_path = _write_defs(
        tmp_path,
        """
fact_sources:
  - {name: events, sql: SELECT * FROM events, timestamp_column: ts, entities: [user_id],
     facts: [{name: page_view, column: null}]}
  - {name: orders, sql: SELECT * FROM orders, timestamp_column: ts, entities: [user_id],
     facts: [{name: purchase, column: revenue}]}
exposures: [{name: enrolled, fact: page_view}]
metrics:
  - {name: converted, type: conversion, entity: user_id, fact: purchase, window_days: 3}
experiments:
  - {name: exp, exposure: enrolled, unit: user_id, start: 2025-01-01, end: 2025-01-01,
     n_pre_periods: 3, observation_end: 2025-01-06, control_group: control,
     plan: {primary: converted}}
""",
    )
    experiment, reader = from_definitions(defs_path, con, experiment_name="exp")
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        run(experiment, reader)
    codes = warning_codes(record)
    assert "frame.censoring.dropped_units" in codes
    assert "source.native.fact_no_rows" not in codes


def test_empty_warehouse_enrollment_is_none_enrolled(tmp_path):
    """A declared 50/50 allocation whose exposure selects no row has zero enrolled units
    by count, so the run names the empty enrollment, not a missing treatment arm."""
    con = ibis.duckdb.connect()
    con.create_table("events", _feed_events())
    defs = _feed_defs(
        tmp_path,
        exposure='{name: enrolled, sql: "SELECT user_id AS unit_id, ts, group_id '
        'FROM events WHERE FALSE"}',
        allocation="allocation: {control: 0.5, treatment: 0.5},",
    )
    experiment, reader = from_definitions(defs, con, experiment_name="exp")
    with pytest.raises(InvalidRequestError) as refused:
        run(experiment, reader)
    assert refused.value.code == "readout.arms.none_enrolled"
    assert dict(cast("Mapping[str, int]", refused.value.context["counts"])) == {
        "control": 0,
        "treatment": 0,
    }


@pytest.mark.parametrize("aware", ["fact_exposure", "sql_exposure", "covariate", "cate"])
def test_mixed_timestamp_kinds_are_session_independent(tmp_path, aware):
    """Every unit is exposed at 10:00Z, buys at 09:00 (1.0) and 10:30 (its outcome), and has
    a pre-exposure tenure recorded at 09:00 (its covariate) and 10:30 (a later value). One
    relation has a time zone: the exposure, read through a fact or SQL, or the tenure's,
    read as a declared CUPED covariate or as a CATE interaction named only at the call;
    naive timestamps are UTC. So whatever the session time zone, only the 10:30 purchase
    follows exposure, each arm's as-of mean is that arm's 5.0 average outcome on every day,
    and the result is the one computed from each unit's 10:30 purchase and 09:00 tenure.
    July puts Los Angeles at a UTC offset other than its offset at the epoch, which an epoch
    difference taken in session time would add to the exposure."""
    # Twenty units, so a one-interaction CATE fit has ten units per covariate column.
    units = {f"{arm[0]}{i}": arm for arm in ("control", "treatment") for i in range(10)}
    tenure = {unit: 1.0 + (3 * i) % 7 for i, unit in enumerate(units)}
    later_tenure = {unit: 100.0 + i for i, unit in enumerate(units)}
    # Outcomes rise with tenure, more steeply under treatment, alternate 0.25 either side of
    # that line, and average 5.0 in each arm.
    arm_tenure = {
        arm: fmean(tenure[unit] for unit in units if units[unit] == arm)
        for arm in ("control", "treatment")
    }
    outcome = {
        unit: 5.0
        + (1.5 if arm == "treatment" else 0.5) * (tenure[unit] - arm_tenure[arm])
        + 0.25 * (-1) ** i
        for i, (unit, arm) in enumerate(units.items())
    }

    def times(values: list[dt.datetime], *, zoned: bool) -> pa.Array:
        if zoned:
            return pa.array([at.replace(tzinfo=dt.UTC) for at in values], pa.timestamp("us", "UTC"))
        return pa.array(values, pa.timestamp("us"))

    exposed = times([dt.datetime(2025, 7, 1, 10)] * len(units), zoned=aware.endswith("exposure"))
    views = pa.table(
        {
            "user_id": list(units),
            "event_at": exposed,
            "event": ["page_view"] * len(units),
            "group_id": list(units.values()),
        }
    )
    enrollments = pa.table(
        {"unit_id": list(units), "ts": exposed, "group_id": list(units.values())}
    )
    # The unenrolled unit's later purchase shows the feed loaded through the window.
    purchases = [
        (unit, dt.datetime(2025, 7, 1, hour, minute), value)
        for unit in units
        for hour, minute, value in ((9, 0, 1.0), (10, 30, outcome[unit]))
    ]
    purchases.append(("late", dt.datetime(2025, 7, 22), 1.0))
    orders = pa.table(
        {
            "user_id": [unit for unit, _, _ in purchases],
            "event_at": times([at for _, at, _ in purchases], zoned=False),
            "event": ["purchase"] * len(purchases),
            "revenue": [value for _, _, value in purchases],
        }
    )
    recorded = [
        (unit, dt.datetime(2025, 7, 1, hour, minute), values[unit])
        for unit in units
        for hour, minute, values in ((9, 0, tenure), (10, 30, later_tenure))
    ]
    profiles = pa.table(
        {
            "user_id": [unit for unit, _, _ in recorded],
            "observed_at": times(
                [at for _, at, _ in recorded], zoned=not aware.endswith("exposure")
            ),
            "tenure": [value for _, _, value in recorded],
        }
    )
    enrolled = (
        '{name: enrolled, sql: "SELECT unit_id, ts, group_id FROM enrollments"}'
        if aware == "sql_exposure"
        else "{name: enrolled, fact: page_view}"
    )
    primary = (
        "revenue"
        if aware == "cate"
        else "{metric: revenue, decision_method: {name: scalar, variance_reduction: cuped, "
        "covariates: [{name: tenure, kind: continuous, property: tenure, source: profiles}]}}"
    )
    defs_path = _write_defs(
        tmp_path,
        f"""
fact_sources:
  - {{name: views, sql: SELECT * FROM views, timestamp_column: event_at, entities: [user_id],
     facts: [{{name: page_view, column: null}}]}}
  - {{name: orders, sql: SELECT * FROM orders, timestamp_column: event_at, entities: [user_id],
     facts: [{{name: purchase, column: revenue}}]}}
  - {{name: profiles, sql: SELECT * FROM profiles, timestamp_column: observed_at,
     entities: [user_id], facts: [],
     properties: [{{name: tenure, column: tenure, dtype: float, as_of: pre_exposure}}]}}
exposures: [{enrolled}]
metrics:
  - {{name: revenue, type: mean, entity: user_id, fact: purchase, aggregation: sum, window_days: 7}}
experiments:
  - {{name: exp, exposure: enrolled, unit: user_id, start: 2025-07-01, end: 2025-07-02,
     observation_end: 2025-07-20, control_group: control, plan: {{primary: {primary}}}}}
""",
    )

    def readout(experiment: Any, reader: Any) -> tuple[float, ...]:
        if aware == "cate":
            fit = estimate_cate(experiment, reader, "revenue", interact=["tenure"])
            return fit.ate, fit.se, fit.interactions[0].coef
        estimate = view_readout(experiment, reader)[0]
        assert isinstance(estimate, LiftEstimate)
        return estimate.require_lift().value, estimate.require_lift().log_se

    method = Method.cuped(
        name="scalar", covariates=CupedCovariate(name="tenure", kind="continuous")
    )
    expected = readout(
        *from_frame(
            pa.table(
                {
                    "unit": list(units),
                    "group": list(units.values()),
                    "revenue": list(outcome.values()),
                    "tenure": list(tenure.values()),
                }
            ),
            shape="summary",
            unit="unit",
            group="group",
            control="control",
            metrics=[MetricSpec(name="revenue", decision_method=method)],
        )
    )
    tables = {"views": views, "enrollments": enrollments, "orders": orders, "profiles": profiles}
    means = {}
    results = {}
    for zone in ("UTC", "America/Los_Angeles", "Asia/Tokyo"):
        con = ibis.duckdb.connect()
        con.raw_sql(f"SET TimeZone = '{zone}'")
        for name, table in tables.items():
            con.create_table(name, table)
        experiment, reader = from_definitions(defs_path, con, experiment_name="exp")
        try:
            rows = view_readout(experiment, reader, View(view="asof", grain="asof", values=True))
            results[zone] = readout(experiment, reader)
        finally:
            reader.close()
            con.disconnect()
        means[zone] = {
            (row.group_id, row.ds): None if row.value is None else row.value.value for row in rows
        }

    for zone in ("America/Los_Angeles", "Asia/Tokyo"):
        assert means[zone].keys() == means["UTC"].keys()
        for key, mean in means[zone].items():
            assert mean == pytest.approx(5.0, abs=1e-12)
            assert mean == pytest.approx(means["UTC"][key], abs=1e-12)
    for observed in results.values():
        assert observed == pytest.approx(expected, rel=1e-9)


def _feed_defect_definitions(tmp_path):
    """Three experiments over one definitions set, each carrying one feed defect: views are
    time-zone-aware and orders naive, every unit is exposed at 10:00Z, ``nulls`` units buy
    once with a NULL revenue, ``unloaded`` reads a refund fact with no loaded row, and
    ``mixed`` units buy at naive 09:00 (1.0) and 10:30 (5.0)."""
    arms = {"c1": "control", "c2": "control", "t1": "treatment", "t2": "treatment"}
    names = ("nulls", "unloaded", "mixed")
    units = [(f"{name}-{unit}", name, arm) for name in names for unit, arm in arms.items()]
    exposed = dt.datetime(2025, 7, 1, 10, tzinfo=dt.UTC)
    views = pa.table(
        {
            "user_id": [unit for unit, _, _ in units],
            "event_at": pa.array([exposed] * len(units), pa.timestamp("us", "UTC")),
            "event": ["page_view"] * len(units),
            "experiment_id": [name for _, name, _ in units],
            "group_id": [arm for _, _, arm in units],
        }
    )
    purchases = [(f"nulls-{unit}", dt.datetime(2025, 7, 1, 10, 30), None) for unit in arms]
    purchases += [
        (f"mixed-{unit}", dt.datetime(2025, 7, 1, hour, minute), value)
        for unit in arms
        for hour, minute, value in ((9, 0, 1.0), (10, 30, 5.0))
    ]
    # The unenrolled unit's later purchase shows the feed loaded through the window.
    purchases.append(("late", dt.datetime(2025, 7, 22), 1.0))
    orders = pa.table(
        {
            "user_id": [unit for unit, _, _ in purchases],
            "event_at": pa.array([at for _, at, _ in purchases], pa.timestamp("us")),
            "event": ["purchase"] * len(purchases),
            "revenue": pa.array([value for _, _, value in purchases], pa.float64()),
        }
    )
    experiments = "\n".join(
        f"  - {{name: {name}, exposure: enrolled, unit: user_id, start: 2025-07-01, "
        f"end: 2025-07-02, observation_end: 2025-07-20, control_group: control, "
        f"plan: {{primary: {'refunded' if name == 'unloaded' else 'revenue'}}}}}"
        for name in names
    )
    defs_path = _write_defs(
        tmp_path,
        f"""
fact_sources:
  - {{name: views, sql: SELECT * FROM views, timestamp_column: event_at, entities: [user_id],
     facts: [{{name: page_view, column: null}}]}}
  - {{name: orders, sql: SELECT * FROM orders, timestamp_column: event_at, entities: [user_id],
     facts: [{{name: purchase, column: revenue}}, {{name: refund, column: null}}]}}
exposures: [{{name: enrolled, fact: page_view}}]
metrics:
  - {{name: revenue, type: mean, entity: user_id, fact: purchase, aggregation: sum, window_days: 7}}
  - {{name: refunded, type: conversion, entity: user_id, fact: refund, window_days: 7}}
experiments:
{experiments}
""",
    )
    return defs_path, {"views": views, "orders": orders}


@pytest.mark.parametrize("experiment_name", ["nulls", "unloaded", "mixed"])
def test_warehouse_feed_defects_report_distinct_causes(tmp_path, experiment_name):
    """Each experiment surfaces its own feed defect beside the others: the NULL revenue
    refuses under the default rule, the unloaded refund fact warns and still runs, and the
    mixed timestamp kinds read each arm's as-of mean as 5.0 in a UTC and a Los Angeles
    session alike."""
    defs_path, tables = _feed_defect_definitions(tmp_path)

    def open_reader(zone):
        con = ibis.duckdb.connect()
        con.raw_sql(f"SET TimeZone = '{zone}'")
        for name, table in tables.items():
            con.create_table(name, table)
        return from_definitions(defs_path, con, experiment_name=experiment_name)

    if experiment_name == "nulls":
        with pytest.raises(InvalidRequestError) as refused:
            run(*open_reader("UTC"))
        assert refused.value.code == "source.native.fact_null_values"
        assert dict(refused.value.context) == {
            "fact": "purchase",
            "column": "revenue",
            "null_rows": 4,
        }
    elif experiment_name == "unloaded":
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            run(*open_reader("UTC"))
        context = warning_context(record, "source.native.fact_no_rows")
        assert (context["fact"], context["fact_source"]) == ("refund", "orders")
    else:
        means = {}
        for zone in ("UTC", "America/Los_Angeles"):
            experiment, reader = open_reader(zone)
            try:
                rows = view_readout(
                    experiment, reader, View(view="asof", grain="asof", values=True)
                )
            finally:
                reader.close()
            means[zone] = {(row.group_id, row.ds): row.value.value for row in rows}
        assert means["America/Los_Angeles"].keys() == means["UTC"].keys()
        assert list(means["UTC"].values()) == pytest.approx([5.0] * len(means["UTC"]), abs=1e-12)
        assert means["America/Los_Angeles"] == pytest.approx(means["UTC"], abs=1e-12)


# Per read: the rows or batches a native read returns for a relation and the NULL counts of
# the rows it consumed.
_EMPTY_NATIVE_READS: dict[
    str, Callable[[Any, ibis.Table, Mapping[str, NullValueCount]], Iterable[object]]
] = {
    "rows": lambda source, relation, counts: source._checked_rows(relation, counts),
    "batches": lambda source, relation, counts: source._outcome_record_batches(relation, counts),
}


@pytest.mark.parametrize("read", list(_EMPTY_NATIVE_READS))
def test_empty_native_null_audits_refuse_before_returning_rows_or_batches(tmp_path, read):
    """An outcome relation without rows still refuses the NULL values of the rows the read
    consumed: one NULL ``amount`` among the purchases refuses the aggregate fetch and the
    stream before any row or batch, and with no NULL both return nothing. The feed-defect
    definitions only supply the warehouse source."""
    defs_path, tables = _feed_defect_definitions(tmp_path)
    con = ibis.duckdb.connect()
    for name, table in tables.items():
        con.create_table(name, table)
    outcomes = con.create_table("outcomes", schema=ibis.schema({"value": "float64"}))

    def counts(amounts: list[float | None]) -> dict[str, NullValueCount]:
        purchases = ibis.memtable(pa.table({"amount": pa.array(amounts, pa.float64())}))
        fact = Fact(name="purchase", column="amount")
        return {"_null_purchase": null_value_count(fact, purchases)}

    fetch = _EMPTY_NATIVE_READS[read]
    delivered: list[object] = []
    _, reader = from_definitions(defs_path, con, experiment_name="mixed")
    try:
        source = bound_source(reader)
        with pytest.raises(InvalidRequestError) as refused:
            delivered.extend(fetch(source, outcomes, counts([None, 5.0])))
        clean = list(fetch(source, outcomes, counts([5.0])))
    finally:
        reader.close()
    assert delivered == []
    assert refused.value.code == "source.native.fact_null_values"
    assert dict(refused.value.context) == {"fact": "purchase", "column": "amount", "null_rows": 1}
    assert clean == []


def test_definitions_assignment_ledger_uses_explicit_role_mapping(tmp_path):
    from increment.evidence import (
        AssignmentEvidence,
        AssignmentRequest,
        EvidenceScope,
        evidence_provider,
        request_evidence,
    )

    yaml = """
fact_sources:
  - name: events
    sql: SELECT * FROM events
    timestamp_column: ts
    entities: [user_id]
    facts:
      - name: enrolled
        column: null
      - name: purchase
        column: value
exposures:
  - name: enrolled
    fact: enrolled
metrics:
  - name: revenue
    type: mean
    entity: user_id
    fact: purchase
    window_days: 7
experiments:
  - name: exp
    exposure: enrolled
    unit: user_id
    start: 2025-01-01T00:00:00
    control_group: control
    plan: {secondaries: [revenue]}
    assignment_ledger:
      sql: |
        SELECT * FROM events
        UNION ALL
        SELECT user_id, ts, event, group_id, value, subject, experiment_key, arm_name,
               4 AS allocation_version, 'campaign' AS allocation_period, allocation_time,
               first_exposure_time, first_trigger_time
        FROM events
      roles:
        unit: subject
        experiment: experiment_key
        arm: arm_name
        version: allocation_version
        period: allocation_period
        allocated_at: allocation_time
        exposed_at: first_exposure_time
        triggered_at: first_trigger_time
"""
    con = ibis.duckdb.connect()
    con.create_table(
        "events",
        obj=[
            {
                "user_id": "u1",
                "ts": dt.datetime(2025, 1, 1, 9),
                "event": "enrolled",
                "group_id": "control",
                "value": 10.0,
                "subject": "u1",
                "experiment_key": "exp",
                "arm_name": "control",
                "allocation_version": 3,
                "allocation_period": "global",
                "allocation_time": dt.datetime(2024, 12, 31, 10),
                "first_exposure_time": dt.datetime(2025, 1, 1, 9),
                "first_trigger_time": None,
            },
            {
                "user_id": "u2",
                "ts": dt.datetime(2025, 1, 1, 9),
                "event": "enrolled",
                "group_id": "treatment",
                "value": 12.0,
                "subject": "u2",
                "experiment_key": "exp",
                "arm_name": "treatment",
                "allocation_version": 3,
                "allocation_period": "global",
                "allocation_time": dt.datetime(2024, 12, 31, 11),
                "first_exposure_time": dt.datetime(2025, 1, 1, 10),
                "first_trigger_time": dt.datetime(2025, 1, 1, 12),
            },
        ],
    )
    analysis_experiment, analysis_resolver = from_definitions(
        _write_defs(tmp_path, yaml), con, experiment_name="exp"
    )
    artifact = None
    try:
        from increment.query.session import WarehouseArtifactStore

        store = WarehouseArtifactStore(con, schema_name="assignment_identity")
        context = artifact_context(analysis_experiment, analysis_resolver)
        reference = publish_unit_day_artifact(analysis_experiment, analysis_resolver, store)
        artifact = from_unit_day_artifact(store, reference, expected_context=context)
        assert {
            (row["group_id"], row["n_cumulative"])
            for row in allocation_history(*artifact).to_pylist()
        } == {("control", 1), ("treatment", 1)}
        artifact_assignment = cast(
            AssignmentEvidence,
            request_evidence(
                evidence_provider(held_source(artifact[1])),
                AssignmentRequest(experiment="exp", version=3, period="global"),
            ),
        )
        assert artifact_assignment.arm_counts == (
            (3, "global", "control", 1),
            (3, "global", "treatment", 1),
        )

        with store.open_snapshot(reference) as snapshot:
            manifest = snapshot.read_manifest(
                reference.manifest, expected_sha256=reference.manifest_sha256
            )
        assignment_extension = next(
            extension for extension in manifest.extensions if extension.kind == "assignment_counts"
        )
        assert assignment_extension.extension_version == 5
        assert assignment_extension.identity_relation is not None
        identity_ref = assignment_extension.identity_relation
        con.raw_sql(
            f'UPDATE "{identity_ref.relation.schema_name}"."{identity_ref.relation.name}" '
            "SET arm = 'mutated' WHERE unit_id = 'u1'"
        )
        with pytest.raises(CapabilityError) as digest_mismatch:
            allocation_history(*artifact)
        assert digest_mismatch.value.code == "artifact.relation.digest_mismatch"
        request = AssignmentRequest(experiment="exp", version=3, period="global")
        provider = evidence_provider(bound_source(analysis_resolver))
        with pytest.raises(CapabilityError) as refused:
            request_evidence(
                provider,
                AssignmentRequest(experiment="other", version=3, period="global"),
            )
        assert refused.value.code == "evidence.assignment.selection_unavailable"
        scoped = provider.scope(
            EvidenceScope(
                metrics=provider.context.metrics,
                population="assigned",
                snapshot=True,
                assignment_requests=(request,),
            )
        )
        assert scoped.capture_status == "captured"
        with scoped.source as pinned:
            evidence = cast(
                AssignmentEvidence,
                request_evidence(evidence_provider(pinned), request),
            )
        assert evidence.population == "assigned"
        assert evidence.versions == (3,)
        assert evidence.periods == ("global",)

        assert evidence.arm_counts == (
            (3, "global", "control", 1),
            (3, "global", "treatment", 1),
        )
        assert {
            (row["group_id"], row["n_cumulative"])
            for row in allocation_history(analysis_experiment, analysis_resolver).to_pylist()
        } == {("control", 1), ("treatment", 1)}
    finally:
        if artifact is not None:
            artifact[1].close()
        cast(Any, analysis_resolver).close()
        con.disconnect()


def test_artifact_without_assignment_rows_refuses_allocation_history(tmp_path):
    yaml = """
fact_sources:
  - name: events
    sql: SELECT * FROM events
    timestamp_column: ts
    entities: [user_id]
    facts:
      - name: enrolled
        column: null
      - name: purchase
        column: value
exposures:
  - name: enrolled
    fact: enrolled
metrics:
  - name: revenue
    type: mean
    entity: user_id
    fact: purchase
    window_days: 7
experiments:
  - name: exp
    exposure: enrolled
    unit: user_id
    start: 2025-01-01T00:00:00
    control_group: control
    plan: {secondaries: [revenue]}
"""
    con = ibis.duckdb.connect()
    con.create_table(
        "events",
        obj=[
            {
                "user_id": "u1",
                "ts": dt.datetime(2025, 1, 1, 9),
                "event": "enrolled",
                "group_id": "control",
                "value": 10.0,
            },
        ],
    )
    experiment, resolver = from_definitions(_write_defs(tmp_path, yaml), con, experiment_name="exp")
    artifact = None
    try:
        from increment.query.session import WarehouseArtifactStore

        store = WarehouseArtifactStore(con, schema_name="assignment_identity_absent")
        context = artifact_context(experiment, resolver)
        reference = publish_unit_day_artifact(experiment, resolver, store)
        artifact = from_unit_day_artifact(store, reference, expected_context=context)
        with pytest.raises(CapabilityError) as refused:
            allocation_history(*artifact)
        assert refused.value.code == "evidence.assignment.identity_unavailable"
    finally:
        if artifact is not None:
            artifact[1].close()
        cast(Any, resolver).close()
        con.disconnect()


def test_cluster_assignment_publication_refuses_a_cluster_on_two_arms(tmp_path):
    from increment.query.session import WarehouseArtifactStore

    yaml = """
fact_sources:
  - name: events
    sql: SELECT * FROM events
    timestamp_column: ts
    entities: [user_id]
    facts:
      - name: enrolled
        column: null
      - name: purchase
        column: value
exposures:
  - name: enrolled
    fact: enrolled
metrics:
  - name: revenue
    type: mean
    entity: user_id
    fact: purchase
    window_days: 7
experiments:
  - name: exp
    exposure: enrolled
    unit: user_id
    cluster: store_id
    start: 2025-01-01T00:00:00
    control_group: control
    plan: {secondaries: [revenue]}
    assignment_ledger:
      sql: SELECT * FROM events
      roles:
        unit: subject
        cluster: store_id
        experiment: experiment_key
        arm: arm_name
        version: allocation_version
        period: allocation_period
"""

    def enrolled(unit: str, assigned_arm: str) -> dict[str, Any]:
        # Exposure groups agree, so the conflict exists only in the assignment ledger.
        return {
            "user_id": unit,
            "subject": unit,
            "store_id": "s1",
            "ts": dt.datetime(2025, 1, 1, 9),
            "event": "enrolled",
            "group_id": "control",
            "value": 10.0,
            "experiment_key": "exp",
            "arm_name": assigned_arm,
            "allocation_version": 1,
            "allocation_period": "campaign",
        }

    con = ibis.duckdb.connect()
    con.create_table("events", obj=[enrolled("u1", "control"), enrolled("u2", "treatment")])
    experiment, resolver = from_definitions(_write_defs(tmp_path, yaml), con, experiment_name="exp")
    try:
        store = WarehouseArtifactStore(con, schema_name="assignment_cluster_arms")
        with pytest.raises(CapabilityError) as refused:
            publish_unit_day_artifact(experiment, resolver, store)
        assert refused.value.code == "evidence.assignment.invalid"
        assert refused.value.context["reason"] == "conflicting_cluster_arms"
    finally:
        cast(Any, resolver).close()
        con.disconnect()


_ORACLE_RELATIVE_LIFT = 13 / 7.5 - 1


def _local_start_day_rows() -> tuple[list[dict], list[dict]]:
    """Sixteen units enrolled at 12:01Z on Jan 1: control i<8, treatment i>=8.

    Unit i's outcome sum is ``2 + i%8 + i%6 + 5*(i>=8)``, split between a 15:00Z event on
    Jan 1 and a 00:00Z event on Jan 2. Both are day zero at UTC+12. The oracle lift is
    mean(treatment) / mean(control) - 1 = 13 / 7.5 - 1, the readout's relative lift.
    """
    enrollments: list[dict] = []
    outcomes: list[dict] = []
    for i in range(16):
        unit = f"u{i:02d}"
        total = float(2 + i % 8 + i % 6 + 5 * (i >= 8))
        enrollments.append(
            {
                "unit_id": unit,
                "ts": dt.datetime(2025, 1, 1, 12, 1),
                "group_id": "control" if i < 8 else "treatment",
            }
        )
        outcomes.append(
            {
                "unit_id": unit,
                "ts": dt.datetime(2025, 1, 1, 15, 0),
                "event": "purchase",
                "value": total - 1.0,
            }
        )
        outcomes.append(
            {
                "unit_id": unit,
                "ts": dt.datetime(2025, 1, 2, 0, 0),
                "event": "purchase",
                "value": 1.0,
            }
        )
    # An unenrolled event on Jan 12 moves the data as-of bound past every enrolled window.
    outcomes.append(
        {"unit_id": "late", "ts": dt.datetime(2025, 1, 12), "event": "purchase", "value": 0.0}
    )
    return enrollments, outcomes


_LOCAL_START_DAY_YAML = """
fact_sources:
  - name: outcomes
    sql: SELECT * FROM outcome_events
    timestamp_column: ts
    entities: [unit_id]
    facts:
      - name: purchase
        column: value
exposures:
  - name: enrollment
    sql: SELECT unit_id, ts, group_id FROM enrolled
metrics:
  - name: revenue
    type: mean
    entity: unit_id
    fact: purchase
    aggregation: sum
    window_days: 7
experiments:
  - name: exp
    exposure: enrollment
    unit: unit_id
    start: {start}
    end: 2025-01-09T00:00:00
    day_boundary: UTC+12:00
    control_group: control
    plan: {{secondaries: [revenue]}}
"""


@pytest.mark.integration
@pytest.mark.parametrize("start", ["2025-01-02", "2025-01-02T00:00:00", "2025-01-02T23:30:00"])
def test_local_start_day_capture_keeps_day_zero_outcomes_at_positive_offset(tmp_path, start):
    """At UTC+12 every spelling of Jan 2 is local day Jan 2, whose midnight is Jan 1 12:00Z.

    Capture must not prune from the raw wall clock (Jan 2 23:30Z), which drops the 15:00Z
    day-zero outcomes. Captured and live readouts both report the oracle lift.
    """
    enrollments, outcomes = _local_start_day_rows()
    con = ibis.duckdb.connect()
    con.create_table("enrolled", obj=enrollments)
    con.create_table("outcome_events", obj=outcomes)
    yaml = _LOCAL_START_DAY_YAML.format(start=start)
    experiment, resolver = from_definitions(_write_defs(tmp_path, yaml), con, experiment_name="exp")
    try:
        captured = view_readout(experiment, resolver)
        live = view_readout(experiment, resolver, coherence="live")
        assert captured[0].require_lift().value == pytest.approx(_ORACLE_RELATIVE_LIFT)
        assert live[0].require_lift().value == pytest.approx(_ORACLE_RELATIVE_LIFT)
    finally:
        cast(Any, resolver).close()
        con.disconnect()


@pytest.mark.integration
def test_local_start_day_capture_opens_at_preperiod_midnight(tmp_path):
    """Capture opens at the UTC instant of local midnight that starts the experiment's day.

    At UTC+12 the start day Jan 2 opens at Jan 1 12:00Z. The Dec 31 23:00Z row lies before
    that bound, and the Jan 1 12:00:00Z row sits exactly on it. Captured outcomes must start
    at 12:00:00Z: an earlier bound keeps the Dec 31 row, a later one drops the 12:00:00 row.
    Both rows carry large values, but each unit's 12:01Z enrollment makes them ineligible,
    so the captured and live readouts both report the oracle lift.
    """
    enrollments, outcomes = _local_start_day_rows()
    outcomes += [
        {
            "unit_id": "u01",
            "ts": dt.datetime(2024, 12, 31, 23, 0),
            "event": "purchase",
            "value": 1000.0,
        },
        {
            "unit_id": "u02",
            "ts": dt.datetime(2025, 1, 1, 12, 0),
            "event": "purchase",
            "value": 1000.0,
        },
    ]
    con = ibis.duckdb.connect()
    con.create_table("enrolled", obj=enrollments)
    con.create_table("outcome_events", obj=outcomes)
    yaml = _LOCAL_START_DAY_YAML.format(start="2025-01-02")
    experiment, resolver = from_definitions(_write_defs(tmp_path, yaml), con, experiment_name="exp")
    try:
        captured = view_readout(experiment, resolver)
        live = view_readout(experiment, resolver, coherence="live")
        assert captured[0].require_lift().value == pytest.approx(_ORACLE_RELATIVE_LIFT)
        assert live[0].require_lift().value == pytest.approx(_ORACLE_RELATIVE_LIFT)
        with bound_source(resolver).readout_snapshot(
            metrics=metrics(experiment, resolver), population="assigned"
        ) as pinned:
            session = _captured_source_session(pinned)
            earliest = session.source_sql("SELECT * FROM outcome_events").ts.min().execute()
        assert earliest == dt.datetime(2025, 1, 1, 12, 0)
    finally:
        cast(Any, resolver).close()
        con.disconnect()


_CUTOFF_YAML = """
dialect: duckdb
fact_sources:
  - name: events
    sql: SELECT * FROM events
    timestamp_column: ts
    entities: [user_id]
    facts:
      - name: revenue
        column: value
      - name: enrolled
        column: null
      - name: clicked
        column: null
exposures:
  - name: assignment
    fact: enrolled
metrics:
  - name: revenue
    type: mean
    entity: user_id
    fact: revenue
    aggregation: sum
    window_days: 1
experiments:
  - name: exp
    exposure: assignment
    unit: user_id
    start: 2025-03-01T00:00:00
    end: 2025-03-31T00:00:00
    control_group: C
    plan:
      secondaries: [revenue]
    design:
      mechanism: encouragement
      uptake:
        fact: clicked
      one_sided: true
      exclusion_restriction:
        justification: Only uptake changes the outcome
"""

_CUTOFF = dt.datetime(2025, 3, 9, 9, 0, tzinfo=dt.UTC)


def _cutoff_event(uid: str, arm: str, event: str, value: float, ts: dt.datetime) -> dict[str, Any]:
    return {
        "user_id": uid,
        "group_id": arm,
        "ts": ts,
        "event": event,
        "value": value,
        "experiment_id": "exp",
    }


def _cutoff_analysis(
    tmp_path,
    late_enrolled_at: dt.datetime,
    store: Literal["auto", "always", "none"] = "auto",
    definitions_yaml: str = _CUTOFF_YAML,
):
    """Two pre-cutoff units per arm, plus one treatment enrollment at *late_enrolled_at*.

    Pre-cutoff outcomes are C=[2, 4] and T=[6, 8], all inside the one-day window.
    """
    enrolled = dt.datetime(2025, 3, 1, 10)
    revenue = dt.datetime(2025, 3, 1, 12)
    rows = [
        _cutoff_event("C1", "C", "enrolled", 0.0, enrolled),
        _cutoff_event("C2", "C", "enrolled", 0.0, enrolled),
        _cutoff_event("T1", "T", "enrolled", 0.0, enrolled),
        _cutoff_event("T2", "T", "enrolled", 0.0, enrolled),
        _cutoff_event("C1", "C", "revenue", 2.0, revenue),
        _cutoff_event("C2", "C", "revenue", 4.0, revenue),
        _cutoff_event("T1", "T", "revenue", 6.0, revenue),
        _cutoff_event("T2", "T", "revenue", 8.0, revenue),
        _cutoff_event("T1", "T", "clicked", 0.0, revenue),
        _cutoff_event("T3", "T", "enrolled", 0.0, late_enrolled_at),
    ]
    con = ibis.duckdb.connect()
    con.create_table("events", obj=rows)
    experiment, resolver = from_definitions(
        _write_defs(tmp_path, definitions_yaml),
        con,
        experiment_name="exp",
        source_snapshot_evidence=SourceSnapshotEvidence(_CUTOFF),
        store=store,
    )
    return con, experiment, resolver


def _outcome_arms(resolver) -> dict[str, tuple[int, float]]:
    """Per-arm (outcome n, outcome mean) from the live moments the readout consumes."""
    source = bound_source(resolver)
    metric = next(item for item in source.context.metrics if item.name == "revenue")
    return {
        row["group_id"]: (row["n"], row["ref_y"] + row["cy1"] / row["n"])
        for row in _moments(source, metric, grain="total")
    }


def test_materialized_outcomes_exclude_post_cutoff_enrollment_on_repeat_reads(tmp_path):
    """A materialized spine built from the cutoff cohort drops late enrollees on each read."""
    con, _experiment, resolver = _cutoff_analysis(
        tmp_path, dt.datetime(2025, 3, 9, 10), store="always"
    )
    try:
        assert _outcome_arms(resolver) == {"C": (2, 3.0), "T": (2, 7.0)}
        assert _outcome_arms(resolver) == {"C": (2, 3.0), "T": (2, 7.0)}
    finally:
        resolver.close()
        con.disconnect()


def test_adopted_outcomes_exclude_post_cutoff_enrollment_like_live(tmp_path):
    con, experiment, resolver = _cutoff_analysis(tmp_path, dt.datetime(2025, 3, 9, 10))
    adopted = None
    try:
        con.raw_sql("CREATE SCHEMA IF NOT EXISTS artifacts")
        store = WarehouseArtifactStore(con, schema_name="artifacts")
        context = artifact_context(experiment, resolver)
        reference = publish_unit_day_artifact(experiment, resolver, store)
        adopted = from_unit_day_artifact(store, reference, expected_context=context)
        assert _outcome_arms(adopted[1]) == {"C": (2, 3.0), "T": (2, 7.0)}
    finally:
        if adopted is not None:
            adopted[1].close()
        resolver.close()
        con.disconnect()


_CUTOFF_DESIGN = Encouragement(
    control_group="C",
    uptake=UptakeSpec(fact="clicked"),
    exclusion_restriction=ExclusionRestriction(justification="Only uptake changes the outcome"),
    one_sided=True,
)


def _cutoff_compliance_arms(summary) -> dict[str, tuple[int, float]]:
    return {arm.group_id: (arm.n_units, arm.uptake_total) for arm in summary.arms}


def test_compliance_excludes_post_cutoff_enrollment_like_outcomes(tmp_path):
    con, _, resolver = _cutoff_analysis(tmp_path, dt.datetime(2025, 3, 9, 10))
    try:
        summary = bound_source(resolver).compliance_summary(_CUTOFF_DESIGN)
        assert _cutoff_compliance_arms(summary) == {"C": (2, 0.0), "T": (2, 1.0)}
    finally:
        resolver.close()
        con.disconnect()


# An open-ended experiment has no declared horizon, so the day axis follows the data.
_OPEN_ENDED_CUTOFF_YAML = _CUTOFF_YAML.replace("    end: 2025-03-31T00:00:00\n", "")


def test_compliance_dates_stop_at_the_cutoff_for_post_cutoff_enrollment(tmp_path):
    """A post-cutoff enrollee does not extend the compliance day axis past the cutoff."""
    con, _, resolver = _cutoff_analysis(
        tmp_path, dt.datetime(2025, 3, 20, 10), definitions_yaml=_OPEN_ENDED_CUTOFF_YAML
    )
    try:
        days = sorted(str(day) for day in bound_source(resolver).compliance_dates())
        assert days[-1] == "2025-03-01"
    finally:
        resolver.close()
        con.disconnect()


def test_adopted_compliance_dates_stop_at_the_cutoff_like_live(tmp_path):
    con, experiment, resolver = _cutoff_analysis(
        tmp_path, dt.datetime(2025, 3, 20, 10), definitions_yaml=_OPEN_ENDED_CUTOFF_YAML
    )
    adopted = None
    try:
        con.raw_sql("CREATE SCHEMA IF NOT EXISTS artifacts")
        store = WarehouseArtifactStore(con, schema_name="artifacts")
        context = artifact_context(experiment, resolver)
        reference = publish_unit_day_artifact(experiment, resolver, store)
        adopted = from_unit_day_artifact(store, reference, expected_context=context)
        live_days = sorted(str(day) for day in bound_source(resolver).compliance_dates())
        adopted_days = sorted(str(day) for day in bound_source(adopted[1]).compliance_dates())
        assert adopted_days == live_days
    finally:
        if adopted is not None:
            adopted[1].close()
        resolver.close()
        con.disconnect()


def test_compliance_dates_stop_at_the_cutoff_under_a_declared_horizon(tmp_path):
    """A declared horizon does not extend the compliance day axis past the snapshot cutoff."""
    con, _, resolver = _cutoff_analysis(tmp_path, dt.datetime(2025, 3, 20, 10))
    try:
        days = sorted(str(day) for day in bound_source(resolver).compliance_dates())
        assert days[-1] == "2025-03-09"
    finally:
        resolver.close()
        con.disconnect()


def test_adopted_compliance_dates_match_live_under_a_declared_horizon(tmp_path):
    con, experiment, resolver = _cutoff_analysis(tmp_path, dt.datetime(2025, 3, 20, 10))
    adopted = None
    try:
        con.raw_sql("CREATE SCHEMA IF NOT EXISTS artifacts")
        store = WarehouseArtifactStore(con, schema_name="artifacts")
        context = artifact_context(experiment, resolver)
        reference = publish_unit_day_artifact(experiment, resolver, store)
        adopted = from_unit_day_artifact(store, reference, expected_context=context)
        live_days = sorted(str(day) for day in bound_source(resolver).compliance_dates())
        adopted_days = sorted(str(day) for day in bound_source(adopted[1]).compliance_dates())
        assert live_days[-1] == "2025-03-09"
        assert adopted_days == live_days
    finally:
        if adopted is not None:
            adopted[1].close()
        resolver.close()
        con.disconnect()


def test_group_data_assigned_counts_keep_post_cutoff_enrollee(tmp_path):
    """The dashboard's assigned count includes a unit enrolled after the cutoff; that unit has
    no observed outcome, so it is not eligible."""
    con, _, resolver = _cutoff_analysis(tmp_path, dt.datetime(2025, 3, 9, 10))
    try:
        metric = next(item for item in resolver._binding.metrics if item.name == "revenue")
        cells = {
            row.group_id: row for row in dashboard_group_data(resolver._binding, metrics=(metric,))
        }
        assert (cells["C"].assigned_units, cells["C"].eligible_units) == (2, 2)
        assert (cells["T"].assigned_units, cells["T"].eligible_units) == (3, 2)
    finally:
        resolver.close()
        con.disconnect()


def test_adopted_compliance_excludes_post_cutoff_enrollment_like_live(tmp_path):
    con, experiment, resolver = _cutoff_analysis(tmp_path, dt.datetime(2025, 3, 9, 10))
    adopted = None
    try:
        con.raw_sql("CREATE SCHEMA IF NOT EXISTS artifacts")
        store = WarehouseArtifactStore(con, schema_name="artifacts")
        context = artifact_context(experiment, resolver)
        reference = publish_unit_day_artifact(experiment, resolver, store)
        adopted = from_unit_day_artifact(store, reference, expected_context=context)
        summary = bound_source(adopted[1]).compliance_summary(_CUTOFF_DESIGN)
        assert _cutoff_compliance_arms(summary) == {"C": (2, 0.0), "T": (2, 1.0)}
    finally:
        if adopted is not None:
            adopted[1].close()
        resolver.close()
        con.disconnect()


@pytest.mark.parametrize(
    ("late_enrolled_at", "treatment_outcome_n"),
    [
        # Exactly at the cutoff is still observed, so the unit is an eligible zero.
        (dt.datetime(2025, 3, 9, 9, 0), 3),
        # One microsecond after the cutoff is excluded from outcomes.
        (dt.datetime(2025, 3, 9, 9, 0, 0, 1), 2),
        # Earlier the same day is observed, so the unit stays eligible.
        (dt.datetime(2025, 3, 9, 8, 0), 3),
        # Later the same day is after the cutoff, so the unit is excluded.
        (dt.datetime(2025, 3, 9, 10, 0), 2),
        # The next day is after the cutoff, so the unit is excluded.
        (dt.datetime(2025, 3, 10, 8, 0), 2),
    ],
)
def test_cutoff_boundary_controls_decide_outcome_eligibility(
    tmp_path, late_enrolled_at, treatment_outcome_n
):
    """Control: only exposures strictly after the observation cutoff leave the outcome cohort."""
    con, experiment, resolver = _cutoff_analysis(tmp_path, late_enrolled_at)
    try:
        outcomes = _outcome_arms(resolver)
        assert outcomes["C"] == (2, pytest.approx(3.0))
        treatment_n, treatment_mean = outcomes["T"]
        assert treatment_n == treatment_outcome_n
        # The third treatment unit contributes a zero when it is eligible.
        expected_mean = 7.0 if treatment_n == 2 else 14.0 / 3.0
        assert treatment_mean == pytest.approx(expected_mean)
        assert _enrolled_by_arm((experiment, resolver)) == {"C": 2, "T": 3}
    finally:
        cast(Any, resolver).close()
        con.disconnect()


def _asof_cells(directory: Path, late_enrolled_at: dt.datetime) -> dict[tuple[str, Any], Any]:
    """Per-arm, per-day as-of outcome values from the live as-of view."""
    con, experiment, resolver = _cutoff_analysis(directory, late_enrolled_at)
    try:
        rows = view_readout(experiment, resolver, View(view="asof", grain="asof", values=True))
        return {
            (row.group_id, row.ds): None if row.value is None else row.value.value for row in rows
        }
    finally:
        cast(Any, resolver).close()
        con.disconnect()


def test_asof_view_excludes_same_day_post_cutoff_enrollment_like_next_day(tmp_path):
    """A same-day enrollment after the cutoff adds no as-of outcome row, as a next-day one does."""
    same_day = tmp_path / "same_day"
    next_day = tmp_path / "next_day"
    same_day.mkdir()
    next_day.mkdir()
    observed = _asof_cells(same_day, dt.datetime(2025, 3, 9, 10))
    excluded = _asof_cells(next_day, dt.datetime(2025, 3, 10, 8))
    assert observed
    assert observed == excluded
    by_group = sorted(observed.items(), key=lambda item: item[0][1])
    latest = {group: value for (group, _ds), value in by_group}
    assert latest == pytest.approx({"C": 3.0, "T": 7.0})
