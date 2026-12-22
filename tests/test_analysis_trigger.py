"""Triggered analysis: declaring a trigger, narrowing the population, and
reporting both effects.

A feature that fires for part of the assigned population has a true effect
and a diluted one. These tests pin that both are reported, and that a
degenerate trigger is refused rather than analyzed.
"""

from __future__ import annotations

import datetime as dt
from typing import Any, Literal, cast

import ibis
import numpy as np
import pyarrow as pa
import pytest

from increment import (
    from_definitions,
    from_frame,
    from_moments,
    from_switchback_frame,
    from_unit_day_artifact,
    run,
    workflows,
)
from increment.artifacts import SourceSnapshotEvidence, publish_unit_day_artifact
from increment.errors import (
    CapabilityError,
    DefinitionError,
    IncrementWarning,
    InvalidRequestError,
    UnsupportedRequestError,
)
from increment.estimation.results import LiftEstimate
from increment.estimation.sitewide import SitewideImpact
from increment.estimators import sitewide
from increment.evidence import (
    BreakoutIdentity,
    UnitRowsRequest,
    evidence_provider,
    request_evidence,
)
from increment.kernel.contracts import View
from increment.semantics import load
from increment.workflows import (
    capture_sequential,
    compiled_decision_plan,
    experiment_definition,
    export_moments,
    metrics,
    sequential_snapshot,
)
from tests.analysis_factory import bound_source, declare_views, make_binding, view_readout
from tests.warning_codes import allow_warning_codes, warning_codes


def _lift_rows(rows: object) -> list[LiftEstimate]:
    return cast(list[LiftEstimate], rows)


def _unit_rows(source, metric, **kwargs) -> pa.Table:
    rows = request_evidence(evidence_provider(source), UnitRowsRequest(metric, **kwargs))
    assert isinstance(rows, pa.Table)
    return rows


_POPULATION_SCOPES = (
    View(view="run", grain="total"),
    View(view="run", grain="total", population="triggered"),
)
_BREAKOUT_POPULATION_SCOPES = (
    View(view="breakout", grain="total"),
    View(view="breakout", grain="total", population="triggered"),
)


def _both_populations(
    experiment: Any, resolver: Any, *, breakout: bool = False, **options: Any
) -> Any:
    """One run's assigned then triggered whole-window (or breakout) collections, concatenated."""
    assigned, triggered = _BREAKOUT_POPULATION_SCOPES if breakout else _POPULATION_SCOPES
    result = run(
        declare_views(experiment, assigned, triggered),
        resolver,
        views=(assigned, triggered),
        **options,
    )
    return result.readout(assigned).concat(result.readout(triggered))


_DAY_AXIS_VIEWS: dict[str, tuple[Literal["daily", "asof"], bool]] = {
    "run_daily": ("daily", True),
    "run_daily_lift": ("daily", False),
    "run_asof": ("asof", True),
    "run_asof_lift": ("asof", False),
}


def _day_axis_scope(
    view_name: str,
    *,
    population: Literal["assigned", "triggered"],
    dimension: str | None = None,
    completed_windows_only: bool = False,
) -> View:
    """The day-axis scope a parametrized view name (values or lift) reads."""
    view, values = _DAY_AXIS_VIEWS[view_name]
    return View(
        view=view,
        grain=view,
        values=values,
        population=population,
        completion_policy=completed_windows_only,
        segment=() if dimension is None else (BreakoutIdentity(dimension, None),),
    )


def _defs_yaml(
    trigger: str | None = "saw_surface",
    *,
    allocation_scheme: str | None = None,
    end: str | None = None,
    observation_end: str | None = None,
    window_days: int | None = 7,
) -> str:
    trigger_line = f"    trigger: {trigger}\n" if trigger else ""
    scheme_line = (
        f"    allocation: {{C: 0.5, T: 0.5}}\n    allocation_scheme: {allocation_scheme}\n"
        if allocation_scheme
        else ""
    )
    end_line = f"    end: {end}\n" if end else ""
    observation_end_line = f"    observation_end: {observation_end}\n" if observation_end else ""
    window_line = f"    window_days: {window_days}\n" if window_days is not None else ""
    return f"""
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
      - name: saw_surface
        column: null
exposures:
  - name: assignment
    fact: enrolled
  - name: saw_surface
    fact: saw_surface
metrics:
  - name: revenue
    type: mean
    entity: user_id
    fact: revenue
    aggregation: sum
{window_line}experiments:
  - name: exp
    exposure: assignment
{trigger_line}{end_line}{observation_end_line}    unit: user_id
{scheme_line}
    start: 2024-01-01T00:00:00
    control_group: C
    plan:
      secondaries: [revenue]
"""


def _write_defs(
    tmp_path, trigger="saw_surface", *, allocation_scheme=None, end=None, window_days=7
):
    p = tmp_path / "defs.yml"
    p.write_text(
        _defs_yaml(
            trigger,
            allocation_scheme=allocation_scheme,
            end=end,
            window_days=window_days,
        )
    )
    return p


def test_triggered_request_requires_explicit_snapshot_evidence_but_assigned_does_not(tmp_path):
    from increment.workflows import trigger_rates
    from tests.capability_consumers_auxiliary import assert_refusal

    con = ibis.duckdb.connect()
    con.create_table("events", obj=_events(n_per_arm=10))
    experiment, resolver = from_definitions(_write_defs(tmp_path), con, experiment_name="exp")
    try:
        con.disconnect()
        with pytest.raises(CapabilityError) as raised:
            trigger_rates(experiment, resolver)
        assert raised.value.code == "source.native.trigger_evidence_required"
        assert_refusal(
            "trigger_source_snapshot_evidence",
            "triggered_read_requires_source_snapshot",
            raised.value,
            stage="read",
        )
    finally:
        cast(Any, resolver).close()


def test_mixed_assignment_refusal_repeats_for_pinned_public_runs(tmp_path):
    events = _events(n_per_arm=2)
    rows = events.to_pylist()
    control_assignment = next(
        row for row in rows if row["user_id"] == "C0" and row["event"] == "enrolled"
    )
    rows.append({**control_assignment, "group_id": "T"})
    con = ibis.duckdb.connect()
    con.create_table("events", obj=pa.Table.from_pylist(rows, schema=events.schema))
    evidence_cutoff = dt.datetime(2024, 1, 31, tzinfo=dt.UTC)
    experiment, resolver = from_definitions(
        _write_defs(tmp_path),
        con,
        experiment_name="exp",
        on_mixed_assignment="error",
        source_snapshot_evidence=SourceSnapshotEvidence(
            evidence_cutoff, {"events": evidence_cutoff}
        ),
    )
    codes = []
    try:
        for _ in range(2):
            with pytest.raises(InvalidRequestError) as raised:
                run(experiment, resolver)
            codes.append(raised.value.code)
        assert codes == [
            "query.integrity.mixed_assignment_units",
            "query.integrity.mixed_assignment_units",
        ]
    finally:
        cast(Any, resolver).close()


def test_kernel_run_preserves_triggered_population_identity(tmp_path):
    events = _events(n_per_arm=300, trigger_rate=0.5)
    con = ibis.duckdb.connect()
    con.create_table("events", obj=events)
    evidence_cutoff = dt.datetime(2024, 1, 31, tzinfo=dt.UTC)
    experiment, resolver = from_definitions(
        _write_defs(tmp_path),
        con,
        experiment_name="exp",
        source_snapshot_evidence=SourceSnapshotEvidence(
            evidence_cutoff, {"events": evidence_cutoff}
        ),
    )
    triggered = View(view="run", grain="total", population="triggered")
    try:
        result = run(experiment.with_views(triggered), resolver, views=(triggered,))
    finally:
        cast(Any, resolver).close()

    assert {cell.identity.key.analysis_population for cell in result.cells} == {"triggered"}


@pytest.mark.integration
def test_uncertified_source_rechecks_assignment_integrity_between_runs(tmp_path):
    import warnings

    events = _events(n_per_arm=10)
    rows = events.to_pylist()
    control_assignment = next(
        row for row in rows if row["user_id"] == "C0" and row["event"] == "enrolled"
    )
    rows.append({**control_assignment, "group_id": "T"})
    con = ibis.duckdb.connect()
    con.create_table("events", obj=pa.Table.from_pylist(rows, schema=events.schema))
    experiment, resolver = from_definitions(
        _write_defs(tmp_path, trigger=None), con, experiment_name="exp", on_mixed_assignment="warn"
    )
    try:
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            view_readout(experiment, resolver)
            view_readout(experiment, resolver)
        assert warning_codes(recorded) == [
            "query.integrity.mixed_assignments_excluded",
            "query.integrity.mixed_assignments_excluded",
        ]
    finally:
        cast(Any, resolver).close()


@pytest.mark.integration
def test_certified_source_rechecks_integrity_after_assignment_change(tmp_path):
    import warnings

    events = _events(n_per_arm=10)
    con = ibis.duckdb.connect()
    con.create_table("events", obj=events)
    cutoff = dt.datetime(2024, 1, 31, tzinfo=dt.UTC)
    experiment, resolver = from_definitions(
        _write_defs(tmp_path, trigger=None),
        con,
        experiment_name="exp",
        on_mixed_assignment="warn",
        source_snapshot_evidence=SourceSnapshotEvidence(cutoff, {}),
    )
    try:
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            view_readout(experiment, resolver)
            control_assignment = next(
                row
                for row in events.to_pylist()
                if row["user_id"] == "C0" and row["event"] == "enrolled"
            )
            con.insert(
                "events",
                obj=pa.Table.from_pylist([{**control_assignment, "group_id": "T"}]),
            )
            view_readout(experiment, resolver)
        assert warning_codes(recorded) == ["query.integrity.mixed_assignments_excluded"]
    finally:
        cast(Any, resolver).close()


@pytest.mark.integration
@pytest.mark.slow
def test_snapshot_identity_distinguishes_pinned_source_evidence(tmp_path):
    path = _write_defs(tmp_path)
    cutoff = dt.datetime(2024, 1, 31, tzinfo=dt.UTC)
    later_cutoff = dt.datetime(2024, 2, 1, tzinfo=dt.UTC)
    earlier_watermark = dt.datetime(2024, 1, 30, tzinfo=dt.UTC)
    evidence = (
        (cutoff, cutoff),
        (cutoff, cutoff),
        (later_cutoff, cutoff),
        (cutoff, earlier_watermark),
    )
    analyses = []
    connections = []
    try:
        for evidence_cutoff, watermark in evidence:
            connection = ibis.duckdb.connect()
            connection.create_table("events", obj=_events(n_per_arm=100))
            connections.append(connection)
            analysis = from_definitions(
                path,
                connection,
                experiment_name="exp",
                source_snapshot_evidence=SourceSnapshotEvidence(
                    evidence_cutoff, {"events": watermark}
                ),
            )
            analyses.append(analysis)
        first, same, different_cutoff, different_watermark = [
            view_readout(*analysis, metrics=["revenue"]) for analysis in analyses
        ]
        assert all((first, same, different_cutoff, different_watermark))
        assert first[0].source_snapshot_id == same[0].source_snapshot_id
        assert first[0].source_snapshot_id != different_cutoff[0].source_snapshot_id
        assert first[0].source_snapshot_id != different_watermark[0].source_snapshot_id
        asof_first, asof_same, asof_different = [
            view_readout(
                *analysis,
                View(view="asof", grain="asof", values=True, population="assigned"),
                metrics=["revenue"],
            )
            for analysis in analyses[:3]
        ]
        assert asof_first[0].source_snapshot_id == asof_same[0].source_snapshot_id
        assert asof_first[0].source_snapshot_id != asof_different[0].source_snapshot_id
        triggered = view_readout(
            *analyses[0],
            View(view="asof", grain="asof", values=True, population="triggered"),
            metrics=["revenue"],
        )
        assert triggered[0].source_snapshot_id != asof_first[0].source_snapshot_id
    finally:
        for analysis in analyses:
            cast(Any, analysis[1]).close()
        for connection in connections:
            connection.disconnect()


def test_native_pinned_identity_survives_moments_export_reload(tmp_path):
    import json

    import pyarrow.parquet as pq

    connection = ibis.duckdb.connect()
    connection.create_table("events", obj=_events(n_per_arm=100))
    experiment, resolver = from_definitions(
        _write_defs(tmp_path, trigger=None),
        connection,
        experiment_name="exp",
        source_snapshot_evidence=SourceSnapshotEvidence(
            dt.datetime(2024, 1, 31, tzinfo=dt.UTC),
            {"events": dt.datetime(2024, 1, 30, tzinfo=dt.UTC)},
        ),
    )
    replay = changed_replay = None
    try:
        path = tmp_path / "pinned-moments.parquet"
        export_moments(experiment, resolver, path)
        rows = pq.read_table(path).to_pylist()
        source_identity = json.loads(rows[0]["source_identity"])
        assert source_identity["source_snapshot_evidence"] == {
            "observation_cutoff_ts": "2024-01-31T00:00:00+00:00",
            "complete_through_by_feed": {
                "events": "2024-01-30T00:00:00+00:00",
            },
        }
        replay = from_moments(rows, metrics={"revenue": "mean"}, control="C")
        replay_row = view_readout(*replay)[0]

        changed_identity = {
            **source_identity,
            "source_snapshot_evidence": {
                **source_identity["source_snapshot_evidence"],
                "observation_cutoff_ts": "2024-02-01T00:00:00+00:00",
            },
        }
        changed_rows = [
            {
                **row,
                "source_identity": json.dumps(
                    changed_identity, sort_keys=True, separators=(",", ":")
                ),
            }
            for row in rows
        ]
        changed_replay = from_moments(changed_rows, metrics={"revenue": "mean"}, control="C")
        assert view_readout(*changed_replay)[0].source_snapshot_id != replay_row.source_snapshot_id
    finally:
        if changed_replay is not None:
            changed_replay[1].close()
        if replay is not None:
            replay[1].close()
        cast(Any, resolver).close()
        connection.disconnect()


@pytest.mark.integration
@pytest.mark.slow
def test_triggered_encouragement_uptake_remains_assignment_anchored(tmp_path):
    definitions = _defs_yaml(end='"2024-01-10"', observation_end='"2024-01-31"').replace(
        "window_days: 7", "window_days: 3"
    )
    definitions = definitions.replace(
        "      - name: saw_surface\n        column: null",
        "      - name: saw_surface\n        column: null\n      - name: clicked\n        column: null",
    )
    definitions = definitions.replace(
        "    control_group: C\n",
        "    control_group: C\n"
        "    design:\n"
        "      mechanism: encouragement\n"
        "      uptake:\n"
        "        fact: clicked\n"
        "        window_days: 7\n"
        "      one_sided: true\n"
        "      exclusion_restriction:\n"
        "        justification: button gates revenue\n",
    )
    path = tmp_path / "encouragement.yml"
    path.write_text(definitions)
    rows = {
        "user_id": [
            "C0",
            "T0",
            "C1",
            "T1",
            "C0",
            "T0",
            "C1",
            "T1",
            "T0",
            "T1",
            "C0",
            "T0",
            "C1",
            "T1",
        ],
        "group_id": ["C", "T", "C", "T", "C", "T", "C", "T", "T", "T", "C", "T", "C", "T"],
        "ts": [
            np.datetime64("2024-01-02T00:00:00"),
            np.datetime64("2024-01-02T00:00:00"),
            np.datetime64("2024-01-02T00:00:00"),
            np.datetime64("2024-01-02T00:00:00"),
            np.datetime64("2024-01-04T00:00:00"),
            np.datetime64("2024-01-04T00:00:00"),
            np.datetime64("2024-01-04T00:00:00"),
            np.datetime64("2024-01-04T00:00:00"),
            np.datetime64("2024-01-03T00:00:00"),
            np.datetime64("2024-01-03T00:00:00"),
            np.datetime64("2024-01-05T00:00:00"),
            np.datetime64("2024-01-05T00:00:00"),
            np.datetime64("2024-01-05T00:00:00"),
            np.datetime64("2024-01-05T00:00:00"),
        ],
        "event": [
            "enrolled",
            "enrolled",
            "enrolled",
            "enrolled",
            "saw_surface",
            "saw_surface",
            "saw_surface",
            "saw_surface",
            "clicked",
            "clicked",
            "revenue",
            "revenue",
            "revenue",
            "revenue",
        ],
        "value": [0.0] * 10 + [1.0, 2.0, 3.0, 4.0],
        "experiment_id": ["exp"] * 14,
    }
    con = ibis.duckdb.connect()
    con.create_table("events", obj=pa.table(rows))
    experiment, resolver = from_definitions(
        path,
        con,
        experiment_name="exp",
        source_snapshot_evidence=SourceSnapshotEvidence(
            dt.datetime(2024, 1, 31, tzinfo=dt.UTC),
            {"events": dt.datetime(2024, 1, 31, tzinfo=dt.UTC)},
        ),
    )
    try:
        moments = bound_source(resolver)._moments_for_metrics(population="triggered").to_pylist()
        by_group = {row["group_id"]: row for row in moments}
        assert by_group["T"]["sum_d"] == 2.0
        completed = view_readout(
            experiment,
            resolver,
            View(
                view="asof",
                grain="asof",
                values=True,
                completion_policy=True,
                population="triggered",
            ),
        )
        mature_by_day_arm = {(row.ds, row.group_id): row.n for row in completed}
        assert mature_by_day_arm[(dt.date(2024, 1, 9), "T")] == 2
        assert by_group["C"]["sum_d"] == 0.0
        triggered_asof = view_readout(
            experiment,
            resolver,
            View(view="asof", grain="asof", population="triggered"),
            estimands=["compliance"],
        )
        assert triggered_asof
        assert {row.estimand for row in triggered_asof} == {"compliance"}
        assert {row.analysis_population for row in triggered_asof} == {"triggered"}
        expected_history = {dt.date(2024, 1, 4) + dt.timedelta(days=offset) for offset in range(27)}
        assert {row.ds for row in triggered_asof} == expected_history
        assert all(row.require_lift().value == pytest.approx(1.0) for row in triggered_asof)
        triggered_daily = view_readout(
            experiment,
            resolver,
            View(view="daily", grain="daily", population="triggered"),
            estimands=["compliance"],
        )
        assert triggered_daily
        assert {row.estimand for row in triggered_daily} == {"compliance"}
        assert {row.analysis_population for row in triggered_daily} == {"triggered"}
        assert {row.ds for row in triggered_daily} == expected_history
        assert all(row.require_lift().value == pytest.approx(1.0) for row in triggered_daily)
        with pytest.raises(InvalidRequestError) as unknown_dimension:
            view_readout(
                experiment,
                resolver,
                View(
                    view="asof",
                    grain="asof",
                    segment=BreakoutIdentity("missing_dimension", None),
                    population="triggered",
                ),
                estimands=["compliance"],
            )
        assert unknown_dimension.value.code == "facade.analysis.unknown_dimension"
        with pytest.raises(UnsupportedRequestError) as daily_dimension:
            view_readout(
                experiment,
                resolver,
                View(
                    view="daily",
                    grain="daily",
                    segment=BreakoutIdentity("missing_dimension", None),
                    population="triggered",
                ),
                estimands=["compliance"],
            )
        assert daily_dimension.value.code == (
            "facade.analysis.daily_compliance_dimension_unsupported"
        )
    finally:
        cast(Any, resolver).close()


def test_empty_triggered_late_request_returns_unavailable_late_cells(tmp_path):
    definitions = (
        _defs_yaml(end='"2024-01-10"', observation_end='"2024-01-31"')
        .replace(
            "      - name: saw_surface\n        column: null",
            "      - name: saw_surface\n        column: null\n      - name: clicked\n        column: null",
        )
        .replace(
            "    control_group: C\n",
            "    control_group: C\n"
            "    design:\n"
            "      mechanism: encouragement\n"
            "      uptake: {fact: clicked, window_days: 2}\n"
            "      one_sided: true\n"
            "      exclusion_restriction: {justification: gates revenue}\n",
        )
        .replace(
            "    aggregation: sum",
            "    aggregation: sum\n    preferred_direction: increase",
        )
        .replace(
            "    plan:\n      secondaries: [revenue]",
            "    plan:\n      alternative: greater\n      secondaries: [revenue]",
        )
    )
    path = tmp_path / "empty-triggered-late.yml"
    path.write_text(definitions)
    events = _events(n_per_arm=2).to_pylist()
    for row in events:
        if row["event"] == "saw_surface":
            row["ts"] = dt.datetime(2024, 1, 17)
    con = ibis.duckdb.connect()
    con.create_table("events", obj=pa.Table.from_pylist(events))
    experiment, resolver = from_definitions(
        path,
        con,
        experiment_name="exp",
        source_snapshot_evidence=SourceSnapshotEvidence(
            dt.datetime(2024, 1, 16, tzinfo=dt.UTC),
            {"events": dt.datetime(2024, 1, 16, tzinfo=dt.UTC)},
        ),
    )
    try:
        rows = view_readout(
            experiment,
            resolver,
            View(view="asof", grain="asof", population="triggered"),
            estimands=["itt", "late"],
        )
        assert rows
        assert {row.estimand for row in rows} == {"itt", "late"}
        assert {row.value_scale for row in rows if row.estimand == "late"} == {
            "absolute",
            "relative",
        }
        assert all(row.failure_code == "readout.cell.missing_arm" for row in rows)
        assert {row.alternative for row in rows} == {"greater"}
        assert {row.null_lift for row in rows} == {0.0}
        assert {row.policy_name for row in rows} == {"compiled_plan"}
    finally:
        cast(Any, resolver).close()
        con.disconnect()


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_trigger_after_enrollment_end_remains_eligible_at_snapshot_cutoff(tmp_path):
    rows = {
        "user_id": ["C1", "T1", "C1", "T1", "C1", "T1"],
        "group_id": ["C", "T", "C", "T", "C", "T"],
        "ts": [
            np.datetime64("2024-01-12T09:00:00"),
            np.datetime64("2024-01-12T09:00:00"),
            np.datetime64("2024-01-17T14:00:00"),
            np.datetime64("2024-01-17T14:00:00"),
            np.datetime64("2024-01-23T09:00:00"),
            np.datetime64("2024-01-23T09:00:00"),
        ],
        "event": ["enrolled", "enrolled", "saw_surface", "saw_surface", "revenue", "revenue"],
        "value": [0.0, 0.0, 0.0, 0.0, 1.0, 2.0],
        "experiment_id": ["exp"] * 6,
    }
    con = ibis.duckdb.connect()
    con.create_table("events", obj=pa.table(rows))
    extended_definitions = tmp_path / "extended_observation.yml"
    default_definitions = tmp_path / "default_observation.yml"
    end = "2024-01-15T00:00:00"
    extended_definitions.write_text(_defs_yaml(end=end, observation_end="2024-01-24T00:00:00"))
    default_definitions.write_text(_defs_yaml(end=end))
    evidence = SourceSnapshotEvidence(
        dt.datetime(2024, 1, 23, 12, tzinfo=dt.UTC),
        {"events": dt.datetime(2024, 1, 23, 12, tzinfo=dt.UTC)},
    )
    analysis_experiment, analysis_resolver = from_definitions(
        extended_definitions, con, experiment_name="exp", source_snapshot_evidence=evidence
    )
    default_experiment, default_resolver = from_definitions(
        default_definitions, con, experiment_name="exp", source_snapshot_evidence=evidence
    )
    try:
        source = bound_source(analysis_resolver)
        grain, randomization_counts, unit_counts = source.triggered_counts()
        assert grain == "unit"
        assert randomization_counts == {"C": 1, "T": 1}
        assert unit_counts == {}
        with pytest.warns(IncrementWarning):
            extended_rows = _unit_rows(
                source, metrics(analysis_experiment, analysis_resolver)[0], population="triggered"
            ).to_pylist()
        assert extended_rows == []
        with pytest.warns(IncrementWarning):
            default_rows = _unit_rows(
                bound_source(default_resolver),
                metrics(default_experiment, default_resolver)[0],
                population="triggered",
            ).to_pylist()
        assert default_rows == []
    finally:
        cast(Any, analysis_resolver).close()
        cast(Any, default_resolver).close()


def test_unknown_trigger_refused_at_load(tmp_path):
    p = tmp_path / "defs.yml"
    p.write_text(_defs_yaml("nope"))
    with pytest.raises(DefinitionError) as raised:
        load(p)
    assert raised.value.code == "definition.invalid"


def test_trigger_equal_to_exposure_refused_at_load(tmp_path):
    p = tmp_path / "defs.yml"
    p.write_text(_defs_yaml("assignment"))
    with pytest.raises(DefinitionError) as raised:
        load(p)
    assert raised.value.code == "definition.invalid"


def test_trigger_declaration_loads(tmp_path):
    defs = load(_write_defs(tmp_path))
    exp = defs.experiment("exp")
    assert exp is not None
    assert exp.trigger == "saw_surface"


def _events(
    n_per_arm=2000,
    trigger_rate=0.2,
    effect=0.5,
    seed=5,
    treatment_trigger_rate=None,
):
    """Only triggered treatment units are affected. The assigned-population
    lift is therefore the true lift times the trigger rate."""

    rng = np.random.default_rng(seed)
    rows = {"user_id": [], "group_id": [], "ts": [], "event": [], "value": [], "experiment_id": []}
    enrolled_ts = np.datetime64("2024-01-02T00:00:00")
    revenue_ts = np.datetime64("2024-01-08T00:00:00")
    freshness_ts = np.datetime64("2024-01-09T00:00:00")

    def add(uid, arm, event, value, ts):
        rows["user_id"].append(uid)
        rows["group_id"].append(arm)
        rows["ts"].append(ts)
        rows["event"].append(event)
        rows["value"].append(value)
        rows["experiment_id"].append("exp")

    for arm in ("C", "T"):
        arm_trigger_rate = (
            treatment_trigger_rate
            if arm == "T" and treatment_trigger_rate is not None
            else trigger_rate
        )
        for i in range(n_per_arm):
            uid = f"{arm}{i}"
            triggered = rng.random() < arm_trigger_rate
            add(uid, arm, "enrolled", 0.0, enrolled_ts)
            if triggered:
                add(uid, arm, "saw_surface", 0.0, enrolled_ts)
            base = rng.lognormal(0.0, 0.4)
            lift = effect if (arm == "T" and triggered) else 0.0
            add(uid, arm, "revenue", base * (1.0 + lift), revenue_ts)
            add(uid, arm, "revenue", base * (1.0 + lift), freshness_ts)
    return pa.table(rows)


def _with_preassignment_region(table: pa.Table) -> pa.Table:
    user_ids = sorted(set(table["user_id"].to_pylist()))
    arms = {user: user[0] for user in user_ids}
    regions = {user: ("north" if int(user[1:]) % 2 else "south") for user in user_ids}
    table = table.append_column(
        "region", pa.array([regions[user] for user in table["user_id"].to_pylist()])
    )
    profiles = pa.table(
        {
            "user_id": user_ids,
            "group_id": [arms[user] for user in user_ids],
            "ts": pa.array(
                [dt.datetime(2024, 1, 1)] * len(user_ids), type=table.schema.field("ts").type
            ),
            "event": ["profile"] * len(user_ids),
            "value": [0.0] * len(user_ids),
            "experiment_id": ["exp"] * len(user_ids),
            "region": [regions[user] for user in user_ids],
        }
    )
    return pa.concat_tables([table, profiles])


def _assert_parity_tables_close(left: pa.Table, right: pa.Table, *, keys: tuple[str, ...]) -> None:
    left_rows = {tuple(row[key] for key in keys): row for row in left.to_pylist()}
    right_rows = {tuple(row[key] for key in keys): row for row in right.to_pylist()}
    assert left_rows.keys() == right_rows.keys()
    for key, left_row in left_rows.items():
        right_row = right_rows[key]
        assert left_row.keys() == right_row.keys()
        for name, value in left_row.items():
            other = right_row[name]
            if isinstance(value, float):
                assert value == pytest.approx(other, rel=1e-12, abs=1e-12)
            else:
                assert value == other


def _analysis(
    tmp_path,
    table,
    trigger="saw_surface",
    *,
    on_mixed_assignment="error",
    allocation_scheme=None,
    end=None,
    window_days=7,
) -> tuple[Any, Any]:
    con = ibis.duckdb.connect()
    con.create_table("events", obj=table)
    return from_definitions(
        _write_defs(
            tmp_path,
            trigger,
            allocation_scheme=allocation_scheme,
            end=end,
            window_days=window_days,
        ),
        con,
        experiment_name="exp",
        on_mixed_assignment=on_mixed_assignment,
        source_snapshot_evidence=SourceSnapshotEvidence(
            observation_cutoff_ts=dt.datetime(2024, 1, 16, tzinfo=dt.UTC),
            complete_through_by_feed={"events": dt.datetime(2024, 1, 17, tzinfo=dt.UTC)},
        ),
    )


def _experiment(
    tmp_path,
    table,
    trigger="saw_surface",
    *,
    end=None,
    window_days=7,
) -> tuple[Any, Any]:
    con = ibis.duckdb.connect()
    con.create_table("events", obj=table)
    return from_definitions(
        _write_defs(tmp_path, trigger, end=end, window_days=window_days),
        con,
        experiment_name="exp",
        source_snapshot_evidence=SourceSnapshotEvidence(
            observation_cutoff_ts=dt.datetime(2024, 1, 16, tzinfo=dt.UTC),
            complete_through_by_feed={"events": dt.datetime(2024, 1, 17, tzinfo=dt.UTC)},
        ),
    )


def _close_pairs(*pairs: tuple[Any, Any] | None) -> None:
    for pair in pairs:
        if pair is not None:
            pair[1].close()


@pytest.mark.integration
def test_headline_run_does_not_capture_unrequested_failing_breakout(tmp_path):
    definitions = (
        _defs_yaml()
        .replace(
            "fact_sources:\n",
            "fact_sources:\n"
            "  - name: profiles\n"
            "    sql: SELECT user_id, ts, event, value, experiment_id, group_id, "
            "error('broken breakout') AS region FROM events\n"
            "    timestamp_column: ts\n"
            "    entities: [user_id]\n"
            "    facts: []\n"
            "    properties:\n"
            "      - {name: region, column: region, dtype: string, as_of: pre_exposure}\n",
            1,
        )
        .replace(
            "    plan:\n",
            "    breakouts: [{property: region, source: profiles}]\n    plan:\n",
            1,
        )
        .replace(
            "      - name: saw_surface\n        column: null\n",
            "      - name: saw_surface\n        column: null\n"
            "    properties:\n"
            "      - {name: region, column: region, dtype: string, as_of: pre_exposure}\n",
            1,
        )
    )
    definitions_path = tmp_path / "definitions.yml"
    definitions_path.write_text(definitions)
    con = ibis.duckdb.connect()
    con.create_table(
        "events",
        obj=_with_preassignment_region(_events(n_per_arm=20, trigger_rate=0.5)),
    )
    experiment, resolver = from_definitions(
        definitions_path,
        con,
        experiment_name="exp",
        source_snapshot_evidence=SourceSnapshotEvidence(
            observation_cutoff_ts=dt.datetime(2024, 1, 16, tzinfo=dt.UTC),
            complete_through_by_feed={"events": dt.datetime(2024, 1, 17, tzinfo=dt.UTC)},
        ),
    )
    try:
        rows = _both_populations(experiment, resolver)
        by_population = {row.analysis_population for row in rows if row.metric == "revenue"}
        assert by_population == {"assigned", "triggered"}
    finally:
        cast(Any, resolver).close()
        con.disconnect()


@pytest.mark.integration
def test_reports_both_populations_and_the_triggered_effect_is_undiluted(tmp_path):
    rate, effect = 0.2, 0.5
    experiment, resolver = _analysis(tmp_path, _events(trigger_rate=rate, effect=effect))
    rows = _both_populations(experiment, resolver)

    by_pop = {r.analysis_population: r for r in rows if r.metric == "revenue"}
    assert set(by_pop) == {"assigned", "triggered"}

    assigned, triggered = by_pop["assigned"], by_pop["triggered"]
    # The assigned reading is the true effect diluted by the trigger rate.
    assert assigned.require_lift().value == pytest.approx(effect * rate, rel=0.25)
    # The triggered reading recovers the real thing.
    assert triggered.require_lift().value == pytest.approx(effect, rel=0.12)
    assert triggered.require_lift().value > assigned.require_lift().value
    assert {row.multiplicity_status for row in rows} == {"declared_plan"}
    families = rows.metadata.scope.families
    secondary = [family for family in families if family.name == "secondary"]
    assert {family.analysis_population for family in secondary} == {"assigned", "triggered"}
    assert len({family.family_id for family in secondary}) == 2
    triggered_rows = rows.filter(lambda row: row.analysis_population == "triggered")
    assert {row.multiplicity_status for row in triggered_rows} == {"declared_plan"}
    assert triggered_rows.metadata.scope.families == families
    import json

    serialized = json.loads(triggered_rows.model_dump_json())
    assert serialized["metadata"]["scope"]["populations"] == ["assigned", "triggered"]
    assert {row.analysis_population for row in triggered_rows} == {"triggered"}
    assert "triggered population" in repr(triggered_rows)

    # The table adapter must carry the population axis through the same
    # assigned/triggered result pair; otherwise the two rows collide in the
    # rendered metric key.
    from increment.tables import estimates_to_readout, readout_table

    readout_rows = estimates_to_readout([assigned, triggered])
    assert [row["analysis_population"] for row in readout_rows] == ["assigned", "triggered"]
    pytest.importorskip("coeftable")
    html = readout_table(readout_rows).gt().as_raw_html()
    assert "(assigned)" in html
    assert "(triggered)" in html


def test_public_decision_keeps_assigned_and_triggered_families_separate(tmp_path):
    from increment import run
    from increment.kernel.contracts import Registration

    experiment, resolver = _analysis(tmp_path, _events(trigger_rate=0.2, effect=0.5))
    compiled = compiled_decision_plan(experiment, resolver)
    registration = Registration.from_plan(compiled)
    try:
        result = run(
            experiment.with_views(_POPULATION_SCOPES[1]),
            resolver,
            run_id="run-triggered-family-scopes",
        )
    finally:
        resolver.close()

    metadata = result.run.metadata
    assert result.decisions.program.status == "not_evaluated"
    assert "decision.primary.not_evaluated" in result.decisions.program.reason_codes
    assert metadata is not None
    declared = {
        (family.source_snapshot_id, str(family.analysis_population)): family
        for family in metadata.scope.families
        if family.name == "secondary"
    }
    verdicts = {
        (family.source_snapshot_id, family.analysis_population): family
        for family in result.decisions.families
    }
    assert set(verdicts) == set(declared)
    assert {population for _, population in verdicts} == {"assigned", "triggered"}
    for scope_key, verdict in verdicts.items():
        declaration = declared[scope_key]
        assert {member.identity_hash for member in verdict.members} == {
            next(
                cell.identity.hash()
                for cell in result.cells
                if cell.identity.source_snapshot_id == declaration.source_snapshot_id
                and cell.identity.key == key
            )
            for key in declaration.members
        }
        assert all(
            cell.identity.key.analysis_population == declaration.analysis_population
            for cell in result.cells
            if cell.identity.hash() in {member.identity_hash for member in verdict.members}
        )

    from dataclasses import replace

    from increment.decide import decide
    from increment.store import Run
    from increment.store.types import pinned_run

    reversed_metadata = metadata.model_copy(
        update={
            "scope": metadata.scope.model_copy(
                update={"families": tuple(reversed(metadata.scope.families))}
            )
        }
    )
    assert isinstance(result.run, Run)
    reordered = decide(
        pinned_run(replace(result.run, metadata=reversed_metadata)), registration, compiled
    )
    assert [
        (family.source_snapshot_id, family.analysis_population, family.family_id)
        for family in reordered.families
    ] == sorted(
        (family.source_snapshot_id, family.analysis_population, family.family_id)
        for family in result.decisions.families
    )


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.filterwarnings("ignore:fact 'missing' has no loaded rows")
@allow_warning_codes("readouts.run.cell_refused")
def test_triggered_multiplicity_keeps_failed_cells_in_fixed_roster_across_ingresses(
    tmp_path,
):
    table_rows = _events(n_per_arm=2000, trigger_rate=0.2, effect=0.5).to_pylist()
    table_rows.extend(
        {
            **row,
            "event": "partial",
        }
        for row in tuple(table_rows)
        if row["group_id"] == "T" and row["event"] == "revenue"
    )
    con = ibis.duckdb.connect()
    con.create_table("events", obj=pa.Table.from_pylist(table_rows))
    definitions = (
        _defs_yaml()
        .replace(
            "      - name: enrolled\n",
            "      - name: partial\n        column: value\n"
            "      - name: missing\n        column: value\n"
            "      - name: enrolled\n",
        )
        .replace(
            "experiments:\n",
            "  - name: partial\n"
            "    type: mean\n"
            "    entity: user_id\n"
            "    fact: partial\n"
            "    aggregation: sum\n"
            "    window_days: 7\n"
            "  - name: missing\n"
            "    type: mean\n"
            "    entity: user_id\n"
            "    fact: missing\n"
            "    aggregation: sum\n"
            "    window_days: 7\n"
            "experiments:\n",
        )
        .replace(
            "    plan:\n      secondaries: [revenue]",
            "    plan:\n"
            "      view_multiplicity: {correction: bonferroni}\n"
            "      secondaries: [revenue, partial, missing]",
        )
    )
    path = tmp_path / "triggered_multiplicity.yml"
    path.write_text(definitions)
    evidence = SourceSnapshotEvidence(
        dt.datetime(2024, 1, 16, tzinfo=dt.UTC),
        {"events": dt.datetime(2024, 1, 16, tzinfo=dt.UTC)},
    )
    experiment, resolver = from_definitions(
        path, con, experiment_name="exp", source_snapshot_evidence=evidence
    )
    reopened = None
    try:
        from increment.query.artifact_contract import unit_day_artifact_extension_catalog
        from increment.query.artifact_publish import artifact_context
        from increment.semantics.loader import load

        context = artifact_context(load(path), experiment_definition(experiment, resolver), "error")
        extensions = [
            entry.request
            for entry in unit_day_artifact_extension_catalog(context)
            if entry.request.kind
            in {"trigger_population", "assignment_counts", "trigger_measure_stats"}
        ]
        from increment.query.session import WarehouseArtifactStore

        store = WarehouseArtifactStore(con, schema_name="triggered_multiplicity")
        reference = publish_unit_day_artifact(experiment, resolver, store, extensions=extensions)
        reopened = from_unit_day_artifact(store, reference, expected_context=context)

        native_rows = _both_populations(
            experiment, resolver, metrics=["revenue", "partial", "missing"]
        )
        artifact_rows = _both_populations(*reopened, metrics=["revenue", "partial", "missing"])
        for rows in (native_rows, artifact_rows):
            triggered = rows.filter(lambda row: row.analysis_population == "triggered")
            family = next(
                scope
                for scope in triggered.metadata.scope.families
                if scope.name == "secondary" and scope.analysis_population == "triggered"
            )
            assert all(cell.analysis_population == "triggered" for cell in family.members)
            assert len(family.members) == 3
            assert {cell.metric for cell in family.members} == {
                "revenue",
                "partial",
                "missing",
            }
            assert {cell.group_id for cell in family.members} == {"T"}
            assert family.complete is True
            missing = next(row for row in triggered if row.metric == "missing")
            assert missing.failure_context is not None
            assert (
                missing.lift is None,
                missing.sampling_available is False,
                missing.failure_code,
                missing.failure_context["reason"],
            ) == (True, True, "estimation.engine.lift_guard", "zero_variance")
            revenue_treatment = next(
                row for row in triggered if row.metric == "revenue" and row.group_id == "T"
            )
            partial_treatment = next(
                row for row in triggered if row.metric == "partial" and row.group_id == "T"
            )
            assert revenue_treatment.family_size == partial_treatment.family_size == 3
            assert revenue_treatment.family_threshold == pytest.approx(0.2 / 3)
            assert {row.metric for row in triggered if row.discovery is True} == {
                "revenue",
                "partial",
            }
            assert partial_treatment.relative_unavailable_reason == "nonpositive_arm_mean"
            assert partial_treatment.p_value() == pytest.approx(1.7335351563063364e-157)
            from increment.tables import estimates_to_readout

            partial_readout = next(
                row for row in estimates_to_readout(triggered) if row["metric"] == "partial"
            )
            assert partial_readout["decision_scale"] == "absolute"
            assert revenue_treatment.require_lift().value == pytest.approx(0.5, rel=0.12)

        native_triggered = {
            (row.metric, row.group_id): row
            for row in native_rows
            if row.analysis_population == "triggered"
        }
        artifact_triggered = {
            (row.metric, row.group_id): row
            for row in artifact_rows
            if row.analysis_population == "triggered"
        }
        assert set(native_triggered) == set(artifact_triggered)
        artifact_cells = artifact_rows.as_cells()
        for cell in artifact_cells:
            assert cell.provenance.source_content_digest is not None
            assert cell.provenance.artifact_manifest_sha256 == reference.manifest_sha256
            assert cell.provenance.artifact_relation_digests
        digest_by_population = {
            population: {
                cell.provenance.source_content_digest
                for cell in artifact_cells
                if cell.identity.key.analysis_population == population
            }
            for population in ("assigned", "triggered")
        }
        assert digest_by_population["assigned"].isdisjoint(digest_by_population["triggered"])
        assert {key: row.family_threshold for key, row in native_triggered.items()} == {
            key: row.family_threshold for key, row in artifact_triggered.items()
        }
        assert {key: row.failure_code for key, row in native_triggered.items()} == {
            key: row.failure_code for key, row in artifact_triggered.items()
        }
    finally:
        cast(Any, resolver).close()
        if reopened is not None:
            reopened[1].close()
        con.disconnect()


def test_observed_trigger_rate_is_reported(tmp_path):
    """The planner needs the measured rate to size a follow-up."""
    from increment.workflows import trigger_rates

    rates = trigger_rates(*_analysis(tmp_path, _events(trigger_rate=0.2)))
    assert set(rates) == {"C", "T"}
    for arm in ("C", "T"):
        assert rates[arm] == pytest.approx(0.2, abs=0.03)


@pytest.mark.parametrize(
    ("policy", "warning"),
    [("error", False), ("warn", True), ("exclude", False)],
)
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_trigger_rates_enforces_assignment_policy(tmp_path, policy, warning):
    from increment.workflows import trigger_rates

    con = ibis.duckdb.connect()
    con.create_table("events", obj=_events(trigger_rate=0.2))
    experiment, resolver = from_definitions(
        _write_defs(tmp_path),
        con,
        experiment_name="exp",
        on_mixed_assignment=policy,
        source_snapshot_evidence=SourceSnapshotEvidence(
            observation_cutoff_ts=dt.datetime(2024, 1, 16, tzinfo=dt.UTC),
            complete_through_by_feed={"events": dt.datetime(2024, 1, 16, tzinfo=dt.UTC)},
        ),
    )
    con.raw_sql("UPDATE events SET group_id = NULL WHERE user_id = 'C0' AND event = 'enrolled'")

    if policy == "error":
        with pytest.raises(InvalidRequestError) as caught:
            trigger_rates(experiment, resolver)
        assert caught.value.code == "query.integrity.unassigned_assignment_units"
        return

    if warning:
        with pytest.warns(IncrementWarning) as rec:
            rates = trigger_rates(experiment, resolver)
        assert "query.integrity.mixed_assignments_excluded" in warning_codes(rec)
    else:
        rates = trigger_rates(experiment, resolver)
    assert set(rates) == {"C", "T"}


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_triggered_assignment_counts_exclude_assigned_audit_counts(tmp_path):
    from increment.workflows import trigger_rates

    rows = _events(trigger_rate=0.2).to_pylist()
    assignments = [row for row in rows if row["event"] == "enrolled"]
    mixed_row = dict(assignments[0])
    mixed_row["group_id"] = "T" if mixed_row["group_id"] == "C" else "C"
    unassigned_row = dict(assignments[1])
    unassigned_row["group_id"] = None
    rows.extend((mixed_row, unassigned_row))
    experiment, resolver = _analysis(
        tmp_path, pa.Table.from_pylist(rows), on_mixed_assignment="exclude"
    )

    try:
        assert trigger_rates(experiment, resolver) == pytest.approx(
            {"C": 0.20270270270270271, "T": 0.1925}
        )
        assert _both_populations(experiment, resolver)
        assert view_readout(experiment, resolver, population="triggered")
    finally:
        resolver.close()


def test_triggered_analysis_store_uses_triggered_scope_for_history(tmp_path):
    from increment.store import HistorySelector, ParquetResultsStore

    experiment, resolver = _analysis(tmp_path, _events(trigger_rate=0.2))
    triggered = _POPULATION_SCOPES[1]
    try:
        store = ParquetResultsStore(tmp_path / "results")
        result = run(
            experiment.with_views(triggered), resolver, views=(triggered,), results_store=store
        )
        handle = store.open_run("exp", result.run.analysis_spec_hash)
        (cell,) = handle.run.cells
        assert cell.identity.scope is not None
        assert cell.identity.scope.population == "triggered"
        assert cell.identity.metric_hash is not None
        assert cell.identity.estimator_id is not None
        assert cell.identity.method_config_hash is not None
        assert cell.identity.method_instance_id is not None
        history = store.history(
            "exp",
            HistorySelector(
                metric_hash=cell.identity.metric_hash,
                estimator_id=cell.identity.estimator_id,
                method_config_hash=cell.identity.method_config_hash,
                method_instance_id=cell.identity.method_instance_id,
                scope_hash=cell.identity.scope.hash(),
            ),
        )
        assert history.num_rows == 1
    finally:
        resolver.close()


def test_persisted_population_specs_keep_their_own_source_reference(tmp_path):
    from increment.store import ParquetResultsStore

    experiment, resolver = _analysis(tmp_path, _events(trigger_rate=0.2))
    try:
        store = ParquetResultsStore(tmp_path / "results")
        both = run(experiment.with_views(_POPULATION_SCOPES[1]), resolver, results_store=store)
        combined = store.open_run("exp", both.run.analysis_spec_hash).run
        combined_hashes = {
            cell.identity.scope.population: cell.identity.analysis_spec_hash
            for cell in combined.cells
            if cell.identity.scope is not None
        }
        assigned = run(experiment, resolver, results_store=store)
        assigned_run = store.open_run("exp", assigned.run.analysis_spec_hash).run
        (assigned_cell,) = assigned_run.cells
        assert combined_hashes["assigned"] == assigned_cell.identity.analysis_spec_hash
    finally:
        resolver.close()


def test_one_arm_trigger_refused(tmp_path):
    """A trigger only the treatment arm can produce is the treatment."""
    table = _events(trigger_rate=0.2)
    events = table.column("event").to_pylist()
    groups = table.column("group_id").to_pylist()
    keep = [
        i for i in range(table.num_rows) if not (events[i] == "saw_surface" and groups[i] == "C")
    ]
    experiment, resolver = _analysis(tmp_path, table.take(keep))
    with pytest.raises(InvalidRequestError) as caught:
        _both_populations(experiment, resolver)
    assert caught.value.code == "query.integrity.trigger_arm_missing"


def test_no_trigger_declared_leaves_every_row_assigned(tmp_path):
    """Backwards compatibility: an experiment with no trigger behaves
    exactly as before and reports one row per metric."""
    experiment, resolver = _analysis(tmp_path, _events(), trigger=None)
    rows = [r for r in view_readout(experiment, resolver) if r.metric == "revenue"]
    assert len(rows) == 1
    assert rows[0].analysis_population == "assigned"


def _assert_population_scoped_consumers(rows):
    from increment.breakout.estimates import BreakoutEstimates
    from increment.estimators import segment_heterogeneity, segment_rollout_recommendation

    by_population = {
        population: [row for row in rows if row.analysis_population == population]
        for population in ("assigned", "triggered")
    }
    assert all(len(population_rows) == 2 for population_rows in by_population.values())
    heterogeneity = segment_heterogeneity(rows)
    by_population_heterogeneity = [
        segment_heterogeneity(BreakoutEstimates(population_rows))
        for population_rows in by_population.values()
    ]
    assert len(heterogeneity.summary) == sum(
        len(result.summary) for result in by_population_heterogeneity
    )
    assert {row.analysis_population for row in heterogeneity.summary} == {"assigned", "triggered"}
    assert {row.analysis_population for row in heterogeneity.segments} == {"assigned", "triggered"}
    assert "analysis_population" in heterogeneity.summary.to_frame(backend="polars").columns
    assert "analysis_population" in heterogeneity.segments.to_frame(backend="polars").columns

    rollout, rollout_segments = segment_rollout_recommendation(rows)
    by_population_rollout = [
        segment_rollout_recommendation(BreakoutEstimates(population_rows))
        for population_rows in by_population.values()
    ]
    assert len(rollout) == sum(len(result[0]) for result in by_population_rollout)
    assert len(rollout_segments) == sum(len(result[1]) for result in by_population_rollout)
    assert {row.analysis_population for row in rollout} == {"assigned", "triggered"}
    assert {row.analysis_population for row in rollout_segments} == {"assigned", "triggered"}
    return by_population


@pytest.mark.integration
@pytest.mark.slow
def test_run_breakout_returns_distinct_triggered_population_and_families(tmp_path):
    from tests.capability_consumers_auxiliary import assert_support

    table = _with_preassignment_region(_events(n_per_arm=300, trigger_rate=0.5, effect=0.6))
    path = tmp_path / "defs.yml"
    path.write_text(_defs_yaml())
    path.write_text(
        path.read_text()
        .replace(
            "    facts:\n",
            "    properties:\n"
            "      - {name: region, column: region, dtype: string, as_of: pre_exposure}\n"
            "    facts:\n",
        )
        .replace(
            "    plan:\n",
            "    breakouts: [{property: region, source: events}]\n"
            "    factors: [{property: region, source: events}]\n"
            "    plan:\n",
        )
    )
    con = ibis.duckdb.connect()
    con.create_table("events", obj=table)
    native = _pinned_experiment(path, con)
    adopted = None
    try:
        native_summaries = workflows.breakout_summaries(*native)
        native_factors = workflows.factor_summaries(*native)
        assert_support(
            "triggered_auxiliary_reads",
            "breakout_definitions_triggered_population",
            native_summaries,
        )
        assert {key.rsplit(":", 1)[1] for key in native_summaries} == {"assigned", "triggered"}
        for key, tables in native_summaries.items():
            population = key.rsplit(":", 1)[1]
            assert all("analysis_population" in table.column_names for table in tables.values())
            assert all(
                set(table["analysis_population"].to_pylist()) == {population}
                for table in tables.values()
            )
        rows = _both_populations(*native, breakout=True)
        assert "analysis_population" in rows.to_frame(backend="polars").columns
        assert {row.analysis_population for row in rows} == {"assigned", "triggered"}
        assert {row.dimension_value for row in rows} == {"north", "south"}
        assert {row.dimension for row in rows} == {"region"}
        by_population = _assert_population_scoped_consumers(rows)
        assert all(
            row.n_control is not None and 0 < row.n_control < 150
            for row in by_population["triggered"]
        )
        assert all(
            row.n_treat is not None and 0 < row.n_treat < 150 for row in by_population["triggered"]
        )
        assert (
            len(
                {
                    row.family_id
                    for population_rows in by_population.values()
                    for row in population_rows
                }
            )
            == 2
        )
        assert rows.metadata is not None
        assert {family.analysis_population for family in rows.metadata.scope.families} == {
            "assigned",
            "triggered",
        }
        from tests.parity_harness.cases import _close_parity_binding, _publish_and_adopt

        adopted = _publish_and_adopt(
            con,
            native,
            kinds=(
                "breakout_dimension",
                "factor_dimension",
                "assignment_counts",
                "trigger_measure_stats",
            ),
        )
        artifact_factors = workflows.factor_summaries(*adopted)
        assert_support(
            "triggered_auxiliary_reads",
            "factor_artifact_complete_trigger_evidence",
            artifact_factors,
        )
        assert native_factors.keys() == artifact_factors.keys()
        for key, table in native_factors.items():
            _assert_parity_tables_close(
                table,
                artifact_factors[key],
                keys=("analysis_population", "group_id", "region"),
            )
        artifact_summaries = workflows.breakout_summaries(*adopted)
        assert_support(
            "triggered_auxiliary_reads",
            "breakout_artifact_complete_trigger_evidence",
            artifact_summaries,
        )
        assert native_summaries.keys() == artifact_summaries.keys()
        for key, tables in native_summaries.items():
            assert tables.keys() == artifact_summaries[key].keys()
            for name, table in tables.items():
                _assert_parity_tables_close(
                    table,
                    artifact_summaries[key][name],
                    keys=tuple(
                        column
                        for column in ("analysis_population", "group_id", "region", "ds", "cohort")
                        if column in table.column_names
                    ),
                )
        artifact_rows = _both_populations(*adopted, breakout=True)
        native_by_cell = {
            (row.analysis_population, row.dimension_value, row.group_id): row for row in rows
        }
        artifact_by_cell = {
            (row.analysis_population, row.dimension_value, row.group_id): row
            for row in artifact_rows
        }
        assert native_by_cell.keys() == artifact_by_cell.keys()
        for cell, native_row in native_by_cell.items():
            artifact_row = artifact_by_cell[cell]
            assert artifact_row.n_control == native_row.n_control
            assert artifact_row.n_treat == native_row.n_treat
            assert artifact_row.require_lift().value == pytest.approx(
                native_row.require_lift().value
            )
    finally:
        if adopted is None:
            native[1].close()
            con.disconnect()
        else:
            _close_parity_binding(adopted)


def test_triggered_artifact_windowed_quantile_refuses_before_evidence_read(tmp_path):
    from tests.parity_harness.cases import _close_parity_binding, _publish_and_adopt

    con = ibis.duckdb.connect()
    con.create_table(
        "events",
        obj=_with_preassignment_region(_events(n_per_arm=30, trigger_rate=0.5, effect=0.6)),
    )
    path = tmp_path / "windowed-quantile.yml"
    path.write_text(
        _defs_yaml()
        .replace("    type: mean\n", "    type: quantile\n    quantile: 0.5\n")
        .replace(
            "    facts:\n",
            "    properties:\n"
            "      - {name: region, column: region, dtype: string, as_of: pre_exposure}\n"
            "    facts:\n",
        )
        .replace(
            "    plan:\n",
            "    breakouts: [{property: region, source: events}]\n    plan:\n",
        )
    )
    native = _pinned_experiment(path, con)
    from increment import runnable

    adopted = None
    try:
        native_preflight = runnable(native[0], "revenue")["randomized.unadjusted"]
        assert native_preflight.static_refusals == ()
        adopted = _publish_and_adopt(con, native, kinds=("breakout_dimension", "assignment_counts"))
        with pytest.raises(CapabilityError) as triggered:
            view_readout(*adopted, View(view="breakout", grain="total", population="triggered"))
        assert triggered.value.code == "facade.analysis.trigger_unsupported"
        assert triggered.value.context == {
            "method": "run_breakout",
            "experiment": "exp",
            "trigger": None,
            "route": "artifact",
            "supported_sources": ("from_definitions", "from_unit_day_artifact"),
        }

        with pytest.raises(InvalidRequestError) as assigned:
            view_readout(*adopted, View(view="breakout", grain="total", population="assigned"))
        assert assigned.value.code == "frame.metric.window_days_supported"
        from dataclasses import replace

        requested = replace(adopted[0], views=(View.overall(population="assigned"),))
        preflight = runnable(requested, "revenue")["randomized.unadjusted"].static_refusals
        with pytest.raises(InvalidRequestError) as overall:
            run(requested, adopted[1], metrics=["revenue"])
        assert overall.value.code == "frame.metric.window_days_supported"
        assert overall.value.context == {"name": "revenue"}
        assert [(error.code, dict(error.context)) for error in preflight] == [
            (overall.value.code, dict(overall.value.context))
        ]
    finally:
        if adopted is None:
            native[1].close()
            con.disconnect()
        else:
            _close_parity_binding(adopted)


def test_triggered_breakout_without_declared_trigger_is_refused_even_without_breakouts(tmp_path):
    con = ibis.duckdb.connect()
    con.create_table("events", obj=_events(n_per_arm=10))
    experiment, resolver = from_definitions(
        _write_defs(tmp_path, trigger=None), con, experiment_name="exp"
    )
    try:
        with pytest.raises(CapabilityError) as raised:
            view_readout(
                experiment, resolver, View(view="breakout", grain="total", population="triggered")
            )
        assert raised.value.code == "facade.analysis.trigger_unsupported"
    finally:
        cast(Any, resolver).close()


def test_triggered_artifact_without_breakouts_refuses_breakout_views(tmp_path):
    from tests.parity_harness.cases import _close_parity_binding, _publish_and_adopt

    path = _write_defs(tmp_path)
    path.write_text(
        path.read_text().replace("    type: mean\n", "    type: quantile\n    quantile: 0.5\n")
    )
    con = ibis.duckdb.connect()
    con.create_table("events", obj=_events(n_per_arm=10))
    native = _pinned_experiment(path, con)
    adopted = None
    try:
        adopted = _publish_and_adopt(
            con,
            native,
            kinds=("trigger_population", "assignment_counts", "trigger_measure_stats"),
        )
        for scope in _BREAKOUT_POPULATION_SCOPES:
            with pytest.raises(CapabilityError) as refused:
                view_readout(*adopted, scope)
            assert refused.value.code == "evidence.breakout_unavailable"
            assert refused.value.context["constructor"] == "from_unit_day_artifact"
    finally:
        if adopted is None:
            native[1].close()
            con.disconnect()
        else:
            _close_parity_binding(adopted)


def test_triggered_artifact_run_refuses_invalid_estimand_before_population_read(
    tmp_path, monkeypatch
):
    from tests.parity_harness.cases import _close_parity_binding, _publish_and_adopt

    con = ibis.duckdb.connect()
    con.create_table("events", obj=_events(n_per_arm=10))
    native = _pinned_experiment(_write_defs(tmp_path), con)
    adopted = None
    armed = False
    try:
        adopted = _publish_and_adopt(
            con,
            native,
            kinds=("trigger_population", "assignment_counts", "trigger_measure_stats"),
        )
        query_calls = []
        for method in ("execute", "to_pyarrow"):
            original = getattr(con, method, None)
            if original is not None:

                def guard_query(*args, _method=method, _original=original, **kwargs):
                    if armed:
                        query_calls.append(_method)
                        raise AssertionError("invalid request must not query the artifact")
                    return _original(*args, **kwargs)

                monkeypatch.setattr(con, method, guard_query)
        armed = True
        with pytest.raises(InvalidRequestError) as refused:
            view_readout(*adopted, population="triggered", estimands=["late"])
        assert refused.value.code == "readout.assignment.estimands"
        assert query_calls == []
    finally:
        armed = False
        if adopted is None:
            native[1].close()
            con.disconnect()
        else:
            _close_parity_binding(adopted)


def test_triggered_artifact_breakout_refuses_invalid_method_before_population_read(
    tmp_path, monkeypatch
):
    from increment.estimation.engine import Method
    from tests.parity_harness.cases import _close_parity_binding, _publish_and_adopt

    definitions = (
        _defs_yaml()
        .replace(
            "    facts:\n",
            "    properties:\n"
            "      - {name: region, column: region, dtype: string, as_of: pre_exposure}\n"
            "    facts:\n",
        )
        .replace(
            "    plan:\n",
            "    breakouts: [{property: region, source: events}]\n    plan:\n",
        )
    )
    con = ibis.duckdb.connect()
    con.create_table("events", obj=_with_preassignment_region(_events(n_per_arm=10)))
    path = tmp_path / "triggered-breakout.yml"
    path.write_text(definitions)
    native = _pinned_experiment(path, con)
    adopted = None
    armed = False
    try:
        adopted = _publish_and_adopt(
            con,
            native,
            kinds=(
                "breakout_dimension",
                "trigger_population",
                "assignment_counts",
                "trigger_measure_stats",
            ),
        )
        query_calls = []
        for method in ("execute", "to_pyarrow"):
            original = getattr(con, method, None)
            if original is not None:

                def guard_query(*args, _method=method, _original=original, **kwargs):
                    if armed:
                        query_calls.append(_method)
                        raise AssertionError("invalid request must not query the artifact")
                    return _original(*args, **kwargs)

                monkeypatch.setattr(con, method, guard_query)
        armed = True
        with pytest.raises(InvalidRequestError) as refused:
            view_readout(
                *adopted,
                View(view="breakout", grain="total", population="triggered"),
                decision_method=Method(name="iptw"),
            )
        assert refused.value.code == "estimation.engine.method_name_observational"
        assert query_calls == []
    finally:
        armed = False
        if adopted is None:
            native[1].close()
            con.disconnect()
        else:
            _close_parity_binding(adopted)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.slow
def test_triggered_breakout_summary_preserves_zero_event_days(tmp_path):
    events = _events(n_per_arm=2, trigger_rate=1.0).to_pylist()
    for row in events:
        if row["event"] == "saw_surface":
            row["ts"] = dt.datetime(2024, 1, 3)
        elif row["event"] == "revenue":
            row["ts"] = dt.datetime(2024, 1, 5)
    table = _with_preassignment_region(pa.Table.from_pylist(events))
    path = tmp_path / "zero-days.yml"
    path.write_text(
        _defs_yaml(end='"2024-01-04T00:00:00"', observation_end='"2024-01-31T00:00:00"')
        .replace(
            "    facts:\n",
            "    properties:\n"
            "      - {name: region, column: region, dtype: string, as_of: pre_exposure}\n"
            "    facts:\n",
        )
        .replace(
            "    plan:\n",
            "    breakouts: [{property: region, source: events}]\n    plan:\n",
        )
    )
    con = ibis.duckdb.connect()
    con.create_table("events", obj=table)
    native_pair = _pinned_experiment(path, con)
    adopted = None
    try:
        native = workflows.breakout_summaries(*native_pair)
        native_daily = native["revenue:region:events:triggered"]["daily_group_summary"]
        zero_days = {dt.date(2024, 1, day) for day in (6, 7, 8, 9)}
        native_rows = native_daily.to_pylist()
        assert zero_days <= {row["ds"] for row in native_rows}
        assert all(
            row["n"] > 0 and row["ref_y"] == row["cy1"] == row["cy2"] == 0
            for row in native_rows
            if row["ds"] in zero_days
        )
        from tests.parity_harness.cases import _close_parity_binding, _publish_and_adopt

        adopted = _publish_and_adopt(
            con,
            native_pair,
            kinds=("breakout_dimension", "trigger_population", "trigger_measure_stats"),
        )
        artifact_daily = workflows.breakout_summaries(*adopted)["revenue:region:events:triggered"][
            "daily_group_summary"
        ]
        _assert_parity_tables_close(
            native_daily,
            artifact_daily,
            keys=("analysis_population", "group_id", "region", "ds"),
        )
        assert zero_days <= {row["ds"] for row in artifact_daily.to_pylist()}
    finally:
        if adopted is None:
            native_pair[1].close()
            con.disconnect()
        else:
            _close_parity_binding(adopted)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.slow
def test_triggered_breakout_summary_stops_at_pinned_cutoff(tmp_path):
    events = _events(n_per_arm=2, trigger_rate=1.0).to_pylist()
    for row in events:
        if row["event"] == "saw_surface":
            row["ts"] = dt.datetime(2024, 1, 3)
    for arm in ("C", "T"):
        for unit in range(2):
            events.append(
                {
                    "user_id": f"{arm}{unit}",
                    "group_id": arm,
                    "ts": dt.datetime(2024, 1, 4),
                    "event": "revenue",
                    "value": 1.0,
                    "experiment_id": "exp",
                }
            )
    table = _with_preassignment_region(pa.Table.from_pylist(events))
    path = tmp_path / "cutoff.yml"
    path.write_text(
        _defs_yaml(end='"2024-01-04T00:00:00"', observation_end='"2024-01-31T00:00:00"')
        .replace(
            "    facts:\n",
            "    properties:\n"
            "      - {name: region, column: region, dtype: string, as_of: pre_exposure}\n"
            "    facts:\n",
        )
        .replace(
            "    plan:\n",
            "    breakouts: [{property: region, source: events}]\n    plan:\n",
        )
    )
    con = ibis.duckdb.connect()
    con.create_table("events", obj=table)
    native_pair = _pinned_experiment(path, con, cutoff_day=5)
    adopted = None
    try:
        with pytest.warns(IncrementWarning):
            native = workflows.breakout_summaries(*native_pair)
        native_daily = native["revenue:region:events:triggered"]["daily_group_summary"]
        native_days = native_daily["ds"].to_pylist()
        assert native_days
        assert max(native_days) <= dt.date(2024, 1, 4)
        from tests.parity_harness.cases import _close_parity_binding, _publish_and_adopt

        adopted = _publish_and_adopt(
            con,
            native_pair,
            kinds=("breakout_dimension", "trigger_population", "trigger_measure_stats"),
        )
        artifact = workflows.breakout_summaries(*adopted)
        artifact_daily = artifact["revenue:region:events:triggered"]["daily_group_summary"]
        assert max(artifact_daily["ds"].to_pylist()) <= dt.date(2024, 1, 4)
        _assert_parity_tables_close(
            native_daily,
            artifact_daily,
            keys=("analysis_population", "group_id", "region", "ds"),
        )
    finally:
        if adopted is None:
            native_pair[1].close()
            con.disconnect()
        else:
            _close_parity_binding(adopted)


def _pinned_experiment(path, con, *, cutoff_day: int = 16) -> tuple[Any, Any]:
    """Definitions pinned to a snapshot whose evidence is complete through `cutoff_day`."""
    cutoff = dt.datetime(2024, 1, cutoff_day, tzinfo=dt.UTC)
    return from_definitions(
        path,
        con,
        experiment_name="exp",
        source_snapshot_evidence=SourceSnapshotEvidence(cutoff, {"events": cutoff}),
    )


def _adopted_cate_experiment(con, native: tuple[Any, Any], kinds) -> tuple[Any, Any]:
    """Publish *native* with the named extensions and reopen the trusted artifact."""
    from increment.artifacts import artifact_context
    from increment.query.artifact_contract import unit_day_artifact_extension_catalog
    from increment.query.session import WarehouseArtifactStore

    context = artifact_context(*native)
    store = WarehouseArtifactStore(con, schema_name="artifacts")
    requests = [
        entry.request
        for entry in unit_day_artifact_extension_catalog(context)
        if entry.request.kind in kinds
    ]
    reference = publish_unit_day_artifact(*native, store, extensions=requests)
    return from_unit_day_artifact(store, reference, expected_context=context)


def _close_experiments(con, *experiments):
    for _, resolver in experiments:
        cast(Any, resolver).close()
    con.disconnect()


@pytest.mark.slow
def test_triggered_cate_uses_native_unit_population(tmp_path):
    from increment.estimators import (
        estimate_cate,
        select_targeting_rule,
        targeting_rule,
        validate_cate,
    )
    from tests.capability_consumers_auxiliary import assert_refusal, assert_support

    events = _events(n_per_arm=300, trigger_rate=0.5, effect=0.6).to_pylist()
    for row in events:
        if row["event"] == "saw_surface":
            row["ts"] = dt.datetime(2024, 1, 3)
    table = _with_preassignment_region(pa.Table.from_pylist(events))
    path = _write_defs(tmp_path)
    path.write_text(
        path.read_text().replace(
            "    facts:\n",
            "    properties:\n"
            "      - {name: region, column: region, dtype: string, as_of: pre_exposure}\n"
            "    facts:\n",
        )
    )
    con = ibis.duckdb.connect()
    con.create_table("events", obj=table)
    native = _pinned_experiment(path, con)
    experiments = [native]
    try:
        from increment.estimation.cate import Covariate
        from increment.query.artifact_contract import ArtifactContractError

        interact = [Covariate(name="region", kind="categorical")]
        estimate = estimate_cate(*native, "revenue", control="C", interact=interact)
        assert_support(
            "triggered_auxiliary_reads",
            "cate_definitions_triggered_population",
            estimate,
        )
        validation = validate_cate(*native, "revenue", control="C", interact=interact, n_groups=3)
        targeting = targeting_rule(*native, "revenue", control="C", interact=interact, fraction=0.5)
        selection = select_targeting_rule(
            *native,
            "revenue",
            control="C",
            interact=interact,
            fractions=[0.5],
            seed=7,
            n_folds=3,
        )
        assert 0 < estimate.n < 400
        assert 0 < estimate.n_treated < 200 and 0 < estimate.n_control < 200
        # Both revenue events fall in the trigger-anchored window; CATE is absolute.
        expected_ate = 2 * np.exp(0.4**2 / 2) * 0.6
        assert estimate.ate == pytest.approx(expected_ate, rel=0.3)
        assert validation.holdout_ate is not None
        assert validation.holdout_ate.value == pytest.approx(expected_ate, rel=0.4)
        assert targeting.fraction == 0.5
        assert targeting.achieved_fraction > 0
        actions = targeting.predict({"region": np.asarray(["north", "south"])})
        assert actions.dtype == np.bool_ and actions.shape == (2,)
        assert selection.selected_fraction == 0.5
        assert selection.rule.fraction == selection.selected_fraction
        assert selection.rule.validation.n_holdout > 0
        adopted = _adopted_cate_experiment(
            con, native, kinds=("trigger_population", "trigger_measure_stats")
        )
        experiments.append(adopted)
        with pytest.raises(ArtifactContractError) as raised:
            estimate_cate(*adopted, "revenue", control="C", interact=interact)
        assert raised.value.code == "artifact.extension.missing"
        assert_refusal(
            "triggered_auxiliary_reads",
            "cate_artifact_missing_extension",
            raised.value,
            stage="read",
        )
    finally:
        _close_experiments(con, *experiments)


@pytest.mark.slow
def test_triggered_cate_observational_artifact_refuses_even_with_covariate_evidence(tmp_path):
    from increment.estimators import (
        estimate_cate,
        select_targeting_rule,
        targeting_rule,
        validate_cate,
    )
    from tests.capability_consumers_auxiliary import assert_refusal, assert_support

    events = _events(n_per_arm=300, trigger_rate=0.5, effect=0.6).to_pylist()
    for row in events:
        if row["event"] == "saw_surface":
            row["ts"] = dt.datetime(2024, 1, 3)
    table = _with_preassignment_region(pa.Table.from_pylist(events))
    expected_triggered_units = len(
        {row["user_id"] for row in table.to_pylist() if row["event"] == "saw_surface"}
    )
    path = _write_defs(tmp_path)
    path.write_text(
        path.read_text()
        .replace(
            "    facts:\n",
            "    properties:\n"
            "      - {name: region, column: region, dtype: string, as_of: pre_exposure}\n"
            "    facts:\n",
        )
        .replace(
            "    plan:\n",
            "    design:\n"
            "      mechanism: observational\n"
            "      covariates:\n"
            "        - {property: region, source: events}\n"
            "    plan:\n",
        )
    )
    con = ibis.duckdb.connect()
    con.create_table("events", obj=table)
    native = _pinned_experiment(path, con)
    experiments = [native]
    try:
        from increment.estimation.cate import Covariate

        adopted = _adopted_cate_experiment(
            con,
            native,
            kinds=("trigger_population", "trigger_measure_stats", "unit_covariate_level"),
        )
        experiments.append(adopted)
        with pytest.raises(InvalidRequestError) as native_refused:
            estimate_cate(
                *native,
                "revenue",
                control="C",
                interact=[Covariate(name="region", kind="categorical")],
            )
        assert_refusal(
            "triggered_auxiliary_reads",
            "cate_definitions_observational_covariates_refused",
            native_refused.value,
            stage="read",
        )
        with pytest.raises(InvalidRequestError) as raised:
            estimate_cate(
                *adopted,
                "revenue",
                control="C",
                interact=[Covariate(name="region", kind="categorical")],
            )
        assert_refusal(
            "triggered_auxiliary_reads",
            "cate_artifact_observational_covariates_refused",
            raised.value,
            stage="read",
        )
        interact = [Covariate(name="region", kind="categorical")]
        native_validation = validate_cate(
            *native, "revenue", control="C", interact=interact, n_groups=3
        )
        assert_support(
            "triggered_auxiliary_reads",
            "cate_definitions_observational_validation_supported",
            native_validation,
        )
        validation = validate_cate(*adopted, "revenue", control="C", interact=interact, n_groups=3)
        assert_support(
            "triggered_auxiliary_reads",
            "cate_artifact_observational_validation_supported",
            validation,
        )
        assert validation.n_train == native_validation.n_train
        assert validation.n_holdout == native_validation.n_holdout
        assert validation.holdout_ate is not None and native_validation.holdout_ate is not None
        for field in ("value", "lb", "ub"):
            assert getattr(validation.holdout_ate, field) == pytest.approx(
                getattr(native_validation.holdout_ate, field)
            )
        native_targeting = targeting_rule(
            *native, "revenue", control="C", interact=interact, fraction=0.5
        )
        assert_support(
            "triggered_auxiliary_reads",
            "cate_definitions_observational_targeting_supported",
            native_targeting,
        )
        targeting = targeting_rule(
            *adopted, "revenue", control="C", interact=interact, fraction=0.5
        )
        assert_support(
            "triggered_auxiliary_reads",
            "cate_artifact_observational_targeting_supported",
            targeting,
        )
        assert targeting.fraction == native_targeting.fraction
        assert targeting.achieved_fraction == pytest.approx(native_targeting.achieved_fraction)
        covariates = {"region": np.asarray(["north", "south"])}
        np.testing.assert_array_equal(
            targeting.predict(covariates), native_targeting.predict(covariates)
        )
        native_selection = select_targeting_rule(
            *native, "revenue", control="C", interact=interact, fractions=[0.5], seed=7, n_folds=3
        )
        assert_support(
            "triggered_auxiliary_reads",
            "cate_definitions_observational_selection_supported",
            native_selection,
        )
        selection = select_targeting_rule(
            *adopted, "revenue", control="C", interact=interact, fractions=[0.5], seed=7, n_folds=3
        )
        assert_support(
            "triggered_auxiliary_reads",
            "cate_artifact_observational_selection_supported",
            selection,
        )
        assert selection.selected_fraction == native_selection.selected_fraction
        assert selection.rule.validation.n_holdout == native_selection.rule.validation.n_holdout
        np.testing.assert_array_equal(
            selection.rule.predict(covariates), native_selection.rule.predict(covariates)
        )
        for consumer_validation in (
            native_validation,
            validation,
            native_targeting.validation,
            targeting.validation,
            native_selection.rule.validation,
            selection.rule.validation,
        ):
            assert consumer_validation is not None
            assert (
                consumer_validation.n_train + consumer_validation.n_holdout
                == expected_triggered_units
            )
        expected_triggered_ate = 2 * np.exp(0.4**2 / 2) * 0.6
        for consumer_validation in (native_validation, validation):
            assert consumer_validation.holdout_ate is not None
            assert consumer_validation.holdout_ate.value == pytest.approx(
                expected_triggered_ate, rel=0.4
            )
    finally:
        _close_experiments(con, *experiments)


def _observational_triggered_analysis(tmp_path):
    # Only triggered treatment units are affected and half the units trigger, so the
    # triggered-population lift is about twice the assigned-population lift.
    table = _with_preassignment_region(_events(n_per_arm=300, trigger_rate=0.5, effect=0.6))
    path = _write_defs(tmp_path)
    path.write_text(
        path.read_text()
        .replace(
            "    facts:\n",
            "    properties:\n"
            "      - {name: region, column: region, dtype: string, as_of: pre_exposure}\n"
            "    facts:\n",
        )
        .replace(
            "    plan:\n",
            "    design:\n"
            "      mechanism: observational\n"
            "      covariates:\n"
            "        - {property: region, source: events}\n"
            "    plan:\n",
        )
    )
    con = ibis.duckdb.connect()
    con.create_table("events", obj=table)
    analysis = from_definitions(
        path,
        con,
        experiment_name="exp",
        source_snapshot_evidence=SourceSnapshotEvidence(
            dt.datetime(2024, 1, 16, tzinfo=dt.UTC),
            {"events": dt.datetime(2024, 1, 16, tzinfo=dt.UTC)},
        ),
    )
    return analysis, con


def _lifts(rows):
    return {(row.method, row.group_id): row.lift.value for row in cast(Any, rows)}


def test_triggered_observational_run_estimates_the_undiluted_triggered_lift(tmp_path):
    (experiment, resolver), con = _observational_triggered_analysis(tmp_path)
    try:
        triggered = view_readout(experiment, resolver, metrics=["revenue"], population="triggered")
        assigned = _lifts(
            view_readout(experiment, resolver, metrics=["revenue"], population="assigned")
        )
        assert {row.analysis_population for row in triggered} == {"triggered"}
        assert set(assigned) == set(_lifts(triggered))
        for key, value in _lifts(triggered).items():
            assert value > 1.4 * assigned[key] > 0
    finally:
        resolver.close()
        con.disconnect()


# Observational triggered parity includes publication and replay of all required extensions.
@pytest.mark.slow
def test_triggered_observational_artifact_matches_the_definitions_readout(tmp_path):
    from tests.parity_harness.cases import _close_parity_binding, _publish_and_adopt

    native, con = _observational_triggered_analysis(tmp_path)
    adopted = None
    try:
        expected = _lifts(view_readout(*native, metrics=["revenue"], population="triggered"))
        adopted = _publish_and_adopt(
            con,
            native,
            kinds=(
                "trigger_population",
                "assignment_counts",
                "trigger_measure_stats",
                "unit_covariate_level",
            ),
        )
        actual = _lifts(view_readout(*adopted, metrics=["revenue"], population="triggered"))
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            assert actual[key] == pytest.approx(value)
    finally:
        if adopted is None:
            native[1].close()
            con.disconnect()
        else:
            _close_parity_binding(adopted)


@pytest.mark.integration
def test_triggered_artifact_cate_checks_the_metric_before_any_query(tmp_path):
    import duckdb
    from packaging.version import Version

    from increment.errors import UnsupportedRequestError
    from increment.estimators import estimate_cate, targeting_rule
    from tests.parity_harness.query_log import disable_query_log, enable_query_log, query_log

    con = ibis.duckdb.connect()
    con.create_table("events", obj=_events(n_per_arm=30, trigger_rate=0.5, effect=0.6))
    native = _pinned_experiment(_write_defs(tmp_path), con)
    experiments = [native]
    try:
        adopted = _adopted_cate_experiment(
            con, native, kinds=("trigger_population", "trigger_measure_stats")
        )
        experiments.append(adopted)
        # A declared decrease objective on the same triggered artifact shape.
        decreasing = tmp_path / "decreasing.yml"
        decreasing.write_text(
            _defs_yaml().replace(
                "    type: mean\n", "    type: mean\n    preferred_direction: decrease\n"
            )
        )
        native_decreasing = _pinned_experiment(decreasing, con)
        experiments.append(native_decreasing)
        adopted_decreasing = _adopted_cate_experiment(
            con, native_decreasing, kinds=("trigger_population", "trigger_measure_stats")
        )
        experiments.append(adopted_decreasing)
        # The query log sees every statement, including the trigger-population check.
        logs_queries = enable_query_log(con)
        # DuckDB's QueryLog first ships in 1.3.0.
        assert logs_queries == (Version(duckdb.__version__) >= Version("1.3.0"))
        try:
            logged = len(query_log(con)) if logs_queries else 0
            with pytest.raises(InvalidRequestError) as raised:
                estimate_cate(*adopted, "orders", interact=[])
            statements = (
                [s for s in query_log(con)[logged:] if "duckdb_logs" not in s]
                if logs_queries
                else []
            )
            assert raised.value.code == "cate.metric_declared_source"
            assert statements == []

            logged = len(query_log(con)) if logs_queries else 0
            with pytest.raises(UnsupportedRequestError) as policy:
                targeting_rule(
                    *adopted_decreasing,
                    "revenue",
                    control="C",
                    interact=[],
                    fraction=0.5,
                )
            policy_statements = (
                [s for s in query_log(con)[logged:] if "duckdb_logs" not in s]
                if logs_queries
                else []
            )
        finally:
            if logs_queries:
                disable_query_log(con)
        assert policy.value.code == "cate.policy.direction"
        assert policy_statements == []
    finally:
        _close_experiments(con, *experiments)


@pytest.mark.slow
def test_triggered_cate_randomized_artifact_without_covariates_preserves_population(tmp_path):
    from collections import Counter

    from increment.estimators import estimate_cate
    from tests.capability_consumers_auxiliary import assert_support

    table = _events(n_per_arm=300, trigger_rate=0.5, effect=0.6)
    counts = Counter(row["group_id"] for row in table.to_pylist() if row["event"] == "saw_surface")
    con = ibis.duckdb.connect()
    con.create_table("events", obj=table)
    native = _pinned_experiment(_write_defs(tmp_path), con)
    experiments = [native]
    try:
        native_result = estimate_cate(*native, "revenue", control="C", interact=[])
        adopted = _adopted_cate_experiment(
            con, native, kinds=("trigger_population", "trigger_measure_stats")
        )
        experiments.append(adopted)
        result = estimate_cate(*adopted, "revenue", control="C", interact=[])
        assert result.n_control == counts["C"]
        assert result.n_treated == counts["T"]
        assert result.n == counts["C"] + counts["T"]
        assert result.ate == pytest.approx(native_result.ate)
        assert result.se == pytest.approx(native_result.se)
        assert_support(
            "triggered_auxiliary_reads",
            "cate_artifact_complete_trigger_evidence",
            result,
        )
    finally:
        _close_experiments(con, *experiments)


@pytest.mark.integration
@pytest.mark.slow
def test_triggered_ratio_breakout_daily_summary_uses_trigger_anchors(tmp_path):
    events = _events(n_per_arm=2, trigger_rate=1.0).to_pylist()
    for row in events:
        if row["event"] == "saw_surface":
            row["ts"] = dt.datetime(2024, 1, 5)
    for arm in ("C", "T"):
        for unit in range(2):
            user = f"{arm}{unit}"
            for day in (9, 10, 11):
                for fact, value in (("revenue", 2.0), ("session", 1.0)):
                    events.append(
                        {
                            "user_id": user,
                            "group_id": arm,
                            "ts": dt.datetime(2024, 1, day),
                            "event": fact,
                            "value": value,
                            "experiment_id": "exp",
                        }
                    )
    table = _with_preassignment_region(pa.Table.from_pylist(events))
    path = _write_defs(tmp_path)
    path.write_text(
        path.read_text()
        .replace(
            "    facts:\n",
            "    properties:\n"
            "      - {name: region, column: region, dtype: string, as_of: pre_exposure}\n"
            "    facts:\n",
        )
        .replace(
            "      - name: saw_surface\n        column: null\n",
            "      - name: saw_surface\n        column: null\n"
            "      - name: session\n        column: null\n",
        )
        .replace(
            "experiments:\n",
            "  - name: revenue_per_session\n"
            "    type: ratio\n"
            "    entity: user_id\n"
            "    numerator: {fact: revenue, aggregation: sum, window_days: 7}\n"
            "    denominator: {fact: session, aggregation: count, window_days: 7}\n"
            "experiments:\n",
        )
        .replace(
            "    plan:\n",
            "    breakouts: [{property: region, source: events}]\n    plan:\n",
        )
        .replace("secondaries: [revenue]", "secondaries: [revenue, revenue_per_session]")
    )
    con = ibis.duckdb.connect()
    con.create_table("events", obj=table)
    native_pair = _pinned_experiment(path, con, cutoff_day=20)
    adopted = None
    try:
        native = workflows.breakout_summaries(*native_pair, metrics=["revenue_per_session"])
        native_daily = native["revenue_per_session:region:events:triggered"]["daily_group_summary"]
        assert {dt.date(2024, 1, day) for day in (9, 10, 11)} <= set(native_daily["ds"].to_pylist())
        from tests.parity_harness.cases import _close_parity_binding, _publish_and_adopt

        adopted = _publish_and_adopt(
            con,
            native_pair,
            kinds=("breakout_dimension", "trigger_population", "trigger_measure_stats"),
        )
        artifact = workflows.breakout_summaries(*adopted, metrics=["revenue_per_session"])
        artifact_daily = artifact["revenue_per_session:region:events:triggered"][
            "daily_group_summary"
        ]
        _assert_parity_tables_close(
            native_daily,
            artifact_daily,
            keys=("analysis_population", "group_id", "region", "ds"),
        )
    finally:
        if adopted is None:
            native_pair[1].close()
            con.disconnect()
        else:
            _close_parity_binding(adopted)


@pytest.mark.slow
def test_triggered_factor_group_and_allocation_preserve_population(tmp_path):
    from increment._dashboard_capture import dashboard_group_data
    from increment.dashboard import DashboardConfig, prepare_dashboard
    from increment.workflows import allocation_history
    from tests.capability_consumers_auxiliary import assert_refusal, assert_support

    events = _events(n_per_arm=300, trigger_rate=0.5, effect=0.6).to_pylist()
    for row in events:
        if row["event"] == "saw_surface":
            row["ts"] += dt.timedelta(days=1)
    table = _with_preassignment_region(pa.Table.from_pylist(events))
    path = _write_defs(tmp_path)
    path.write_text(
        path.read_text()
        .replace(
            "    facts:\n",
            "    properties:\n"
            "      - {name: region, column: region, dtype: string, as_of: pre_exposure}\n"
            "    facts:\n",
        )
        .replace(
            "    plan:\n",
            "    breakouts: [{property: region}]\n    factors: [{property: region}]\n    plan:\n",
        )
    )
    con = ibis.duckdb.connect()
    con.create_table("events", obj=table)
    native = _pinned_experiment(path, con)
    adopted = None
    try:
        factors = workflows.factor_summaries(*native)
        assert_support(
            "triggered_auxiliary_reads", "factor_definitions_triggered_population", factors
        )
        assert {key.rsplit(":", 1)[1] for key in factors} == {"assigned", "triggered"}
        assert all("analysis_population" in table.column_names for table in factors.values())
        assert all(
            set(table["region"].to_pylist()) == {"north", "south"} for table in factors.values()
        )
        assert {
            value
            for table in factors.values()
            for value in table["analysis_population"].to_pylist()
        } == {"assigned", "triggered"}

        declared = metrics(*native)
        assigned = dashboard_group_data(native[1]._binding, metrics=declared)
        triggered = dashboard_group_data(
            native[1]._binding, metrics=declared, population="triggered"
        )
        assert_support("triggered_auxiliary_reads", "dashboard_definitions_population", triggered)
        assert assigned and triggered
        assert {row.analysis_population for row in assigned} == {"assigned"}
        assert {row.analysis_population for row in triggered} == {"triggered"}
        assert all(row.assigned_units is not None and row.assigned_units < 300 for row in triggered)

        assigned_history = allocation_history(*native)
        triggered_history = allocation_history(*native, population="triggered")
        assert_support(
            "triggered_auxiliary_reads", "allocation_definitions_population", triggered_history
        )
        assert "analysis_population" in triggered_history.column_names
        assert set(triggered_history["analysis_population"].to_pylist()) == {"triggered"}
        assert sum(triggered_history["n_daily"].to_pylist()) < sum(
            assigned_history["n_daily"].to_pylist()
        )
        assert set(assigned_history["ds"].to_pylist()) == {dt.date(2024, 1, 2)}
        assert set(triggered_history["ds"].to_pylist()) == {dt.date(2024, 1, 3)}
        from tests.parity_harness.cases import _close_parity_binding, _publish_and_adopt

        adopted = _publish_and_adopt(
            con, native, kinds=("trigger_population", "trigger_measure_stats")
        )
        from increment.query.artifact_contract import ArtifactContractError

        with pytest.raises(ArtifactContractError) as missing:
            _both_populations(*adopted, breakout=True)
        assert_refusal(
            "triggered_auxiliary_reads",
            "breakout_artifact_missing_extension",
            missing.value,
            stage="read",
        )
        with pytest.raises(CapabilityError) as missing_factor:
            workflows.factor_summaries(*adopted)
        assert_refusal(
            "triggered_auxiliary_reads",
            "factor_artifact_missing_extension",
            missing_factor.value,
            stage="read",
        )
        for operation, outcome_id in (
            (
                lambda: prepare_dashboard(
                    *adopted, config=DashboardConfig(expected_allocation={"C": 0.5, "T": 0.5})
                ),
                "dashboard_artifact_refused",
            ),
            (
                lambda: allocation_history(*adopted, population="triggered"),
                "allocation_artifact_refused",
            ),
        ):
            with pytest.raises(CapabilityError) as refused:
                operation()
            expected_code = (
                "evidence.assignment.identity_unavailable"
                if outcome_id == "allocation_artifact_refused"
                else "dashboard.unsupported_experiment"
            )
            assert refused.value.code == expected_code
            assert_refusal("triggered_auxiliary_reads", outcome_id, refused.value, stage="read")
    finally:
        if adopted is None:
            native[1].close()
            con.disconnect()
        else:
            _close_parity_binding(adopted)


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore:metric .* has window_days=None")
def test_sitewide_reports_assigned_impact_for_triggered_experiment(tmp_path):
    from tests.analysis_factory import native_connection

    # Each resolver refuses once its definitions file is rewritten, so each gets its own.
    triggered_path, untriggered_path = tmp_path / "triggered", tmp_path / "untriggered"
    triggered_path.mkdir()
    untriggered_path.mkdir()
    native = _experiment(
        triggered_path,
        _events(n_per_arm=100, trigger_rate=0.2, effect=0.5),
        end="2024-01-15",
        window_days=None,
    )
    untriggered = _experiment(
        untriggered_path,
        _events(n_per_arm=100, trigger_rate=0.2, effect=0.5),
        trigger=None,
        end="2024-01-15",
        window_days=None,
    )
    adopted = None
    try:
        triggered_result = sitewide(*native, "revenue")
        untriggered_result = sitewide(*untriggered, "revenue")
        assert triggered_result.analysis_population == "assigned"
        assert triggered_result.absolute_impact == pytest.approx(untriggered_result.absolute_impact)
        assert triggered_result.relative_impact == pytest.approx(untriggered_result.relative_impact)

        adopted = _adopted_cate_experiment(
            native_connection(native[1]._binding.source), native, kinds=("site_volume",)
        )
        artifact_result = sitewide(*adopted, "revenue")
        assert artifact_result.analysis_population == "assigned"
        assert artifact_result.absolute_impact == pytest.approx(triggered_result.absolute_impact)
        assert artifact_result.relative_impact == pytest.approx(triggered_result.relative_impact)
        from tests.capability_consumers_auxiliary import assert_support

        assert_support(
            "triggered_auxiliary_reads",
            "sitewide_definitions_assigned_supported",
            triggered_result,
        )
        assert_support(
            "triggered_auxiliary_reads",
            "sitewide_artifact_assigned_supported",
            artifact_result,
        )

        triggered_result = sitewide(*native, "revenue", population="triggered")
        assert triggered_result.analysis_population == "triggered"
    finally:
        _close_pairs(adopted, native, untriggered)


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore:metric .* has window_days=None")
def test_sitewide_site_volume_excludes_events_after_the_snapshot_cutoff(tmp_path):
    from tests.analysis_factory import native_connection

    base = _events(n_per_arm=100, trigger_rate=0.2, effect=0.5)
    late = pa.table(
        {
            "user_id": ["visitor"],
            "group_id": [None],
            "ts": pa.array([dt.datetime(2024, 1, 16, 12)], type=base.schema.field("ts").type),
            "event": ["revenue"],
            "value": [1_000.0],
            "experiment_id": [None],
        },
        schema=base.schema,
    )
    with_late = _experiment(
        tmp_path, pa.concat_tables([base, late]), end="2024-01-15", window_days=None
    )
    without_late = _experiment(tmp_path, base, end="2024-01-15", window_days=None)
    adopted = None
    try:
        native = sitewide(*with_late, "revenue")
        reference = sitewide(*without_late, "revenue")
        adopted = _adopted_cate_experiment(
            native_connection(with_late[1]._binding.source), with_late, kinds=("site_volume",)
        )
        artifact = sitewide(*adopted, "revenue")
        assert isinstance(reference, SitewideImpact)
        for result in (native, artifact):
            assert isinstance(result, SitewideImpact)
            assert result.site_total_volume == pytest.approx(reference.site_total_volume)
            assert result.relative_impact == pytest.approx(reference.relative_impact)
    finally:
        _close_pairs(adopted, with_late, without_late)


@pytest.mark.filterwarnings("ignore:metric .* has window_days=None")
def test_triggered_sitewide_requires_an_experiment_end_before_loading(tmp_path, monkeypatch):
    experiment, resolver = _analysis(tmp_path, _events(n_per_arm=10), end=None, window_days=None)
    try:
        source = bound_source(resolver)
        monkeypatch.setattr(
            source,
            "sitewide_evidence",
            lambda *args, **kwargs: pytest.fail("loaded sitewide data"),
        )
        with pytest.raises(CapabilityError) as refused:
            sitewide(experiment, resolver, "revenue", population="triggered")
        assert refused.value.code == "facade.analysis.sitewide_triggered_end_missing"
    finally:
        resolver.close()


def test_sitewide_triggered_population_refuses_before_loading_on_every_ingress():
    from tests.test_constructor_refusal_matrix import (
        _moments_analysis,
        _panel_analysis,
        _summary_analysis,
    )

    analyses = (
        _summary_analysis(),
        _panel_analysis(),
        _moments_analysis(),
        _switchback_panel_analysis(),
    )
    try:
        for experiment, resolver in analyses:
            with pytest.raises(CapabilityError) as refused:
                sitewide(experiment, resolver, "revenue", population="triggered")
            assert refused.value.code in {
                "evidence.operation_unavailable",
                "facade.analysis.contrast_unavailable",
            }
    finally:
        for _, resolver in analyses:
            resolver.close()


def test_triggered_sitewide_seam_keeps_source_specific_refusal():
    import pandas as pd

    experiment, resolver = from_frame(
        pd.DataFrame(
            {
                "user_id": ["c1", "c2", "t1", "t2"],
                "variant": ["control", "control", "treatment", "treatment"],
                "revenue": [1.0, 2.0, 2.0, 3.0],
            }
        ),
        shape="summary",
        unit="user_id",
        group="variant",
        control="control",
        metrics={"revenue": "mean"},
    )
    with pytest.raises(CapabilityError) as raised:
        sitewide(experiment, resolver, "revenue")
    assert raised.value.code == "evidence.operation_unavailable"


def test_sitewide_unknown_population_refuses():

    experiment, resolver = make_binding()
    try:
        with pytest.raises(InvalidRequestError) as raised:
            sitewide(experiment, resolver, "revenue", population="both")  # ty: ignore[invalid-argument-type]
        assert raised.value.code == "facade.analysis.invalid_population"
    finally:
        resolver.close()


@pytest.mark.parametrize("population", ["assigned", "triggered"])
@pytest.mark.parametrize(
    "method_name",
    ("run_daily", "run_daily_lift", "run_asof", "run_asof_lift"),
)
def test_triggered_experiment_day_axis_readouts_retain_population_identity(
    tmp_path, method_name, population
):
    experiment, resolver = _analysis(tmp_path, _events(n_per_arm=100))
    try:
        rows = view_readout(
            experiment,
            resolver,
            _day_axis_scope(method_name, population=population),
            coherence="captured",
        )
        assert rows
        assert {row.analysis_population for row in rows} == {population}
        assert rows.metadata is not None
        assert rows.metadata.scope.populations == (population,)
        assert {cell.analysis_population for cell in rows.metadata.scope.cells} == {population}
        assert rows.metadata.coherence == "captured"
        assert rows.metadata.effective_modes
        assert set(rows.metadata.effective_modes.values()) == {"captured"}
        frame_rows = rows.to_frame(backend="pyarrow").to_pylist()
        assert {row["analysis_population"] for row in frame_rows} == {population}
        from increment.estimation.readout_types import ReadoutResults

        restored = ReadoutResults.model_validate_json(rows.model_dump_json())
        assert {row.analysis_population for row in restored} == {population}
        assert restored.metadata == rows.metadata
        if method_name in ("run_daily_lift", "run_asof_lift"):
            from increment.tables import estimates_to_readout

            assert {row["analysis_population"] for row in estimates_to_readout(rows)} == {
                population
            }
    finally:
        resolver.close()


def test_srm_population_triggered_counts_the_narrowed_population(tmp_path):
    """srm(population='triggered') is a real guardrail: a trigger
    correlated with assignment shows up as an allocation imbalance there
    even when enrollment itself is balanced."""
    from increment.results import SRMResult
    from increment.workflows import srm

    experiment, resolver = _analysis(
        tmp_path,
        _events(trigger_rate=0.2, n_per_arm=500),
        allocation_scheme="independent",
    )
    expected = {"C": 0.5, "T": 0.5}
    assigned = srm(experiment, resolver, expected=expected)
    triggered = srm(experiment, resolver, expected=expected, population="triggered")
    assert isinstance(assigned, SRMResult) and isinstance(triggered, SRMResult)
    assert sum(assigned.observed.values()) == 1000
    assert sum(triggered.observed.values()) < sum(assigned.observed.values())
    assert assigned.grain == triggered.grain == "unit"


def test_triggered_run_does_not_retest_assigned_law_on_selected_counts(tmp_path):
    experiment, resolver = _analysis(
        tmp_path,
        _events(n_per_arm=500, trigger_rate=0.1, treatment_trigger_rate=0.9),
        allocation_scheme="independent",
    )

    results = _both_populations(experiment, resolver)
    cells = [row.as_cells(metadata=results.metadata)[0] for row in results]
    digests_by_population = {
        population: {
            cell.provenance.source_content_digest
            for cell in cells
            if cell.identity.key.analysis_population == population
        }
        for population in ("assigned", "triggered")
    }
    assert all(None not in digests for digests in digests_by_population.values())
    assert digests_by_population["assigned"].isdisjoint(digests_by_population["triggered"])

    scopes = {
        scope.rosters[0].analysis_population: scope
        for scope in results.metadata.scope.by_source.values()
    }
    assert scopes["assigned"].integrity[0].status == "not_rejected"
    assert scopes["assigned"].integrity[0].analysis_population == "assigned"
    (triggered_integrity,) = scopes["triggered"].integrity
    assert triggered_integrity.status == "not_checked_missing_counts"
    assert triggered_integrity.analysis_population == "triggered"
    assert triggered_integrity.observed is None
    assert triggered_integrity.code == "integrity.triggered_population_not_checked"
    rendered = str(results.filter(lambda row: row.analysis_population == "triggered"))
    assert "triggered population" in rendered
    assert "not recorded" not in rendered
    triggered_only = results.filter(lambda row: row.analysis_population == "triggered")
    retained = next(
        scope
        for scope in triggered_only.metadata.scope.by_source.values()
        if scope.rosters[0].analysis_population == "assigned"
    )
    assert retained.integrity[0] == scopes["assigned"].integrity[0]


def _registered_sequential_trigger_fixture(tmp_path, monkeypatch, *, store="auto"):
    import datetime as dt

    from tests.binary_sequential_cases import definitions_yaml, event_rows, unit_rows
    from tests.sequential_cases import registered_native

    units = unit_rows(seed=17, n=500)
    rng = np.random.default_rng(51)
    for unit in units:
        threshold = 0.1 if unit["variant"] == "control" else 0.9
        unit["triggered"] = rng.random() < threshold
    events = event_rows(units)
    trigger_time = dt.datetime(2025, 1, 10, 10, tzinfo=dt.UTC)
    events.extend(
        {
            "user_id": unit["user_id"],
            "ts": trigger_time,
            "event": "saw_surface",
            "experiment_id": None,
            "group_id": None,
        }
        for unit in units
        if unit["triggered"]
    )
    definitions = (
        definitions_yaml("duckdb", "events", plan="      primary: purchase\n")
        .replace(
            "      - {name: buy, column: null}",
            "      - {name: buy, column: null}\n      - {name: saw_surface, column: null}",
        )
        .replace(
            "  - {name: enrollment, fact: enrolled}",
            "  - {name: enrollment, fact: enrolled}\n  - {name: saw_surface, fact: saw_surface}",
        )
        .replace(
            "    allocation: {control: 0.5, treatment: 0.5}",
            "    allocation: {control: 0.5, treatment: 0.5}\n"
            "    allocation_scheme: independent\n    trigger: saw_surface",
        )
    )
    definitions_path = tmp_path / "sequential-trigger.yml"
    definitions_path.write_text(definitions)
    con = ibis.duckdb.connect()
    con.create_table("events", obj=pa.Table.from_pylist(events))
    warehouse_calls = []
    armed = [False]
    for method in ("execute", "to_pyarrow", "create_table"):
        original = getattr(con, method, None)
        if original is not None:

            def guard_query(*args, _method=method, _original=original, **kwargs):
                if armed[0]:
                    warehouse_calls.append(_method)
                    raise AssertionError("run() must not query or materialize after capture")
                return _original(*args, **kwargs)

            monkeypatch.setattr(con, method, guard_query)
    certified = dt.datetime(2025, 1, 31, tzinfo=dt.UTC)
    analysis = registered_native(
        from_definitions(
            definitions_path,
            con,
            experiment_name="exp",
            store=store,
            source_snapshot_evidence=SourceSnapshotEvidence(certified, {"events": certified}),
        )
    )
    return con, analysis, units, warehouse_calls, armed, definitions_path


def _assert_live_assignment_counts_refuse(analysis: tuple[Any, Any]):
    with pytest.raises(InvalidRequestError) as count_refusal:
        workflows.unit_counts(*analysis)
    assert count_refusal.value.code == "query.integrity.mixed_assignment_units"


@pytest.mark.parametrize("store", ["auto", "always"])
def test_registered_sequential_trigger_checks_assigned_integrity_once_per_view(
    tmp_path, monkeypatch, store
):
    import datetime as dt

    from increment.readouts import _sequential_scope
    from tests.sequential_cases import registered_native

    con, native, units, warehouse_calls, armed, definitions_path = (
        _registered_sequential_trigger_fixture(tmp_path, monkeypatch, store=store)
    )
    native_experiment, native_resolver = native
    capture_sequential(
        native_experiment, native_resolver, finalized=True, as_of=dt.date(2025, 1, 12)
    )
    snapshot = sequential_snapshot(native_experiment, native_resolver)
    assert snapshot.triggered is not None
    triggered_history = view_readout(
        native_experiment, native_resolver, View(view="asof", grain="asof", population="triggered")
    )
    assert triggered_history
    assert {row.analysis_population for row in triggered_history} == {"triggered"}
    assert {row.failure_code for row in triggered_history} == {None}
    assert {row.sequential_result.checkpoint.prefix_id for row in triggered_history} == {
        snapshot.triggered.prefix_id
    }
    assert any(
        family.analysis_population == "triggered"
        for family in triggered_history.metadata.scope.families
    )

    assert snapshot.assignment_counts == {"control": 500, "treatment": 500}
    assert snapshot.triggered.assignment_counts is not None
    assert sum(snapshot.triggered.assignment_counts.values()) == sum(
        unit["triggered"] for unit in units
    )
    integrity_calls = []
    original_integrity = _sequential_scope.assignment_integrity

    def counted_integrity(*args, **kwargs):
        integrity_calls.append(kwargs.get("counts", args[1] if len(args) > 1 else None))
        return original_integrity(*args, **kwargs)

    monkeypatch.setattr(_sequential_scope, "assignment_integrity", counted_integrity)
    armed[0] = True
    results = _both_populations(native_experiment, native_resolver)
    repeated_results = _both_populations(native_experiment, native_resolver)

    (scope,) = results.metadata.scope.by_source.values()
    (integrity,) = scope.integrity
    assert warehouse_calls == []
    assert integrity_calls == [snapshot.assignment_counts] * (2 * len(_POPULATION_SCOPES))
    # Triggered counts are not assignment-law evidence: integrity stays assigned.
    assert integrity.analysis_population == "assigned"
    assert integrity.observed == snapshot.assignment_counts
    assert integrity.observed == {"control": 500, "treatment": 500}
    assert repeated_results == results
    by_population = {row.analysis_population: row for row in results}
    assert by_population["triggered"].require_sequential_result().checkpoint.population == (
        "triggered"
    )
    components = {
        (component["kind"], component["population"]) for component in results.source["components"]
    }
    assert {("assignment_counts", "assigned"), ("assignment_counts", "triggered")} <= components
    assert {("sequential_prefix", "assigned"), ("sequential_prefix", "triggered")} <= components
    armed[0] = False
    control = next(unit for unit in units if unit["variant"] == "control")
    changed_at = dt.datetime(2025, 2, 1, tzinfo=dt.UTC)
    con.insert(
        "events",
        obj=[
            {
                "user_id": control["user_id"],
                "ts": dt.datetime(2025, 1, 10, 8, tzinfo=dt.UTC),
                "event": "enrolled",
                "experiment_id": "exp",
                "group_id": "treatment",
            }
        ],
    )
    _assert_live_assignment_counts_refuse(native)
    from increment.query.session import WarehouseArtifactStore

    store = WarehouseArtifactStore(con, schema_name="sequential_integrity")
    with pytest.raises(InvalidRequestError) as publication_refusal:
        publish_unit_day_artifact(native_experiment, native_resolver, store)
    assert publication_refusal.value.code == "query.integrity.mixed_assignment_units"
    with pytest.raises(InvalidRequestError) as recapture_refusal:
        capture_sequential(
            native_experiment, native_resolver, finalized=True, as_of=dt.date(2025, 1, 12)
        )
    assert recapture_refusal.value.code == "query.integrity.mixed_assignment_units"
    experiment, resolver = registered_native(
        from_definitions(
            definitions_path,
            con,
            experiment_name="exp",
            source_snapshot_evidence=SourceSnapshotEvidence(changed_at, {"events": changed_at}),
        )
    )
    try:
        with pytest.raises(InvalidRequestError) as refusal:
            capture_sequential(experiment, resolver, finalized=True, as_of=dt.date(2025, 1, 12))
        assert refusal.value.code == "query.integrity.mixed_assignment_units"
    finally:
        resolver.close()


def test_srm_population_triggered_refuses_on_a_seam_instance():
    import pandas as pd

    from increment.errors import CapabilityError
    from increment.workflows import srm

    df = pd.DataFrame(
        {
            "user_id": ["u1", "u2", "u3", "u4"],
            "variant": ["treatment", "treatment", "control", "control"],
            "revenue": [25.0, 35.0, 22.5, 13.0],
        }
    )
    experiment, resolver = from_frame(
        df,
        shape="summary",
        unit="user_id",
        group="variant",
        control="control",
        metrics={"revenue": "mean"},
    )
    with pytest.raises(CapabilityError) as raised:
        srm(experiment, resolver, population="triggered")
    assert raised.value.code == "evidence.operation_unavailable"
    assert raised.value.context["requested"] == "triggered_counts"


def test_srm_rejects_unknown_population_before_assigned_readout():
    import pandas as pd

    from increment.workflows import srm

    df = pd.DataFrame(
        {
            "user_id": ["u1", "u2", "u3", "u4"],
            "variant": ["treatment", "treatment", "control", "control"],
            "revenue": [25.0, 35.0, 22.5, 13.0],
        }
    )
    experiment, resolver = from_frame(
        df,
        shape="summary",
        unit="user_id",
        group="variant",
        control="control",
        metrics={"revenue": "mean"},
    )
    with pytest.raises(InvalidRequestError) as caught:
        srm(experiment, resolver, population="trigger")  # ty: ignore[invalid-argument-type]
    assert caught.value.code == "facade.analysis.invalid_population"
    assert caught.value.context["population"] == "trigger"


def _defs_yaml_clustered(trigger: str | None = "saw_surface") -> str:
    trigger_line = f"    trigger: {trigger}\n" if trigger else ""
    return f"""
dialect: duckdb
fact_sources:
  - name: events
    sql: SELECT * FROM cluster_trigger_events
    timestamp_column: ts
    entities: [user_id]
    facts:
      - name: revenue
        column: value
      - name: enrolled
        column: null
      - name: saw_surface
        column: null
exposures:
  - name: assignment
    fact: enrolled
  - name: saw_surface
    fact: saw_surface
metrics:
  - name: revenue
    type: mean
    entity: user_id
    fact: revenue
    aggregation: sum
    window_days: 7
experiments:
  - name: exp
    exposure: assignment
{trigger_line}    unit: user_id
    cluster: store_id
    start: 2024-01-01T00:00:00
    control_group: C
    plan:
      secondaries: [revenue]
"""


def _clustered_trigger_events(
    n_stores_per_arm=20,
    units_per_store=5,
    trigger_rate=0.2,
    effect=0.5,
    seed=5,
):
    """Same dilution shape as `_events`, but store-clustered: every row
    also carries a `store_id`, and a store's units share triggered status
    so the population narrowing and the cluster grouping are both live."""

    rng = np.random.default_rng(seed)
    rows: dict[str, list] = {
        "user_id": [],
        "group_id": [],
        "store_id": [],
        "ts": [],
        "event": [],
        "value": [],
        "experiment_id": [],
    }
    enrolled_ts = np.datetime64("2024-01-02T00:00:00")
    revenue_ts = np.datetime64("2024-01-08T00:00:00")
    freshness_ts = np.datetime64("2024-01-09T00:00:00")

    def add(uid, arm, store, event, value, ts):
        rows["user_id"].append(uid)
        rows["group_id"].append(arm)
        rows["store_id"].append(store)
        rows["ts"].append(ts)
        rows["event"].append(event)
        rows["value"].append(value)
        rows["experiment_id"].append("exp")

    for arm in ("C", "T"):
        for s in range(n_stores_per_arm):
            store = f"{arm}{s}"
            store_triggered = rng.random() < trigger_rate
            arm_units_per_store = (
                units_per_store[arm] if isinstance(units_per_store, dict) else units_per_store
            )
            for u in range(arm_units_per_store):
                uid = f"{store}_{u}"
                add(uid, arm, store, "enrolled", 0.0, enrolled_ts)
                if store_triggered:
                    add(uid, arm, store, "saw_surface", 0.0, enrolled_ts)
                base = rng.lognormal(0.0, 0.4)
                lift = effect if (arm == "T" and store_triggered) else 0.0
                add(uid, arm, store, "revenue", base * (1.0 + lift), revenue_ts)
                add(uid, arm, store, "revenue", base * (1.0 + lift), freshness_ts)
    return pa.table(rows)


@pytest.mark.parametrize(
    "method_name",
    ("run_daily", "run_daily_lift", "run_asof", "run_asof_lift"),
)
def test_triggered_clustered_day_axis_keeps_existing_refusal(tmp_path, method_name, monkeypatch):
    from tests.capability_consumers_auxiliary import assert_refusal

    con = ibis.duckdb.connect()
    con.create_table(
        "cluster_trigger_events",
        obj=_clustered_trigger_events(
            n_stores_per_arm=5,
            units_per_store=4,
            trigger_rate=1.0,
        ),
    )
    path = tmp_path / "clustered.yml"
    path.write_text(_defs_yaml_clustered())
    experiment, resolver = from_definitions(
        path,
        con,
        experiment_name="exp",
        source_snapshot_evidence=SourceSnapshotEvidence(
            observation_cutoff_ts=dt.datetime(2024, 1, 16, tzinfo=dt.UTC),
            complete_through_by_feed={"events": dt.datetime(2024, 1, 16, tzinfo=dt.UTC)},
        ),
    )
    try:

        def fail(*args, **kwargs):
            raise AssertionError("cluster refusal performed a warehouse read")

        monkeypatch.setattr(con, "raw_sql", fail)
        monkeypatch.setattr(con, "execute", fail)
        monkeypatch.setattr(con, "to_pyarrow", fail)
        with pytest.raises(CapabilityError) as raised:
            view_readout(experiment, resolver, _day_axis_scope(method_name, population="triggered"))
        assert raised.value.code == "facade.analysis.clustered_day_axis"
        assert raised.value.context == {
            "method": method_name,
            "experiment": "exp",
            "cluster": "store_id",
        }
        assert_refusal(
            "triggered_clustered_day_axis",
            "clustered_outcome_history_refused",
            raised.value,
            stage="read",
        )
    finally:
        cast(Any, resolver).close()
        con.disconnect()


def test_clustered_experiment_with_trigger_narrows_to_the_triggered_population(tmp_path):
    """A clustered experiment routes its triggered readout through the
    source-owned triggered-population operation."""
    from tests.capability_consumers_auxiliary import assert_support

    rate, effect = 0.5, 0.5
    con = ibis.duckdb.connect()
    con.create_table(
        "cluster_trigger_events",
        obj=_clustered_trigger_events(n_stores_per_arm=40, trigger_rate=rate, effect=effect),
    )
    defs_path = tmp_path / "defs.yml"
    defs_path.write_text(_defs_yaml_clustered())
    experiment, resolver = from_definitions(
        defs_path,
        con,
        experiment_name="exp",
        source_snapshot_evidence=SourceSnapshotEvidence(
            observation_cutoff_ts=dt.datetime(2024, 1, 16, tzinfo=dt.UTC),
            complete_through_by_feed={"events": dt.datetime(2024, 1, 16, tzinfo=dt.UTC)},
        ),
    )
    rows = _lift_rows(_both_populations(experiment, resolver))
    assert_support(
        "triggered_clustered_day_axis",
        "clustered_triggered_population_supported",
        rows,
    )
    by_pop = {r.analysis_population: r for r in rows if r.metric == "revenue"}
    assert set(by_pop) == {"assigned", "triggered"}
    assigned, triggered = by_pop["assigned"], by_pop["triggered"]

    # Assigned lift is the effect diluted by the trigger rate; triggered lift
    # recovers it. Equal or reversed values would mean both read the assigned source.
    assert triggered.require_lift().value > assigned.require_lift().value
    assert triggered.require_lift().value == pytest.approx(effect, rel=0.3)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_staggered_cluster_trigger_windows_censor_by_each_member_anchor(tmp_path):
    definitions = _defs_yaml_clustered().replace(
        "    start: 2024-01-01T00:00:00",
        "    start: 2024-01-01T00:00:00\n"
        "    end: 2024-01-01T00:00:00\n"
        "    observation_end: 2024-01-20T00:00:00",
    )
    path = tmp_path / "staggered-clusters.yml"
    path.write_text(definitions)
    rows = []
    for arm in ("C", "T"):
        for timing, trigger_day, revenue_day, value in (
            ("early", 2, 3, 1.0),
            ("late", 8, 9, 2.0),
        ):
            unit_id = f"{arm}-{timing}"
            cluster_id = f"{arm}-store"
            rows.extend(
                [
                    {
                        "user_id": unit_id,
                        "group_id": arm,
                        "store_id": cluster_id,
                        "event": "enrolled",
                        "ts": np.datetime64("2024-01-01T00:00:00"),
                        "value": 0.0,
                        "experiment_id": "exp",
                    },
                    {
                        "user_id": unit_id,
                        "group_id": arm,
                        "store_id": cluster_id,
                        "event": "saw_surface",
                        "ts": np.datetime64(f"2024-01-{trigger_day:02d}T00:00:00"),
                        "value": 0.0,
                        "experiment_id": "exp",
                    },
                    {
                        "user_id": unit_id,
                        "group_id": arm,
                        "store_id": cluster_id,
                        "event": "revenue",
                        "ts": np.datetime64(f"2024-01-{revenue_day:02d}T00:00:00"),
                        "value": value,
                        "experiment_id": "exp",
                    },
                ]
            )
    con = ibis.duckdb.connect()
    con.create_table("cluster_trigger_events", obj=pa.Table.from_pylist(rows))
    experiment, resolver = from_definitions(
        path,
        con,
        experiment_name="exp",
        source_snapshot_evidence=SourceSnapshotEvidence(
            dt.datetime(2024, 1, 12, tzinfo=dt.UTC),
            {"events": dt.datetime(2024, 1, 12, tzinfo=dt.UTC)},
        ),
    )
    try:
        with pytest.warns(IncrementWarning):
            frame = _unit_rows(
                bound_source(resolver), metrics(experiment, resolver)[0], population="triggered"
            ).to_pylist()
        assert {row["unit_id"] for row in frame} == {"C-early", "T-early"}
        assert {row["cluster_id"] for row in frame} == {"C-store", "T-store"}
    finally:
        cast(Any, resolver).close()
        con.disconnect()


def test_triggered_asof_uses_per_unit_entry_and_maturity_without_future_members(
    tmp_path,
):
    rows = []
    trigger_days = {
        "C-early": 2,
        "C-late": 8,
        "T-early": 5,
        "T-late": 8,
    }
    for unit, trigger_day in trigger_days.items():
        arm = unit[0]
        rows.extend(
            [
                {
                    "user_id": unit,
                    "group_id": arm,
                    "ts": np.datetime64("2024-01-01T00:00:00"),
                    "event": "enrolled",
                    "value": 0.0,
                    "experiment_id": "exp",
                },
                {
                    "user_id": unit,
                    "group_id": arm,
                    "ts": np.datetime64(f"2024-01-{trigger_day:02d}T00:00:00"),
                    "event": "saw_surface",
                    "value": 0.0,
                    "experiment_id": "exp",
                },
                {
                    "user_id": unit,
                    "group_id": arm,
                    "ts": np.datetime64(f"2024-01-{trigger_day + 1:02d}T00:00:00"),
                    "event": "revenue",
                    "value": 1.0 if arm == "C" else 2.0,
                    "experiment_id": "exp",
                },
                {
                    "user_id": unit,
                    "group_id": arm,
                    "ts": np.datetime64("2024-01-16T00:00:00"),
                    "event": "revenue",
                    "value": 0.0,
                    "experiment_id": "exp",
                },
            ]
        )
    experiment, resolver = _analysis(tmp_path, pa.Table.from_pylist(rows))
    try:
        asof = view_readout(
            experiment,
            resolver,
            View(view="asof", grain="asof", values=True, population="triggered"),
        )
        by_day_arm = {(row.ds.isoformat(), row.group_id): row for row in asof}
        assert by_day_arm[("2024-01-04", "C")].n == 1
        assert by_day_arm[("2024-01-04", "T")].n == 0
        assert by_day_arm[("2024-01-05", "T")].n == 1
        assert by_day_arm[("2024-01-07", "T")].n == 1
        assert by_day_arm[("2024-01-08", "C")].n == 2
        assert by_day_arm[("2024-01-08", "T")].n == 2

        completed = view_readout(
            experiment,
            resolver,
            View(
                view="asof",
                grain="asof",
                values=True,
                completion_policy=True,
                population="triggered",
            ),
        )
        mature = {(row.ds.isoformat(), row.group_id): row.n for row in completed}
        assert mature[("2024-01-14", "C")] == 1
        assert mature[("2024-01-14", "T")] == 1
        assert mature[("2024-01-15", "C")] == 2
        assert mature[("2024-01-15", "T")] == 2

        lift = view_readout(
            experiment, resolver, View(view="asof", grain="asof", population="triggered")
        )
        early_treatment = [
            row for row in lift if row.ds.isoformat() == "2024-01-04" and row.group_id == "T"
        ]
        assert early_treatment
        assert all(row.lift is None and row.unavailable == "few_units" for row in early_treatment)
        assert {row.failure_code for row in early_treatment} == {"readout.cell.missing_arm"}
        assert {row.sampling_reason_code for row in early_treatment} == {"readout.cell.missing_arm"}
        failed_cells = [
            cell
            for cell in lift.metadata.cells
            if cell.cell.group_id == "T" and cell.failure is not None
        ]
        assert failed_cells
        assert {cell.failure.code for cell in failed_cells} == {
            "readout.cell.missing_arm",
            "readout.cell.missing_metric_observations",
        }
        frame = lift.to_frame(backend="pyarrow").to_pylist()
        early_rows = [
            row
            for row in frame
            if row["group_id"] == "T" and row["failure_code"] == "readout.cell.missing_arm"
        ]
        assert early_rows
        from increment.estimation.readout_types import ReadoutResults

        restored = ReadoutResults.model_validate_json(lift.model_dump_json())
        assert {
            cell.failure.code
            for cell in restored.metadata.cells
            if cell.cell.group_id == "T" and cell.failure is not None
        } == {
            "readout.cell.missing_arm",
            "readout.cell.missing_metric_observations",
        }

    finally:
        resolver.close()


@pytest.mark.parametrize(
    "method_name",
    ("run_daily", "run_daily_lift", "run_asof", "run_asof_lift"),
)
def test_triggered_day_axis_emits_typed_cells_without_eligible_trigger_rows(tmp_path, method_name):
    events = _events(n_per_arm=2).to_pylist()
    for row in events:
        if row["event"] == "saw_surface":
            row["ts"] = dt.datetime(2024, 1, 17)
    experiment, resolver = _analysis(tmp_path, pa.Table.from_pylist(events))
    try:
        rows = view_readout(
            experiment, resolver, _day_axis_scope(method_name, population="triggered")
        )
        assert rows
        assert rows.metadata is not None
        assert rows.metadata.scope.populations == ("triggered",)
        assert {row.analysis_population for row in rows} == {"triggered"}
        assert {row.ds for row in rows} == {dt.date(2024, 1, day) for day in range(1, 16)}
        assert {row.group_id for row in rows} == {"C", "T"}
        if method_name.endswith("_lift"):
            codes = {cell.failure.code for cell in rows.metadata.cells if cell.failure is not None}
            assert codes <= {
                "readout.cell.missing_arm",
                "readout.cell.missing_metric_observations",
            }
            assert "readout.cell.missing_arm" in codes
            assert all(row.failure_code in codes for row in rows if row.failure_code)
        else:
            assert all(row.value is None and row.n == 0 for row in rows)
            assert all(row.decision_scope_complete is False for row in rows)
    finally:
        resolver.close()


@pytest.mark.parametrize("method_name", ("run_asof", "run_asof_lift"))
def test_completed_triggered_windows_emit_cells_when_no_units_are_mature(tmp_path, method_name):
    events = _events(n_per_arm=2).to_pylist()
    for row in events:
        if row["event"] == "saw_surface":
            row["ts"] = dt.datetime(2024, 1, 15)
    experiment, resolver = _analysis(tmp_path, pa.Table.from_pylist(events))
    try:
        rows = view_readout(
            experiment,
            resolver,
            _day_axis_scope(method_name, population="triggered", completed_windows_only=True),
        )
        assert rows
        assert rows.metadata.scope.populations == ("triggered",)
        assert {row.analysis_population for row in rows} == {"triggered"}
        assert {row.ds for row in rows} == {dt.date(2024, 1, day) for day in range(1, 16)}
        assert {row.group_id for row in rows} == {"C", "T"}
        if method_name.endswith("_lift"):
            codes = {cell.failure.code for cell in rows.metadata.cells if cell.failure is not None}
            assert codes <= {
                "readout.cell.missing_arm",
                "readout.cell.missing_metric_observations",
            }
            assert "readout.cell.missing_arm" in codes
            assert all(row.failure_code in codes for row in rows if row.failure_code)
        else:
            assert all(row.value is None and row.n == 0 for row in rows)
            assert all(row.decision_scope_complete is False for row in rows)
    finally:
        resolver.close()


def test_triggered_dimension_fills_missing_arm_within_each_segment(tmp_path):
    definitions = (
        _defs_yaml()
        .replace(
            "        column: null\nexposures:",
            "        column: null\n"
            "    properties:\n"
            "      - name: country\n"
            "        column: country\n"
            "        as_of: static\n"
            "exposures:",
        )
        .replace(
            "    plan:\n      secondaries: [revenue]",
            "    breakouts:\n"
            "      - {property: country, source: events}\n"
            "    plan:\n"
            "      secondaries: [revenue]",
        )
    )
    path = tmp_path / "country-trigger.yml"
    path.write_text(definitions)
    rows = []
    for unit, arm, country, trigger_day in (
        ("C-US", "C", "US", 2),
        ("C-CA", "C", "CA", 2),
        ("T-US", "T", "US", 2),
        ("T-CA", "T", "CA", 8),
    ):
        for event, day, value in (
            ("enrolled", 1, 0.0),
            ("saw_surface", trigger_day, 0.0),
            ("revenue", trigger_day + 1, 3.0 if arm == "C" else 6.0),
            ("revenue", 16, 0.0),
        ):
            rows.append(
                {
                    "user_id": unit,
                    "group_id": arm,
                    "country": country,
                    "ts": np.datetime64(f"2024-01-{day:02d}T00:00:00"),
                    "event": event,
                    "value": value,
                    "experiment_id": "exp",
                }
            )
    con = ibis.duckdb.connect()
    con.create_table("events", obj=pa.Table.from_pylist(rows))
    experiment, resolver = from_definitions(
        path,
        con,
        experiment_name="exp",
        source_snapshot_evidence=SourceSnapshotEvidence(
            dt.datetime(2024, 1, 16, tzinfo=dt.UTC),
            {"events": dt.datetime(2024, 1, 16, tzinfo=dt.UTC)},
        ),
    )
    try:
        estimates = view_readout(
            experiment,
            resolver,
            View(
                view="asof",
                grain="asof",
                segment=BreakoutIdentity("country", None),
                population="triggered",
            ),
        )
        california_treatment = [
            row
            for row in estimates
            if row.ds == dt.date(2024, 1, 3) and row.group_id == "T" and row.dimension_value == "CA"
        ]
        assert california_treatment
        assert {row.failure_code for row in california_treatment} == {"readout.cell.missing_arm"}
        assert all(
            row.sampling_reason_code == "readout.cell.missing_arm" for row in california_treatment
        )
    finally:
        cast(Any, resolver).close()
        con.disconnect()


def _country_analysis(
    tmp_path,
    unit_specs,
    *,
    cutoff_day=16,
    observation_end=None,
    end=None,
    view_correction=None,
    vary_outcome=False,
    second_source=False,
    conversion=False,
    retention=False,
):
    definitions = (
        _defs_yaml(end=end, observation_end=observation_end)
        .replace(
            "        column: null\nexposures:",
            "        column: null\n"
            "    properties:\n"
            "      - name: country\n"
            "        column: country\n"
            "        as_of: static\n"
            "exposures:",
        )
        .replace(
            "    plan:\n      secondaries: [revenue]",
            "    breakouts:\n"
            "      - {property: country, source: events}\n"
            "    plan:\n"
            "      secondaries: [revenue]",
        )
    )
    if second_source:
        definitions = definitions.replace(
            "exposures:\n",
            "  - name: events_secondary\n"
            "    sql: SELECT * FROM events\n"
            "    timestamp_column: ts\n"
            "    entities: [user_id]\n"
            "    facts: []\n"
            "    properties:\n"
            "      - name: country\n"
            "        column: country\n"
            "        as_of: static\n"
            "exposures:\n",
        ).replace(
            "      - {property: country, source: events}\n",
            "      - {property: country, source: events}\n"
            "      - {property: country, source: events_secondary}\n",
        )
    if view_correction is not None:
        definitions = definitions.replace(
            "    plan:\n      secondaries: [revenue]",
            f"    plan:\n      view_multiplicity: {{correction: {view_correction}}}\n"
            "      secondaries: [revenue]",
        )
    if conversion:
        definitions = definitions.replace(
            "experiments:\n",
            "  - name: conversion\n"
            "    type: conversion\n"
            "    entity: user_id\n"
            "    fact: revenue\n"
            "    window_days: 7\n"
            "experiments:\n",
        )
        definitions = definitions.replace(
            "secondaries: [revenue]", "secondaries: [revenue, conversion]"
        )
    if retention:
        definitions = definitions.replace(
            "experiments:\n",
            "  - name: retention\n"
            "    type: retention\n"
            "    entity: user_id\n"
            "    fact: revenue\n"
            "    threshold_days: [0, 7]\n"
            "experiments:\n",
        )
        definitions = definitions.replace(
            "secondaries: [revenue]", "secondaries: [revenue, retention]"
        )
    path = tmp_path / "country-trigger.yml"
    path.write_text(definitions)
    rows = []
    for unit, arm, country, trigger_day in unit_specs:
        value = 3.0 if arm == "C" else 6.0
        if vary_outcome and unit.rsplit("-", 1)[-1].isdigit():
            value += 0.25 * int(unit.rsplit("-", 1)[-1])
        for event, day, event_value in (
            ("enrolled", 1, 0.0),
            ("saw_surface", trigger_day, 0.0),
            ("revenue", trigger_day + 1, value),
            ("revenue", cutoff_day, 0.0),
        ):
            rows.append(
                {
                    "user_id": unit,
                    "group_id": arm,
                    "country": country,
                    "ts": np.datetime64(f"2024-01-{day:02d}T00:00:00"),
                    "event": event,
                    "value": event_value,
                    "experiment_id": "exp",
                }
            )
    con = ibis.duckdb.connect()
    con.create_table("events", obj=pa.Table.from_pylist(rows))
    analysis = from_definitions(
        path,
        con,
        experiment_name="exp",
        source_snapshot_evidence=SourceSnapshotEvidence(
            dt.datetime(2024, 1, cutoff_day, tzinfo=dt.UTC),
            {
                "events": dt.datetime(2024, 1, cutoff_day, tzinfo=dt.UTC),
                **(
                    {"events_secondary": dt.datetime(2024, 1, cutoff_day, tzinfo=dt.UTC)}
                    if second_source
                    else {}
                ),
            },
        ),
    )
    return analysis, con


def test_triggered_dimension_includes_assigned_segments_with_no_eligible_members(tmp_path):
    (experiment, resolver), con = _country_analysis(
        tmp_path,
        (
            ("C-US", "C", "US", 2),
            ("T-US", "T", "US", 2),
            ("C-CA", "C", "CA", 17),
            ("T-CA", "T", "CA", 17),
        ),
    )
    try:
        values = view_readout(
            experiment,
            resolver,
            View(
                view="daily",
                grain="daily",
                values=True,
                segment=BreakoutIdentity("country", None),
                population="triggered",
            ),
        )
        california = [row for row in values if row.dimension_value == "CA"]
        assert california
        assert all(row.value is None and row.n == 0 for row in california)
        lifts = view_readout(
            experiment,
            resolver,
            View(
                view="daily",
                grain="daily",
                segment=BreakoutIdentity("country", None),
                population="triggered",
            ),
        )
        california_lifts = [row for row in lifts if row.dimension_value == "CA"]
        assert california_lifts
        assert all(row.failure_code == "readout.cell.missing_arm" for row in california_lifts)
    finally:
        resolver.close()
        con.disconnect()


def test_empty_triggered_segment_rows_are_scoped_to_each_breakout_source(tmp_path):
    (experiment, resolver), con = _country_analysis(
        tmp_path,
        (("C-US", "C", "US", 17), ("T-US", "T", "US", 17)),
        second_source=True,
    )
    try:
        rows = view_readout(
            experiment,
            resolver,
            View(
                view="asof",
                grain="asof",
                segment=BreakoutIdentity("country", None),
                population="triggered",
            ),
        )
        us_rows = [row for row in rows if row.dimension_value == "US"]
        assert us_rows
        assert {row.source for row in us_rows} == {"events", "events_secondary"}
    finally:
        resolver.close()
        con.disconnect()


def test_triggered_asof_empty_segment_keeps_bonferroni_family_size(tmp_path):
    one_segment = (
        *((f"C-US-{i}", "C", "US", 2) for i in range(8)),
        *((f"T-US-{i}", "T", "US", 2) for i in range(8)),
    )
    two_segment = (
        *one_segment,
        ("C-CA", "C", "CA", 17),
        ("T-CA", "T", "CA", 17),
    )
    two_path = tmp_path / "two-segments"
    one_path = tmp_path / "one-segment"
    two_path.mkdir()
    one_path.mkdir()
    (two_experiment, two_resolver), two_con = _country_analysis(
        two_path, two_segment, view_correction="bonferroni", vary_outcome=True
    )
    (one_experiment, one_resolver), one_con = _country_analysis(
        one_path, one_segment, view_correction="bonferroni", vary_outcome=True
    )
    try:
        two_rows = view_readout(
            two_experiment,
            two_resolver,
            View(
                view="asof",
                grain="asof",
                segment=BreakoutIdentity("country", None),
                population="triggered",
            ),
        )
        one_rows = view_readout(
            one_experiment,
            one_resolver,
            View(
                view="asof",
                grain="asof",
                segment=BreakoutIdentity("country", None),
                population="triggered",
            ),
        )
        two_us = next(
            row
            for row in two_rows
            if row.ds == dt.date(2024, 1, 4) and row.group_id == "T" and row.dimension_value == "US"
        )
        one_us = next(
            row
            for row in one_rows
            if row.ds == dt.date(2024, 1, 4) and row.group_id == "T" and row.dimension_value == "US"
        )
        assert two_us.require_lift().alpha == pytest.approx(one_us.require_lift().alpha / 2)
        assert (
            two_us.require_lift().value,
            two_us.n_treat,
            two_us.n_control,
            two_us.alternative,
            two_us.null_lift,
            two_us.policy_name,
        ) == (
            one_us.require_lift().value,
            one_us.n_treat,
            one_us.n_control,
            one_us.alternative,
            one_us.null_lift,
            one_us.policy_name,
        )
    finally:
        two_resolver.close()
        one_resolver.close()
        two_con.disconnect()
        one_con.disconnect()


def test_triggered_daily_primary_keeps_full_treatment_roster_alpha_when_arm_is_empty(
    tmp_path,
):
    definitions = _defs_yaml().replace(
        "    plan:\n      secondaries: [revenue]",
        "    plan:\n      primary: revenue\n      alternative: greater",
    )
    path = tmp_path / "three-arm.yml"
    path.write_text(definitions)
    events = []
    for group in ("C", "T1", "T2"):
        for index in range(40):
            user_id = f"{group}-{index}"
            events.extend(
                (
                    {
                        "user_id": user_id,
                        "group_id": group,
                        "ts": dt.datetime(2024, 1, 1),
                        "event": "enrolled",
                        "value": 0.0,
                        "experiment_id": "exp",
                    },
                    {
                        "user_id": user_id,
                        "group_id": group,
                        "ts": dt.datetime(2024, 1, 2),
                        "event": "saw_surface",
                        "value": 0.0,
                        "experiment_id": "exp",
                    },
                )
            )
            if group != "T2":
                value = (7.0 if index % 2 == 0 else 9.0) + (0.4 if group == "T1" else 0.0)
                events.append(
                    {
                        "user_id": user_id,
                        "group_id": group,
                        "ts": dt.datetime(2024, 1, 3),
                        "event": "revenue",
                        "value": value,
                        "experiment_id": "exp",
                    }
                )
    con = ibis.duckdb.connect()
    con.create_table("events", obj=pa.Table.from_pylist(events))
    cutoff = dt.datetime(2024, 1, 5, tzinfo=dt.UTC)
    experiment, resolver = from_definitions(
        path,
        con,
        experiment_name="exp",
        source_snapshot_evidence=SourceSnapshotEvidence(
            cutoff,
            {"events": cutoff},
        ),
    )
    try:
        rows = view_readout(
            experiment, resolver, View(view="daily", grain="daily", population="triggered")
        )
        treatment = next(
            row for row in rows if row.ds == dt.date(2024, 1, 3) and row.group_id == "T1"
        )
        assert treatment.unavailable is None, treatment.model_dump()
        lift = treatment.require_lift()
        assert lift.log_mean is not None and lift.log_se is not None
        from scipy.stats import norm as _norm

        p_value = float(_norm.sf(lift.log_mean / lift.log_se))
        assert lift.alpha is not None
        assert lift.alpha == pytest.approx(0.05)
        assert lift.alpha / 2.0 == pytest.approx(0.025)
        assert 0.025 < p_value < 0.05
    finally:
        cast(Any, resolver).close()
        con.disconnect()


def test_triggered_asof_empty_dimension_with_unbounded_retention_uses_asof_roster(
    tmp_path,
):
    from increment.semantics.models import RetentionMetric

    (experiment, resolver), con = _country_analysis(
        tmp_path,
        (
            ("C-US", "C", "US", 17),
            ("T-US", "T", "US", 17),
            ("C-CA", "C", "CA", 17),
            ("T-CA", "T", "CA", 17),
        ),
        cutoff_day=4,
    )
    retention = RetentionMetric(
        name="retention", entity="user_id", fact="revenue", threshold_days=7
    )
    try:
        rows = view_readout(
            experiment,
            resolver,
            View(
                view="asof",
                grain="asof",
                values=True,
                segment=BreakoutIdentity("country", None),
                population="triggered",
            ),
            metrics=[retention],
        )
        assert rows
        assert {row.dimension_value for row in rows} == {"US", "CA"}
        assert all(row.value is None and row.n == 0 for row in rows)
    finally:
        resolver.close()
        con.disconnect()


def test_triggered_empty_retention_cohort_cell_keeps_cohort_basis(tmp_path):
    from increment.semantics.models import RetentionMetric

    (experiment, resolver), con = _country_analysis(
        tmp_path,
        (("C-US", "C", "US", 17), ("T-US", "T", "US", 17)),
        cutoff_day=4,
        retention=True,
    )
    retention = RetentionMetric(
        name="retention", entity="user_id", fact="revenue", threshold_days=(0, 7)
    )
    try:
        rows = view_readout(
            experiment,
            resolver,
            View(
                view="daily",
                grain="daily",
                segment=BreakoutIdentity("country", None),
                population="triggered",
            ),
            metrics=[retention],
        )
        assert rows
        assert all(row.ds_basis == "cohort" for row in rows)
        assert all(row.failure_code == "readout.cell.missing_arm" for row in rows)
    finally:
        resolver.close()
        con.disconnect()


def test_triggered_roster_uses_only_the_evidence_breakout_source():
    from types import SimpleNamespace

    from increment._day_axis import _assigned_segment_roster
    from increment.semantics.models import Breakout

    breakouts = (
        Breakout(property="country", source="first"),
        Breakout(property="country", source="second"),
    )
    calls = []

    class Source:
        def assigned_breakout_values(self, breakout, *, source_name=None):
            calls.append((breakout.source, source_name))
            if breakout.source == source_name:
                return {"first": ("US",), "second": ("CA",)}[breakout.source]
            return ()

    roster = _assigned_segment_roster(
        cast(Any, Source()),
        "country",
        cast(Any, SimpleNamespace(breakouts=breakouts)),
        "first",
    )
    assert roster == ["US"]
    assert calls == [("first", "first"), ("second", "first")]


def test_triggered_empty_dimension_respects_declared_observation_horizon(tmp_path):
    (experiment, resolver), con = _country_analysis(
        tmp_path,
        (("C-US", "C", "US", 17), ("T-US", "T", "US", 17)),
        observation_end='"2024-01-04"',
        end='"2024-01-04"',
    )
    try:
        rows = view_readout(
            experiment,
            resolver,
            View(
                view="daily",
                grain="daily",
                values=True,
                segment=BreakoutIdentity("country", None),
                population="triggered",
            ),
        )
        assert {row.ds for row in rows} == {dt.date(2024, 1, day) for day in range(1, 5)}
        assert {row.dimension_value for row in rows} == {"US"}
    finally:
        resolver.close()
        con.disconnect()


@pytest.mark.slow
def test_triggered_empty_dimensioned_slice_retains_assigned_segment_roster(tmp_path):
    (experiment, resolver), con = _country_analysis(
        tmp_path,
        (
            ("C-US", "C", "US", 17),
            ("T-US", "T", "US", 17),
            ("C-CA", "C", "CA", 17),
            ("T-CA", "T", "CA", 17),
        ),
    )
    try:
        for method_name in ("run_daily", "run_daily_lift"):
            rows = view_readout(
                experiment,
                resolver,
                _day_axis_scope(method_name, population="triggered", dimension="country"),
            )
            assert rows
            assert {row.dimension_value for row in rows} == {"US", "CA"}
            assert {row.analysis_population for row in rows} == {"triggered"}
        lifts = view_readout(
            experiment,
            resolver,
            _day_axis_scope("run_daily_lift", population="triggered", dimension="country"),
        )
        assert not lifts.metadata.scope.families
        assert all(
            row.family_q is None and row.family_axes is None and row.family_guarantee is None
            for row in lifts
        )
    finally:
        resolver.close()
        con.disconnect()


@pytest.mark.slow
def test_triggered_early_look_roster_keeps_null_and_literal_sentinel_native_and_artifact(
    tmp_path,
):
    from tests.parity_harness.cases import _close_parity_binding, _publish_and_adopt

    native, con = _country_analysis(
        tmp_path,
        (
            ("C-literal", "C", "__null__", 17),
            ("T-literal", "T", "__null__", 17),
            ("C-null", "C", None, 17),
            ("T-null", "T", None, 17),
        ),
    )
    scope = _day_axis_scope("run_daily", population="triggered", dimension="country")
    adopted = None
    try:
        native_rows = view_readout(native[0], native[1], scope)
        adopted = _publish_and_adopt(
            con,
            native,
            kinds=(
                "breakout_dimension",
                "trigger_population",
                "assignment_counts",
                "trigger_measure_stats",
            ),
        )
        expected = {"__null__", "\\__null__"}
        for rows in (native_rows, view_readout(*adopted, scope)):
            assert rows
            assert {row.dimension_value for row in rows} == expected
    finally:
        if adopted is not None:
            _close_parity_binding(adopted)
        else:
            native[1].close()
        con.disconnect()


def test_triggered_lift_marks_treatment_when_control_segment_is_unavailable(tmp_path):
    (experiment, resolver), con = _country_analysis(
        tmp_path,
        (
            ("C-US", "C", "US", 2),
            ("T-US", "T", "US", 2),
            ("C-CA", "C", "CA", 17),
            ("T-CA-1", "T", "CA", 2),
            ("T-CA-2", "T", "CA", 2),
        ),
    )
    try:
        estimates = view_readout(
            experiment,
            resolver,
            View(
                view="daily",
                grain="daily",
                segment=BreakoutIdentity("country", None),
                population="triggered",
            ),
        )
        treatment = [
            row
            for row in estimates
            if row.ds == dt.date(2024, 1, 3) and row.group_id == "T" and row.dimension_value == "CA"
        ]
        assert treatment
        assert all(row.lift is None and row.unavailable == "no_control_arm" for row in treatment)
        assert {row.failure_code for row in treatment} == {"readout.cell.missing_arm"}
        assert {row.sampling_reason_code for row in treatment} == {"readout.cell.missing_arm"}
        assert all(row.decision_scope_complete is False for row in treatment)
        assert {row.decision_scope_reason_code for row in treatment} == {
            "readout.scope.decision_incomplete"
        }
        assert all(
            row.decision_scope_reason_context == {"reason": "triggered_cell_unavailable"}
            for row in treatment
        )
        cell = next(
            cell
            for cell in estimates.metadata.cells
            if cell.cell.group_id == "T"
            and cell.cell.ds == dt.date(2024, 1, 3)
            and cell.cell.dimension_value == "CA"
        )
        assert cell.failure.code == "readout.cell.missing_arm"
        from increment.estimation.readout_types import ReadoutResults

        restored = ReadoutResults.model_validate_json(estimates.model_dump_json())
        restored_cell = next(
            cell
            for cell in restored.metadata.cells
            if cell.cell.group_id == "T"
            and cell.cell.ds == dt.date(2024, 1, 3)
            and cell.cell.dimension_value == "CA"
        )
        assert restored_cell.failure == cell.failure
        from increment._interpretation import interpret_readout, readout_evidence_columns

        # The control arm is missing; the interpretation must not claim the treatment arm is.
        hidden = estimates.filter(lambda row: False)
        interpretation = interpret_readout(hidden, hidden.metadata)
        messages = [
            item.failure_message
            for group in interpretation.groups
            for item in group.source_cells
            if item.key.group_id == "T"
            and item.key.ds == dt.date(2024, 1, 3)
            and item.key.dimension_value == "CA"
        ]
        assert messages
        assert all("requested arm T" not in (message or "") for message in messages)
        assert all((message or "").startswith("readout.cell.missing_arm") for message in messages)
        visible = treatment[0]
        columns = readout_evidence_columns(
            interpret_readout(estimates, estimates.metadata), visible
        )
        assert "requested arm T" not in str(columns.get("failure_message"))
    finally:
        resolver.close()
        con.disconnect()


def test_triggered_missing_lift_rows_use_each_groups_observed_count(tmp_path):
    (experiment, resolver), con = _country_analysis(
        tmp_path,
        (
            ("C-US", "C", "US", 2),
            ("C-US-2", "C", "US", 2),
            ("T-US", "T", "US", 17),
        ),
        cutoff_day=4,
    )
    try:
        estimates = view_readout(
            experiment,
            resolver,
            View(
                view="daily",
                grain="daily",
                segment=BreakoutIdentity("country", None),
                population="triggered",
            ),
        )
        assert all(
            row.failure_code is None
            for row in estimates
            if row.group_id == "C" and row.ds == dt.date(2024, 1, 3) and row.dimension_value == "US"
        )
        control_cells = [
            cell
            for cell in estimates.metadata.cells
            if cell.cell.group_id == "C" and cell.cell.ds == dt.date(2024, 1, 3)
        ]
        assert all(cell.failure is None for cell in control_cells)
    finally:
        resolver.close()
        con.disconnect()


def test_triggered_empty_conversion_rows_are_typed_before_estimation(tmp_path):
    from increment.semantics.models import ConversionMetric

    (experiment, resolver), con = _country_analysis(
        tmp_path,
        (
            ("C-US", "C", "US", 17),
            ("T-US", "T", "US", 17),
        ),
        cutoff_day=4,
    )
    metric = ConversionMetric(name="conversion", entity="user_id", fact="revenue", window_days=7)
    try:
        rows = view_readout(
            experiment,
            resolver,
            View(view="daily", grain="daily", population="triggered"),
            metrics=[metric],
        )
        assert rows
        assert {row.failure_code for row in rows} == {"readout.cell.missing_arm"}
        assert all(row.sampling_available is False for row in rows)
    finally:
        resolver.close()
        con.disconnect()


def test_triggered_conversion_mixed_empty_days_and_segments_skip_empty_fits(tmp_path):
    from increment.semantics.models import ConversionMetric

    populated = (
        *((f"C-US-{i}", "C", "US", 2) for i in range(8)),
        *((f"T-US-{i}", "T", "US", 2) for i in range(8)),
    )
    with_empty = (*populated, ("C-CA", "C", "CA", 17), ("T-CA", "T", "CA", 17))
    baseline_path = tmp_path / "populated"
    mixed_path = tmp_path / "mixed"
    baseline_path.mkdir()
    mixed_path.mkdir()
    (baseline_experiment, baseline_resolver), baseline_con = _country_analysis(
        baseline_path, populated, cutoff_day=4, vary_outcome=True, conversion=True
    )
    (mixed_experiment, mixed_resolver), mixed_con = _country_analysis(
        mixed_path, with_empty, cutoff_day=4, vary_outcome=True, conversion=True
    )
    metric = ConversionMetric(name="conversion", entity="user_id", fact="revenue", window_days=7)
    try:
        baseline_rows = view_readout(
            baseline_experiment,
            baseline_resolver,
            View(
                view="daily",
                grain="daily",
                segment=BreakoutIdentity("country", None),
                population="triggered",
            ),
            metrics=[metric],
        )
        mixed_rows = view_readout(
            mixed_experiment,
            mixed_resolver,
            View(
                view="daily",
                grain="daily",
                segment=BreakoutIdentity("country", None),
                population="triggered",
            ),
            metrics=[metric],
        )
        baseline_us = {
            (row.ds, row.group_id): row.lift.value
            for row in baseline_rows
            if row.dimension_value == "US" and row.lift is not None
        }
        mixed_us = {
            (row.ds, row.group_id): row.lift.value
            for row in mixed_rows
            if row.dimension_value == "US" and row.lift is not None
        }
        empty_ca = [row for row in mixed_rows if row.dimension_value == "CA"]
        assert baseline_us
        assert mixed_us.keys() == baseline_us.keys()
        assert mixed_us == pytest.approx(baseline_us)
        assert empty_ca
        assert all(row.failure_code == "readout.cell.missing_arm" for row in empty_ca)
        assert all(row.sampling_available is False for row in empty_ca)
    finally:
        baseline_resolver.close()
        mixed_resolver.close()
        baseline_con.disconnect()
        mixed_con.disconnect()


def test_triggered_single_unit_exact_binomial_cells_keep_sampling_evidence(tmp_path):
    definitions = (
        _defs_yaml()
        .replace(
            "  - name: revenue\n"
            "    type: mean\n"
            "    entity: user_id\n"
            "    fact: revenue\n"
            "    aggregation: sum\n"
            "    window_days: 7",
            "  - name: converted\n"
            "    type: conversion\n"
            "    entity: user_id\n"
            "    fact: converted\n"
            "    window_days: 7",
        )
        .replace(
            "      - name: revenue\n",
            "      - name: converted\n        column: null\n      - name: revenue\n",
        )
        .replace("      secondaries: [revenue]", "      secondaries: [converted]")
    )
    path = tmp_path / "exact-binomial-trigger.yml"
    path.write_text(definitions)
    rows = []
    for unit, arm, converted in (("C1", "C", True), ("T1", "T", True)):
        rows.extend(
            [
                {
                    "user_id": unit,
                    "group_id": arm,
                    "ts": np.datetime64("2024-01-01T00:00:00"),
                    "event": "enrolled",
                    "value": 0.0,
                    "experiment_id": "exp",
                },
                {
                    "user_id": unit,
                    "group_id": arm,
                    "ts": np.datetime64("2024-01-01T00:01:00"),
                    "event": "saw_surface",
                    "value": 0.0,
                    "experiment_id": "exp",
                },
                *(
                    [
                        {
                            "user_id": unit,
                            "group_id": arm,
                            "ts": np.datetime64("2024-01-03T00:00:00"),
                            "event": "converted",
                            "value": 1.0,
                            "experiment_id": "exp",
                        }
                    ]
                    if converted
                    else []
                ),
            ]
        )
    con = ibis.duckdb.connect()
    con.create_table("events", obj=pa.Table.from_pylist(rows))
    experiment, resolver = from_definitions(
        path,
        con,
        experiment_name="exp",
        source_snapshot_evidence=SourceSnapshotEvidence(
            dt.datetime(2024, 1, 16, tzinfo=dt.UTC),
            {"events": dt.datetime(2024, 1, 16, tzinfo=dt.UTC)},
        ),
    )
    try:
        estimates = view_readout(
            experiment,
            resolver,
            View(view="daily", grain="daily", population="triggered"),
            metrics=["converted"],
        )
        treatment = [row for row in estimates if row.group_id == "T"]
        assert treatment
        assert all(row.reference_kind == "binomial" for row in treatment)
        assert all(row.binomial_set is not None for row in treatment)
        assert all(row.sampling_available for row in treatment)
        assert all(row.failure_code is None for row in treatment)
    finally:
        cast(Any, resolver).close()
        con.disconnect()


def _defs_yaml_quantile(trigger: str | None = "saw_surface") -> str:
    trigger_line = f"    trigger: {trigger}\n" if trigger else ""
    return f"""
dialect: duckdb
fact_sources:
  - name: events
    sql: SELECT * FROM quantile_trigger_events
    timestamp_column: ts
    entities: [user_id]
    facts:
      - name: latency
        column: value
      - name: enrolled
        column: null
      - name: saw_surface
        column: null
exposures:
  - name: assignment
    fact: enrolled
  - name: saw_surface
    fact: saw_surface
metrics:
  - name: p90_latency
    type: quantile
    quantile: 0.9
    entity: user_id
    fact: latency
    aggregation: sum
experiments:
  - name: exp
    exposure: assignment
{trigger_line}    unit: user_id
    start: 2024-01-01T00:00:00
    control_group: C
    plan:
      secondaries: [p90_latency]
"""


def _quantile_trigger_events(n_per_arm=300, trigger_rate=0.3, shift=1.6, seed=7):
    """Only triggered treatment units see the latency shift, mirroring
    `_events`'s dilution shape for the quantile per-unit path."""

    rng = np.random.default_rng(seed)
    rows: dict[str, list] = {
        "user_id": [],
        "group_id": [],
        "ts": [],
        "event": [],
        "value": [],
        "experiment_id": [],
    }
    enrolled_ts = np.datetime64("2024-01-02T00:00:00")
    metric_ts = np.datetime64("2024-01-02T01:00:00")

    def add(uid, arm, event, value, ts):
        rows["user_id"].append(uid)
        rows["group_id"].append(arm)
        rows["ts"].append(ts)
        rows["event"].append(event)
        rows["value"].append(value)
        rows["experiment_id"].append("exp")

    for arm in ("C", "T"):
        for i in range(n_per_arm):
            uid = f"{arm}{i}"
            triggered = rng.random() < trigger_rate
            add(uid, arm, "enrolled", 0.0, enrolled_ts)
            if triggered:
                add(uid, arm, "saw_surface", 0.0, enrolled_ts)
            mult = shift if (arm == "T" and triggered) else 1.0
            add(uid, arm, "latency", rng.lognormal(0.0, 0.5) * mult, metric_ts)
    return pa.table(rows)


def test_quantile_experiment_with_trigger_narrows_to_the_triggered_population(tmp_path):
    """A quantile experiment routes its triggered unit-frame readout through
    the source-owned triggered-population operation."""
    con = ibis.duckdb.connect()
    con.create_table("quantile_trigger_events", obj=_quantile_trigger_events())
    defs_path = tmp_path / "defs.yml"
    defs_path.write_text(_defs_yaml_quantile())
    experiment, resolver = from_definitions(
        defs_path,
        con,
        experiment_name="exp",
        source_snapshot_evidence=SourceSnapshotEvidence(
            dt.datetime(2024, 1, 16, tzinfo=dt.UTC),
            {"events": dt.datetime(2024, 1, 16, tzinfo=dt.UTC)},
        ),
    )
    rows = _lift_rows(_both_populations(experiment, resolver))
    by_pop = {r.analysis_population: r for r in rows if r.metric == "p90_latency"}
    assert set(by_pop) == {"assigned", "triggered"}
    assigned, triggered = by_pop["assigned"], by_pop["triggered"]

    # Public assigned/triggered rows prove the native routing.
    # A triggered-only shift diluted by the trigger rate in the assigned
    # reading, undiluted in the triggered one -- equal values would mean
    # both were read off the same (assigned) source.
    assert triggered.require_lift().value > assigned.require_lift().value


@pytest.mark.parametrize(
    "ingress",
    ("from_unit_summary", "from_unit_panel", "from_switchback_panel", "from_moments"),
)
@pytest.mark.parametrize("operation", ("run_daily", "run_asof", "run_daily_lift", "run_asof_lift"))
def test_triggered_day_axis_refuses_non_native_ingresses(ingress, operation):
    from tests.capability_consumers_auxiliary import assert_refusal

    if ingress == "from_unit_summary":
        source = from_frame(
            pa.table({"unit": [1, 2], "arm": ["control", "treatment"], "revenue": [1.0, 2.0]}),
            shape="summary",
            unit="unit",
            group="arm",
            metrics={"revenue": "mean"},
            control="control",
        )
    elif ingress == "from_unit_panel":
        source = from_frame(
            pa.table(
                {
                    "unit": [1, 2],
                    "arm": ["control", "treatment"],
                    "day": ["2025-01-01", "2025-01-01"],
                    "revenue": [1.0, 2.0],
                }
            ),
            shape="panel",
            unit="unit",
            group="arm",
            date="day",
            metrics={"revenue": "mean"},
            control="control",
        )
    elif ingress == "from_switchback_panel":
        source = _switchback_panel_analysis()
    else:
        source = make_binding()

    experiment, resolver = source
    try:
        with pytest.raises(CapabilityError) as refused:
            view_readout(experiment, resolver, _day_axis_scope(operation, population="triggered"))
        assert_refusal(
            "triggered_day_axis_boundary",
            f"day_axis_{ingress}_{operation}_refused",
            refused.value,
            stage="read",
        )
    finally:
        resolver.close()


def _switchback_panel_analysis() -> Any:
    from increment.semantics.assignment import (
        IndependentBernoulliOrder,
        SwitchbackAssignment,
        SwitchbackWindow,
    )
    from increment.semantics.design import Randomized
    from increment.semantics.unit_cycle import UnitCycleTApproximation

    return from_switchback_frame(
        pa.Table.from_pylist(
            [
                {
                    "unit": unit,
                    "cycle": cycle,
                    "period": period,
                    "step": step,
                    "group": group,
                    "value": float(cycle + period + step),
                }
                for unit, order in (
                    ("u1", ("control", "treatment")),
                    ("u2", ("treatment", "control")),
                )
                for cycle in range(2)
                for period, group in enumerate(order)
                for step in range(2)
            ]
        ),
        unit="unit",
        cycle="cycle",
        period="period",
        step="step",
        group="group",
        metrics={"value": "mean"},
        identification=Randomized(
            control_group="control", allocation={"control": 0.5, "treatment": 0.5}
        ),
        assignment=SwitchbackAssignment(
            sequence=IndependentBernoulliOrder(probability_ct=0.5),
            window=SwitchbackWindow(washout_steps=1, observation_steps=1),
        ),
        contrast_references={"value": UnitCycleTApproximation()},
    )


@pytest.mark.slow
def test_triggered_moments_source_unit_evidence_uses_triggered_units(tmp_path):
    import narwhals as nw

    from increment import Method
    from increment.estimation.engine import estimate_cuped_linear

    text = (
        _defs_yaml()
        .replace(
            "      - name: saw_surface\n        column: null",
            "      - name: saw_surface\n        column: null\n    properties:\n"
            "      - {name: region, column: region, dtype: string, as_of: pre_exposure}",
        )
        .replace(
            "    plan:\n      secondaries: [revenue]",
            "    plan:\n      primary:\n        metric: revenue\n"
            "        decision_method: {name: plain}\n"
            "        sensitivity_methods:\n"
            "          - {name: linear, variance_reduction: cuped_multicovariate, covariates: "
            "[{name: region, kind: categorical, property: region, source: events}]}",
        )
    )
    defs_path = tmp_path / "triggered-cuped.yaml"
    defs_path.write_text(text)
    con = ibis.duckdb.connect()
    con.create_table(
        "events",
        obj=_with_preassignment_region(_events(n_per_arm=100, trigger_rate=0.5)),
    )
    experiment, resolver = from_definitions(
        defs_path,
        con,
        experiment_name="exp",
        source_snapshot_evidence=SourceSnapshotEvidence(
            observation_cutoff_ts=dt.datetime(2024, 1, 16, tzinfo=dt.UTC),
            complete_through_by_feed={"events": dt.datetime(2024, 1, 16, tzinfo=dt.UTC)},
        ),
    )
    try:
        rows = _lift_rows(_both_populations(experiment, resolver))
        estimates = {
            row.analysis_population: row
            for row in rows
            if row.method == "linear" and row.group_id == "T"
        }
        assert set(estimates) == {"assigned", "triggered"}
        assert estimates["assigned"].require_lift().value != pytest.approx(
            estimates["triggered"].require_lift().value
        )

        source = bound_source(resolver)
        metric = source.context.metrics[0]
        covariates = source.context.configs[0].covariates
        triggered_frame = _unit_rows(
            source.moments_source(metrics=[metric], population="triggered"),
            metric,
            covariates=tuple(item.name for item in covariates),
            population="triggered",
        )
        assert nw.from_native(triggered_frame, eager_only=True).shape[0] == pytest.approx(
            100, abs=25
        )
        expected = estimate_cuped_linear(
            metric,
            triggered_frame,
            control_group="C",
            method=Method.cuped_multicovariate(name="linear", covariates=covariates),
            method_role="sensitivity",
            covariates=covariates,
            alpha=0.05,
            alternative="two-sided",
        )
        expected_treatment = next(row for row in expected.results if row.group_id == "T")
        assert estimates["triggered"].require_lift().value == pytest.approx(
            expected_treatment.require_lift().value, rel=1e-10, abs=1e-10
        )
    finally:
        cast(Any, resolver).close()
        con.disconnect()


pytestmark = pytest.mark.integration
