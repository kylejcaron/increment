from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import narwhals.stable.v2 as nw
import pytest

from increment import View, from_definitions, from_unit_day_artifact, run
from increment.errors import CodedError
from increment.estimation.results import LiftEstimate
from increment.estimators import ComparisonResult, UnitComparison
from tests.warning_codes import allow_warning_codes


class _MeanDifference(UnitComparison):
    def evaluate(self, units, *, control, treatments):
        control_values = units.filter(nw.col("group_id") == control)["value"].to_numpy()
        control_mean = float(control_values.mean())
        return {
            arm: ComparisonResult(
                estimate=float(units.filter(nw.col("group_id") == arm)["value"].to_numpy().mean())
                - control_mean
            )
            for arm in treatments
        }


def _artifact_pair(experiment, reader, con, tmp_path: Path):
    from increment.artifacts import artifact_context, publish_unit_day_artifact
    from increment.query.artifact_contract import unit_day_artifact_extension_catalog
    from increment.query.session import WarehouseArtifactStore

    context = artifact_context(experiment, reader)
    store = WarehouseArtifactStore(con, schema_name=f"comparison_artifacts_{tmp_path.name}")
    extensions = [entry.request for entry in unit_day_artifact_extension_catalog(context)]
    reference = publish_unit_day_artifact(experiment, reader, store, extensions=extensions)
    return from_unit_day_artifact(store, reference, expected_context=context)


def _comparison_rows(result, metric: str, view: str = "total"):
    return [row for row in result.comparisons if row.metric == metric and row.view == view]


def _assert_daily_readouts_match_with_float_tolerance(actual, expected):
    def assert_field_matches(actual_value, expected_value):
        if isinstance(actual_value, dict) and isinstance(expected_value, dict):
            assert actual_value.keys() == expected_value.keys()
            for key in actual_value:
                assert_field_matches(actual_value[key], expected_value[key])
        elif isinstance(actual_value, float) and isinstance(expected_value, float):
            assert actual_value == pytest.approx(expected_value, rel=1e-9, abs=1e-12)
        else:
            assert actual_value == expected_value

    actual_rows = tuple(actual)
    expected_rows = tuple(expected)
    assert len(actual_rows) == len(expected_rows)
    for actual_row, expected_row in zip(actual_rows, expected_rows, strict=True):
        actual_fields = actual_row.model_dump(mode="python")
        expected_fields = expected_row.model_dump(mode="python")
        assert_field_matches(actual_fields, expected_fields)


@pytest.mark.integration
@allow_warning_codes("analysis.cuped.covariate_unused")
def test_definitions_comparison_counts_match_builtin_overall(seeded_defs, seeded_con):
    experiment, reader = from_definitions(
        seeded_defs, seeded_con, experiment_name="new_onboarding_v2", store="none"
    )
    try:
        baseline = run(experiment, reader)
        actual = run(
            experiment,
            reader,
            comparisons={
                "avg_session_duration": [_MeanDifference()],
                "purchase_rate": [_MeanDifference()],
            },
        )
        builtin = {
            row.metric: cast(LiftEstimate, row) for row in baseline.readout(experiment.views[0])
        }
        for metric in ("avg_session_duration", "purchase_rate"):
            (row,) = _comparison_rows(actual, metric)
            expected = builtin[metric]
            assert row.n_control == expected.n_control
            assert row.n_treatment == expected.n_treat
            assert expected.mean_treat is not None and expected.mean_control is not None
            assert row.estimate == pytest.approx(
                expected.mean_treat - expected.mean_control, abs=1e-9
            )
    finally:
        reader.close()


@pytest.mark.integration
@allow_warning_codes("analysis.cuped.covariate_unused")
def test_artifact_comparison_counts_match_builtin_overall(seeded_defs, seeded_con, tmp_path):
    definitions_experiment, definitions_reader = from_definitions(
        seeded_defs, seeded_con, experiment_name="new_onboarding_v2", store="none"
    )
    reader = None
    try:
        experiment, reader = _artifact_pair(
            definitions_experiment, definitions_reader, seeded_con, tmp_path
        )
        baseline = run(experiment, reader)
        actual = run(
            experiment,
            reader,
            comparisons={
                "avg_session_duration": [_MeanDifference()],
                "purchase_rate": [_MeanDifference()],
            },
        )
        builtin = {
            row.metric: cast(LiftEstimate, row) for row in baseline.readout(experiment.views[0])
        }
        for metric in ("avg_session_duration", "purchase_rate"):
            (row,) = _comparison_rows(actual, metric)
            expected = builtin[metric]
            assert row.n_control == expected.n_control
            assert row.n_treatment == expected.n_treat
            assert expected.mean_treat is not None and expected.mean_control is not None
            assert row.estimate == pytest.approx(
                expected.mean_treat - expected.mean_control, abs=1e-9
            )
    finally:
        if reader is not None:
            reader.close()
        definitions_reader.close()


@pytest.mark.integration
@allow_warning_codes(
    "analysis.cuped.covariate_unused", "definition.metric.variable_window_days_none"
)
def test_warehouse_daily_view_yields_unavailable_rows(seeded_defs, seeded_con, tmp_path):
    import yaml

    from increment._evidence_loaders import load_unit_slices
    from tests.parity_harness.query_log import (
        disable_query_log,
        enable_query_log,
        query_log,
    )

    definitions_path = Path(seeded_defs)
    metrics_path = definitions_path / "metrics.yaml"
    metrics_doc = yaml.safe_load(metrics_path.read_text())
    metrics_doc["metrics"].append(
        {
            "type": "mean",
            "name": "unwindowed_purchase_count",
            "description": "Purchases per enrolled user",
            "entity": "user_id",
            "fact": "purchase",
            "aggregation": "count",
        }
    )
    metrics_path.write_text(yaml.safe_dump(metrics_doc, sort_keys=False))
    experiments_path = definitions_path / "experiments.yaml"
    experiments_doc = yaml.safe_load(experiments_path.read_text())
    experiment_doc = next(
        item for item in experiments_doc["experiments"] if item["name"] == "new_onboarding_v2"
    )
    experiment_doc["plan"]["secondaries"].append("unwindowed_purchase_count")
    experiments_path.write_text(yaml.safe_dump(experiments_doc, sort_keys=False))

    experiment, reader = from_definitions(
        seeded_defs, seeded_con, experiment_name="new_onboarding_v2", store="none"
    )
    artifact_reader = None
    try:
        artifact_experiment, artifact_reader = _artifact_pair(
            experiment, reader, seeded_con, tmp_path
        )
        from tests.analysis_factory import bound_source

        metrics = {metric.name: metric for metric in bound_source(reader).context.metrics}
        experiment = experiment.with_views(View.daily())
        artifact_experiment = artifact_experiment.with_views(View.daily())
        comparisons = {
            "avg_session_duration": [_MeanDifference()],
            "purchase_rate": [_MeanDifference()],
            "unwindowed_purchase_count": [_MeanDifference()],
        }
        baseline = run(experiment, reader, views=experiment.views)
        actual = run(experiment, reader, views=experiment.views, comparisons=comparisons)
        total = _comparison_rows(actual, "avg_session_duration", "total")
        daily = _comparison_rows(actual, "avg_session_duration", "daily")
        unwindowed_daily = _comparison_rows(actual, "unwindowed_purchase_count", "daily")
        assert total and all(row.unavailable_reason is None for row in total)
        assert daily
        assert all(row.unavailable_reason == "windowed_metric" for row in daily)
        assert unwindowed_daily and all(
            row.unavailable_reason == "not_built" for row in unwindowed_daily
        )
        _assert_daily_readouts_match_with_float_tolerance(
            actual.readout(View.daily()), baseline.readout(View.daily())
        )

        artifact_baseline = run(
            artifact_experiment, artifact_reader, views=artifact_experiment.views
        )
        artifact_actual = run(
            artifact_experiment,
            artifact_reader,
            views=artifact_experiment.views,
            comparisons=comparisons,
        )
        assert _comparison_rows(artifact_actual, "avg_session_duration", "daily")
        _assert_daily_readouts_match_with_float_tolerance(
            artifact_actual.readout(View.daily()), artifact_baseline.readout(View.daily())
        )

        assert enable_query_log(seeded_con)
        try:
            before = len(query_log(seeded_con))
            for source, metric in (
                (bound_source(reader), metrics["avg_session_duration"]),
                (bound_source(artifact_reader), metrics["avg_session_duration"]),
            ):
                with pytest.raises(CodedError) as error:
                    tuple(load_unit_slices(source, metric, "daily"))
                assert error.value.code == "evidence.grain_unavailable"
            assert not [
                statement
                for statement in query_log(seeded_con)[before:]
                if "duckdb_logs" not in statement
            ]
        finally:
            disable_query_log(seeded_con)
    finally:
        if artifact_reader is not None:
            artifact_reader.close()
        reader.close()


@pytest.mark.integration
def test_triggered_view_yields_triggered_population_rows(tmp_path):
    import ibis

    from increment.artifacts import SourceSnapshotEvidence
    from tests.test_analysis_trigger import _events, _write_defs

    con = ibis.duckdb.connect()
    con.create_table("events", obj=_events(n_per_arm=20, trigger_rate=0.5))
    snapshot = datetime(2024, 1, 16, tzinfo=UTC)
    experiment, reader = from_definitions(
        _write_defs(tmp_path, trigger="saw_surface", window_days=7),
        con,
        experiment_name="exp",
        source_snapshot_evidence=SourceSnapshotEvidence(
            snapshot, {"events": datetime(2024, 1, 17, tzinfo=UTC)}
        ),
    )
    triggered = View.overall(population="triggered")
    try:
        selected = experiment.with_views(triggered)
        assigned = experiment.views[0]
        baseline = run(selected, reader, views=(assigned, triggered))
        actual = run(
            selected,
            reader,
            views=(assigned, triggered),
            comparisons={"revenue": [_MeanDifference()]},
        )
        assigned_row = next(
            row
            for row in _comparison_rows(actual, "revenue", "total")
            if row.population == "assigned"
        )
        triggered_rows = [row for row in actual.comparisons if row.population == "triggered"]
        assert assigned_row.unavailable_reason is None
        assert triggered_rows
        assert all(row.unavailable_reason == "triggered_population" for row in triggered_rows)
        assert all(row.population == "triggered" for row in triggered_rows)
        assert tuple((cell.identity, cell.summary) for cell in actual.cells) == tuple(
            (cell.identity, cell.summary) for cell in baseline.cells
        )

        from tests.parity_harness.query_log import disable_query_log, enable_query_log, query_log

        assert enable_query_log(con)
        try:
            before = len(query_log(con))
            with pytest.raises(CodedError) as error:
                run(
                    selected,
                    reader,
                    views=(triggered,),
                    comparisons={"revenue": [_MeanDifference()]},
                )
            assert error.value.code == "comparison.no_runnable_view"
            assert not [
                statement for statement in query_log(con)[before:] if "duckdb_logs" not in statement
            ]
        finally:
            disable_query_log(con)
    finally:
        reader.close()
        con.disconnect()


@pytest.mark.integration
def test_warehouse_slice_type(seeded_defs, seeded_con):
    import pyarrow as pa

    from increment._evidence_loaders import load_unit_slices
    from tests.analysis_factory import bound_source

    experiment, reader = from_definitions(
        seeded_defs, seeded_con, experiment_name="new_onboarding_v2", store="none"
    )
    try:
        source = bound_source(reader)
        metric = next(
            metric for metric in source.context.metrics if metric.name == "avg_session_duration"
        )
        (unit_slice,) = tuple(load_unit_slices(source, metric, "total"))
        assert isinstance(unit_slice.units, nw.DataFrame)
        native = unit_slice.units.to_native()
        assert isinstance(native, pa.Table)
        assert native.column_names == ["unit_id", "group_id", "value"]
        assert native.schema.field("unit_id").type == pa.string()
        assert native.schema.field("group_id").type == pa.string()
        assert native.schema.field("value").type == pa.float64()
    finally:
        reader.close()


@pytest.mark.integration
@allow_warning_codes("analysis.cuped.covariate_unused")
def test_single_view_slice_reads_the_run_capture(seeded_defs, seeded_con):
    from tests.parity_harness.query_log import disable_query_log, enable_query_log, query_log

    experiment, reader = from_definitions(
        seeded_defs, seeded_con, experiment_name="new_onboarding_v2", store="none"
    )
    try:
        assert enable_query_log(seeded_con)
        try:
            before = len(query_log(seeded_con))
            run(
                experiment,
                reader,
                coherence="captured",
                comparisons={"avg_session_duration": [_MeanDifference()]},
            )
            comparison_statements = query_log(seeded_con)[before:]
        finally:
            disable_query_log(seeded_con)
        assert comparison_statements
        slice_statements = [
            statement
            for statement in comparison_statements
            if "unit_id" in statement and "group_id" in statement
        ]
        assert slice_statements

        def relation_names(statements):
            return {
                name
                for statement in statements
                for name in re.findall(r"(?:FROM|JOIN)\s+[\"`]?([\w.]+)", statement, re.I)
            }

        readout_statements = [
            statement for statement in comparison_statements if statement not in slice_statements
        ]
        builtin_relations = relation_names(readout_statements) - {
            "event_log",
            "analytics.event_log",
        }
        slice_relations = relation_names(slice_statements) - {
            "event_log",
            "analytics.event_log",
        }
        assert builtin_relations
        assert slice_relations
        assert builtin_relations & slice_relations
        assert all("event_log" not in statement for statement in slice_statements)
    finally:
        reader.close()
