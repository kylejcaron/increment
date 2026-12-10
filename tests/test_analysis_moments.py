"""Test Analysis facade — integration with examples/definitions.

TDD Step 1: this test should fail before analysis.py exists, then pass
after the facade is implemented.
"""

from __future__ import annotations

import json
import warnings
from typing import Any, cast

import pytest

from increment import from_frame, from_moments, from_switchback_frame, run
from increment.errors import CapabilityError, InvalidRequestError, WireFormatError
from increment.estimation.diagnostics import SRMResult
from increment.estimation.results import LiftEstimate
from increment.frame import MetricSpec
from increment.semantics.design import AdjustmentSet, Observational
from increment.semantics.loader import load
from increment.semantics.models import AnalysisPlan, MeanMetric, Winsorization
from increment.workflows import export_moments, srm, unit_counts
from tests.analysis_factory import make_binding, view_readout
from tests.capability_consumers_auxiliary import assert_refusal
from tests.sequential_cases import registration


def _lift_rows(rows: object) -> list[LiftEstimate]:
    return cast(list[LiftEstimate], rows)


def _analysis_with_metrics(con, definitions_path, metrics, *, store):
    """Build a native source whose experiment plan names the selected metrics."""
    defs = load(definitions_path)
    experiment = defs.experiment("new_onboarding_v2")
    assert experiment is not None
    metric_names = [metric.name for metric in metrics]
    experiment = experiment.model_copy(update={"plan": AnalysisPlan(primary=metric_names)})
    defs = defs.model_copy(
        update={
            "metrics": [*defs.metrics, *metrics],
            "experiments": [
                experiment if candidate.name == experiment.name else candidate
                for candidate in defs.experiments
            ],
        }
    )
    return make_binding(con, defs, experiment=experiment, metrics=list(metrics), store=store)


def _legacy_fixed10_rows(**extra: object) -> list[dict[str, object]]:
    base = {
        "experiment_id": "e1",
        "metric": "revenue",
        "n": 2,
        "successes": None,
        "ref_x": None,
        "cx1": None,
        "cx2": None,
        "cxy": None,
        "ref_den": None,
        "cden1": None,
        "cden2": None,
        "cyden": None,
        "x_role": None,
        "winsor_lower_percentile": None,
        "winsor_upper_percentile": None,
        "winsor_lower_bound": None,
        "winsor_upper_bound": None,
        "winsor_n": None,
        "winsor_n_lower": None,
        "winsor_n_upper": None,
        "moments_format": 10,
        **extra,
    }
    from increment.decision_wire import compiled_plan_to_json
    from increment.plan import compile_decision_plan
    from increment.semantics.models import MeanMetric

    base["decision_plan"] = compiled_plan_to_json(
        compile_decision_plan(
            None,
            [MeanMetric(name="revenue", entity="user", fact="revenue")],
        )
    )
    return [
        {**base, "group_id": "treatment", "ref_y": 30.0, "cy1": 0.0, "cy2": 50.0},
        {**base, "group_id": "control", "ref_y": 17.75, "cy1": 0.0, "cy2": 44.5},
    ]


def test_current_conformance_runs_restored_writer_rows(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    original_experiment, original_resolver = from_frame(
        pa.table(
            {
                "unit": [1, 2, 3, 4, 5, 6],
                "arm": ["control", "control", "control", "treatment", "treatment", "treatment"],
                "revenue": [10.0, 12.0, 11.0, 18.0, 20.0, 19.0],
                "converted": [0, 1, 0, 1, 1, 0],
            }
        ),
        shape="summary",
        unit="unit",
        group="arm",
        metrics={"revenue": "mean", "converted": "conversion"},
        control="control",
    )
    path = tmp_path / "current.parquet"
    export_moments(original_experiment, original_resolver, path)
    payload = pq.read_table(path).to_pylist()
    assert {row["moments_format"] for row in payload} == {12}
    replay_experiment, replay_resolver = from_moments(
        payload, metrics={"revenue": "mean", "converted": "conversion"}, control="control"
    )
    original_rows = {
        row.metric: row for row in _lift_rows(view_readout(original_experiment, original_resolver))
    }
    replay_rows = {
        row.metric: row for row in _lift_rows(view_readout(replay_experiment, replay_resolver))
    }
    assert replay_rows.keys() == original_rows.keys()
    for metric, original_row in original_rows.items():
        replay_row = replay_rows[metric]
        assert replay_row.value_scale == original_row.value_scale
        assert replay_row.require_lift().value == pytest.approx(
            original_row.require_lift().value, rel=1e-12
        )
        assert replay_row.require_lift().lb == pytest.approx(
            original_row.require_lift().lb, rel=1e-12
        )
        assert replay_row.require_lift().ub == pytest.approx(
            original_row.require_lift().ub, rel=1e-12
        )
        assert replay_row.source_snapshot_id == original_row.source_snapshot_id
        assert replay_row.model_dump(exclude={"source_snapshot_id"}) == original_row.model_dump(
            exclude={"source_snapshot_id"}
        )


def test_moments_source_persists_declared_identity(tmp_path):
    from increment.store import ParquetResultsStore

    experiment, resolver = from_moments(
        _legacy_fixed10_rows(), metrics={"revenue": "mean"}, control="control"
    )
    store = ParquetResultsStore(tmp_path)
    try:
        saved = run(experiment, resolver, results_store=store).run
        assert saved.analysis_spec_hash is not None
        assert saved.run_id is not None
        handle = store.open_run("moments", saved.analysis_spec_hash, saved.run_id)
        assert handle.get(saved.cells[0].identity)
    finally:
        resolver.close()


def test_legacy_moments_preserve_missing_evidence():

    experiment, resolver = from_moments(
        _legacy_fixed10_rows(), metrics={"revenue": "mean"}, control="control"
    )
    result = _lift_rows(view_readout(experiment, resolver))[0]
    assert result.require_lift().value == pytest.approx(0.6901408450703352)
    assert result.source_snapshot_id
    with pytest.raises(CapabilityError) as exc:
        srm(experiment, resolver, inference="fixed")
    assert exc.value.code == "integrity.allocation_scheme_missing"
    assert exc.value.context == {"population": "assigned"}


def test_legacy_fixed10_identity_is_stable_across_reload(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    legacy_rows = _legacy_fixed10_rows()
    assert {row["moments_format"] for row in legacy_rows} == {10}
    assert all("source_identity" not in row for row in legacy_rows)
    legacy_path = tmp_path / "legacy-fixed10.parquet"
    pq.write_table(pa.Table.from_pylist(legacy_rows), legacy_path)
    experiment, resolver = from_moments(
        pq.read_table(legacy_path).to_pylist(), metrics={"revenue": "mean"}, control="control"
    )
    reloaded = None
    try:
        (legacy_row,) = view_readout(experiment, resolver)
        reloaded = from_moments(
            pq.read_table(legacy_path).to_pylist(), metrics={"revenue": "mean"}, control="control"
        )
        (reloaded_row,) = view_readout(*reloaded)
        assert reloaded_row.source_snapshot_id == legacy_row.source_snapshot_id
    finally:
        if reloaded is not None:
            reloaded[1].close()
        resolver.close()


def test_triggered_run_refuses_unit_summary_and_moment_replay():
    import pyarrow as pa

    analysis = from_frame(
        pa.table({"unit": [1, 2], "arm": ["control", "treatment"], "revenue": [1.0, 2.0]}),
        shape="summary",
        unit="unit",
        group="arm",
        metrics={"revenue": "mean"},
        control="control",
    )
    replay = from_moments(_legacy_fixed10_rows(), metrics={"revenue": "mean"}, control="control")
    panel = from_frame(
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
    from increment.semantics.assignment import (
        IndependentBernoulliOrder,
        SwitchbackAssignment,
        SwitchbackWindow,
    )
    from increment.semantics.design import Randomized
    from increment.semantics.unit_cycle import UnitCycleTApproximation

    switchback = from_switchback_frame(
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
    candidates = (
        ("from_unit_summary", analysis),
        ("from_moments", replay),
        ("from_unit_panel", panel),
        ("from_switchback_panel", switchback),
    )
    for ingress, candidate in candidates:
        with pytest.raises(CapabilityError) as refused:
            view_readout(*candidate, population="triggered")
        assert refused.value.code == "facade.analysis.trigger_unsupported"
        assert refused.value.context["route"] in {"moments", "native", "switchback"}
        assert refused.value.context["supported_sources"] == (
            "from_definitions",
            "from_unit_day_artifact",
        )
        assert_refusal("triggered-sequential-boundary", ingress, refused.value, stage="run")


@pytest.mark.parametrize("version", [7, 8])
def test_legacy_moments_cannot_claim_exact_count_transport(version):
    with pytest.raises(WireFormatError) as exc:
        from_moments(
            _legacy_fixed10_rows(moments_format=version),
            metrics={"revenue": "mean"},
            control="control",
        )
    assert exc.value.code == "moments.format.unsupported_legacy"


def test_moments_reject_noncanonical_source_identity_at_replay():
    from increment.sources import SOURCE_IDENTITY_FIELD

    rows = _legacy_fixed10_rows()
    for row in rows:
        row[SOURCE_IDENTITY_FIELD] = json.dumps({"oversized": 2**53})

    with pytest.raises(WireFormatError) as refused:
        from_moments(rows, metrics={"revenue": "mean"}, control="control")
    assert refused.value.code == "moments.format.invalid"


def test_moments_reject_conflicting_boolean_and_integer_identities():
    from increment.sources import SOURCE_IDENTITY_FIELD

    rows = _legacy_fixed10_rows()
    rows[0][SOURCE_IDENTITY_FIELD] = json.dumps({"generation": True})
    rows[1][SOURCE_IDENTITY_FIELD] = json.dumps({"generation": 1})

    with pytest.raises(WireFormatError) as refused:
        from_moments(rows, metrics={"revenue": "mean"}, control="control")
    assert refused.value.code == "moments.format.invalid"


@pytest.mark.parametrize(
    ("field", "value"),
    [("n", float(2**61)), ("successes", float(2**61 - 513)), ("successes", True)],
)
def test_moments_refuse_counts_encoded_as_floats_or_booleans(field, value):
    with pytest.raises(WireFormatError) as exc:
        from_moments(
            _legacy_fixed10_rows(**{field: value}), metrics={"revenue": "mean"}, control="control"
        )
    assert exc.value.code == "moments.count_not_integer"


def test_current_moments_require_the_nullable_success_count_field():
    rows = _legacy_fixed10_rows()
    del rows[0]["successes"]
    with pytest.raises(WireFormatError) as exc:
        from_moments(rows, metrics={"revenue": "mean"}, control="control")
    assert exc.value.code == "moments.count_field_missing"


def test_moments_metric_name_requires_explicit_type() -> None:
    with pytest.raises(InvalidRequestError) as raised:
        from_moments(_legacy_fixed10_rows(), metrics=["revenue"], control="control")
    assert raised.value.code == "frame.metrics.type_required"
    assert raised.value.context == {
        "metric": "revenue",
        "dtype": "unavailable",
        "options": ("mean", "conversion"),
    }


@pytest.mark.parametrize(
    ("field", "value"), [("n", 0), ("n", -1), ("successes", -1), ("successes", 3)]
)
@pytest.mark.parametrize("selected", [True, False])
def test_moments_count_ranges_are_validated_even_for_unselected_rows(field, value, selected):
    rows = _legacy_fixed10_rows()
    if selected:
        rows[0][field] = value
    else:
        rows.append({**rows[0], "metric": "unselected", field: value})
    with pytest.raises(WireFormatError) as exc:
        from_moments(rows, metrics={"revenue": "mean"}, control="control")
    assert exc.value.code == "moments.count_out_of_range"
    assert exc.value.context["field"] == field


@pytest.mark.parametrize(
    ("field", "value"), [("n", 0), ("n", -1), ("successes", -1), ("successes", 3)]
)
def test_export_refuses_invalid_provider_counts_before_writing(field, value, monkeypatch, tmp_path):
    import json

    from increment._frame_validation import refuse_observational_quantile
    from increment.sources import ASSIGNMENT_COUNTS_FIELD, MomentsSource, export_source_moments

    source = MomentsSource(
        _legacy_fixed10_rows(
            **{ASSIGNMENT_COUNTS_FIELD: json.dumps({"control": 2, "treatment": 2})}
        ),
        metrics=[MeanMetric(name="revenue", entity="user", fact="revenue")],
        study_id="e1",
    )
    moments = source.moments

    def invalid_moments(metric, **kwargs):
        rows = [dict(row) for row in moments(metric, **kwargs)]
        rows[0][field] = value
        return rows

    monkeypatch.setattr(source, "moments", invalid_moments)
    path = tmp_path / "invalid.parquet"
    with pytest.raises(WireFormatError) as exc:
        export_source_moments(source, path, observational_refusal=refuse_observational_quantile)
    assert exc.value.code == "moments.count_out_of_range"
    assert exc.value.context["field"] == field
    assert not path.exists()


@pytest.mark.slow
def test_export_round_trips_through_from_moments(seeded_con, seeded_defs, tmp_path):
    """Source operations export and replay moments without changing numerical answers."""
    import yaml

    from increment import from_definitions, run
    from increment.estimation.engine import Method

    definitions = load(seeded_defs)
    experiment_definition = definitions.experiment("new_onboarding_v2")
    assert experiment_definition is not None
    experiment_definition = experiment_definition.model_copy(
        update={"allocation_scheme": "independent"}
    )
    definitions = definitions.model_copy(
        update={
            "experiments": tuple(
                experiment_definition if item.name == experiment_definition.name else item
                for item in definitions.experiments
            )
        }
    )
    definitions_path = tmp_path / "definitions.yaml"
    definitions_path.write_text(
        yaml.safe_dump(definitions.model_dump(mode="json", exclude_unset=True)),
        encoding="utf-8",
    )
    experiment, resolver = from_definitions(
        definitions_path, seeded_con, experiment_name="new_onboarding_v2", store="auto"
    )
    a_experiment, a_resolver = make_binding(
        seeded_con,
        definitions,
        experiment=experiment_definition,
        design=experiment_definition.resolved_design(),
        store="auto",
    )
    replay_resolver = None
    try:
        baseline = {
            (row.metric, row.group_id): row.require_lift().value
            for row in _lift_rows(
                view_readout(a_experiment, a_resolver, decision_method=Method(name="unadjusted"))
            )
        }
        assert {"purchase_rate", "avg_session_duration"} <= {m for m, _ in baseline}

        path = tmp_path / "moments.parquet"
        export_moments(experiment, resolver, path)
        import pyarrow.parquet as pq

        table = pq.read_table(path)
        assert table.schema.metadata[b"increment.moments_format"] == b"12"
        rows = table.to_pylist()
        assert {row["moments_format"] for row in rows} == {12}
        assert {row["metric"] for row in rows} == {
            "purchase_rate",
            "avg_session_duration",
            "d7_retention",
        }

        from increment.sources import ASSIGNMENT_COUNTS_FIELD

        payloads = {row[ASSIGNMENT_COUNTS_FIELD] for row in rows}
        assert len(payloads) == 1
        legacy_replay_experiment, legacy_replay_resolver = from_moments(
            rows,
            metrics={"purchase_rate": "conversion", "avg_session_duration": "mean"},
            design=experiment_definition.resolved_design(),
        )
        native_srm = srm(a_experiment, a_resolver, expected={"control": 0.5, "treatment": 0.5})
        restored_srm = srm(
            legacy_replay_experiment,
            legacy_replay_resolver,
            expected={"control": 0.5, "treatment": 0.5},
        )
        assert isinstance(restored_srm, SRMResult)
        assert isinstance(native_srm, SRMResult)
        assert restored_srm.observed == native_srm.observed

        replayed, replay_resolver = from_moments(
            rows,
            metrics={"purchase_rate": "conversion", "avg_session_duration": "mean"},
            design=experiment_definition.resolved_design(),
        )
        result = run(
            replayed,
            replay_resolver,
            decision_method=Method(name="unadjusted"),
        )
        got = {
            (cell.identity.key.metric, cell.identity.key.group_id): effect.point
            for cell, effect in zip(result.cells, result.effects, strict=True)
            if effect is not None and effect.point is not None
        }
        for key in (("purchase_rate", "treatment"), ("avg_session_duration", "treatment")):
            assert got[key] == pytest.approx(baseline[key], rel=1e-12), key
    finally:
        for active_resolver in (replay_resolver, resolver):
            if active_resolver is not None:
                close = getattr(active_resolver, "close", None)
                if callable(close):
                    close()
        a_resolver.close()


@pytest.mark.integration
def test_percentile_winsorization_export_reloads_resolved_bounds(con, tmp_path):
    metric = MeanMetric(
        name="revenue",
        entity="user_id",
        fact="purchase",
        aggregation="sum",
        winsorization=Winsorization(upper_percentile=0.99),
    )
    analysis_experiment, analysis_resolver = _analysis_with_metrics(
        con,
        "examples/definitions",
        [metric],
        store="none",
    )

    path = tmp_path / "winsorized-moments.parquet"
    export_moments(analysis_experiment, analysis_resolver, path)
    import pyarrow.parquet as pq

    reloaded_experiment, reloaded_resolver = from_moments(
        pq.read_table(path).to_pylist(),
        metrics=[
            MetricSpec(
                name="revenue",
                winsorization={"upper_percentile": 0.99},
            )
        ],
        control="control",
    )
    exported_rows = pq.read_table(path).to_pylist()
    assert {row["winsor_upper_percentile"] for row in exported_rows} == {0.99}
    assert all(row["winsor_upper_bound"] is not None for row in exported_rows)

    expected_bound = exported_rows[0]["winsor_upper_bound"]
    assert expected_bound is not None
    fixed_rows = [
        {
            **row,
            "n": 200,
            "cy2": float(row["cy2"]) * 100,
            "winsor_upper_percentile": None,
            "winsor_n": 200,
            "winsor_n_upper": 200,
        }
        for row in pq.read_table(path).to_pylist()
    ]
    reloaded_output_experiment, reloaded_output_resolver = from_moments(
        fixed_rows,
        metrics=[
            MetricSpec(
                name="revenue",
                winsorization={"upper_value": expected_bound},
            )
        ],
        control="control",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        output_rows = _lift_rows(view_readout(reloaded_output_experiment, reloaded_output_resolver))
    assert output_rows
    assert all(row.winsor_upper_bound == pytest.approx(expected_bound) for row in output_rows)
    with pytest.raises(CapabilityError) as exc_info:
        view_readout(reloaded_experiment, reloaded_resolver)
    assert exc_info.value.code == "evidence.raw_outcomes_unavailable"


def test_portable_subset_validates_only_selected_winsorization_declarations(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    n = 30
    frame = pa.table(
        {
            "unit": list(range(2 * n)),
            "arm": ["control"] * n + ["treatment"] * n,
            "plain": [float(10 + i % 5) for i in range(2 * n)],
            "capped": [float(20 + i % 8) for i in range(2 * n)],
        }
    )
    metrics = [
        MetricSpec(name="plain"),
        MetricSpec(name="capped", winsorization={"upper_value": 25.0}),
    ]
    original_experiment, original_resolver = from_frame(
        frame, shape="summary", unit="unit", group="arm", control="control", metrics=metrics
    )
    path = tmp_path / "portable-winsorization.parquet"
    export_moments(original_experiment, original_resolver, path)
    rows = pq.read_table(path).to_pylist()

    full_experiment, full_resolver = from_moments(rows, control="control", metrics=metrics)
    subset_experiment, subset_resolver = from_moments(
        rows, control="control", metrics={"plain": "mean"}
    )
    full_plain = {
        result.group_id: result.require_lift()
        for result in _lift_rows(view_readout(full_experiment, full_resolver))
        if result.metric == "plain"
    }
    subset_plain = {
        result.group_id: result.require_lift()
        for result in _lift_rows(view_readout(subset_experiment, subset_resolver))
        if result.metric == "plain"
    }
    assert set(subset_plain) == set(full_plain) == {"treatment"}
    for group, observed in subset_plain.items():
        expected = full_plain[group]
        assert (observed.value, observed.lb, observed.ub) == pytest.approx(
            (expected.value, expected.lb, expected.ub), rel=1e-12
        )
    assert subset_plain["treatment"].value == pytest.approx(0.0, abs=1e-12)

    with pytest.raises(CapabilityError) as missing:
        from_moments(rows, control="control", metrics={"capped": "mean"})
    assert missing.value.code == "moments.winsorization.metadata_missing"

    malformed = [dict(row) for row in rows]
    capped_row = next(row for row in malformed if row["metric"] == "capped")
    capped_row["moments_format"] = 7
    with pytest.raises(WireFormatError) as global_refusal:
        from_moments(malformed, control="control", metrics={"plain": "mean"})
    assert global_refusal.value.code == "moments.format.mixed"


def _score_spec(*, cuped: bool, missing: Any = "error", families: int = 2) -> MetricSpec:
    """``score``, with ``families`` scalar CUPED families when ``cuped``.

    Two families export in format 13; one exports in format 12.
    """
    from increment import Method
    from increment.frame import CupedCovariate

    methods = tuple(
        Method.cuped(name=column, covariates=CupedCovariate(name=column, kind="continuous"))
        for column in (("history_a", "history_b")[:families] if cuped else ())
    )
    return MetricSpec(
        name="score",
        type="mean",
        missing=missing,
        decision_method=methods[0] if methods else None,
        sensitivity_methods=methods[1:],
    )


def _exported_score_rows(
    tmp_path, *, cuped: bool, zero_filled: bool = False, families: int = 2
) -> list[dict[str, Any]]:
    """Export a unit summary of 40 units per arm whose every tenth ``score`` is missing.

    ``zero_filled`` also exports ``filled``, the same column read with missing values as 0.
    """
    import math

    import pyarrow as pa
    import pyarrow.parquet as pq

    records = [
        {
            "unit": f"{arm}-{i}",
            "arm": arm,
            "score": None if i % 10 == 0 else 5.0 + a + math.sin(i + a),
            "history_a": 4.0 + math.sin(i + a),
            "history_b": float((i * 7) % 13),
        }
        for a, arm in enumerate(("control", "treatment"))
        for i in range(40)
    ]
    experiment, resolver = from_frame(
        pa.Table.from_pylist(records),
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics=[
            _score_spec(cuped=cuped, missing="skip", families=families),
            *(
                [MetricSpec(name="filled", value_column="score", missing="zero")]
                if zero_filled
                else []
            ),
        ],
    )
    path = tmp_path / "score.parquet"
    export_moments(experiment, resolver, path)
    rows = pq.read_table(path).to_pylist()
    assert {row["moments_format"] for row in rows} == {13 if cuped and families > 1 else 12}
    return rows


def _score_populations(rows: list[dict[str, Any]], spec: MetricSpec) -> set[str | None]:
    experiment, resolver = from_moments(rows, metrics=[spec], control="control")
    return {
        row.population
        for row in _lift_rows(view_readout(experiment, resolver))
        if row.metric == "score"
    }


def test_frame_moments_export_reopen_preserves_skip_population_label(tmp_path):
    rows = _exported_score_rows(tmp_path, cuped=False)
    declared = _score_populations(rows, _score_spec(cuped=False, missing="skip"))

    assert None not in declared
    assert _score_populations(rows, _score_spec(cuped=False)) == declared


def test_cuped_evidence_moments_export_preserves_skip_missingness(tmp_path):
    rows = _exported_score_rows(tmp_path, cuped=True)
    declared = _score_populations(rows, _score_spec(cuped=True, missing="skip"))

    assert None not in declared
    assert _score_populations(rows, _score_spec(cuped=True)) == declared
    # Each outcome row and evidence envelope carries the same canonical map.
    assert {row.get("record_kind") for row in rows} == {None, "cuped_evidence"}
    assert {row.get("metric_missingness") for row in rows} == {'{"score":"skip"}'}


def _control_skipped_table():
    """Six units per arm; every control ``score`` is missing and the metric skips it."""
    import math

    import pyarrow as pa

    return pa.Table.from_pylist(
        [
            {
                "unit": f"{arm}-{i}",
                "arm": arm,
                "score": None if arm == "control" else 5.0 + math.sin(i),
            }
            for arm in ("control", "treatment")
            for i in range(6)
        ]
    )


def _outcome_cells(readouts: object) -> dict[tuple[str, str], tuple[object, ...]]:
    return {
        (row.metric, row.group_id): (row.failure_code, row.family_size, row.discovery)
        for row in cast(list[Any], readouts)
    }


def test_all_control_skipped_moments_export_reopens_to_the_live_missing_cell(tmp_path):
    import pyarrow.parquet as pq

    spec = MetricSpec(name="score", type="mean", missing="skip")
    experiment, resolver = from_frame(
        _control_skipped_table(),
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics=[spec],
    )
    live = _outcome_cells(run(experiment, resolver).readout())
    path = tmp_path / "control_skipped.parquet"
    export_moments(experiment, resolver, path)

    replay_experiment, replay_resolver = from_moments(
        pq.read_table(path).to_pylist(), metrics=[spec], control="control"
    )
    replay = _outcome_cells(run(replay_experiment, replay_resolver).readout())

    assert live[("score", "treatment")][0] == "readout.cell.missing_metric_observations"
    assert replay == live


@pytest.mark.filterwarnings("ignore::increment.errors.IncrementWarning")
def test_healthy_secondary_keeps_its_family_when_a_sibling_skips_all_control(tmp_path):
    import math

    import pyarrow as pa
    import pyarrow.parquet as pq

    records = [
        {
            "unit": f"{arm}-{i}",
            "arm": arm,
            "revenue": float(i % 5) + (1.0 if arm == "treatment" else 0.0),
            "score": None if arm == "control" else 5.0 + math.sin(i),
            "score2": float(i % 7) + 1.0 + (3.0 if arm == "treatment" else 0.0),
        }
        for arm in ("control", "treatment")
        for i in range(40)
    ]
    metrics = [
        MetricSpec(name="revenue", type="mean"),
        MetricSpec(name="score", type="mean", missing="skip"),
        MetricSpec(name="score2", type="mean"),
    ]
    plan = AnalysisPlan(primary="revenue", secondaries=["score", "score2"], q=0.10)
    experiment, resolver = from_frame(
        pa.Table.from_pylist(records),
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics=metrics,
        plan=plan,
    )
    live = _outcome_cells(run(experiment, resolver).readout())
    path = tmp_path / "family.parquet"
    export_moments(experiment, resolver, path)

    replay_experiment, replay_resolver = from_moments(
        pq.read_table(path).to_pylist(), metrics=metrics, control="control", plan=plan
    )
    replay = _outcome_cells(run(replay_experiment, replay_resolver).readout())

    assert replay == live
    assert live[("score2", "treatment")][1:] == (2, True)
    assert live[("score", "treatment")][0] == "readout.cell.missing_metric_observations"


@pytest.mark.parametrize("cuped", [False, True], ids=["format-12", "format-13"])
def test_moments_missing_value_account_counts_each_unit_once(tmp_path, cuped):
    from increment.frame import synthesise_metric
    from increment.sources import MomentsSource

    spec = _score_spec(cuped=cuped, missing="skip")
    rows = _exported_score_rows(tmp_path, cuped=cuped)
    source = MomentsSource(rows, metrics=[synthesise_metric(spec)], study_id="moments")

    account = source.missing_value_account(synthesise_metric(spec))

    # Every tenth unit is missing: four per arm of forty, however many envelopes ride along.
    assert account is not None
    assert account.units_by_arm == {"control": 40, "treatment": 40}
    assert account.observed_by_arm == {"control": 36, "treatment": 36}


def test_single_cuped_family_moments_account_counts_outcome_rows(tmp_path):
    from increment.frame import synthesise_metric
    from increment.sources import MomentsSource

    spec = _score_spec(cuped=True, missing="skip", families=1)
    rows = _exported_score_rows(tmp_path, cuped=True, families=1)
    source = MomentsSource(rows, metrics=[synthesise_metric(spec)], study_id="moments")

    account = source.missing_value_account(synthesise_metric(spec))

    # One CUPED family leaves the outcome rows in format 12, tagged with the covariate role.
    assert account is not None
    assert account.units_by_arm == {"control": 40, "treatment": 40}
    assert account.observed_by_arm == {"control": 36, "treatment": 36}

    experiment, resolver = from_moments(rows, metrics=[spec], control="control")
    replay = [
        row for row in _lift_rows(view_readout(experiment, resolver)) if row.metric == "score"
    ]
    assert replay and all(row.failure_code is None for row in replay)


def test_all_control_skipped_moments_account_reports_zero_observed_control(tmp_path):
    import pyarrow.parquet as pq

    from increment.frame import synthesise_metric
    from increment.sources import MomentsSource

    spec = MetricSpec(name="score", type="mean", missing="skip")
    experiment, resolver = from_frame(
        _control_skipped_table(),
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics=[spec],
    )
    path = tmp_path / "control_skipped.parquet"
    export_moments(experiment, resolver, path)
    rows = pq.read_table(path).to_pylist()
    source = MomentsSource(rows, metrics=[synthesise_metric(spec)], study_id="moments")

    account = source.missing_value_account(synthesise_metric(spec))

    assert account is not None
    assert account.units_by_arm == {"control": 6, "treatment": 6}
    assert account.observed_by_arm == {"control": 0, "treatment": 6}


@pytest.mark.parametrize("cuped", [False, True], ids=["format-12", "format-13"])
def test_moments_exports_without_the_map_still_reopen(tmp_path, cuped):
    earlier = [
        {key: value for key, value in row.items() if key != "metric_missingness"}
        for row in _exported_score_rows(tmp_path, cuped=cuped)
    ]

    assert _score_populations(earlier, _score_spec(cuped=cuped)) == {None}
    assert None not in _score_populations(earlier, _score_spec(cuped=cuped, missing="skip"))


@pytest.mark.parametrize(
    ("payload", "code"),
    [
        ("score", "moments.format.invalid"),
        ('["score"]', "moments.format.invalid"),
        ('{"score":"zero"}', "moments.format.invalid"),
        ('{"score":"skip","score":"skip"}', "moments.duplicate_key"),
        ('{"other":"skip","score":"skip"}', "moments.format.invalid"),
        (None, "moments.format.invalid"),
    ],
    ids=["not-json", "not-an-object", "other-policy", "duplicate", "conflicting", "partial"],
)
def test_moments_rows_with_an_invalid_or_disagreeing_skip_map_refuse(tmp_path, payload, code):
    rows = _exported_score_rows(tmp_path, cuped=False)
    rows[0] = {**rows[0], "metric_missingness": payload}

    with pytest.raises(WireFormatError) as refused:
        from_moments(rows, metrics=[_score_spec(cuped=False)], control="control")
    assert refused.value.code == code


def test_moments_replay_cannot_declare_skip_for_a_metric_the_export_did_not_skip(tmp_path):
    rows = _exported_score_rows(tmp_path, cuped=False, zero_filled=True)

    with pytest.raises(WireFormatError) as refused:
        from_moments(
            rows,
            metrics=[_score_spec(cuped=False), MetricSpec(name="filled", missing="skip")],
            control="control",
        )
    assert refused.value.code == "moments.plan.conflict"


@pytest.mark.parametrize("policy", ["zero", "error"])
def test_moments_source_cannot_declare_another_policy_for_a_metric_the_export_skipped(
    tmp_path, policy
):
    from increment.frame import synthesise_metric
    from increment.sources import MomentsSource

    rows = _exported_score_rows(tmp_path, cuped=False)

    with pytest.raises(WireFormatError) as refused:
        MomentsSource(
            rows,
            metrics=[synthesise_metric(_score_spec(cuped=False))],
            study_id="moments",
            metric_missingness={"score": policy},
        )
    assert refused.value.code == "moments.plan.conflict"


def test_moments_exports_of_different_metrics_share_one_column_schema(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    frame = pa.table(
        {
            "unit": list(range(40)),
            "arm": ["control", "treatment"] * 20,
            "value": [float(i % 7) for i in range(40)],
            "den": [1.0 + i % 3 for i in range(40)],
        }
    )
    specs = {
        "mean": MetricSpec(name="value"),
        "ratio": MetricSpec(name="per_den", type="ratio", numerator="value", denominator="den"),
    }
    tables = []
    for label, spec in specs.items():
        experiment, resolver = from_frame(
            frame, shape="summary", unit="unit", group="arm", control="control", metrics=[spec]
        )
        export_moments(experiment, resolver, tmp_path / f"{label}.parquet")
        tables.append(pq.read_table(tmp_path / f"{label}.parquet"))

    combined = pa.concat_tables(tables)
    declared = {"n": "int64", "successes": "int64", "ref_den": "double", "cden3": "double"}
    assert {name: str(combined.schema.field(name).type) for name in declared} == declared
    assert combined.schema.field("x_role").type == pa.string()


@pytest.mark.slow
@pytest.mark.integration
def test_mixed_winsorization_metrics_survive_run_and_export(tmp_path):
    """A fixed-value-winsorized metric and an unwinsorized one must both
    survive run() and export(), despite differing winsor-percentile dtypes."""
    from datetime import datetime

    import ibis

    from tests.analysis_factory import _make_event_log_table

    winsorized = MeanMetric(
        name="revenue",
        entity="user_id",
        fact="purchase",
        aggregation="sum",
        winsorization=Winsorization(upper_value=1_000.0),
    )
    plain = MeanMetric(
        name="revenue_unwinsorized",
        entity="user_id",
        fact="purchase",
        aggregation="sum",
    )
    # `con` (the shared micro fixture) is too thin for infer_lift's guards on
    # any relative-lift estimate; build a bigger-but-still-local warehouse so
    # run()/export() exercise the real end-to-end path without the slow
    # seeded warehouse.
    extra_rows = []
    for i in range(15):
        for arm, group in (("c", "control"), ("t", "treatment")):
            uid = f"extra_{arm}{i}"
            extra_rows.append(
                {
                    "event_at": datetime(2025, 1, 16, 9, 0, 0),
                    "user_id": uid,
                    "session_id": f"s_{uid}",
                    "event": "page_view",
                    "experiment_id": "new_onboarding_v2",
                    "group_id": group,
                    "revenue": None,
                    "duration_s": None,
                    "country_code": "US",
                    "device_type": "web",
                    "plan": "free",
                }
            )
            extra_rows.append(
                {
                    "event_at": datetime(2025, 1, 17, 9, 0, 0),
                    "user_id": uid,
                    "session_id": f"s_{uid}",
                    "event": "purchase",
                    "experiment_id": None,
                    "group_id": None,
                    "revenue": (10.0 + i) if arm == "c" else (12.0 + i * 1.1),
                    "duration_s": None,
                    "country_code": "US",
                    "device_type": "web",
                    "plan": "free",
                }
            )
    con = ibis.duckdb.connect()
    _make_event_log_table(con, extra_rows=extra_rows)

    experiment, resolver = _analysis_with_metrics(
        con,
        "examples/definitions",
        [winsorized, plain],
        store="none",
    )

    from increment.estimation.engine import Method

    results = view_readout(experiment, resolver, decision_method=Method(name="unadjusted"))
    assert {e.metric for e in _lift_rows(results)} == {"revenue", "revenue_unwinsorized"}

    path = tmp_path / "mixed-winsorization-moments.parquet"
    export_moments(experiment, resolver, path)
    import pyarrow.parquet as pq

    exported = pq.read_table(path).to_pylist()
    assert {row["metric"] for row in exported} == {"revenue", "revenue_unwinsorized"}


def test_from_unit_panel_control_and_design_mutually_exclusive():
    import pandas as pd

    df = pd.DataFrame(
        {
            "user_id": ["u1", "u1", "u2", "u2"],
            "variant": ["treatment", "treatment", "control", "control"],
            "day": ["2026-01-01", "2026-01-02", "2026-01-01", "2026-01-02"],
            "revenue": [10.0, 20.0, 5.0, 7.0],
        }
    )
    design = Observational(
        control_group="control", adjustment=AdjustmentSet(covariates=("revenue",))
    )
    with pytest.raises(InvalidRequestError) as both:
        from_frame(
            df,
            shape="panel",
            unit="user_id",
            group="variant",
            date="day",
            control="control",
            metrics={"revenue": "mean"},
            design=design,
        )
    with pytest.raises(InvalidRequestError) as neither:
        from_frame(
            df,
            shape="panel",
            unit="user_id",
            group="variant",
            date="day",
            metrics={"revenue": "mean"},
        )
    assert both.value.code == neither.value.code == "query.fact_resolution.pass_exactly_one"


def test_from_moments_control_and_design_mutually_exclusive():
    rows = [
        {
            "experiment_id": "e",
            "metric": "revenue",
            "group_id": g,
            "n": 10,
            "sum_y": s,
            "sum_y2": q,
        }
        for g, s, q in (("T", 45.0, 240.0), ("C", 30.0, 110.0))
    ]
    design = Observational(control_group="C", adjustment=AdjustmentSet(covariates=("sum_y",)))
    with pytest.raises(InvalidRequestError) as both:
        from_moments(rows, metrics={"revenue": "mean"}, control="C", design=design)
    with pytest.raises(InvalidRequestError) as neither:
        from_moments(rows, metrics={"revenue": "mean"})
    assert both.value.code == neither.value.code == "query.fact_resolution.pass_exactly_one"


def test_from_moments_run_refuses_call_time_epistemic_policy_kwargs():
    """The frame/moments seam has no execute() dispatch to forward
    alpha=/alternative=/inference=/margins=/null_lifts=/margins_abs= to.
    Analysis.run() used to silently ignore every one of these on this
    path (e.g. margins={'revenue': 0.02} returned a result
    byte-identical to omitting it entirely - a non-inferiority
    guardrail silently degrading to a test against 0, with no error).
    Each must now raise TypeError instead of no-oping."""
    from increment.estimators import AlwaysValid

    rows = _legacy_fixed10_rows()
    experiment, resolver = from_moments(rows, metrics={"revenue": "mean"}, control="control")
    baseline = _lift_rows(view_readout(experiment, resolver))
    assert baseline[0].require_lift().level == pytest.approx(0.95)

    with pytest.raises(TypeError):
        view_readout(experiment, resolver, alpha=0.01)
    with pytest.raises(TypeError):
        view_readout(experiment, resolver, alternative="greater")
    with pytest.raises(TypeError):
        view_readout(
            experiment, resolver, inference=AlwaysValid(registration=registration("gaussian"))
        )
    with pytest.raises(TypeError):
        view_readout(experiment, resolver, margins={"revenue": 0.02})
    with pytest.raises(TypeError):
        view_readout(experiment, resolver, null_lifts={"revenue": 0.02})
    with pytest.raises(TypeError):
        view_readout(experiment, resolver, margins_abs={"revenue": 0.02})


def test_from_moments_declared_plan_reaches_role_based_dispatch():
    """`Analysis.from_moments(..., plan=)` didn't exist before this fix --
    the classmethod accepted no `plan=` at all, despite `MomentsSource`
    (its underlying source) already supporting one, and `run()`'s own
    refusal message told a seam caller to declare policy "via the
    source's plan= construction argument" even though no `from_*` seam
    constructor actually exposed one -- a caller following that advice
    hit a second, more confusing `TypeError: unexpected keyword argument
    'plan'`. Proves `plan=` is now wired all the way through to
    `readouts.run()`'s role-based dispatch, not just accepted and
    dropped: a declared `primary="revenue"` stamps `role="primary"` and
    `discovery=None`, while the same rows with no `plan=` stay
    undeclared (`role=None`)."""
    rows = _legacy_fixed10_rows()
    undeclared_experiment, undeclared_resolver = from_moments(
        rows, metrics={"revenue": "mean"}, control="control"
    )
    assert view_readout(undeclared_experiment, undeclared_resolver)[0].role is None

    declared_experiment, declared_resolver = from_moments(
        rows, metrics={"revenue": "mean"}, control="control", plan=AnalysisPlan(primary="revenue")
    )
    result = _lift_rows(view_readout(declared_experiment, declared_resolver))[0]
    assert result.role == "primary"


def _v7_rows(experiment_id, ref_y_treatment, cy2):
    from increment.decision_wire import compiled_plan_to_json
    from increment.plan import compile_decision_plan
    from increment.semantics.models import MeanMetric

    plan = compiled_plan_to_json(
        compile_decision_plan(None, [MeanMetric(name="revenue", entity="user", fact="revenue")])
    )
    base = {
        "experiment_id": experiment_id,
        "metric": "revenue",
        "n": 200,
        "ref_x": None,
        "cx1": None,
        "cx2": None,
        "cxy": None,
        "ref_den": None,
        "cden1": None,
        "cden2": None,
        "cyden": None,
        "x_role": None,
        "winsor_lower_percentile": None,
        "winsor_upper_percentile": None,
        "winsor_lower_bound": None,
        "winsor_upper_bound": None,
        "winsor_n": None,
        "winsor_n_lower": None,
        "winsor_n_upper": None,
        "successes": None,
        "moments_format": 11,
        "decision_plan": plan,
    }
    return [
        {**base, "group_id": "treatment", "ref_y": ref_y_treatment, "cy1": 0.0, "cy2": cy2},
        {**base, "group_id": "control", "ref_y": 17.75, "cy1": 0.0, "cy2": 4450.0},
    ]


def test_moments_cube_refuses_duplicate_and_cross_experiment_arm_rows():
    """One cube is one experiment with exactly one row per (metric, group_id)."""
    import pytest

    from increment.errors import CodedError

    def run(rows):
        experiment, resolver = from_moments(rows, metrics={"revenue": "mean"}, control="control")
        return [
            (row.group_id, row.require_lift().value)
            for row in _lift_rows(view_readout(experiment, resolver))
        ]

    rows = _v7_rows("e1", 30.0, 5000.0)
    extra = {**rows[0], "ref_y": 99.0, "n": 5, "cy2": 10.0}

    with pytest.raises(CodedError) as excinfo:
        run([*rows, extra])
    assert excinfo.value.code == "moments.rows.duplicate"
    with pytest.raises(CodedError) as cross_experiment:
        run([*rows, *_v7_rows("e2", 99.0, 10.0)])
    assert cross_experiment.value.code == "moments.rows.experiment_conflict"

    def answer(cube):
        try:
            return run(cube)
        except CodedError as exc:
            return exc.code

    assert answer([*rows, extra]) == answer([extra, *rows])


def test_moments_cube_refuses_disjoint_arms_from_different_experiments():
    import pytest

    from increment.errors import CodedError

    rows = [_v7_rows("e1", 30.0, 5000.0)[1], _v7_rows("e2", 99.0, 10.0)[0]]
    for cube in (rows, list(reversed(rows))):
        with pytest.raises(CodedError) as refusal:
            from_moments(cube, metrics={"revenue": "mean"}, control="control")
        assert refusal.value.code == "moments.rows.experiment_conflict"
        assert refusal.value.context["experiments"] == ("e1", "e2")


def test_moments_cube_normalizes_arm_identity_before_duplicate_check():
    import pytest

    from increment.errors import CodedError

    rows = _v7_rows("e1", 30.0, 5000.0)
    rows[0]["group_id"] = 1
    extra = {**rows[0], "group_id": "1"}
    for cube in ([*rows, extra], [extra, *rows]):
        with pytest.raises(CodedError) as refusal:
            from_moments(cube, metrics={"revenue": "mean"}, control="control")
        assert refusal.value.code == "moments.rows.duplicate"


def test_moments_from_summaries_replays_mean_and_conversion_summary(tmp_path):
    import pandas as pd

    from increment.estimators import moments_from_summaries

    units = [
        {"unit": f"{group}-{index}", "arm": group, "value": value, "converted": converted}
        for group, values, conversions in (
            ("control", [0.0, 1.0, -1.0], [0, 1, 0]),
            ("treatment", [2.0, 3.0, 1.0], [1, 1, 0]),
        )
        for index, (value, converted) in enumerate(zip(values, conversions, strict=True))
    ]
    offset_units = [{**unit, "value": 1_000_000_000.0 + float(unit["value"])} for unit in units]
    original_experiment, original_resolver = from_frame(
        pd.DataFrame(offset_units),
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics={"value": "mean", "converted": "conversion"},
        experiment_id="summary-audit",
    )

    import pyarrow.parquet as pq

    source_export = tmp_path / "source.parquet"
    export_moments(original_experiment, original_resolver, source_export)
    source_rows = {
        (row["metric"], row["group_id"]): row for row in pq.read_table(source_export).to_pylist()
    }
    summaries = [
        {"metric": "value", "group_id": group, "n": 3, "mean": mean, "var": 1.0}
        for group, mean in (("control", 1_000_000_000.0), ("treatment", 1_000_000_002.0))
    ] + [
        {"metric": "converted", "group_id": group, "n": 3, "successes": successes}
        for group, successes in (("control", 1), ("treatment", 2))
    ]
    exported = moments_from_summaries(
        summaries,
        metrics={"value": "mean", "converted": "conversion"},
        control="control",
        study_id="summary-audit",
    )
    replay_experiment, replay_resolver = from_moments(
        exported, metrics={"value": "mean", "converted": "conversion"}, control="control"
    )
    original_rows = {
        row.metric: row for row in _lift_rows(view_readout(original_experiment, original_resolver))
    }
    replay_rows = {
        row.metric: row for row in _lift_rows(view_readout(replay_experiment, replay_resolver))
    }
    for metric, original_row in original_rows.items():
        replay_row = replay_rows[metric]
        assert replay_row.require_lift().value == pytest.approx(
            original_row.require_lift().value, abs=1e-10
        )
        assert replay_row.require_lift().lb == pytest.approx(
            original_row.require_lift().lb, abs=1e-10
        )
        assert replay_row.require_lift().ub == pytest.approx(
            original_row.require_lift().ub, abs=1e-10
        )
    assert {row["moments_format"] for row in exported} == {12}
    assert all(row["decision_plan"] and row["source_identity"] for row in exported)
    from increment.sources import WINSORIZATION_MOMENT_FIELDS

    assert all(all(field in row for field in WINSORIZATION_MOMENT_FIELDS) for row in exported)

    for row in exported:
        source_row = source_rows[(row["metric"], row["group_id"])]
        assert row["decision_plan"] == source_row["decision_plan"]
        assert row["source_identity"] == source_row["source_identity"]


@pytest.mark.parametrize(("n", "reason"), [(1, "below_two"), (30.0, "not_integer")])
def test_moments_from_summaries_requires_an_integer_mean_count_of_at_least_two(n, reason):
    from increment.errors import CodedError
    from increment.estimators import moments_from_summaries

    with pytest.raises(CodedError) as raised:
        moments_from_summaries(
            [
                {"metric": "value", "group_id": "control", "n": n, "mean": 2.0, "var": 9.0},
                {"metric": "value", "group_id": "treatment", "n": 2, "mean": 3.0, "var": 7.0},
            ],
            metrics={"value": "mean"},
            control="control",
        )
    assert raised.value.code == "moments.summaries.invalid"
    assert raised.value.context["reason"] == reason


def test_moments_from_summaries_preserves_optional_assignment_counts():
    import json

    from increment.estimators import moments_from_summaries
    from increment.sources import ASSIGNMENT_COUNTS_FIELD

    rows = moments_from_summaries(
        [
            {"metric": "value", "group_id": "control", "n": 2, "mean": 1.0, "var": 0.5},
            {"metric": "value", "group_id": "treatment", "n": 2, "mean": 2.0, "var": 0.5},
        ],
        metrics={"value": "mean"},
        control="control",
        assignment_counts={"control": 5, "treatment": 7},
    )
    for row in rows:
        payload = row[ASSIGNMENT_COUNTS_FIELD]
        assert isinstance(payload, str)
        assert json.loads(payload) == {"control": 5, "treatment": 7}
    experiment, resolver = from_moments(rows, metrics={"value": "mean"}, control="control")
    assert unit_counts(experiment, resolver) == {"control": 5, "treatment": 7}
    from increment.estimation.diagnostics import SRMResult

    result = srm(
        experiment,
        resolver,
        expected={"control": 5 / 12, "treatment": 7 / 12},
        inference="fixed",
    )
    assert isinstance(result, SRMResult)
    assert result.observed == {"control": 5, "treatment": 7}
    assert result.grain == "unit"


@pytest.mark.parametrize(
    "assignment_counts",
    [
        {"control": -1, "treatment": 1},
        {"control": True, "treatment": 1},
        {"control": 1},
    ],
)
def test_moments_from_summaries_rejects_invalid_assignment_counts(assignment_counts):
    from increment.errors import CodedError
    from increment.estimators import moments_from_summaries

    with pytest.raises(CodedError) as raised:
        moments_from_summaries(
            [
                {"metric": "value", "group_id": "control", "n": 2, "mean": 1.0, "var": 0.5},
                {"metric": "value", "group_id": "treatment", "n": 2, "mean": 2.0, "var": 0.5},
            ],
            metrics={"value": "mean"},
            control="control",
            assignment_counts=assignment_counts,
        )
    assert raised.value.code == "moments.summaries.invalid"


def test_moments_from_summaries_without_assignment_counts_refuses_count_operations():
    from increment.errors import CodedError
    from increment.estimators import moments_from_summaries
    from increment.semantics.design import Randomized
    from increment.workflows import health_check

    rows = moments_from_summaries(
        [
            {"metric": "value", "group_id": "control", "n": 2, "mean": 1.0, "var": 0.5},
            {"metric": "value", "group_id": "treatment", "n": 2, "mean": 2.0, "var": 0.5},
        ],
        metrics={"value": "mean"},
        control="control",
    )
    experiment, resolver = from_moments(
        rows,
        metrics={"value": "mean"},
        design=Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme="independent",
        ),
    )
    with pytest.raises(CodedError) as counts:
        unit_counts(experiment, resolver)
    assert counts.value.code == "source.moments.assignment_counts"
    with pytest.raises(CodedError) as refused:
        srm(experiment, resolver, expected={"control": 0.5, "treatment": 0.5})
    assert refused.value.code == "source.moments.assignment_counts"
    allocation = next(
        check
        for check in health_check(
            experiment, resolver, expected_allocation={"control": 0.5, "treatment": 0.5}
        ).checks
        if check.check == "assigned_allocation"
    )
    assert allocation.analysis_population == "assigned"
    assert allocation.availability == "unavailable"
    assert allocation.code == "source.moments.assignment_counts"


@pytest.mark.parametrize(
    "row, metric_type, accepted",
    [
        (
            {"metric": "value", "group_id": "control", "n": 2, "successes": 1, "mean": 0.9},
            "conversion",
            "successes",
        ),
        (
            {"metric": "value", "group_id": "control", "n": 2, "successes": 1, "cluster": "store"},
            "conversion",
            "successes",
        ),
        (
            {"metric": "value", "group_id": "control", "n": 30, "mean": 5.0, "sd": 1.0},
            "mean",
            "var",
        ),
    ],
)
def test_moments_from_summaries_rejects_unexpected_row_fields(row, metric_type, accepted):
    from increment.errors import CodedError
    from increment.estimators import moments_from_summaries

    with pytest.raises(CodedError) as raised:
        moments_from_summaries(
            [row],
            metrics={"value": metric_type},
            control="control",
        )
    assert raised.value.code == "moments.summaries.invalid"
    assert raised.value.context["reason"] == "unknown_field"
    expected = raised.value.context["expected"]
    assert isinstance(expected, tuple) and accepted in expected


def test_moments_from_summaries_refuses_metrics_without_control_or_rows():
    from increment.errors import CodedError
    from increment.estimators import moments_from_summaries

    for rows, reason in (
        (
            [{"metric": "value", "group_id": "treatment", "n": 2, "mean": 2.0, "var": 0.5}],
            "missing_control_row",
        ),
        (
            [{"metric": "other", "group_id": "control", "n": 2, "mean": 1.0, "var": 0.5}],
            "unknown_metric",
        ),
    ):
        with pytest.raises(CodedError) as raised:
            moments_from_summaries(
                rows,
                metrics={"value": "mean"},
                control="control",
            )
        assert raised.value.code == "moments.summaries.invalid"
        assert raised.value.context["reason"] == reason


def test_moments_from_summaries_conversion_family_matches_canonicalizer():
    from increment._bernoulli_moments import canonical_bernoulli_family
    from increment.estimators import moments_from_summaries

    summarized = moments_from_summaries(
        [
            {"metric": "converted", "group_id": "control", "n": 7, "successes": 5},
            {"metric": "converted", "group_id": "treatment", "n": 7, "successes": 5},
        ],
        metrics={"converted": "conversion"},
        control="control",
    )
    expected = canonical_bernoulli_family(7, 5)
    for row in summarized:
        assert tuple(row[key] for key in ("ref_y", "cy1", "cy2")) == expected


def test_moments_from_summaries_refuses_nonfinite_derived_mean_moments():
    from increment.errors import CodedError
    from increment.estimators import moments_from_summaries

    with pytest.raises(CodedError) as raised:
        moments_from_summaries(
            [
                {"metric": "value", "group_id": "control", "n": 100, "mean": 0.0, "var": 1e307},
                {"metric": "value", "group_id": "treatment", "n": 100, "mean": 1.0, "var": 1.0},
            ],
            metrics={"value": "mean"},
            control="control",
        )
    assert raised.value.code == "moments.summaries.invalid"


def test_moments_from_summaries_rejects_invalid_study_id_before_plan_compile(monkeypatch):
    import increment.summaries as summaries
    from increment.errors import CodedError
    from increment.estimators import moments_from_summaries

    def unexpected_compile(*_args, **_kwargs):
        raise AssertionError("invalid study ID must be rejected before plan compilation")

    monkeypatch.setattr(summaries, "_wire_metadata", unexpected_compile)
    with pytest.raises(CodedError) as raised:
        moments_from_summaries(
            [
                {"metric": "value", "group_id": "control", "n": 2, "mean": 1.0, "var": 0.5},
                {"metric": "value", "group_id": "treatment", "n": 2, "mean": 2.0, "var": 0.5},
            ],
            metrics={"value": "mean"},
            control="control",
            study_id="",
        )
    assert raised.value.code == "moments.summaries.invalid"


def test_moments_from_summaries_rejects_unknown_metric_type():
    from increment.errors import CodedError
    from increment.estimators import moments_from_summaries

    with pytest.raises(CodedError) as raised:
        moments_from_summaries([], metrics={"value": "maen"}, control="control")
    assert raised.value.code == "moments.summaries.invalid"


def test_moments_from_summaries_runs_two_arm_example():
    from increment.estimators import moments_from_summaries

    rows = moments_from_summaries(
        [
            {"metric": "value", "group_id": "control", "n": 100, "mean": 100.0, "var": 4.0},
            {"metric": "value", "group_id": "treatment", "n": 100, "mean": 110.0, "var": 4.0},
        ],
        metrics={"value": "mean"},
        control="control",
    )
    assert view_readout(*from_moments(rows, metrics={"value": "mean"}, control="control"))


@pytest.mark.parametrize(
    "summary_rows, metric_types",
    [
        (
            [
                {"metric": "value", "group_id": "control", "n": 2, "mean": 1.0, "var": -1.0},
                {"metric": "value", "group_id": "treatment", "n": 2, "mean": 2.0, "var": 1.0},
            ],
            {"value": "mean"},
        ),
        (
            [
                {
                    "metric": "value",
                    "group_id": "control",
                    "n": 2,
                    "mean": float("nan"),
                    "var": 1.0,
                },
                {"metric": "value", "group_id": "treatment", "n": 2, "mean": 2.0, "var": 1.0},
            ],
            {"value": "mean"},
        ),
        (
            [
                {
                    "metric": "value",
                    "group_id": "control",
                    "n": 2,
                    "mean": 1.0,
                    "var": float("inf"),
                },
                {"metric": "value", "group_id": "treatment", "n": 2, "mean": 2.0, "var": 1.0},
            ],
            {"value": "mean"},
        ),
        (
            [
                {"metric": "converted", "group_id": "control", "n": 2, "successes": 3},
                {"metric": "converted", "group_id": "treatment", "n": 2, "successes": 1},
            ],
            {"converted": "conversion"},
        ),
        (
            [
                {"metric": "converted", "group_id": "control", "n": 2, "successes": 1.5},
                {"metric": "converted", "group_id": "treatment", "n": 2, "successes": 1},
            ],
            {"converted": "conversion"},
        ),
    ],
)
def test_moments_from_summaries_refuses_invalid_summary_values(summary_rows, metric_types):
    from increment.errors import CodedError
    from increment.estimators import moments_from_summaries

    with pytest.raises(CodedError) as raised:
        moments_from_summaries(summary_rows, metrics=metric_types, control="control")
    assert raised.value.code == "moments.summaries.invalid"


@pytest.mark.parametrize("metric_type", ["ratio", "covariate", "cluster", "sequential"])
def test_moments_from_summaries_refuses_unsupported_requests(metric_type):
    from increment.errors import CodedError
    from increment.estimators import moments_from_summaries

    with pytest.raises(CodedError) as raised:
        moments_from_summaries(
            [],
            metrics={"value": metric_type},
            control="control",
        )
    assert raised.value.code == "moments.summaries.unsupported"
    assert raised.value.context["route"] == "from_unit_summary"


def _two_arm_mean_rows() -> list[dict[str, object]]:
    from increment.estimators import moments_from_summaries

    return moments_from_summaries(
        [
            {"metric": "x", "group_id": "control", "n": 30, "mean": 5.0, "var": 1.0},
            {"metric": "x", "group_id": "treatment", "n": 30, "mean": 5.5, "var": 1.0},
        ],
        metrics={"x": "mean"},
        control="control",
    )


def test_from_moments_names_the_available_metrics_for_a_metric_not_in_the_rows():
    with pytest.raises(WireFormatError) as raised:
        from_moments(_two_arm_mean_rows(), metrics={"y": "mean"}, control="control")
    assert raised.value.code == "moments.plan.invalid"
    assert raised.value.context["reason"] == "metric_without_rows"
    assert raised.value.context["available"] == ("x",)


def test_from_moments_refuses_a_dataframe_or_table_with_its_row_conversion():
    import pandas as pd
    import pyarrow as pa

    rows = _two_arm_mean_rows()
    for table, input_type, route in (
        (pd.DataFrame(rows), "DataFrame", '.to_dict("records")'),
        (pa.Table.from_pylist(rows), "Table", ".to_pylist()"),
    ):
        with pytest.raises(InvalidRequestError) as raised:
            from_moments(cast(Any, table), metrics={"x": "mean"}, control="control")
        assert raised.value.code == "source.frame.input_type"
        assert raised.value.context == {
            "constructor": "from_moments",
            "input_type": input_type,
            "route": route,
        }


def test_boolean_moment_control_preserves_count_only_literal_false(tmp_path):
    import json

    import pandas as pd
    import pyarrow.parquet as pq

    original_experiment, original_resolver = from_frame(
        pd.DataFrame(
            {
                "unit": ["c1", "c2", "t1", "t2"],
                "arm": ["control", "control", "treatment", "treatment"],
                "y": [1.0, 2.0, 3.0, 4.0],
            }
        ),
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics={"y": "mean"},
    )
    path = tmp_path / "literal-false-count-only.parquet"
    export_moments(original_experiment, original_resolver, path)
    rows = pq.read_table(path).to_pylist()
    counts = {"True": 2, "treatment": 2, "False": 2}
    expected_counts = {"true": 2, "treatment": 2, "False": 2}
    for row in rows:
        row["assignment_counts"] = json.dumps(counts)
        row["group_id"] = True if row["group_id"] == "treatment" else "treatment"
    replay_experiment, replay_resolver = from_moments(rows, metrics={"y": "mean"}, control="False")
    assert unit_counts(replay_experiment, replay_resolver) == expected_counts


def test_rowless_moments_export_refuses_without_writing_or_overwriting(tmp_path):
    import pyarrow as pa

    records = [
        {"unit": f"{arm}-{i}", "arm": arm, "score": None}
        for arm in ("control", "treatment")
        for i in range(6)
    ]
    experiment, resolver = from_frame(
        pa.Table.from_pylist(records),
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics=[MetricSpec(name="score", type="mean", missing="skip")],
    )
    path = tmp_path / "rowless.parquet"
    path.write_bytes(b"previous export")
    with pytest.raises(CapabilityError) as refused:
        export_moments(experiment, resolver, path)
    assert refused.value.code == "evidence.operation_unavailable"
    assert path.read_bytes() == b"previous export"
    absent = tmp_path / "absent.parquet"
    with pytest.raises(CapabilityError):
        export_moments(experiment, resolver, absent)
    assert not absent.exists()


def _cuped_metric(name: str, missing: Any) -> MetricSpec:
    """``name`` with two scalar CUPED families, each adjusting on its own history column."""
    from increment import Method
    from increment.frame import CupedCovariate

    methods = tuple(
        Method.cuped(name=column, covariates=CupedCovariate(name=column, kind="continuous"))
        for column in (f"{name}_history_a", f"{name}_history_b")
    )
    return MetricSpec(
        name=name,
        type="mean",
        missing=missing,
        decision_method=methods[0],
        sensitivity_methods=methods[1:],
    )


def test_all_null_multi_family_cuped_export_refuses_without_overwriting(tmp_path):
    import pyarrow as pa

    records = [
        {
            "unit": f"{arm}-{i}",
            "arm": arm,
            "score": None,
            "score_history_a": float(i),
            "score_history_b": float(2 * i),
        }
        for arm in ("control", "treatment")
        for i in range(6)
    ]
    experiment, resolver = from_frame(
        pa.Table.from_pylist(records),
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics=[_cuped_metric("score", "skip")],
    )
    path = tmp_path / "cuped_rowless.parquet"
    path.write_bytes(b"previous export")
    with pytest.raises(CapabilityError) as refused:
        export_moments(experiment, resolver, path)
    assert refused.value.code == "evidence.operation_unavailable"
    assert refused.value.context["constructor"] == "FrameTotalsSource"
    assert path.read_bytes() == b"previous export"


@pytest.mark.parametrize("method_kind", ["multicovariate", "categorical"])
def test_all_null_skip_categorical_or_multicovariate_cuped_export_refuses_without_overwriting(
    tmp_path, method_kind
):
    import pyarrow as pa

    from increment import Method
    from increment.frame import CupedCovariate

    if method_kind == "multicovariate":
        method = Method.cuped_multicovariate(
            covariates=[
                CupedCovariate(name="score_history_a", kind="continuous"),
                CupedCovariate(name="score_history_b", kind="continuous"),
            ]
        )
    else:
        method = Method.cuped_multicovariate(
            covariates=CupedCovariate(name="segment", kind="categorical")
        )
    records = [
        {
            "unit": f"{arm}-{i}",
            "arm": arm,
            "score": None,
            "score_history_a": float(i),
            "score_history_b": float(2 * i),
            "segment": "a" if i % 2 else "b",
        }
        for arm in ("control", "treatment")
        for i in range(6)
    ]
    experiment, resolver = from_frame(
        pa.Table.from_pylist(records),
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics=[MetricSpec(name="score", type="mean", missing="skip", decision_method=method)],
    )
    path = tmp_path / f"{method_kind}_rowless.parquet"
    path.write_bytes(b"previous export")
    with pytest.raises(CapabilityError) as refused:
        export_moments(experiment, resolver, path)
    assert refused.value.code == "evidence.operation_unavailable"
    assert path.read_bytes() == b"previous export"


def test_mixed_export_with_rowless_cuped_metric_refuses_without_overwriting(tmp_path):
    import pyarrow as pa

    metrics = [_cuped_metric("observed", "error"), _cuped_metric("score", "skip")]
    records = [
        {
            "unit": f"{arm}-{i}",
            "arm": arm,
            "observed": float(i % 3),
            "score": None,
            "observed_history_a": float(i),
            "observed_history_b": float(2 * i),
            "score_history_a": float(i),
            "score_history_b": float(2 * i),
        }
        for arm in ("control", "treatment")
        for i in range(6)
    ]
    experiment, resolver = from_frame(
        pa.Table.from_pylist(records),
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics=metrics,
    )
    path = tmp_path / "mixed_cuped.parquet"
    path.write_bytes(b"previous export")
    with pytest.raises(CapabilityError) as refused:
        export_moments(experiment, resolver, path)
    assert refused.value.code == "moments.cuped_evidence.empty_family"
    assert path.read_bytes() == b"previous export"


def test_write_moments_table_refuses_declared_metrics_without_rows(tmp_path):
    from increment.sources import MOMENTS_FORMAT, write_moments_table

    path = tmp_path / "empty.parquet"
    path.write_bytes(b"previous export")
    with pytest.raises(CapabilityError) as refused:
        write_moments_table(
            path, [], MOMENTS_FORMAT, constructor="MomentsSource", metric_declared=True
        )
    assert refused.value.code == "evidence.operation_unavailable"
    assert refused.value.context["constructor"] == "MomentsSource"
    assert path.read_bytes() == b"previous export"

    metric_free = tmp_path / "metric_free.parquet"
    write_moments_table(metric_free, [], MOMENTS_FORMAT, constructor="MomentsSource")
    assert metric_free.exists()
