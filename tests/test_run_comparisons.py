from __future__ import annotations

import copy
import json
import pickle
import sys
from contextlib import contextmanager
from datetime import date
from typing import Any, Literal, cast

import pyarrow as pa
import pytest

from increment import AnalysisPlan, MetricSpec, View, from_frame, run
from increment.comparisons import ComparisonResult, UnitComparison
from increment.errors import CodedError
from increment.semantics.design import Randomized


class MannWhitney(UnitComparison):
    def evaluate(self, units, *, control, treatments):
        return {arm: ComparisonResult(estimate=0.5, p_value=0.2) for arm in treatments}


class _Named(MannWhitney):
    def __init__(self, name, grains=None):
        super().__init__()
        self.name = name
        if grains is not None:
            self.grains = frozenset(grains)


@contextmanager
def _frame_read_calls():
    calls = []
    previous = sys.getprofile()
    names = {"unit_frame", "unit_day_rows", "moments", "_ensure", "_bounded_day_panel"}

    def observe(frame, event, arg):
        if event == "call" and frame.f_code.co_name in names:
            if frame.f_globals.get("__name__", "").startswith("increment."):
                calls.append(frame.f_code.co_name)
        if previous is not None:
            previous(frame, event, arg)

    try:
        sys.setprofile(observe)
        yield calls
    finally:
        sys.setprofile(previous)


def _setup(
    *,
    shape: Literal["panel", "summary"] = "panel",
    views=(),
    metrics=None,
    design=None,
    plan=None,
    cluster=None,
    intervention_grain="unit",
):
    rows = []
    for unit, arm, value in (
        ("c1", "C", 1.0),
        ("c2", "C", 2.0),
        ("t1", "T", 3.0),
        ("t2", "T", 4.0),
    ):
        for day in (1, 2):
            rows.append((unit, arm, date(2026, 1, day), value + day - 1, unit))
    table = pa.table(
        {
            "unit": [row[0] for row in rows],
            "arm": [row[1] for row in rows],
            "ds": [row[2] for row in rows],
            "orders": [row[3] for row in rows],
            "orders2": [2 * row[3] for row in rows],
            "cluster_id": [row[4] for row in rows],
            "exposed_on": [date(2026, 1, 1) for row in rows],
        }
    )
    design = design or Randomized(control_group="C", allocation={"C": 1, "T": 1})
    metric_specs = metrics or [MetricSpec(name="orders", missing="zero")]
    if shape == "summary":
        table = table.take(pa.array([0, 2, 4, 6]))
        if cluster is None:
            experiment, reader = from_frame(
                table,
                shape="summary",
                unit="unit",
                group="arm",
                design=design,
                plan=plan,
                metrics=metric_specs,
            )
        else:
            experiment, reader = from_frame(
                table,
                shape="summary",
                unit="unit",
                group="arm",
                design=design,
                plan=plan,
                metrics=metric_specs,
                cluster=cluster,
                intervention_grain=intervention_grain,
            )
    else:
        experiment, reader = from_frame(
            table,
            shape="panel",
            unit="unit",
            group="arm",
            date="ds",
            exposure_date="exposed_on",
            design=design,
            plan=plan,
            metrics=metric_specs,
            cluster=cluster,
        )
    if views:
        experiment = experiment.with_views(*views)
    return experiment, reader


def test_run_returns_comparisons():
    experiment, reader = _setup(views=(View.daily(), View.asof()))
    with reader:
        result = run(experiment, reader, comparisons={"orders": [MannWhitney()]})
    assert len(result.comparisons) == 5
    assert {row.view for row in result.comparisons} == {"total", "daily", "asof"}
    assert all(row.control == "C" and row.treatment == "T" for row in result.comparisons)
    assert all(row.multiplicity_status == "exploratory_unadjusted" for row in result.comparisons)
    assert f"Custom comparisons: {len(result.comparisons)} exploratory rows" in repr(result)
    frame = result.comparisons.to_frame(backend="pyarrow")
    assert frame.column_names == [
        "metric",
        "comparison",
        "view_hash",
        "view",
        "segment",
        "population",
        "ds",
        "control",
        "treatment",
        "n_control",
        "n_treatment",
        "estimate",
        "lower",
        "upper",
        "level",
        "p_value",
        "multiplicity_status",
        "notes",
        "unavailable_reason",
        "detail",
    ]


def test_builtin_results_unchanged_with_comparisons():
    experiment, reader = _setup()
    before = experiment.to_json()
    with reader:
        baseline = run(experiment, reader, run_id="same")
        actual = run(experiment, reader, run_id="same", comparisons={"orders": [MannWhitney()]})
    assert tuple(
        (cell.identity, cell.identity.analysis_spec_hash) for cell in actual.cells
    ) == tuple((cell.identity, cell.identity.analysis_spec_hash) for cell in baseline.cells)
    assert tuple(cell.summary for cell in actual.cells) == tuple(
        cell.summary for cell in baseline.cells
    )
    assert actual.effects == baseline.effects
    assert actual.decisions == baseline.decisions
    assert actual.decisions.families == baseline.decisions.families
    assert cast(Any, actual.run).cell_scope_hashes == cast(Any, baseline.run).cell_scope_hashes
    assert len(baseline.comparisons) == 0
    assert experiment.to_json() == before
    assert (
        json.loads(experiment.to_json())["analysis_context"]["operation_parameters"]
        == json.loads(before)["analysis_context"]["operation_parameters"]
    )
    assert not repr(baseline).splitlines()[-1].startswith("Custom comparisons:")


def test_run_result_keeps_comparisons_through_pickle_and_deepcopy():
    experiment, reader = _setup()
    with reader:
        result = run(experiment, reader, comparisons={"orders": [MannWhitney()]})
    assert tuple(pickle.loads(pickle.dumps(result)).comparisons) == tuple(result.comparisons)
    assert tuple(copy.deepcopy(result).comparisons) == tuple(result.comparisons)


@pytest.mark.integration
def test_store_and_log_receive_builtins_only(tmp_path):
    from increment._run import RunResult
    from increment.store import DecisionLog, ParquetResultsStore

    experiment, reader = _setup(plan=AnalysisPlan(secondaries=["orders"]))
    compared_store = ParquetResultsStore(tmp_path / "compared")
    baseline_store = ParquetResultsStore(tmp_path / "baseline")
    compared_log = DecisionLog()
    baseline_log = DecisionLog()
    with reader:
        compared = run(
            experiment,
            reader,
            run_id="comparison-run",
            comparisons={"orders": [MannWhitney()]},
            results_store=compared_store,
            decision_log=compared_log,
        )
        baseline = run(
            experiment,
            reader,
            run_id="comparison-run",
            results_store=baseline_store,
            decision_log=baseline_log,
        )
    assert len(compared.comparisons) == 1
    assert tuple((cell.identity, cell.summary) for cell in compared.cells) == tuple(
        (cell.identity, cell.summary) for cell in baseline.cells
    )
    assert compared.decisions == baseline.decisions
    assert compared_log.events

    def logged(events):
        return tuple(
            (
                event.rule,
                event.threshold,
                event.alpha_spent,
                event.outcome,
                tuple(reference.identity for reference in event.references),
            )
            for event in events
        )

    assert logged(compared_log.events) == logged(baseline_log.events)
    handle = compared_store.open_run(
        experiment.experiment_id,
        compared.run.analysis_spec_hash,
        "comparison-run",
    )
    restored = RunResult.from_handle(handle, registration=experiment.registration)
    assert len(restored.comparisons) == 0


def _assert_refusal(experiment, reader, comparisons, code, **options):
    with _frame_read_calls() as reads, pytest.raises(CodedError) as error:
        run(experiment, reader, comparisons=comparisons, **options)
    assert error.value.code == code
    assert reads == []
    restored = pickle.loads(pickle.dumps(error.value))
    assert restored.code == code
    assert set(restored.context) == set(error.value.context)


@pytest.mark.parametrize(
    ("comparisons", "options", "code"),
    [
        ({"missing": [MannWhitney()]}, {}, "comparison.request_invalid"),
        ({"orders": [MannWhitney()]}, {"metrics": ["other"]}, "comparison.request_invalid"),
        (
            {"orders": [MannWhitney()]},
            {"exploratory_metrics": ["orders"]},
            "comparison.request_invalid",
        ),
        ({"orders": [_Named("same"), _Named("same")]}, {}, "comparison.request_invalid"),
        ({"orders": []}, {}, "comparison.request_invalid"),
        ({"orders": [object()]}, {}, "comparison.request_invalid"),
        ({"orders": [_Named("")]}, {}, "comparison.request_invalid"),
        ({"orders": [_Named("bad", {"hourly"})]}, {}, "comparison.request_invalid"),
        (
            {"orders": [MannWhitney()]},
            {"population": "triggered"},
            "kernel.request.population_scope_only",
        ),
    ],
)
def test_request_errors_refuse_before_read(comparisons, options, code):
    experiment, reader = _setup()
    _assert_refusal(experiment, reader, comparisons, code, **options)


@pytest.mark.parametrize(
    ("metric", "wire_type", "code"),
    [
        (
            MetricSpec(name="orders", type="ratio", numerator="orders", denominator="orders2"),
            None,
            "comparison.metric_unsupported",
        ),
        (
            MetricSpec(name="orders", type="quantile", value_column="orders", quantile=0.5),
            None,
            "comparison.metric_unsupported",
        ),
        (
            MetricSpec(name="orders", type="retention", value_column="orders", threshold_days=1),
            None,
            "comparison.metric_unsupported",
        ),
        (MetricSpec(name="orders"), "total", "comparison.metric_unsupported"),
        (MetricSpec(name="orders"), "active", "comparison.metric_unsupported"),
        (
            MetricSpec(name="orders", type="mean", winsorization={"lower_percentile": 0.1}),
            None,
            "comparison.metric_unsupported",
        ),
    ],
)
def test_design_and_metric_hazards_refuse_before_read(metric, wire_type, code):
    from dataclasses import replace

    experiment, reader = _setup(metrics=[metric])
    if wire_type is not None:
        spec = dict(experiment.metrics["orders"])
        spec["type"] = wire_type
        experiment = replace(experiment, metrics={"orders": spec})
    _assert_refusal(experiment, reader, {"orders": [MannWhitney()]}, code)


def test_sequential_and_source_hazards_refuse_before_read():
    from dataclasses import replace
    from types import SimpleNamespace

    from increment.evidence import SequentialCaptureRequest

    experiment, reader = _setup()
    _assert_refusal(
        experiment,
        reader,
        {"orders": [MannWhitney()]},
        "comparison.sequential_unsupported",
        capture=SequentialCaptureRequest(finalized=True, as_of=date(2026, 1, 2)),
    )
    _assert_refusal(
        experiment,
        reader,
        {"orders": [MannWhitney()]},
        "comparison.sequential_unsupported",
        decision_method=SimpleNamespace(sequential_policy=SimpleNamespace(kind="always_valid")),
    )
    context = dict(experiment.analysis_context)
    context["plan"] = {"inference": {"kind": "always_valid"}}
    declared = replace(experiment, analysis_context=context)
    _assert_refusal(
        declared, reader, {"orders": [MannWhitney()]}, "comparison.sequential_unsupported"
    )

    from increment import from_moments
    from tests.test_analysis_moments import _legacy_fixed10_rows

    moments_experiment, moments_reader = from_moments(
        _legacy_fixed10_rows(),
        metrics=[MetricSpec(name="revenue", type="mean")],
        control="control",
    )
    _assert_refusal(
        moments_experiment,
        moments_reader,
        {"revenue": [MannWhitney()]},
        "evidence.unit_rows_unavailable",
    )


@pytest.mark.parametrize("intervention_grain", ["cluster", "unit"])
def test_clustered_design_refuses_comparisons_before_read(intervention_grain):
    experiment, reader = _setup(
        shape="summary", cluster="cluster_id", intervention_grain=intervention_grain
    )
    _assert_refusal(
        experiment,
        reader,
        {"orders": [MannWhitney()]},
        "comparison.design_unsupported",
    )


@pytest.mark.parametrize("mechanism", ["observational", "encouragement"])
def test_nonrandomized_design_refuses_comparisons_before_read(mechanism):
    from dataclasses import replace

    experiment, reader = _setup()
    design = dict(experiment.design)
    design["mechanism"] = mechanism
    experiment = replace(experiment, design=design)
    _assert_refusal(
        experiment,
        reader,
        {"orders": [MannWhitney()]},
        "comparison.design_unsupported",
    )


def test_switchback_design_refuses_comparisons_before_read():
    import polars as pl

    from increment import from_switchback_frame
    from increment.semantics.assignment import (
        IndependentBernoulliOrder,
        SwitchbackAssignment,
        SwitchbackWindow,
    )

    rows = [
        {
            "unit": unit,
            "cycle": cycle,
            "period": period,
            "step": 0,
            "arm": arm,
            "orders": float(value),
        }
        for unit, cycle, period, arm, value in (
            ("u1", 0, 0, "C", 1),
            ("u1", 0, 1, "T", 2),
            ("u1", 1, 0, "T", 3),
            ("u1", 1, 1, "C", 4),
            ("u2", 0, 0, "T", 5),
            ("u2", 0, 1, "C", 6),
            ("u2", 1, 0, "C", 7),
            ("u2", 1, 1, "T", 8),
        )
    ]
    experiment, reader = from_switchback_frame(
        pl.DataFrame(rows),
        unit="unit",
        cycle="cycle",
        period="period",
        step="step",
        group="arm",
        metrics={"orders": "mean"},
        identification=Randomized(control_group="C", allocation={"C": 0.5, "T": 0.5}),
        assignment=SwitchbackAssignment(
            sequence=IndependentBernoulliOrder(probability_ct=0.5),
            window=SwitchbackWindow(washout_steps=0, observation_steps=1),
        ),
    )
    _assert_refusal(
        experiment,
        reader,
        {"orders": [MannWhitney()]},
        "comparison.design_unsupported",
    )


def test_refusal_precedence():
    from dataclasses import replace

    from increment import from_moments
    from tests.test_analysis_moments import _legacy_fixed10_rows

    experiment, reader = _setup()
    _assert_refusal(
        experiment,
        reader,
        {"missing": [MannWhitney()]},
        "comparison.request_invalid",
        capture=object(),
    )

    moments_experiment, moments_reader = from_moments(
        _legacy_fixed10_rows(),
        metrics=[MetricSpec(name="revenue", type="mean")],
        control="control",
    )
    only_daily = _Named("daily", {"daily"})
    _assert_refusal(
        moments_experiment,
        moments_reader,
        {"revenue": [only_daily]},
        "evidence.unit_rows_unavailable",
    )

    summary_experiment, summary_reader = _setup(shape="summary")
    summary_experiment = replace(summary_experiment, views=(View.daily(),))
    _assert_refusal(
        summary_experiment,
        summary_reader,
        {"orders": [MannWhitney()]},
        "evidence.grain_unavailable",
    )
