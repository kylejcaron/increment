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
from increment.comparisons import ComparisonResult, ComparisonRow, UnitComparison
from increment.errors import CodedError
from increment.estimation.results import LiftEstimate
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


def test_summary_shape_comparison_matches_builtin_readout():
    experiment, reader = _setup(shape="summary")

    class MeanDifference(UnitComparison):
        def evaluate(self, units, *, control, treatments):
            import narwhals.stable.v2 as nw

            control_mean = units.filter(nw.col("group_id") == control)["value"].mean()
            return {
                arm: ComparisonResult(
                    estimate=units.filter(nw.col("group_id") == arm)["value"].mean() - control_mean
                )
                for arm in treatments
            }

    with reader:
        baseline = run(experiment, reader)
        result = run(experiment, reader, comparisons={"orders": [MeanDifference()]})
    rows = tuple(result.comparisons)
    (row,) = baseline.readout(experiment.views[0])
    builtin = cast(LiftEstimate, row)
    assert len(rows) == 1
    assert rows[0].n_control == builtin.n_control
    assert rows[0].n_treatment == builtin.n_treat
    assert builtin.mean_treat is not None and builtin.mean_control is not None
    assert rows[0].estimate == pytest.approx(builtin.mean_treat - builtin.mean_control)


def test_comparison_rows_keep_request_order_when_first_is_unavailable():
    experiment, reader = _setup(views=(View.daily(),))
    first = _Named("daily_only", grains={"daily"})
    second = _Named("all_grains")
    with reader:
        result = run(experiment, reader, comparisons={"orders": [first, second]})
    total = [row.comparison for row in result.comparisons if row.view == "total"]
    assert total == ["daily_only", "all_grains"]


def test_integer_day_axis_comparison_rows_sort_numerically():
    from increment.readouts import _comparisons

    class TotalOnly(MannWhitney):
        pass

    comparison = TotalOnly()
    view = View.daily()
    rows = []
    for ds in (1, 10, 2):
        rows.append(
            ComparisonRow(
                metric="orders",
                comparison=cast(str, comparison.name),
                view_hash=view.hash(),
                view="daily",
                segment=None,
                population="assigned",
                ds=ds,
                control="C",
                treatment="T",
                n_control=1,
                n_treatment=1,
                estimate=0.0,
                lower=None,
                upper=None,
                level=None,
                p_value=None,
                multiplicity_status="exploratory_unadjusted",
                notes=None,
                unavailable_reason=None,
                detail=None,
            )
        )
    plan = _comparisons.ComparisonPlan(
        _comparisons.ComparisonRequest({"orders": [comparison]}),
        {view.hash(): ()},
        {view.hash(): ()},
        (cast(Any, type("Metric", (), {"name": "orders"})()),),
        ((view, cast(Any, None)),),
    )
    ordered = _comparisons._ordered_rows(rows, plan, ("C", "T"))
    assert [row.ds for row in ordered] == [1, 2, 10]


def test_string_day_axis_comparison_rows_sort_numerically():
    from increment.readouts import _comparisons

    comparison = MannWhitney()
    view = View.daily()
    rows = [
        ComparisonRow(
            metric="orders",
            comparison=cast(str, comparison.name),
            view_hash=view.hash(),
            view="daily",
            segment=None,
            population="assigned",
            ds=ds,
            control="C",
            treatment="T",
            n_control=1,
            n_treatment=1,
            estimate=0.0,
            lower=None,
            upper=None,
            level=None,
            p_value=None,
            multiplicity_status="exploratory_unadjusted",
            notes=None,
            unavailable_reason=None,
            detail=None,
        )
        for ds in ("d1", "d10", "d2")
    ]
    plan = _comparisons.ComparisonPlan(
        _comparisons.ComparisonRequest({"orders": [comparison]}),
        {view.hash(): ()},
        {view.hash(): ()},
        (cast(Any, type("Metric", (), {"name": "orders"})()),),
        ((view, cast(Any, None)),),
    )
    ordered = _comparisons._ordered_rows(
        rows,
        plan,
        ("C", "T"),
        slice_order={
            (view.hash(), label): index for index, label in enumerate(("d1", "d2", "d10"))
        },
    )
    assert [row.ds for row in ordered] == ["d1", "d2", "d10"]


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
        baseline = run(experiment, reader)
        result = run(experiment, reader, comparisons={"orders": [MannWhitney()]})
    assert tuple(pickle.loads(pickle.dumps(result)).comparisons) == tuple(result.comparisons)
    assert tuple(copy.deepcopy(result).comparisons) == tuple(result.comparisons)
    assert pickle.loads(pickle.dumps(result)) == result
    assert copy.deepcopy(result) == result
    assert pickle.loads(pickle.dumps(baseline)) == baseline
    assert copy.deepcopy(baseline) == baseline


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
    return error.value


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
    error = _assert_refusal(experiment, reader, {"orders": [MannWhitney()]}, code)
    if code == "comparison.metric_unsupported":
        assert error.context["metric"] == "orders"


def test_sequential_and_source_hazards_refuse_before_read():
    from dataclasses import replace

    from increment.evidence import SequentialCaptureRequest

    experiment, reader = _setup()
    _assert_refusal(
        experiment,
        reader,
        {"orders": [MannWhitney()]},
        "comparison.sequential_unsupported",
        capture=SequentialCaptureRequest(finalized=True, as_of=date(2026, 1, 2)),
    )
    from increment.semantics.models import InferenceSpec

    for kind in ("asymptotic_mean",):
        declared, sequential_reader = _setup(plan=AnalysisPlan(inference=InferenceSpec(kind=kind)))
        context = dict(declared.analysis_context)
        plan_context = dict(context["plan"])
        plan_context["inference"] = AnalysisPlan(inference=InferenceSpec(kind=kind)).model_dump(
            mode="python", exclude_none=True
        )["inference"]
        context["plan"] = plan_context
        declared = replace(declared, analysis_context=context)
        _assert_refusal(
            declared,
            sequential_reader,
            {"orders": [MannWhitney()]},
            "comparison.sequential_unsupported",
        )
        sequential_reader.close()
    context = dict(experiment.analysis_context)
    context["plan"] = {"inference": {"kind": "always_valid"}}
    declared = replace(experiment, analysis_context=context)
    _assert_refusal(
        declared, reader, {"orders": [MannWhitney()]}, "comparison.sequential_unsupported"
    )


def test_moments_source_refuses_custom_comparisons():
    from increment import from_moments
    from tests.test_analysis_moments import _legacy_fixed10_rows

    experiment, reader = from_moments(
        _legacy_fixed10_rows(),
        metrics=[MetricSpec(name="revenue", type="mean")],
        control="control",
    )
    _assert_refusal(
        experiment,
        reader,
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
