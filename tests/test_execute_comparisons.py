from __future__ import annotations

from datetime import date
from typing import Any, cast

import narwhals.stable.v2 as nw
import pyarrow as pa
import pytest

from increment import MetricSpec, View, from_frame, run
from increment._run import _run_with_comparisons
from increment.comparisons import ComparisonResult, PairwiseComparison, UnitComparison
from increment.errors import CodedError
from increment.readouts._comparisons import ComparisonRequest
from increment.semantics.design import Randomized


def _experiment(
    *,
    views=None,
    empty_a=False,
    empty_c=False,
    window_days=None,
    extra_metric=False,
    allocation=True,
):
    if views is None:
        views = (View.overall(),)
    rows = []
    by_day = {
        "c1": (5.0, 0.0, 0.0),
        "c2": (0.0, 1.0, 0.0),
        "c3": (0.0, 3.0, 0.0),
        "b1": (0.0, -1.0, 0.0),
        "b2": (1.0, 2.0, 0.0),
        "b3": (7.0, 2.0, 0.0),
        "a1": (0.0, -1.0, 0.0),
        "a2": (1.0, 2.0, 0.0),
        "a3": (7.0, 2.0, 0.0),
    }
    for unit, arm, _value in (
        ("c1", "C", 5.0),
        ("c2", "C", 0.0),
        ("c3", "C", 3.0),
        ("b1", "B", 7.0),
        ("b2", "B", 0.0),
        ("b3", "B", 1.0),
        ("a1", "A", 7.0),
        ("a2", "A", 0.0),
        ("a3", "A", 1.0),
    ):
        if (empty_a and arm == "A") or (empty_c and arm == "C"):
            continue
        for day in range(1, 4):
            day_value = by_day[unit][day - 1]
            rows.append((unit, arm, date(2026, 1, day), day_value))
    table = pa.table(
        {
            "unit": [r[0] for r in rows],
            "arm": [r[1] for r in rows],
            "ds": [r[2] for r in rows],
            "orders": [r[3] for r in rows],
            **({"revenue": [r[3] * 2 for r in rows]} if extra_metric else {}),
            "exposed_on": [date(2026, 1, 1)] * len(rows),
            "region": ["east"] * len(rows),
        }
    )
    experiment, reader = from_frame(
        table,
        shape="panel",
        unit="unit",
        group="arm",
        date="ds",
        design=Randomized(
            control_group="C", allocation={"C": 1, "B": 1, "A": 1} if allocation else None
        ),
        metrics=[
            MetricSpec(name="orders", missing="zero", window_days=window_days),
            *([MetricSpec(name="revenue", missing="zero")] if extra_metric else []),
        ],
        exposure_date="exposed_on",
        breakouts=("region",),
    )
    additional = tuple(
        view for view in views if view.hash() not in {item.hash() for item in experiment.views}
    )
    if additional:
        experiment = experiment.with_views(*additional)
    return experiment, reader


class _Const(UnitComparison):
    def evaluate(self, units, *, control, treatments):
        return {arm: ComparisonResult(estimate=0.5, p_value=0.2) for arm in treatments}


def _request():
    return ComparisonRequest({"orders": (_Const(),)})


def _builtin_signature(result):
    return (
        tuple(cell.identity for cell in result.cells),
        tuple(None if cell.summary is None else cell.summary.point for cell in result.cells),
        tuple(None if cell.summary is None else cell.summary.intervals for cell in result.cells),
        result.effects,
        result.decisions,
        result.run.cell_scope_hashes,
    )


def test_single_view_builtins_identical_with_comparisons_frame():
    experiment, reader = _experiment()
    with reader:
        expected = run(experiment, reader, run_id="same")
        actual, rows = _run_with_comparisons(experiment, reader, _request(), run_id="same")
    assert _builtin_signature(actual) == _builtin_signature(expected)
    assert len(rows) == 2


def test_comparison_receives_raw_panel_values_for_cuped_metric():
    from increment import CupedCovariate, Method

    rows = [
        (unit, arm, date(2026, 1, day), value, covariate)
        for unit, arm, value, covariate in (
            ("c1", "C", 1.0, 0.0),
            ("c2", "C", 2.0, 1.0),
            ("c3", "C", 4.0, 2.0),
            ("a1", "A", 3.0, 0.0),
            ("a2", "A", 7.0, 1.0),
            ("a3", "A", 12.0, 2.0),
        )
        for day in (1, 2)
    ]
    experiment, reader = from_frame(
        pa.table(
            {
                "unit": [row[0] for row in rows],
                "arm": [row[1] for row in rows],
                "ds": [row[2] for row in rows],
                "orders": [row[3] for row in rows],
                "prior_orders": [row[4] for row in rows],
                "exposed_on": [date(2026, 1, 1)] * len(rows),
            }
        ),
        shape="panel",
        unit="unit",
        group="arm",
        date="ds",
        design=Randomized(control_group="C", allocation={"C": 1, "A": 1}),
        metrics=[
            MetricSpec(
                name="orders",
                missing="zero",
                decision_method=Method.cuped(
                    covariates=CupedCovariate(name="prior_orders", kind="continuous")
                ),
            )
        ],
        exposure_date="exposed_on",
    )

    class RawValues(UnitComparison):
        seen = None

        def evaluate(self, units, *, control, treatments):
            self.seen = {row["unit_id"]: row["value"] for row in units.iter_rows(named=True)}
            return {arm: ComparisonResult(estimate=0.0) for arm in treatments}

    comparison = RawValues()
    with reader:
        expected = run(experiment, reader, run_id="cuped-raw")
        actual, _ = _run_with_comparisons(
            experiment,
            reader,
            ComparisonRequest({"orders": (comparison,)}),
            run_id="cuped-raw",
        )
    assert comparison.seen == {"c1": 2.0, "c2": 4.0, "c3": 8.0, "a1": 6.0, "a2": 14.0, "a3": 24.0}
    assert _builtin_signature(actual) == _builtin_signature(expected)


@pytest.mark.integration
def test_single_view_builtins_identical_with_comparisons_warehouse(tmp_path):
    from tests.source_conformance import definitions_source, unit_day_artifact_analysis

    cases = []
    definitions_dir = tmp_path / "definitions"
    definitions_dir.mkdir()
    (experiment, reader), _ = definitions_source(
        definitions_dir, return_binding=True, window_days=None
    )
    cases.append((experiment, reader))
    artifact_dir = tmp_path / "artifact"
    artifact_dir.mkdir()
    cases.append(unit_day_artifact_analysis(artifact_dir))
    for experiment, reader in cases:
        metric = reader._source.context.metrics[0].name
        with reader:
            expected = run(experiment, reader, run_id="warehouse-comparison")
            actual, rows = _run_with_comparisons(
                experiment,
                reader,
                ComparisonRequest({metric: (_Const(),)}),
                run_id="warehouse-comparison",
            )
        assert _builtin_signature(actual) == _builtin_signature(expected)
        assert rows


def test_two_view_run_unchanged_by_comparisons():
    experiment, reader = _experiment(views=(View.overall(), View.daily()))
    with reader:
        expected = run(experiment, reader, run_id="same")
        actual, rows = _run_with_comparisons(experiment, reader, _request(), run_id="same")
    assert _builtin_signature(actual) == _builtin_signature(expected)
    assert actual.metadata is not None and expected.metadata is not None
    assert len(rows) > 2


def test_mann_whitney_daily_and_asof_values():
    class MannWhitney(UnitComparison):
        def evaluate(self, units, *, control, treatments):
            values = nw.to_native(units).to_pylist()
            control_values = [row["value"] for row in values if row["group_id"] == control]
            out = {}
            for arm in treatments:
                treatment_values = [row["value"] for row in values if row["group_id"] == arm]
                u = sum(t > c for t in treatment_values for c in control_values) + 0.5 * sum(
                    t == c for t in treatment_values for c in control_values
                )
                out[arm] = ComparisonResult(
                    estimate=u / (len(treatment_values) * len(control_values))
                )
            return out

    experiment, reader = _experiment(views=(View.overall(), View.daily(), View.asof()))
    request = ComparisonRequest({"orders": (MannWhitney(),)})
    with reader:
        actual, rows = _run_with_comparisons(experiment, reader, request)
    from pyarrow import Table

    daily_frame = cast(Table, actual.readout(View.daily()).to_frame(backend="pyarrow"))
    builtin_days = set(daily_frame.column("ds").to_pylist())
    assert all(row.ds in builtin_days for row in rows if row.view == "daily" and row.ds is not None)
    daily = next(
        row
        for row in rows
        if row.view == "daily"
        and row.ds is not None
        and cast(date, row.ds).day == 2
        and row.treatment == "B"
    )
    asof = next(
        row
        for row in rows
        if row.view == "asof"
        and row.ds is not None
        and cast(date, row.ds).day == 2
        and row.treatment == "B"
    )
    assert daily.estimate == pytest.approx(4 / 9)
    assert asof.estimate == pytest.approx(1 / 2)
    assert daily.n_control == daily.n_treatment == 3
    assert daily.notes and asof.notes
    assert daily.view_hash != asof.view_hash


def test_pairwise_mann_whitney_matches_spec_values():
    from scipy.stats import mannwhitneyu

    class MannWhitney(PairwiseComparison):
        def compare(self, treatment, control):
            u = mannwhitneyu(treatment, control, alternative="two-sided").statistic
            return ComparisonResult(
                estimate=u / (len(treatment) * len(control)),
                p_value=mannwhitneyu(treatment, control, alternative="two-sided").pvalue,
            )

    experiment, reader = _experiment(views=(View.overall(), View.daily(), View.asof()))
    with reader:
        actual, rows = _run_with_comparisons(
            experiment, reader, ComparisonRequest({"orders": (MannWhitney(),)})
        )
    daily_frame = cast(pa.Table, actual.readout(View.daily()).to_frame(backend="pyarrow"))
    builtin_days = set(daily_frame.column("ds").to_pylist())
    assert all(row.ds in builtin_days for row in rows if row.view == "daily" and row.ds is not None)
    daily = next(
        row
        for row in rows
        if row.view == "daily"
        and row.ds is not None
        and cast(date, row.ds).day == 2
        and row.treatment == "B"
    )
    asof = next(
        row
        for row in rows
        if row.view == "asof"
        and row.ds is not None
        and cast(date, row.ds).day == 2
        and row.treatment == "B"
    )
    assert daily.estimate == pytest.approx(4 / 9)
    assert asof.estimate == pytest.approx(1 / 2)
    assert daily.n_control == daily.n_treatment == 3
    assert daily.p_value is not None and 0 <= daily.p_value <= 1


def test_pairwise_non_result_return_is_result_invalid():
    class Invalid(PairwiseComparison):
        def compare(self, treatment, control):
            return 0.5

    experiment, reader = _experiment()
    with reader, pytest.raises(CodedError) as caught:
        _run_with_comparisons(experiment, reader, ComparisonRequest({"orders": (Invalid(),)}))
    assert caught.value.code == "comparison.result_invalid"
    assert caught.value.context["treatment"] == "B"


def test_pairwise_exception_is_evaluate_failed():
    class Broken(PairwiseComparison):
        def compare(self, treatment, control):
            raise ZeroDivisionError

    experiment, reader = _experiment()
    with reader, pytest.raises(CodedError) as caught:
        _run_with_comparisons(experiment, reader, ComparisonRequest({"orders": (Broken(),)}))
    assert caught.value.code == "comparison.evaluate_failed"
    assert isinstance(caught.value.__cause__, ZeroDivisionError)
    assert {"metric", "comparison"} <= set(caught.value.context)


def test_pairwise_skips_empty_treatment():
    class Recording(PairwiseComparison):
        calls = []

        def compare(self, treatment, control):
            self.calls.append(treatment.copy())
            return ComparisonResult(estimate=0.1)

    comparison = Recording()
    experiment, reader = _experiment(empty_a=True, views=(View.daily(),))
    with reader:
        _, rows = _run_with_comparisons(
            experiment, reader, ComparisonRequest({"orders": (comparison,)})
        )
    assert all(len(values) for values in comparison.calls)
    assert len(comparison.calls) == sum(
        row.treatment == "B" and row.unavailable_reason is None for row in rows
    )
    assert any(row.treatment == "A" and row.unavailable_reason == "empty_arm" for row in rows)


def test_evaluate_exception_is_wrapped():
    class Broken(UnitComparison):
        def evaluate(self, units, *, control, treatments):
            raise ZeroDivisionError

    from increment.errors import CodedError

    experiment, reader = _experiment()
    with reader, pytest.raises(CodedError) as caught:
        _run_with_comparisons(experiment, reader, ComparisonRequest({"orders": (Broken(),)}))
    assert caught.value.code == "comparison.evaluate_failed"
    assert isinstance(caught.value.__cause__, ZeroDivisionError)


def test_invalid_output_raises_result_invalid():
    class Invalid(UnitComparison):
        def evaluate(self, units, *, control, treatments):
            return {arm: ComparisonResult(p_value=1.2) for arm in treatments}

    from increment.errors import CodedError

    experiment, reader = _experiment()
    with reader, pytest.raises(CodedError) as caught:
        _run_with_comparisons(experiment, reader, ComparisonRequest({"orders": (Invalid(),)}))
    assert caught.value.code == "comparison.result_invalid"


def test_invalid_value_holder_created_in_evaluate_has_slice_context():
    class Invalid(UnitComparison):
        def evaluate(self, units, *, control, treatments):
            return {arm: ComparisonResult(estimate=cast(Any, "x")) for arm in treatments}

    experiment, reader = _experiment()
    with reader, pytest.raises(CodedError) as caught:
        run(experiment, reader, comparisons={"orders": [Invalid()]})
    assert caught.value.code == "comparison.result_invalid"
    assert caught.value.context["metric"] == "orders"
    assert caught.value.context["comparison"] == "Invalid"
    assert caught.value.context["view_hash"]
    assert caught.value.context["ds"] is None
    assert caught.value.context["treatment"] == ("B", "A")
    assert isinstance(caught.value.__cause__, CodedError)
    assert {"metric", "view_hash", "ds", "comparison", "treatment"} <= set(caught.value.context)


def test_wrong_output_keys_and_non_mapping_are_result_invalid():
    from increment.errors import CodedError

    for output in ({}, None):

        class Invalid(UnitComparison):
            output: object = None

            def evaluate(self, units, *, control, treatments):
                return type(self).output

        Invalid.output = output
        experiment, reader = _experiment()
        with reader, pytest.raises(CodedError) as caught:
            _run_with_comparisons(experiment, reader, ComparisonRequest({"orders": (Invalid(),)}))
        assert caught.value.code == "comparison.result_invalid"
        assert {"metric", "view_hash", "ds", "comparison", "treatment"} <= set(caught.value.context)


def test_no_allocation_uses_one_stable_roster_for_each_slice():
    experiment, reader = _experiment(views=(View.overall(), View.daily()), allocation=False)
    with reader:
        _, rows = _run_with_comparisons(experiment, reader, _request())
    assert {row.treatment for row in rows} == {"A", "B"}
    assert [row.treatment for row in rows[:2]] == ["A", "B"]
    for day in {row.ds for row in rows if row.view == "daily"}:
        assert [row.treatment for row in rows if row.view == "daily" and row.ds == day] == [
            "A",
            "B",
        ]


def test_class_attributes_work_without_base_initializer():
    class ClassConfigured(UnitComparison):
        name = "configured"
        grains = frozenset({"total"})

        def __init__(self):
            self.called = True

        def evaluate(self, units, *, control, treatments):
            return {arm: ComparisonResult(estimate=0.1) for arm in treatments}

    comparison = ClassConfigured()
    experiment, reader = _experiment(views=(View.overall(), View.daily()))
    with reader:
        _, rows = _run_with_comparisons(
            experiment, reader, ComparisonRequest({"orders": (comparison,)})
        )
    assert comparison.name == "configured"
    assert {row.view for row in rows} == {"total", "daily"}
    assert {row.unavailable_reason for row in rows if row.view == "daily"} == {
        "grain_not_requested"
    }


def test_comparison_name_uses_inherited_and_property_declarations():
    class NamedBase(UnitComparison):
        name = "inherited-name"

    class Inherited(NamedBase):
        def evaluate(self, units, *, control, treatments):
            return {arm: ComparisonResult(estimate=0.1) for arm in treatments}

    class PropertyNamed(UnitComparison):
        @property
        def name(self):
            return "property-name"

        def evaluate(self, units, *, control, treatments):
            return {arm: ComparisonResult(estimate=0.1) for arm in treatments}

    assert Inherited().name == "inherited-name"
    assert PropertyNamed().name == "property-name"


def test_comparison_frame_defaults_to_the_run_input_backend():
    import polars as pl

    experiment, reader = from_frame(
        pl.DataFrame(
            {
                "unit": ["c1", "c2", "b1", "b2"],
                "arm": ["C", "C", "B", "B"],
                "orders": [1.0, 2.0, 2.0, 3.0],
            }
        ),
        shape="summary",
        unit="unit",
        group="arm",
        control="C",
        metrics=[MetricSpec(name="orders", missing="zero")],
    )
    with reader:
        result = run(experiment, reader, comparisons={"orders": [_Const()]})
    assert isinstance(result.to_frame(), pl.DataFrame)
    assert isinstance(result.comparisons.to_frame(), pl.DataFrame)


def test_invalid_output_names_the_offending_treatment():
    class InvalidSecondTreatment(UnitComparison):
        def evaluate(self, units, *, control, treatments):
            return {arm: ComparisonResult(p_value=1.2 if arm == "A" else 0.2) for arm in treatments}

    from increment.errors import CodedError

    experiment, reader = _experiment()
    with reader, pytest.raises(CodedError) as caught:
        _run_with_comparisons(
            experiment, reader, ComparisonRequest({"orders": (InvalidSecondTreatment(),)})
        )
    assert caught.value.code == "comparison.result_invalid"
    assert caught.value.context["treatment"] == "A"


def test_one_unrunnable_metric_pair_refuses_even_when_another_pair_runs():
    class DailyOnly(_Const):
        def __init__(self):
            super().__init__()
            self.grains = frozenset({"daily"})

    from increment.errors import CodedError

    experiment, reader = _experiment(extra_metric=True)
    with reader, pytest.raises(CodedError) as caught:
        _run_with_comparisons(
            experiment,
            reader,
            ComparisonRequest({"orders": (_Const(),), "revenue": (DailyOnly(),)}),
        )
    assert caught.value.code == "comparison.no_runnable_view"
    assert caught.value.context["metric"] == "revenue"
    assert caught.value.context["comparison"] == "DailyOnly"
    assert "revenue" in str(caught.value.context["reason"])
    assert "DailyOnly" in str(caught.value.context["reason"])


def test_non_finite_result_is_one_unavailable_row():
    class SometimesNonFinite(UnitComparison):
        calls = 0

        def evaluate(self, units, *, control, treatments):
            type(self).calls += 1
            p_value = float("nan") if type(self).calls == 3 else 0.25
            return {arm: ComparisonResult(estimate=0.5, p_value=p_value) for arm in treatments}

    experiment, reader = _experiment(views=(View.overall(), View.daily()))
    with reader:
        _, rows = _run_with_comparisons(
            experiment, reader, ComparisonRequest({"orders": (SometimesNonFinite(),)})
        )
    daily = [row for row in rows if row.view == "daily" and row.treatment == "B"]
    assert [row.unavailable_reason for row in daily] == [None, "non_finite_result", None]
    assert daily[0].estimate == 0.5 and daily[2].estimate == 0.5


def test_rows_are_ordered_and_stable():
    class Named(_Const):
        pass

    first = Named()
    first.name = "first"
    second = Named()
    second.name = "second"
    experiment, reader = _experiment(views=(View.overall(), View.daily()))
    request = ComparisonRequest({"orders": (first, second)})
    with reader:
        _, rows = _run_with_comparisons(experiment, reader, request, run_id="ordered")
        _, repeated = _run_with_comparisons(experiment, reader, request, run_id="ordered")
    assert rows == repeated
    assert [row.comparison for row in rows[:4]] == ["first", "first", "second", "second"]
    assert [row.treatment for row in rows[:2]] == ["B", "A"]
    daily = [row for row in rows if row.view == "daily"]
    days = [cast(date, row.ds) for row in daily if row.ds is not None]
    assert len(days) == len(daily)
    assert days == sorted(days)
    for day in sorted(set(days)):
        day_rows = [row for row in daily if row.ds == day]
        assert [row.comparison for row in day_rows] == ["first", "first", "second", "second"]
        assert [row.treatment for row in day_rows] == ["B", "A", "B", "A"]


def test_plan_runs_after_builtin_view_checks(monkeypatch):
    from increment.errors import CodedError
    from increment.readouts import _comparisons

    called = False
    original = _comparisons.plan_views

    def spy(*args, **kwargs):
        nonlocal called
        called = True
        return original(*args, **kwargs)

    monkeypatch.setattr(_comparisons, "plan_views", spy)
    table = pa.table({"unit": ["c", "b"], "arm": ["C", "B"], "orders": [1.0, 2.0]})
    experiment, reader = from_frame(
        table,
        shape="summary",
        unit="unit",
        group="arm",
        design=Randomized(control_group="C", allocation={"C": 1, "B": 1}),
        metrics=[MetricSpec(name="orders", missing="zero")],
    )
    experiment = experiment.with_views(View.daily())
    with reader, pytest.raises(CodedError) as caught:
        _run_with_comparisons(experiment, reader, _request())
    assert caught.value.code == "evidence.grain_unavailable"
    assert not called


def test_empty_arms(monkeypatch):
    class TracksArms(UnitComparison):
        called_with = None

        def evaluate(self, units, *, control, treatments):
            type(self).called_with = treatments
            return {arm: ComparisonResult(estimate=0.1) for arm in treatments}

    experiment, reader = _experiment(empty_a=True)
    with reader:
        _, rows = _run_with_comparisons(
            experiment, reader, ComparisonRequest({"orders": (TracksArms(),)})
        )
    assert TracksArms.called_with == ("B",)
    treatment_rows = {row.treatment: row for row in rows}
    assert treatment_rows["A"].unavailable_reason == "empty_arm"
    assert treatment_rows["B"].estimate == 0.1

    class EmptyControl(_Const):
        calls = 0

        def evaluate(self, units, *, control, treatments):
            type(self).calls += 1
            return super().evaluate(units, control=control, treatments=treatments)

    import increment._evidence_loaders as loaders
    from increment._evidence_types import UnitSlice

    empty_control_experiment, empty_control_reader = _experiment()
    original_loader = loaders.load_unit_slices

    def without_control(source, metric, grain):
        for item in original_loader(source, metric, grain):
            units = item.units.filter(nw.col("group_id") != "C")
            yield UnitSlice(item.ds, units)

    monkeypatch.setattr(loaders, "load_unit_slices", without_control)
    with empty_control_reader:
        _, empty_control_rows = _run_with_comparisons(
            empty_control_experiment,
            empty_control_reader,
            ComparisonRequest({"orders": (EmptyControl(),)}),
        )
    assert EmptyControl.calls == 0
    assert {row.unavailable_reason for row in empty_control_rows} == {"empty_control"}
    assert {row.n_treatment for row in empty_control_rows} == {3}


def test_unassigned_units_are_not_fallback_comparison_arms():
    table = pa.table(
        {
            "unit": ["c1", "c2", "b1", "b2", "unassigned"],
            "arm": ["C", "C", "B", "B", None],
            "orders": [1.0, 2.0, 2.0, 3.0, 9.0],
        }
    )
    experiment, reader = from_frame(
        table,
        shape="summary",
        unit="unit",
        group="arm",
        control="C",
        on_unassigned="exclude",
        metrics=[MetricSpec(name="orders", missing="zero")],
    )
    with reader:
        result = run(experiment, reader, comparisons={"orders": [_Const()]})
    assert {row.treatment for row in result.comparisons} == {"B"}


def test_comparisons_load_each_metric_view_slice_once(monkeypatch):
    import increment._evidence_loaders as loaders

    original = loaders.load_unit_slices
    calls = []

    def counted(source, metric, grain):
        calls.append((metric.name, grain))
        yield from original(source, metric, grain)

    class Second(_Const):
        name = "second"

    monkeypatch.setattr(loaders, "load_unit_slices", counted)
    experiment, reader = _experiment(views=(View.overall(), View.daily()))
    with reader:
        _run_with_comparisons(
            experiment,
            reader,
            ComparisonRequest({"orders": (_Const(), Second())}),
        )
    assert calls == [("orders", "total"), ("orders", "daily")]


def test_views_that_cannot_run_yield_unavailable_rows():
    class TotalOnly(_Const):
        def __init__(self):
            super().__init__()
            self.grains = frozenset({"total"})

    from increment.evidence import BreakoutIdentity

    segment = (BreakoutIdentity("region", None),)
    experiment, reader = _experiment(
        views=(View.overall(), View.daily(), View.breakout(segment), View.daily(segment=segment))
    )
    with reader:
        expected = run(experiment, reader, run_id="views")
        actual, rows = _run_with_comparisons(
            experiment, reader, ComparisonRequest({"orders": (TotalOnly(),)}), run_id="views"
        )
    assert _builtin_signature(actual) == _builtin_signature(expected)
    daily = [row for row in rows if row.view_hash == View.daily().hash()]
    assert len(daily) == 2
    assert {row.unavailable_reason for row in daily} == {"grain_not_requested"}
    segmented_hashes = {View.breakout(segment).hash(), View.daily(segment=segment).hash()}
    segments = [row for row in rows if row.view_hash in segmented_hashes]
    assert segments and {row.unavailable_reason for row in segments} == {"segment_view"}
    assert {row.segment for row in segments} == {"region"}
    assert len(
        {(row.metric, row.comparison, row.view_hash, row.ds, row.treatment) for row in rows}
    ) == len(rows)


def test_evaluate_called_once_per_slice_with_declared_roster():
    class TracksRoster(UnitComparison):
        calls = []

        def evaluate(self, units, *, control, treatments):
            type(self).calls.append((control, treatments))
            return {arm: ComparisonResult(estimate=0.1) for arm in treatments}

    experiment, reader = _experiment(views=(View.overall(), View.daily()))
    TracksRoster.calls.clear()
    with reader:
        _, rows = _run_with_comparisons(
            experiment, reader, ComparisonRequest({"orders": (TracksRoster(),)})
        )
    assert TracksRoster.calls == [("C", ("B", "A"))] * 4
    assert {row.treatment for row in rows} == {"B", "A"}


def test_supplied_context_single_view_builtins_identical():
    from increment.evidence import EvidenceScope, evidence_provider
    from increment.kernel.context import EvidenceExecutionContext

    experiment, reader = _experiment()
    source = evidence_provider(reader._source)
    context = EvidenceExecutionContext(
        source,
        EvidenceScope(
            metrics=tuple(reader._source.context.metrics),
            configs=tuple(reader._source.context.configs),
            execution=True,
        ),
        run_id="comparison-supplied-context",
    )
    context.open()
    try:
        with reader:
            expected = run(experiment, reader, run_id="same")
            actual, rows = _run_with_comparisons(
                experiment, reader, _request(), run_id="same", execution_context=context
            )
    finally:
        context.close()
    assert _builtin_signature(actual) == _builtin_signature(expected)
    assert len(rows) == 2


def test_supplied_context_without_comparison_stream_refuses_before_read(monkeypatch):
    from typing import Any, cast

    import increment._execute as execute
    from increment.errors import CodedError
    from increment.evidence import EvidenceScope, evidence_provider
    from increment.kernel.context import EvidenceExecutionContext

    experiment, reader = _experiment()
    expected_metric = reader._source.context.metrics[0]
    reads = 0
    day_reads = 0
    borrowed_scopes = []
    original_borrowed = execute._borrowed

    def counted_borrowed(context, source, scopes):
        borrowed_scopes.extend(scopes)
        return original_borrowed(context, source, scopes)

    monkeypatch.setattr(execute, "_borrowed", counted_borrowed)
    provider = evidence_provider(reader._source)

    def counted_read(method):
        def read(self, request):
            nonlocal reads
            reads += 1
            return method(self, request)

        return read

    provider_type = cast(Any, type(provider))
    monkeypatch.setattr(provider_type, "unit_rows", counted_read(provider_type.unit_rows))
    original_day_read = provider_type.unit_day_rows

    def counted_day_read(self, request):
        nonlocal day_reads
        day_reads += 1
        return original_day_read(self, request)

    monkeypatch.setattr(provider_type, "unit_day_rows", counted_day_read)
    context = EvidenceExecutionContext(
        provider,
        EvidenceScope(metrics=(), execution=True),
        run_id="missing-comparison-stream",
    )
    with reader, pytest.raises(CodedError) as caught:
        _run_with_comparisons(experiment, reader, _request(), execution_context=context)
    assert caught.value.code == "kernel.context.undeclared_stream"
    assert len(borrowed_scopes) == 1
    assert borrowed_scopes[0].metrics == (expected_metric,)
    assert reads == 0
    assert day_reads == 0


def test_windowed_metric_on_frame_refuses():
    from increment.errors import CodedError

    experiment, reader = _experiment(views=(View.overall(), View.daily()), window_days=2)
    reads = 0
    original = reader._source.unit_day_rows

    def counted(request):
        nonlocal reads
        reads += 1
        return original(request)

    reader._source.unit_day_rows = counted
    with reader, pytest.raises(CodedError) as caught:
        _run_with_comparisons(experiment, reader, _request())
    assert caught.value.code == "comparison.no_runnable_view"
    reason = str(caught.value.context["reason"])
    assert "total view: source has no windowed unit rows" in reason
    assert "unwindowed metric or a warehouse experiment" in reason
    assert reads == 0


@pytest.mark.parametrize("grains", [["total"], "total"])
def test_comparison_rejects_non_set_grains(grains):
    from increment.comparisons import validate_comparison
    from increment.errors import CodedError

    class InvalidGrains(UnitComparison):
        def evaluate(self, units, *, control, treatments):
            return {arm: ComparisonResult(estimate=0.0) for arm in treatments}

    InvalidGrains.grains = grains
    with pytest.raises(CodedError) as caught:
        validate_comparison(InvalidGrains())
    assert caught.value.code == "comparison.request_invalid"


def test_custom_provider_whole_window():
    from contextlib import nullcontext
    from dataclasses import replace

    from increment._evidence_types import EvidenceScopeResult
    from increment.errors import CodedError
    from increment.evidence import EvidenceProvider, EvidenceScope, evidence_provider
    from increment.kernel.context import EvidenceExecutionContext
    from increment.readouts._comparisons import evaluate_comparisons, plan_views

    class CustomProvider(EvidenceProvider):
        def __init__(self, source, *, kind=None):
            self.context = source.context
            self.evidence = (
                source.evidence
                if kind is None
                else replace(
                    source.evidence,
                    kind=kind,
                    grains=frozenset({"total", "daily", "asof"}),
                )
            )
            self.adapter = evidence_provider(source)

        def moments(self, request):
            return self.adapter.moments(request)

        def breakout_method_moments(self, request):
            return self.adapter.breakout_method_moments(request)

        def unit_rows(self, request):
            return self.adapter.unit_rows(request)

        def method_fit(self, request):
            return self.adapter.method_fit(request)

        def compliance(self, request):
            return self.adapter.compliance(request)

        def compliance_series(self, request):
            return self.adapter.compliance_series(request)

        def counts(self, request):
            return self.adapter.counts(request)

        def capture_sequential(self, request):
            return self.adapter.capture_sequential(request)

        def scope(self, request):
            return EvidenceScopeResult(nullcontext(self), request)

    class RequestView(_Const):
        pass

    comparison = RequestView()
    experiment, reader = _experiment(views=(View.overall(), View.daily()))
    metric = reader._source.context.metrics[0]

    def evaluate_provider(provider, experiment):
        pair_scopes = tuple(
            (view, EvidenceScope(metrics=(metric,), execution=True)) for view in experiment.views
        )
        request = ComparisonRequest({"orders": (comparison,)})
        context = EvidenceExecutionContext(
            provider,
            EvidenceScope(
                metrics=tuple(provider.context.metrics),
                configs=tuple(provider.context.configs),
                execution=True,
            ),
            run_id="custom-provider-comparison",
        )
        context.open()
        try:
            plan = plan_views(request, provider, pair_scopes)
            return evaluate_comparisons(context, provider, plan)
        finally:
            context.close()

    # This frame fixture has three declared units in control and each treatment,
    # matching the built-in overall readout's arm counts.
    provider = CustomProvider(reader._source)
    rows = evaluate_provider(provider, experiment)
    total = [row for row in rows if row.view == "total"]
    builtin_units = reader._source.unit_frame(metric).to_pylist()
    builtin_counts = {
        arm: sum(row["group_id"] == arm for row in builtin_units) for arm in ("C", "B", "A")
    }
    assert [(row.n_control, row.n_treatment) for row in total] == [
        (builtin_counts["C"], builtin_counts[row.treatment]) for row in total
    ]
    assert builtin_counts == {"C": 3, "B": 3, "A": 3}
    daily = [row for row in rows if row.view == "daily"]
    assert len(daily) == 2
    assert {row.unavailable_reason for row in daily} == {"not_built"}

    panel_provider = CustomProvider(reader._source, kind="unit_panel")
    panel_rows = evaluate_provider(panel_provider, experiment)
    assert {row.unavailable_reason for row in panel_rows if row.view == "daily"} == {"not_built"}

    windowed_experiment, windowed_reader = _experiment(window_days=2)
    windowed_provider = CustomProvider(windowed_reader._source, kind="unit_panel")
    windowed_metric = windowed_reader._source.context.metrics[0]
    context = EvidenceExecutionContext(
        windowed_provider,
        EvidenceScope(
            metrics=(windowed_metric,),
            configs=tuple(windowed_provider.context.configs),
            execution=True,
        ),
        run_id="custom-windowed-comparison",
    )
    context.open()
    try:
        with pytest.raises(CodedError) as caught:
            plan_views(
                ComparisonRequest({"orders": (comparison,)}),
                windowed_provider,
                ((View.overall(), EvidenceScope(metrics=(windowed_metric,), execution=True)),),
            )
    finally:
        context.close()
    assert caught.value.code == "comparison.no_runnable_view"
