from __future__ import annotations

from datetime import date

import narwhals.stable.v2 as nw
import pyarrow as pa
import pytest

from increment import MetricSpec, View, from_frame, run
from increment._run import _run_with_comparisons
from increment.comparisons import ComparisonResult, UnitComparison
from increment.readouts._comparisons import ComparisonRequest
from increment.semantics.design import Randomized


def _experiment(*, views=None, empty_a=False):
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
        if empty_a and arm == "A":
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
            "exposed_on": [date(2026, 1, 1)] * len(rows),
        }
    )
    experiment, reader = from_frame(
        table,
        shape="panel",
        unit="unit",
        group="arm",
        date="ds",
        design=Randomized(control_group="C", allocation={"C": 1, "B": 1, "A": 1}),
        metrics=[MetricSpec(name="orders", missing="zero")],
        exposure_date="exposed_on",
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
        _, rows = _run_with_comparisons(experiment, reader, request)
    daily = next(
        row
        for row in rows
        if row.view == "daily"
        and row.ds is not None
        and row.ds.endswith("02")
        and row.treatment == "B"
    )
    asof = next(
        row
        for row in rows
        if row.view == "asof"
        and row.ds is not None
        and row.ds.endswith("02")
        and row.treatment == "B"
    )
    assert daily.estimate == pytest.approx(4 / 9)
    assert asof.estimate == pytest.approx(1 / 2)
    assert daily.n_control == daily.n_treatment == 3
    assert daily.notes and asof.notes
    assert daily.view_hash != asof.view_hash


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


def test_invalid_output_raises_result_invalid_with_slice_identity():
    class Invalid(UnitComparison):
        def evaluate(self, units, *, control, treatments):
            return {arm: ComparisonResult(p_value=1.2) for arm in treatments}

    from increment.errors import CodedError

    experiment, reader = _experiment()
    with reader, pytest.raises(CodedError) as caught:
        _run_with_comparisons(experiment, reader, ComparisonRequest({"orders": (Invalid(),)}))
    assert caught.value.code == "comparison.result_invalid"
    assert {"metric", "view_hash", "ds", "comparison", "treatment"} <= set(caught.value.context)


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


def test_empty_treatment_arm_is_unavailable_without_calling_it():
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


def test_declared_non_runnable_view_keeps_a_reason_row():
    class TotalOnly(_Const):
        def __init__(self):
            super().__init__()
            self.grains = frozenset({"total"})

    experiment, reader = _experiment(views=(View.overall(), View.daily()))
    with reader:
        _, rows = _run_with_comparisons(
            experiment, reader, ComparisonRequest({"orders": (TotalOnly(),)})
        )
    daily = [row for row in rows if row.view == "daily"]
    assert len(daily) == 2
    assert {row.unavailable_reason for row in daily} == {"grain_not_requested"}
    assert len({(row.view_hash, row.treatment) for row in daily}) == 2
