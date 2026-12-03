"""Tests for user-written unit comparisons."""

from __future__ import annotations

import copy
import pickle
from datetime import datetime
from typing import Any, cast

import narwhals.stable.v2 as nw
import numpy as np
import pyarrow as pa
import pytest

from increment.comparisons import (
    ComparisonResult,
    ComparisonResults,
    ComparisonRow,
    ComparisonUnavailable,
    PairwiseComparison,
    UnitComparison,
    _UnavailableRow,
    check_output,
    validate_comparison,
)
from increment.errors import CodedError


class SimpleComparison(UnitComparison):
    """Test comparison that always returns a simple result."""

    def evaluate(self, units, *, control, treatments):
        return {arm: ComparisonResult(estimate=0.5, p_value=0.05) for arm in treatments}


def _pairwise_units():
    return nw.from_native(
        pa.table(
            {
                "unit_id": ["c1", "c2", "b1", "a1", "a2", "a3"],
                "group_id": ["C", "C", "B", "A", "A", "A"],
                "value": pa.array([1, 2, 3, 4, 5, 6], type=pa.float64()),
            }
        ),
        eager_only=True,
    )


def test_pairwise_compare_receives_arm_arrays_per_treatment() -> None:
    class Recording(PairwiseComparison):
        calls = []

        def compare(self, treatment, control):
            self.calls.append((treatment, control))
            return ComparisonResult(estimate=float(treatment[0]))

    comparison = Recording()
    result = comparison.evaluate(_pairwise_units(), control="C", treatments=("B", "A"))
    assert all(isinstance(t, np.ndarray) and t.ndim == 1 for t, _ in comparison.calls)
    assert all(isinstance(c, np.ndarray) and c.ndim == 1 for _, c in comparison.calls)
    np.testing.assert_array_equal(comparison.calls[0][0], [3.0])
    np.testing.assert_array_equal(comparison.calls[1][0], [4.0, 5.0, 6.0])
    for _, control_values in comparison.calls:
        np.testing.assert_array_equal(control_values, [1.0, 2.0])
    assert tuple(result) == ("B", "A")
    assert result == {"B": ComparisonResult(estimate=3.0), "A": ComparisonResult(estimate=4.0)}


def test_pairwise_in_place_changes_do_not_leak() -> None:
    class Mutating(PairwiseComparison):
        calls = []

        def compare(self, treatment, control):
            self.calls.append((treatment.copy(), control.copy()))
            if len(self.calls) == 1:
                control -= 10
                treatment[:] = 0
            return ComparisonResult(estimate=0.0)

    comparison = Mutating()
    comparison.evaluate(_pairwise_units(), control="C", treatments=("B", "A"))
    np.testing.assert_array_equal(comparison.calls[1][0], [4.0, 5.0, 6.0])
    np.testing.assert_array_equal(comparison.calls[1][1], [1.0, 2.0])


def test_pairwise_exception_notes_failing_treatment() -> None:
    class Broken(PairwiseComparison):
        def compare(self, treatment, control):
            if treatment[0] == 4:
                raise ValueError("bad arm")
            return ComparisonResult(estimate=0.0)

    with pytest.raises(ValueError) as caught:
        Broken().evaluate(_pairwise_units(), control="C", treatments=("B", "A"))
    assert any("'A'" in note and "'C'" in note for note in caught.value.__notes__)


def test_pairwise_requires_compare() -> None:
    class Missing(PairwiseComparison):
        pass

    with pytest.raises(TypeError):
        Missing()


def test_comparison_instance_validation() -> None:
    """Test validate_comparison checks name and grains."""
    # Valid comparisons
    comp = SimpleComparison()
    validate_comparison(comp)  # Should not raise

    comp_with_name = SimpleComparison()
    comp_with_name.name = "custom_name"
    validate_comparison(comp_with_name)  # Should not raise

    # Class name default
    assert SimpleComparison().name == "SimpleComparison"

    # Empty name
    invalid = SimpleComparison()
    invalid.name = ""
    with pytest.raises(CodedError) as excinfo:
        validate_comparison(invalid)
    assert excinfo.value.code == "comparison.request_invalid"
    assert "item" in excinfo.value.context

    cast(Any, invalid).name = 1
    with pytest.raises(CodedError) as excinfo:
        validate_comparison(invalid)
    assert excinfo.value.code == "comparison.request_invalid"

    # Invalid grains value
    invalid = SimpleComparison()
    invalid.grains = cast(frozenset, frozenset(["weekly"]))
    with pytest.raises(CodedError) as excinfo:
        validate_comparison(invalid)
    assert excinfo.value.code == "comparison.request_invalid"

    # Empty grains
    invalid = SimpleComparison()
    invalid.grains = frozenset()
    with pytest.raises(CodedError) as excinfo:
        validate_comparison(invalid)
    assert excinfo.value.code == "comparison.request_invalid"

    # Non-UnitComparison subclass
    with pytest.raises(CodedError) as excinfo:
        validate_comparison("not a comparison")
    assert excinfo.value.code == "comparison.request_invalid"

    with pytest.raises(CodedError) as excinfo:
        validate_comparison(42)
    assert excinfo.value.code == "comparison.request_invalid"


def test_output_checks_run_in_order() -> None:
    """Test that check_output applies Behavior 4 (a)-(d) in order."""
    # Test context
    context = {
        "metric": "test_metric",
        "view_hash": "hash123",
        "ds": "2026-01-01",
        "comparison": "test_comp",
        "treatment": "arm_b",
    }
    treatments = ("arm_b",)

    # (a) Keys and type validation
    # Wrong keys
    with pytest.raises(CodedError) as excinfo:
        check_output(
            {"arm_c": ComparisonResult(estimate=0.5)}, treatments=treatments, context=context
        )
    assert excinfo.value.code == "comparison.result_invalid"
    assert excinfo.value.context.get("metric") == "test_metric"
    assert excinfo.value.context.get("view_hash") == "hash123"
    assert excinfo.value.context.get("ds") == "2026-01-01"
    assert excinfo.value.context.get("comparison") == "test_comp"
    assert excinfo.value.context.get("treatment") == "arm_b"

    # Non-result value
    with pytest.raises(CodedError) as excinfo:
        check_output(cast(dict, {"arm_b": "not a result"}), treatments=treatments, context=context)
    assert excinfo.value.code == "comparison.result_invalid"

    # (b) ComparisonUnavailable with empty reason
    with pytest.raises(CodedError) as excinfo:
        check_output({"arm_b": ComparisonUnavailable("")}, treatments=treatments, context=context)
    assert excinfo.value.code == "comparison.result_invalid"

    # ComparisonUnavailable with reason → author_unavailable
    result = check_output(
        {"arm_b": ComparisonUnavailable("insufficient data")},
        treatments=treatments,
        context=context,
    )
    assert isinstance(result["arm_b"], _UnavailableRow)
    assert result["arm_b"].reason == "author_unavailable"
    assert result["arm_b"].detail == "insufficient data"

    # (c) NaN/infinite values
    # p_value = nan
    result = check_output(
        {"arm_b": ComparisonResult(estimate=0.5, p_value=float("nan"))},
        treatments=treatments,
        context=context,
    )
    assert isinstance(result["arm_b"], _UnavailableRow)
    assert result["arm_b"].reason == "non_finite_result"
    assert result["arm_b"].detail is None

    # lower = -inf
    result = check_output(
        {"arm_b": ComparisonResult(estimate=0.5, lower=float("-inf"), upper=1.0, level=0.95)},
        treatments=treatments,
        context=context,
    )
    assert isinstance(result["arm_b"], _UnavailableRow)
    assert result["arm_b"].reason == "non_finite_result"

    # estimate = inf
    result = check_output(
        {"arm_b": ComparisonResult(estimate=float("inf"))},
        treatments=treatments,
        context=context,
    )
    assert isinstance(result["arm_b"], _UnavailableRow)
    assert result["arm_b"].reason == "non_finite_result"

    # (d) Finite value validation
    # At least one of estimate/p_value
    with pytest.raises(CodedError) as excinfo:
        check_output({"arm_b": ComparisonResult()}, treatments=treatments, context=context)
    assert excinfo.value.code == "comparison.result_invalid"

    # p_value > 1
    with pytest.raises(CodedError) as excinfo:
        check_output(
            {"arm_b": ComparisonResult(estimate=0.5, p_value=1.2)},
            treatments=treatments,
            context=context,
        )
    assert excinfo.value.code == "comparison.result_invalid"

    # p_value < 0 (implicit in [0, 1] check)
    with pytest.raises(CodedError) as excinfo:
        check_output(
            {"arm_b": ComparisonResult(estimate=0.5, p_value=-0.1)},
            treatments=treatments,
            context=context,
        )
    assert excinfo.value.code == "comparison.result_invalid"

    # lower > upper
    with pytest.raises(CodedError) as excinfo:
        check_output(
            {"arm_b": ComparisonResult(estimate=0.5, lower=2.0, upper=1.0, level=0.95)},
            treatments=treatments,
            context=context,
        )
    assert excinfo.value.code == "comparison.result_invalid"

    # level not in (0, 1)
    with pytest.raises(CodedError) as excinfo:
        check_output(
            {"arm_b": ComparisonResult(estimate=0.5, lower=0.3, upper=0.7, level=1.0)},
            treatments=treatments,
            context=context,
        )
    assert excinfo.value.code == "comparison.result_invalid"

    # estimate outside interval
    with pytest.raises(CodedError) as excinfo:
        check_output(
            {"arm_b": ComparisonResult(estimate=0.9, lower=0.3, upper=0.7, level=0.95)},
            treatments=treatments,
            context=context,
        )
    assert excinfo.value.code == "comparison.result_invalid"

    # Partial interval (some but not all of lower/upper/level)
    with pytest.raises(CodedError) as excinfo:
        check_output(
            {"arm_b": ComparisonResult(estimate=0.5, lower=0.3, upper=0.7)},
            treatments=treatments,
            context=context,
        )
    assert excinfo.value.code == "comparison.result_invalid"

    # Valid result
    result = check_output(
        {"arm_b": ComparisonResult(estimate=0.5, p_value=0.05)},
        treatments=treatments,
        context=context,
    )
    assert isinstance(result["arm_b"], ComparisonResult)
    assert result["arm_b"].estimate == 0.5
    assert result["arm_b"].p_value == 0.05


def test_to_frame_rows_keep_identity_reasons_and_notes() -> None:
    """Test ComparisonResults.to_frame output format and content."""
    # Create mock ComparisonRow objects with different view types
    rows = [
        ComparisonRow(
            metric="orders",
            comparison="test_comp",
            view_hash="hash_total",
            view="total",
            segment=None,
            population="assigned",
            ds=None,  # total views have no ds
            control="ctrl",
            treatment="arm_a",
            n_control=100,
            n_treatment=100,
            estimate=0.5,
            p_value=0.05,
            lower=None,
            upper=None,
            level=None,
            multiplicity_status="exploratory_unadjusted",
            notes=None,  # total rows have no notes
            unavailable_reason=None,
            detail=None,
        ),
        ComparisonRow(
            metric="orders",
            comparison="test_comp",
            view_hash="hash_daily",
            view="daily",
            segment=None,
            population="assigned",
            ds=datetime(2026, 1, 1),  # daily views have ds
            control="ctrl",
            treatment="arm_a",
            n_control=50,
            n_treatment=50,
            estimate=0.6,
            p_value=0.03,
            lower=None,
            upper=None,
            level=None,
            multiplicity_status="exploratory_unadjusted",
            notes="monitoring readout: fixed-alpha, not valid under repeated looks",  # daily/as-of only
            unavailable_reason=None,
            detail=None,
        ),
        ComparisonRow(
            metric="orders",
            comparison="test_comp",
            view_hash="hash_daily",
            view="daily",
            segment=None,
            population="assigned",
            ds=datetime(2026, 1, 2),
            control="ctrl",
            treatment="arm_a",
            n_control=None,  # unavailable rows have null numeric fields
            n_treatment=None,
            estimate=None,
            p_value=None,
            lower=None,
            upper=None,
            level=None,
            multiplicity_status="exploratory_unadjusted",
            notes="monitoring readout: fixed-alpha, not valid under repeated looks",
            unavailable_reason="author_unavailable",
            detail="insufficient data",  # detail only on author row
        ),
        ComparisonRow(
            metric="orders",
            comparison="test_comp",
            view_hash="hash_breakout",
            view="breakout",
            segment="US",  # breakout view has segment
            population="assigned",
            ds=None,
            control="ctrl",
            treatment="arm_a",
            n_control=75,
            n_treatment=75,
            estimate=0.55,
            p_value=0.04,
            lower=None,
            upper=None,
            level=None,
            multiplicity_status="exploratory_unadjusted",
            notes=None,  # breakout views have no monitoring note
            unavailable_reason=None,
            detail=None,
        ),
    ]

    results = ComparisonResults(rows)

    # Test iteration
    assert len(results) == 4
    assert list(results) == rows

    # Test uniqueness: (metric, comparison, view_hash, ds, treatment) unique across total, daily, breakout
    keys = {(r.metric, r.comparison, r.view_hash, r.ds, r.treatment) for r in rows}
    assert len(keys) == 4

    # Verify detail field only on author_unavailable row
    for row in rows:
        if row.unavailable_reason == "author_unavailable":
            assert row.detail is not None, "author_unavailable row must have detail"
        else:
            assert row.detail is None, (
                f"row with unavailable_reason {row.unavailable_reason} should have detail=None"
            )

    # Test to_frame
    frame = results.to_frame(backend="pyarrow")

    # Check columns equal spec row fields IN ORDER
    expected_columns = [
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
    assert frame.column_names == expected_columns
    assert frame.schema.field("ds").type == __import__("pyarrow").timestamp("us")
    from dataclasses import replace

    integer_frame = ComparisonResults([replace(rows[1], ds=7)]).to_frame(backend="pyarrow")
    assert integer_frame.column("ds").to_pylist() == [7]
    assert integer_frame.schema.field("ds").type == __import__("pyarrow").int64()

    # Repr states rows are nominal and daily/as-of not valid
    repr_str = repr(results)
    assert "nominal" in repr_str
    assert "repeated looks" in repr_str


def test_results_and_refusals_survive_pickle_and_deepcopy() -> None:
    """Test that results and refusals survive serialization."""
    # Test ComparisonResult
    result = ComparisonResult(estimate=0.5, p_value=0.05, lower=0.3, upper=0.7, level=0.95)
    pickled = pickle.loads(pickle.dumps(result))
    assert pickled.estimate == result.estimate
    assert pickled.p_value == result.p_value

    copied = copy.deepcopy(result)
    assert copied.estimate == result.estimate

    # Test ComparisonUnavailable
    unavail = ComparisonUnavailable("test reason")
    pickled = pickle.loads(pickle.dumps(unavail))
    assert pickled.reason == unavail.reason

    copied = copy.deepcopy(unavail)
    assert copied.reason == unavail.reason

    from increment.errors import CodedError

    # Test ComparisonResults
    rows = [
        ComparisonRow(
            metric="m1",
            comparison="c1",
            view_hash="vh1",
            view="total",
            segment=None,
            population="assigned",
            ds=None,
            control="ctrl",
            treatment="arm_a",
            n_control=100,
            n_treatment=100,
            estimate=0.5,
            p_value=None,
            lower=None,
            upper=None,
            level=None,
            multiplicity_status="exploratory_unadjusted",
            notes=None,
            unavailable_reason=None,
            detail=None,
        ),
        ComparisonRow(
            metric="m1",
            comparison="c1",
            view_hash="vh1",
            view="total",
            segment=None,
            population="assigned",
            ds=None,
            control="ctrl",
            treatment="arm_b",
            n_control=100,
            n_treatment=100,
            estimate=None,
            p_value=None,
            lower=None,
            upper=None,
            level=None,
            multiplicity_status="exploratory_unadjusted",
            notes=None,
            unavailable_reason="author_unavailable",
            detail="test",
        ),
    ]
    results = ComparisonResults(rows)
    pickled = pickle.loads(pickle.dumps(results))
    assert len(pickled) == len(results)

    copied = copy.deepcopy(results)
    assert len(copied) == len(results)

    # Test CodedError from real raise path
    with pytest.raises(CodedError) as excinfo:
        validate_comparison("not a comparison")

    # Pickle and deepcopy the real error
    pickled = pickle.loads(pickle.dumps(excinfo.value))
    assert pickled.code == excinfo.value.code
    assert pickled.context == excinfo.value.context

    copied = copy.deepcopy(excinfo.value)
    assert copied.code == excinfo.value.code
    assert copied.context == excinfo.value.context


def test_comparison_unavailable_rejects_non_string_reason_with_code() -> None:
    with pytest.raises(CodedError) as caught:
        ComparisonUnavailable(cast(Any, 42))
    assert caught.value.code == "comparison.request_invalid"


def test_local_comparison_refusal_is_picklable_and_names_the_item() -> None:
    from increment.readouts._comparisons import ComparisonRequest

    class LocalComparison(UnitComparison):
        def evaluate(self, units, *, control, treatments):
            return {}

    comparison = LocalComparison()
    comparison.name = "duplicate"
    duplicate = LocalComparison()
    duplicate.name = "duplicate"
    with pytest.raises(CodedError) as caught:
        ComparisonRequest({"metric": (comparison, duplicate)})
    restored = pickle.loads(pickle.dumps(caught.value))
    assert restored.code == "comparison.request_invalid"
    assert restored.context["item"].endswith("LocalComparison")
    assert "LocalComparison" in str(restored)


def test_comparison_result_coerces_real_numeric_scalars() -> None:
    import numpy as np

    result = ComparisonResult(estimate=cast(Any, np.float32(1.25)), p_value=cast(Any, np.int64(1)))
    assert result.estimate == 1.25
    assert type(result.estimate) is float
    assert result.p_value == 1.0


def test_empty_comparison_frame_keeps_typed_columns() -> None:
    import pyarrow as pa

    frame = ComparisonResults([]).to_frame(backend="pyarrow")
    assert frame.num_rows == 0
    assert frame.schema.field("metric").type == pa.string()
    assert frame.schema.field("ds").type == pa.timestamp("us")
    assert frame.schema.field("estimate").type == pa.float64()
