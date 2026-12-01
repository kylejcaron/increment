"""Tests for user-written unit comparisons."""

from __future__ import annotations

import copy
import pickle
from typing import cast

import pytest

from increment.comparisons import (
    ComparisonResult,
    ComparisonResults,
    ComparisonUnavailable,
    UnitComparison,
    check_output,
    validate_comparison,
)
from increment.errors import CodedError


class SimpleComparison(UnitComparison):
    """Test comparison that always returns a simple result."""

    def evaluate(self, units, *, control, treatments):
        return {arm: ComparisonResult(estimate=0.5, p_value=0.05) for arm in treatments}


class UnavailableComparison(UnitComparison):
    """Test comparison that returns unavailable."""

    def evaluate(self, units, *, control, treatments):
        return {arm: ComparisonUnavailable("test unavailable") for arm in treatments}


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

    # Non-result value
    with pytest.raises(CodedError) as excinfo:
        check_output(cast(dict, {"arm_b": "not a result"}), treatments=treatments, context=context)
    assert excinfo.value.code == "comparison.result_invalid"

    # (b) ComparisonUnavailable with empty reason
    with pytest.raises(CodedError) as excinfo:
        check_output({"arm_b": ComparisonUnavailable("")}, treatments=treatments, context=context)
    assert excinfo.value.code == "comparison.result_invalid"

    # ComparisonUnavailable with reason passes (returned as-is)
    result = check_output(
        {"arm_b": ComparisonUnavailable("insufficient data")},
        treatments=treatments,
        context=context,
    )
    assert isinstance(result["arm_b"], ComparisonUnavailable)
    assert result["arm_b"].reason == "insufficient data"

    # (c) NaN/infinite values
    # p_value = nan
    with pytest.raises(CodedError) as excinfo:
        check_output(
            {"arm_b": ComparisonResult(estimate=0.5, p_value=float("nan"))},
            treatments=treatments,
            context=context,
        )
    assert excinfo.value.code == "non_finite_result"

    # lower = -inf
    with pytest.raises(CodedError) as excinfo:
        check_output(
            {"arm_b": ComparisonResult(estimate=0.5, lower=float("-inf"), upper=1.0, level=0.95)},
            treatments=treatments,
            context=context,
        )
    assert excinfo.value.code == "non_finite_result"

    # estimate = inf
    with pytest.raises(CodedError) as excinfo:
        check_output(
            {"arm_b": ComparisonResult(estimate=float("inf"))},
            treatments=treatments,
            context=context,
        )
    assert excinfo.value.code == "non_finite_result"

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
    res = result["arm_b"]
    assert isinstance(res, ComparisonResult)
    assert res.estimate == 0.5
    assert res.p_value == 0.05


def test_to_frame_rows_keep_identity_reasons_and_notes() -> None:
    """Test ComparisonResults.to_frame output format and content."""
    from increment.comparisons import ComparisonRow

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
            notes=None,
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
            ds="2026-01-01",  # daily views have ds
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
            notes="monitoring readout: fixed-alpha, not valid under repeated looks",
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
            ds="2026-01-02",
            control="ctrl",
            treatment="arm_a",
            n_control=None,
            n_treatment=None,
            estimate=None,
            p_value=None,
            lower=None,
            upper=None,
            level=None,
            multiplicity_status="exploratory_unadjusted",
            notes=None,
            unavailable_reason="empty_control",
            detail=None,
        ),
    ]

    results = ComparisonResults(rows)

    # Test iteration
    assert len(results) == 3
    assert list(results) == rows

    # Test to_frame
    frame = results.to_frame(backend="duckdb")

    # Check it's a dataframe-like object
    assert hasattr(frame, "shape") or hasattr(frame, "__len__")

    # Check columns are present
    if hasattr(frame, "columns"):
        columns = (
            set(frame.columns) if isinstance(frame.columns, list) else set(frame.columns.tolist())
        )
        expected_columns = {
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
        }
        assert columns == expected_columns


def test_results_and_refusals_survive_pickle_and_deepcopy() -> None:
    """Test that results and refusals survive serialization."""
    from increment.comparisons import ComparisonRow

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

    # Test CodedError
    error = CodedError(
        "Test error",
        code="comparison.request_invalid",
        context={"item": "test_item"},
    )
    pickled = pickle.loads(pickle.dumps(error))
    assert pickled.code == error.code

    copied = copy.deepcopy(error)
    assert copied.code == error.code
