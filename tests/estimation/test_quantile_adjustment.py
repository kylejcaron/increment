"""The adjusted quantile is an inverse marginal CDF, not a mean adjustment."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from increment.errors import CodedError
from increment.estimators import (
    ArmCDFPrediction,
    FrozenPrediction,
    PredictionProvenance,
    QuantileAdjustmentPlan,
    QuantileUnit,
    estimate_adjusted_quantile,
)

_ASSIGNED = datetime(2026, 1, 5, tzinfo=UTC)
_PRE = _ASSIGNED - timedelta(days=1)
_MODEL = PredictionProvenance("cdf-v1", "pilot-v1", frozenset({"pilot"}), _PRE, _PRE)


def _trial(control, treatment, predictions, *, repeats=1):
    return [
        QuantileUnit(
            uid,
            _ASSIGNED,
            treated,
            outcome,
            FrozenPrediction(uid, _MODEL.bundle_id, _PRE, _PRE, _PRE, predictions),
        )
        for treated, outcomes in ((False, control), (True, treatment))
        for i, outcome in enumerate(outcomes * repeats)
        for uid in [f"{treated}-{i}"]
    ]


def test_complete_registered_support_preserves_a_cdf_jump_at_the_quantile():
    control = [0.0, 0.0, 1.0, 3.0]
    treatment = [0.0, 1.0, 3.0, 3.0]
    units = _trial(control, treatment, ArmCDFPrediction((0.5, 0.75, 1), (0.25, 0.5, 1)))
    plan = QuantileAdjustmentPlan((0.0, 1.0, 3.0), 0.2, complete_support=True)
    result = estimate_adjusted_quantile(units, plan=plan, model=_MODEL)
    assert result.control.point == 0.0
    assert result.treatment.point == 1.0
    assert result.effect == 1.0


def test_sampling_uncertainty_widens_both_binary_quantile_bounds():
    # At the first threshold the estimated probabilities are .75 and .25.
    # With 256 units, score range length 3, and eight one-tailed bounds sharing
    # .05 error, the Hoeffding half-width is about .299, exceeding either arm's
    # .25 distance from the median threshold.
    units = _trial(
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 1.0, 1.0],
        ArmCDFPrediction((0.75, 1.0), (0.25, 1.0)),
        repeats=32,
    )
    plan = QuantileAdjustmentPlan((0.0, 1.0), 0.5, complete_support=True)
    result = estimate_adjusted_quantile(units, plan=plan, model=_MODEL)
    assert result.effect == 1.0
    assert (result.control.lower, result.control.upper) == (0.0, 1.0)
    assert (result.treatment.lower, result.treatment.upper) == (0.0, 1.0)
    assert (result.lower, result.upper) == (-1.0, 1.0)


def test_assignment_weighted_residuals_correct_a_wrong_frozen_distribution():
    # At threshold 0, the frozen probabilities are 0 in both arms.
    # The trial correction is 2/(12 * .75) for control and 2/(12 * .25) for treatment.
    # Neither the prediction alone nor the raw arm proportions cross the treatment quantile.
    units = _trial(
        [0.0] * 2 + [1.0] * 6,
        [0.0] * 2 + [1.0] * 2,
        ArmCDFPrediction((0.0, 1.0), (0.0, 1.0)),
    )
    units = [replace(unit, treatment_probability=0.25) for unit in units]
    plan = QuantileAdjustmentPlan((0.0, 1.0), (0.2, 0.3), 0.6, complete_support=True)
    result = estimate_adjusted_quantile(units, plan=plan, model=_MODEL)
    assert (result.control.point, result.treatment.point, result.effect) == (1.0, 0.0, -1.0)


def test_a_grid_with_an_unmeasured_support_point_does_not_invent_a_point_quantile():
    outcomes = [0.0, 1.0, 1.0, 2.0]
    units = _trial(outcomes, outcomes, ArmCDFPrediction((0.25, 1), (0.25, 1)), repeats=1000)
    result = estimate_adjusted_quantile(
        units, plan=QuantileAdjustmentPlan((0.0, 2.0), 0.5), model=_MODEL
    )
    assert result.control.point is None
    assert (result.control.lower, result.control.upper) == (0.0, 2.0)
    assert (result.lower, result.upper) == (-2.0, 2.0)


def test_varying_probability_uses_the_registered_range_not_the_observed_range():
    outcomes = [0.0, 1.0, 1.0, 2.0]
    units = _trial(outcomes, outcomes, ArmCDFPrediction((0.25, 1), (0.25, 1)))
    units = [replace(row, treatment_probability=0.2) for row in units]
    plan = QuantileAdjustmentPlan((0.0, 2.0), (0.1, 0.5))
    units[0] = replace(units[0], treatment_probability=0.05)
    with pytest.raises(CodedError) as exc:
        estimate_adjusted_quantile(units, plan=plan, model=_MODEL)
    assert exc.value.code == "estimation.adjusted_quantile.invalid_probability"


def test_claiming_complete_support_cannot_hide_an_unregistered_outcome():
    units = _trial([1.0], [2.0], ArmCDFPrediction((0.0, 1), (0.0, 1)))
    plan = QuantileAdjustmentPlan((0.0, 2.0), 0.5, complete_support=True)
    with pytest.raises(CodedError) as exc:
        estimate_adjusted_quantile(units, plan=plan, model=_MODEL)
    assert exc.value.code == "estimation.adjusted_quantile.outcome_outside_support"
