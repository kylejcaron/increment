"""Prediction targets an independent new true effect, not another estimate."""

from __future__ import annotations

from math import log, sqrt

import pytest


def test_prediction_targets_new_latent_effect_with_unequal_precision():
    from increment.estimation.replication_prediction import predict_new_effect

    fit = predict_new_effect((-0.02, 0.0, 0.02), (0.01, 0.04, 0.01))
    expected = 0.0008 / (-2 * log(0.975)) - 0.0001
    assert fit.center == pytest.approx(0.0)
    assert fit.variance_upper is not None and fit.variance_upper >= expected
    assert fit.variance_upper == pytest.approx(expected, rel=1e-11)
    assert (fit.lower, fit.upper) == pytest.approx((-0.325831, 0.325831), abs=1e-6)


def test_prediction_centers_on_equal_experiment_mean_not_paule_mandel():
    from increment.estimation.replication_prediction import predict_new_effect

    fit = predict_new_effect((0.02, 0.08, -0.01), (0.01, 0.025, 0.04))
    assert fit.center == pytest.approx(0.03)
    assert fit.upper is not None and fit.lower is not None
    assert (fit.upper + fit.lower) / 2 == pytest.approx(0.03)


def test_two_tied_estimates_still_predict_with_positive_uncertainty():
    from increment.estimation.replication_prediction import predict_new_effect

    fit = predict_new_effect((2.0, 2.0), (0.1, 0.3))
    width = 2.241402727604947 * sqrt(0.1**2 + 0.3**2) / 2
    assert fit.variance_upper == 0.0
    assert (fit.lower, fit.upper) == pytest.approx((2 - width, 2 + width))


def test_unrepresentable_prediction_keeps_the_center():
    from increment.estimation.replication_prediction import predict_new_effect

    fit = predict_new_effect((-1e200, 1e200), (0.01, 0.02))
    assert fit.center == 0.0
    assert fit.variance_upper is None and fit.lower is None and fit.upper is None
    assert fit.reason == "numeric_range"


def test_prediction_refuses_a_nonpositive_standard_error():
    from increment.errors import InvalidRequestError
    from increment.estimation.replication_prediction import predict_new_effect

    with pytest.raises(InvalidRequestError) as exc:
        predict_new_effect((0.0, 1.0), (0.1, 0.0))
    assert exc.value.code == "synthesis.invalid_fit_input"
