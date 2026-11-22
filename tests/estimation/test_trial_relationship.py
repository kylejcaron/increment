"""Covariance components preserve their respective numeric scales."""

import numpy as np
import pytest

from increment.estimation.trial_relationship import _trial_moments


@pytest.mark.parametrize(("effect_power", "noise_power"), [(500, -500), (-300, 1000)])
def test_representable_covariance_is_not_erased_by_the_other_component(effect_power, noise_power):
    # The three corners give marginal sample variances of (2**effect_power)**2 / 3.
    effects = np.ldexp(np.array([[1.0, 1.0], [2.0, 1.0], [1.0, 2.0]]), effect_power)
    sampling = np.broadcast_to(np.ldexp(np.eye(2), noise_power), (3, 2, 2))
    result = _trial_moments(effects, sampling)

    assert np.ldexp(result.observed[0][0], -2 * effect_power) == pytest.approx(1 / 3)
    assert np.ldexp(result.sampling[0][0], -noise_power) == pytest.approx(1)
    assert result.observed_correlation == pytest.approx(-0.5)


def test_correction_resolves_correlation_when_published_covariance_is_subnormal():
    effects = np.ldexp(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), -536)
    result = _trial_moments(effects, np.zeros((3, 2, 2)))

    assert result.corrected is not None
    assert result.corrected_correlation == pytest.approx(-0.5)


@pytest.mark.parametrize("large_power", [1000, 1023])
def test_signed_sampling_covariance_survives_cancellation_between_trials(large_power):
    large = np.ldexp(1.0, large_power)
    small = np.ldexp(1.0, -500)
    positive = [[large, large], [large, large]]
    negative = [[large, -large], [-large, large]]
    sampling = np.array([positive, positive, [[small, small], [small, small]], negative, negative])
    effects = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [1.0, 1.0]])
    result = _trial_moments(effects, sampling)

    assert result.sampling[0][1] / small == pytest.approx(1 / 5)
    assert result.sampling[0][0] / large == pytest.approx(4 / 5)


def test_observed_cross_covariance_retains_small_effect_after_large_cancellation():
    large = float(2**60)
    effects = np.array(
        [[large, large], [large, -large], [-large, large], [-large, -large], [1.0, 1.0]]
    )
    sampling = np.broadcast_to(np.eye(2), (5, 2, 2))
    result = _trial_moments(effects, sampling)

    # sum(x*y) = sum(x) = sum(y) = 1, so sample covariance = (1 - 1/5)/4.
    assert result.observed[0][1] == pytest.approx(1 / 5)
    assert result.corrected is not None
    assert result.corrected[0][1] == pytest.approx(1 / 5)


def test_indefinite_correction_does_not_clip_correlation_to_one():
    effects = np.array([[0.0, 0.0], [2.0, 2.0], [4.0, 4.0]])
    sampling = np.broadcast_to(np.eye(2), (3, 2, 2))
    result = _trial_moments(effects, sampling)

    # Subtracting the diagonal noise leaves variances of 3 and covariance of 4.
    assert result.corrected is None
    assert result.corrected_correlation is None
