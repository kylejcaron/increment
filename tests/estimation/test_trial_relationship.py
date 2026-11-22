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
