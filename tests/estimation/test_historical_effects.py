"""Independent likelihood and posterior witnesses for historical effects."""

import numpy as np
import pytest

from increment.errors import InvalidRequestError
from increment.estimation.historical_effects import fit_effects

_Y = np.array([-0.045, -0.01, 0.013, 0.036, 0.075])
_SE = np.array([0.008, 0.016, 0.021, 0.034, 0.05])


def test_latent_prior_does_not_include_future_sampling_error() -> None:
    # Offline linear-tau Gauss–Legendre integral with full covariance Cholesky.
    fit = fit_effects(_Y, _SE, baseline_sd=0.1)
    assert fit.true_effect_tail(0.02) == pytest.approx(0.321372373221, abs=1e-8)
    assert fit.readout_tail(0.02, standard_error=0.04) == pytest.approx(0.375831128185, abs=1e-8)
    assert fit.true_effect_quantile(tail_probability=0.05) == pytest.approx(
        0.0993257828812, abs=1e-8
    )
    assert fit.readout_quantile(
        tail_probability=0.375831128185, standard_error=0.04
    ) == pytest.approx(0.02, abs=1e-8)


def test_lower_tail_inversion_reflects_the_effect_distribution() -> None:
    fit = fit_effects(-_Y, _SE, baseline_sd=0.1)
    assert fit.true_effect_quantile(tail_probability=0.05, upper=False) == pytest.approx(
        -0.0993257828812, abs=1e-8
    )


def test_readout_reweights_heterogeneity_for_its_own_effect() -> None:
    # Independent six-observation Cholesky calculation, not a second future forecast.
    fit = fit_effects(_Y, _SE, baseline_sd=0.1)
    updated = fit.update(0.045, standard_error=0.04)
    assert updated.tail(0.02) == pytest.approx(0.533698671423, abs=1e-8)
    assert fit.log_readout_density(0.045, standard_error=0.04) == pytest.approx(
        1.52654325687, abs=1e-8
    )
    assert fit.true_effect_tail(0.02) == pytest.approx(0.321372373221, abs=1e-8)


@pytest.mark.parametrize("scale", [1e-180, 1e180])
def test_simultaneous_unit_rescaling_does_not_square_the_native_scale(scale: float) -> None:
    fit = fit_effects(_Y * scale, _SE * scale, baseline_sd=0.1 * scale)
    assert fit.true_effect_tail(0.02 * scale) == pytest.approx(0.321372373221, abs=1e-8)


def test_nearly_identical_precise_estimates_retain_mass_near_zero_heterogeneity() -> None:
    fit = fit_effects(np.zeros(5), np.full(5, 1e-12), baseline_sd=1.0)
    assert fit.heterogeneity_below(1e-12) == pytest.approx(0.818309886184, abs=1e-8)


@pytest.mark.parametrize(
    ("studies", "error", "upper_in_error_units"),
    [(5, 1e-12, 1.5147048382412416), (3, 1e-16, 5.7741501316719805)],
)
def test_concentrated_predictive_quantile_resolves_in_sampling_error_units(
    studies: int, error: float, upper_in_error_units: float
) -> None:
    # For equal zero effects and tiny s, u=tau/s has density proportional to
    # (1+u^2)^(-(studies-1)/2). Integrating with u=tan(a) gives the reference.
    fit = fit_effects(np.zeros(studies), np.full(studies, error), baseline_sd=1.0)
    quantile = fit.true_effect_quantile(tail_probability=0.05)
    assert quantile / error == pytest.approx(upper_in_error_units, abs=1e-7)
    assert fit.true_effect_tail(quantile) == pytest.approx(0.05, abs=1e-9)


def test_quantile_does_not_require_relative_accuracy_far_outside_its_tail() -> None:
    fit = fit_effects(np.zeros(1000), np.full(1000, 0.01), baseline_sd=1.0)
    # For equal variances, the marginal covariance has one eigenvalue v+n and
    # n-1 of v=s²+tau². Integrate this scalar density in sqrt(n)*tau/s.
    assert fit.true_effect_quantile(tail_probability=0.05) == pytest.approx(
        0.0007162918527084819, abs=1e-12
    )


@pytest.mark.slow
def test_weighted_tail_resolves_a_concentrated_positive_heterogeneity_mode() -> None:
    effects = np.tile([-0.5, 0.5], 5000)
    fit = fit_effects(effects, np.full(effects.shape, 0.01), baseline_sd=1.0)
    # Symmetry of the likelihood and centered hyperprior fixes the tail at zero.
    assert fit.true_effect_tail(0.0) == pytest.approx(0.5, abs=1e-9)


def test_unequal_precision_retains_contributions_from_both_heterogeneity_modes() -> None:
    effects = np.array([-0.006, 0.011, -0.00046, -17.2, -0.000012])
    errors = np.array([0.00026, 0.00515, 1.4e-7, 2.9, 3.6e-10])
    fit = fit_effects(effects, errors, baseline_sd=1.0)
    # Linear-tau 32- and 64-point rules agree despite modes near .007 and 2.25.
    assert fit.heterogeneity_below(0.1) == pytest.approx(0.993139739259, abs=1e-8)
    assert fit.true_effect_tail(0.02) == pytest.approx(0.06658113136525, abs=1e-8)


def test_historical_win_counts_share_the_uncertain_hyper_mean() -> None:
    fit = fit_effects(np.zeros(2), np.full(2, 0.4), baseline_sd=1.0)
    counts = fit.roster_win_counts(threshold=0.0, draws=24_000, seed=21120)
    # Integrated bivariate Normal orthant probabilities, not Bernoulli(1/2) fits.
    assert counts.probabilities == pytest.approx(
        (0.329555434661, 0.340889130678, 0.329555434661), abs=0.014
    )
    assert counts.max_mc_standard_error == pytest.approx(0.003227486121839514)


def test_zero_sampling_error_is_outside_the_normal_likelihood() -> None:
    with pytest.raises(InvalidRequestError) as raised:
        fit_effects(np.array([1.0]), np.array([0.0]), baseline_sd=1.0)
    assert raised.value.code == "estimation.historical_effects.invalid_input"
    context = raised.value.context
    assert context["field"] == "standard_errors"
    assert context["value"] == 0.0
    assert context["baseline_sd"] == 1.0
