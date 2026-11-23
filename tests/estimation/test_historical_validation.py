"""Reference values for readout scoring and independent holdout checks."""

import numpy as np
import pytest

from increment.errors import InvalidRequestError
from increment.estimation.historical_validation import (
    baseline_log_readout_density,
    holdout_statistics,
)


def test_positive_mean_gain_does_not_imply_positive_bootstrap_lower_bound() -> None:
    # The exact two-pair resampling law has means -1, 1, 3 with probabilities 1/4, 1/2, 1/4.
    stats = holdout_statistics(np.array([-1.0, 3.0]), np.array([True, True]), seed=21120)
    assert stats.lower_score_gain == -1.0


@pytest.mark.parametrize(
    ("covered", "total", "interval"),
    [
        (27, 30, (0.761402142706749, 0.9721844502602504)),
        (100, 110, (0.850677584473648, 0.949847212901884)),
    ],
)
def test_predictive_coverage_uses_exact_two_sided_bounds(
    covered: int, total: int, interval: tuple[float, float]
) -> None:
    stats = holdout_statistics(np.ones(total), np.arange(total) < covered, seed=21120)
    lower, upper = stats.coverage_interval
    # This solver encloses the unrounded beta roots rather than rounding inward.
    assert interval[0] - 5e-7 < lower <= interval[0]
    assert interval[1] <= upper < interval[1] + 5e-7


def test_declared_baseline_scores_a_noisy_readout_not_a_true_effect() -> None:
    score = baseline_log_readout_density(0.045, baseline_sd=0.1, standard_error=0.04)
    # Direct Normal log density at .045 with SD sqrt(.1**2 + .04**2).
    assert score == pytest.approx(1.222152074471616, abs=1e-12)


def test_different_score_and_coverage_cohorts_are_refused() -> None:
    with pytest.raises(InvalidRequestError) as raised:
        holdout_statistics(np.array([1.0, 3.0]), np.array([True]), seed=21120)
    assert raised.value.code == "estimation.historical_validation.invalid_input"
    context = raised.value.context
    assert context["field"] == "holdout_pairs"
    assert context["paired_log_score_gains_shape"] == (2,)
    assert context["covered_shape"] == (1,)
    assert context["covered_dtype"] == "bool"
