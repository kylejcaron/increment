"""Data-only scores and uncertainty for a separate historical holdout."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite, log, pi

import numpy as np
from numpy.typing import NDArray

from increment.errors import InvalidRequestError, RefusalSpec, refuse
from increment.estimation.binomial_rr import clopper_pearson

_BOOTSTRAP_DRAWS = 20_000

_INVALID_INPUT = RefusalSpec(
    "estimation.historical_validation.invalid_input",
    InvalidRequestError,
    template="Invalid historical scoring input ({field}): {reason}.",
)


@dataclass(frozen=True, slots=True)
class HoldoutStatistics:
    """Lower 95% bound on mean score gain and exact 90% interval for coverage."""

    lower_score_gain: float
    coverage_interval: tuple[float, float]


def baseline_log_readout_density(
    effect: float, *, baseline_sd: float, standard_error: float
) -> float:
    """Score a noisy readout under a declared zero-centered Normal effect law."""
    if (
        not all(map(isfinite, (effect, baseline_sd, standard_error)))
        or min(baseline_sd, standard_error) <= 0
    ):
        refuse(
            _INVALID_INPUT,
            field="baseline_readout",
            reason="use a finite effect and positive finite baseline and sampling scales",
            effect=effect,
            baseline_sd=baseline_sd,
            standard_error=standard_error,
        )
    scale = max(baseline_sd, standard_error)
    combined = hypot(baseline_sd / scale, standard_error / scale)
    standardized = (effect / scale) / combined
    score = -0.5 * (log(2 * pi) + standardized * standardized) - log(scale) - log(combined)
    if not isfinite(score):
        raise ArithmeticError("The baseline score is outside numeric range")
    return score


def _bootstrap_lower(gains: NDArray[np.float64], seed: int) -> float:
    scale = float(np.abs(gains).max())
    if not scale:
        return 0.0
    scaled = gains / scale
    n = len(scaled)
    batch = max(1, 2**16 // n)
    means = np.empty(_BOOTSTRAP_DRAWS)
    rng = np.random.Generator(np.random.PCG64(seed))
    for start in range(0, _BOOTSTRAP_DRAWS, batch):
        end = min(start + batch, _BOOTSTRAP_DRAWS)
        indices = rng.integers(n, size=(end - start, n))
        means[start:end] = scaled[indices].mean(axis=1)
    # Inverted empirical CDF at 1/20, with no interpolation across a score jump.
    index = _BOOTSTRAP_DRAWS // 20 - 1
    means.partition(index)
    return float(means[index]) * scale


def holdout_statistics(
    paired_log_score_gains: NDArray[np.float64], covered: NDArray[np.bool_], *, seed: int
) -> HoldoutStatistics:
    """Return a one-sided score bound and exact two-sided coverage interval."""
    if (
        paired_log_score_gains.ndim != 1
        or not paired_log_score_gains.size
        or covered.shape != paired_log_score_gains.shape
        or covered.dtype != np.bool_
        or not np.isfinite(paired_log_score_gains).all()
    ):
        refuse(
            _INVALID_INPUT,
            field="holdout_pairs",
            reason="use one finite paired score gain and coverage flag per holdout experiment",
            paired_log_score_gains_shape=paired_log_score_gains.shape,
            covered_shape=covered.shape,
            covered_dtype=str(covered.dtype),
        )
    return HoldoutStatistics(
        _bootstrap_lower(paired_log_score_gains, seed),
        clopper_pearson(int(np.count_nonzero(covered)), len(covered), 0.10),
    )
