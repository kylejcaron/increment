"""The spread between experiments, averaged over how sure we are of that spread."""

from collections.abc import Sequence

import numpy as np
from scipy import integrate, stats


def spread_mean(
    residuals2: Sequence[float] | np.ndarray,
    variances: Sequence[float] | np.ndarray,
    groups: Sequence[int] | np.ndarray,
    df: float,
) -> float:
    """The integral of the chi-square cdf of Q(t) from 0 to infinity, Q(t) being the sum over
    groups of the mean of residual^2 / (variance + t).

    It is the mean of the spread's distribution under a flat prior on it, so it is the variance
    a new experiment's gap carries beyond its own error: the spread is not known, only its
    distribution is, and a single value would understate that.
    """
    residuals2 = np.asarray(residuals2, dtype=float)
    variances = np.asarray(variances, dtype=float)
    _, inverse = np.unique(np.asarray(groups), return_inverse=True)
    counts = np.bincount(inverse)

    def cdf(t: float) -> float:
        sums = np.bincount(inverse, weights=residuals2 / (variances + t))
        return float(stats.chi2.cdf(np.sum(sums / counts), df))

    value, _ = integrate.quad(cdf, 0.0, np.inf)
    return value
