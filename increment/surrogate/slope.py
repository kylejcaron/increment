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

    It needs df of 3 or more: below that the integral has no end, which is why a range comes
    from four experiments on. The integral runs in log units of the problem's own scale, so it is
    accurate whatever size the errors are.
    """
    residuals2 = np.asarray(residuals2, dtype=float)
    if not np.any(residuals2 > 0):
        return 0.0
    variances = np.asarray(variances, dtype=float)
    _, inverse = np.unique(np.asarray(groups), return_inverse=True)
    counts = np.bincount(inverse)
    scale = float(variances.max() + residuals2.sum() / df)

    # The integrand decays like e^x below and e^(-x/2) above, so +-120 is past double precision.
    def cdf_at(x: float) -> float:
        t = scale * np.exp(x)
        sums = np.bincount(inverse, weights=residuals2 / (variances + t))
        return float(stats.chi2.cdf(np.sum(sums / counts), df)) * t

    value, _ = integrate.quad(cdf_at, -120.0, 120.0, epsabs=0.0, epsrel=1e-10, limit=200)
    return value
