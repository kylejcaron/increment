"""The spread between experiments, averaged over how sure we are of that spread."""

import numpy as np
from scipy import integrate, special


def spread_mean(residuals2: np.ndarray, variances: np.ndarray, df: float) -> float:
    """The integral of the chi-square cdf of Q(t) from 0 to infinity, Q(t) being the sum of
    residual^2 / (variance + t).

    It is the mean of the spread's confidence distribution, and has no end below a df of 3. The
    integral runs in log units of the problem's own scale, so it is accurate at any size of error.
    """
    scale = float(variances.max() + residuals2.sum() / df)

    # The integrand decays like e^x below and e^(-x/2) above, so +-120 is past double precision.
    def cdf_at(x: float) -> float:
        t = scale * np.exp(x)
        return float(special.chdtr(df, np.sum(residuals2 / (variances + t)))) * t

    value, _ = integrate.quad(cdf_at, -120.0, 120.0, epsabs=0.0, epsrel=1e-10, limit=200)
    return value
