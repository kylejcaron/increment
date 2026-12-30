"""The equal-weight average over experiments, and what lifts need before and after it."""

import math
from collections.abc import Sequence

import numpy as np

from increment.numerics import interval


def reference(v: Sequence[float], df: Sequence[float | None]) -> float | None:
    """Satterthwaite's degrees of freedom of a sum of variances; None: Normal.

    A variance without its own `df` adds nothing to the denominator.
    """
    largest = max(v)
    spread = math.fsum((one / largest) ** 2 / d for one, d in zip(v, df, strict=True) if d)
    return math.fsum(one / largest for one in v) ** 2 / spread if spread else None


def plain_mean(
    y: Sequence[float], v: Sequence[float], df: Sequence[float | None]
) -> tuple[float, float, float, float]:
    """The mean with equal weights, its standard error and its 95% ends."""
    mean = math.fsum(y) / len(y)
    se = math.sqrt(math.fsum(v)) / len(y)
    return mean, se, *interval(mean, se, reference(v, df), 0.025)


def corrected(y: float, q_control: float, q_treatment: float) -> float:
    """A log ratio less its lean, `(q_control - q_treatment) / 2` (Lajeunesse 2015)."""
    return y - (q_control - q_treatment) / 2.0


def excess(y: Sequence[float], q: Sequence[tuple[float, float]]) -> float:
    """What a log ratio of skewed arms varies beyond `q_control + q_treatment`, on average.

    `y` are corrected lifts, `q` their (control, treatment) relative variances.
    """
    if not y:
        return 0.0
    q_c, q_t = np.asarray(q, dtype=float).T
    found = 2.0 * _covariance(y, q_t - q_c) + 1.5 * np.mean(q_c**2 + q_t**2)
    return max(0.0, float(found))


def average_error(
    y: Sequence[float], q: Sequence[tuple[float, float]], v: Sequence[float]
) -> float:
    """The standard error of the average of lifts whose variances are `v`, with `excess` added.

    `y` and `q` are of those with arm errors, which may be fewer than `v`.
    """
    return math.sqrt((math.fsum(v) / len(v) + excess(y, q)) / len(v))


def leftover(y: Sequence[float], se: float, q: Sequence[tuple[float, float]]) -> float:
    """The lean left in the average of corrected lifts, in standard errors `se` of that average."""
    if not y:
        return 0.0
    q_c, q_t = np.asarray(q, dtype=float).T
    lean = -2.0 / 3.0 * _covariance(y, q_c + q_t) + 7.0 / 12.0 * np.mean(q_c**2 - q_t**2)
    return float(abs(lean) / se)


def _covariance(a: Sequence[float], b: np.ndarray) -> float:
    """The sample covariance across experiments; zero for one, which shows no spread."""
    return float(np.cov(a, b)[0, 1]) if len(a) > 1 else 0.0
