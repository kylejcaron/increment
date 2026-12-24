"""Percent lifts: each arm's relative variance and the small-sample bias of a log ratio.

An arm's relative variance is its variance of the mean over its mean squared,
``q = v / (n m**2)``; the log ratio's delta-method variance is ``q_c + q_t``.
"""

from __future__ import annotations

from collections.abc import Sequence
from math import sqrt

import numpy as np
from numpy.typing import NDArray

_Lifts = Sequence[float] | NDArray[np.float64]
_Pairs = Sequence[tuple[float, float]] | NDArray[np.float64]

# Below this relative difference between the arm means, the two standard errors no longer
# separate the arms.
_EQUAL_MEANS = 1e-9


def relative_variances(
    abs_se: float,
    log_se: float,
    mean_control: float,
    mean_treat: float,
    n_control: int,
    n_treat: int,
) -> tuple[float, float]:
    """Each arm's relative variance, (control, treatment), recovered from a saved row.

    ``abs_se**2 = a_c + a_t`` and ``log_se**2 = a_c / m_c**2 + a_t / m_t**2``, with ``a``
    an arm's variance of its mean, solve for both when the means differ. Within
    ``_EQUAL_MEANS`` of each other the arms are taken to vary alike relative to their means,
    as equal conversion rates do, so ``q`` falls with each arm's units.
    """
    s2, l2 = (abs_se / mean_control) ** 2, log_se**2
    r = mean_treat / mean_control
    if abs(r - 1.0) < _EQUAL_MEANS:
        total = n_control + n_treat
        return l2 * n_treat / total, l2 * n_control / total
    # q_t (r - 1)(r + 1) = s2 - l2, with r - 1 taken from the means' difference for precision.
    q_t = (s2 - l2) / ((mean_treat - mean_control) / mean_control * (r + 1.0))
    q_t = min(max(q_t, 0.0), s2 / (r * r))
    return s2 - q_t * r * r, q_t


def corrected_log_ratio(y: float, q_control: float, q_treat: float) -> float:
    """``y`` less its small-sample bias: ``E log(mean) = log(mu) - q / 2`` per arm
    (Lajeunesse 2015), so the log ratio leans by ``(q_c - q_t) / 2``."""
    return y - (q_control - q_treat) / 2.0


def leftover_bias_ratio(y: _Lifts, se: float, q: _Pairs) -> float:
    """The bias left in the average of corrected lifts ``y``, over the standard error ``se``
    of the range shown for it.

    ``q`` holds each experiment's (control, treatment) relative variances, so its own
    variance is ``q_c + q_t``. Per arm, ``E log(mean) - log(mu) = -q/2 + k/3 - 3 q**2 / 4``
    to second order, with ``k`` the arm's third moment of its mean over ``mu**3``. After the
    correction, ``k`` shows in the covariance of lift and variance across experiments:
    ``|-(2/3) Cov(y, q_c + q_t) + (7/12) mean(q_c**2 - q_t**2)| / se``.
    """
    lifts, (q_c, q_t) = np.asarray(y, dtype=float), np.asarray(q, dtype=float).T
    leftover = -2.0 / 3.0 * _covariance(lifts, q_c + q_t) + 7.0 / 12.0 * np.mean(q_c**2 - q_t**2)
    return float(abs(leftover) / se)


def percent_excess_variance(y: _Lifts, q: _Pairs) -> float:
    """How much more than ``q_c + q_t`` a log ratio of skewed arms varies, on average over
    the experiments with corrected lifts ``y``:
    ``V = max(0, 2 Cov(y, q_t - q_c) + 1.5 mean(q_c**2 + q_t**2))``."""
    lifts, (q_c, q_t) = np.asarray(y, dtype=float), np.asarray(q, dtype=float).T
    excess = 2.0 * _covariance(lifts, q_t - q_c) + 1.5 * np.mean(q_c**2 + q_t**2)
    return max(0.0, float(excess))


def percent_average_se(y: _Lifts, q: _Pairs) -> float:
    """Standard error of the equal-weight average of corrected lifts ``y``, with
    ``percent_excess_variance`` added to the mean variance:
    ``SE**2 = (mean(q_c + q_t) + V) / K``.
    """
    q_c, q_t = np.asarray(q, dtype=float).T
    return sqrt((np.mean(q_c + q_t) + percent_excess_variance(y, q)) / len(q_c))


def _covariance(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    """Sample covariance across experiments, from centered values; zero for one experiment,
    which shows no spread."""
    if len(a) < 2:
        return 0.0
    return float(np.dot(a - a.mean(), b - b.mean()) / (len(a) - 1))
