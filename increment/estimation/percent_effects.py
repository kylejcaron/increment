"""Percent lifts: each arm's relative variance and the small-sample bias of a log ratio.

An arm's relative variance is its variance of the mean over its mean squared,
``q = v / (n m**2)``; the log ratio's delta-method variance is ``q_c + q_t``.
"""

from __future__ import annotations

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
