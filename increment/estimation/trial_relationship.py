"""Centered moment estimates for two noisy effects per independent trial."""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

import numpy as np
from numpy.typing import NDArray

_Matrix2 = tuple[tuple[float, float], tuple[float, float]]
_TOL = 32 * np.finfo(float).eps


@dataclass(frozen=True, slots=True)
class _TrialMoments:
    observed: _Matrix2
    sampling: _Matrix2
    corrected: _Matrix2 | None
    observed_correlation: float | None
    corrected_correlation: float | None


def _in_effect_units(
    matrix: NDArray[np.float64], exponents: NDArray[np.int32]
) -> NDArray[np.float64]:
    with np.errstate(over="ignore", under="ignore"):
        original = np.ldexp(matrix, exponents)
    if not np.isfinite(original).all() or np.any((original == 0) & (matrix != 0)):
        raise ArithmeticError("Trial covariance cannot be represented in the metric units")
    return original


def _as_matrix2(original: NDArray[np.float64]) -> _Matrix2:
    a, b, c = float(original[0, 0]), float(original[0, 1]), float(original[1, 1])
    return (a, b), (b, c)


def _correlation(matrix: NDArray[np.float64]) -> float | None:
    a, b, c = float(matrix[0, 0]), float(matrix[0, 1]), float(matrix[1, 1])
    return (b / sqrt(a)) / sqrt(c) if min(a, c) > 0 else None


def _trial_moments(effects: NDArray[np.float64], sampling: NDArray[np.float64]) -> _TrialMoments:
    # A power-of-two change of units avoids squaring raw offsets and preserves
    # differences between adjacent floats before centering.
    powers = np.frexp(np.abs(effects).max(axis=0))[1]
    # Scale each covariance entry independently so small but representable
    # sampling covariances survive even when the trial estimates are large.
    noise_powers = np.frexp(np.abs(sampling).max(axis=0))[1]
    with np.errstate(under="ignore"):
        centered = np.ldexp(effects, -powers)
        centered -= centered[0].copy()
        centered -= centered.mean(axis=0)
        observed = (centered.T @ centered) / (len(effects) - 1)
        noise = np.ldexp(sampling, -noise_powers).mean(axis=0)
    observed_r = _correlation(observed)
    if observed_r is not None:
        observed_r = min(1.0, max(-1.0, observed_r))
    observed = _in_effect_units(observed, powers[:, None] + powers[None, :])
    noise = _in_effect_units(noise, noise_powers)
    # Opposite-signed off-diagonals can overflow on subtraction. Such a
    # correction cannot be a positive covariance with finite variances.
    with np.errstate(over="ignore"):
        corrected = observed - noise
    diagonal = corrected.diagonal()
    resolved = bool(np.all(diagonal > _TOL * np.maximum(observed.diagonal(), noise.diagonal())))
    corrected_r = _correlation(corrected) if resolved else None
    if corrected_r is not None and abs(corrected_r) >= 1 - _TOL:
        corrected_r = None
    return _TrialMoments(
        _as_matrix2(observed),
        _as_matrix2(noise),
        _as_matrix2(corrected) if corrected_r is not None else None,
        observed_r,
        corrected_r,
    )
