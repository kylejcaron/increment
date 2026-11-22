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


def _in_effect_units(matrix: NDArray[np.float64], powers: NDArray[np.int32]) -> _Matrix2:
    with np.errstate(over="ignore", under="ignore"):
        original = np.ldexp(matrix, powers[:, None] + powers[None, :])
    if not np.isfinite(original).all() or np.any((original == 0) & (matrix != 0)):
        raise ArithmeticError("Trial covariance cannot be represented in the metric units")
    a, b, c = float(original[0, 0]), float(original[0, 1]), float(original[1, 1])
    return (a, b), (b, c)


def _correlation(matrix: NDArray[np.float64]) -> float | None:
    a, b, c = float(matrix[0, 0]), float(matrix[0, 1]), float(matrix[1, 1])
    return (b / sqrt(a)) / sqrt(c) if min(a, c) > 0 else None


def _trial_moments(effects: NDArray[np.float64], sampling: NDArray[np.float64]) -> _TrialMoments:
    # A power-of-two change of units avoids squaring raw offsets and preserves
    # differences between adjacent floats before centering.
    magnitudes = np.maximum(
        np.abs(effects).max(axis=0), np.sqrt(sampling.diagonal(axis1=1, axis2=2).max(axis=0))
    )
    powers = np.frexp(magnitudes)[1]
    with np.errstate(under="ignore"):
        centered = np.ldexp(effects, -powers)
        centered -= centered[0].copy()
        centered -= centered.mean(axis=0)
        observed = (centered.T @ centered) / (len(effects) - 1)
        noise = np.ldexp(sampling, -powers[:, None] - powers[None, :]).mean(axis=0)
    corrected = observed - noise
    diagonal = corrected.diagonal()
    observed_r = _correlation(observed)
    if observed_r is not None:
        observed_r = min(1.0, max(-1.0, observed_r))
    resolved = bool(np.all(diagonal > _TOL * np.maximum(observed.diagonal(), noise.diagonal())))
    corrected_r = _correlation(corrected) if resolved else None
    if corrected_r is not None and abs(corrected_r) >= 1 - _TOL:
        corrected_r = None
    return _TrialMoments(
        _in_effect_units(observed, powers),
        _in_effect_units(noise, powers),
        _in_effect_units(corrected, powers) if corrected_r is not None else None,
        observed_r,
        corrected_r,
    )
