"""Centered moment estimates for two noisy effects per independent trial."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import frexp, fsum, sqrt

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


def _in_effect_units(matrix: NDArray[np.float64], exponents: NDArray[np.int32]) -> _Matrix2:
    with np.errstate(over="ignore", under="ignore"):
        original = np.ldexp(matrix, exponents)
    if not np.isfinite(original).all() or np.any((original == 0) & (matrix != 0)):
        raise ArithmeticError("Trial covariance cannot be represented in the metric units")
    a, b, c = float(original[0, 0]), float(original[0, 1]), float(original[1, 1])
    return (a, b), (b, c)


def _correlation(matrix: NDArray[np.float64]) -> float | None:
    a, b, c = float(matrix[0, 0]), float(matrix[0, 1]), float(matrix[1, 1])
    return (b / sqrt(a)) / sqrt(c) if min(a, c) > 0 else None


def _corrected(
    observed: NDArray[np.float64],
    sampling: NDArray[np.float64],
    observed_exponents: NDArray[np.int32],
    sampling_exponents: NDArray[np.int32],
) -> tuple[_Matrix2 | None, float | None]:
    # Compare each entry in a common scale, without rounding to output units.
    exponents = np.where(
        observed == 0,
        sampling_exponents,
        np.where(
            sampling == 0, observed_exponents, np.maximum(observed_exponents, sampling_exponents)
        ),
    )
    with np.errstate(under="ignore"):
        observed = np.ldexp(observed, observed_exponents - exponents)
        sampling = np.ldexp(sampling, sampling_exponents - exponents)
    delta = observed - sampling
    if np.any(delta.diagonal() <= _TOL * np.maximum(observed.diagonal(), sampling.diagonal())):
        return None, None
    correlation = _correlation(delta)
    if correlation is None:
        return None, None
    # Undo the entry scales in b / sqrt(a*c) without squaring either variance.
    power, odd = divmod(int(exponents[0, 0]) + int(exponents[1, 1]), 2)
    with np.errstate(over="ignore", under="ignore"):
        correlation = float(
            np.ldexp(correlation / sqrt(2.0) if odd else correlation, int(exponents[0, 1]) - power)
        )
    if abs(correlation) >= 1 - _TOL:
        return None, None
    return _in_effect_units(delta, exponents), correlation


def _mean_in_scaled_units(values: NDArray[np.float64]) -> tuple[float, int]:
    # Sum before scaling: large signed terms can cancel and leave a small mean.
    try:
        mantissa, power = frexp(fsum(values))
    except OverflowError:
        # A sum can overflow even when the mean is representable.
        total = sum((Fraction(float(value)) for value in values), start=Fraction())
        power = total.numerator.bit_length() - total.denominator.bit_length()
        mantissa = float(total / Fraction(2) ** power)
    return mantissa / len(values), power


def _sampling_mean(
    sampling: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.int32]]:
    values = np.empty((2, 2))
    powers = np.empty((2, 2), dtype=np.int32)
    for i, j in ((0, 0), (0, 1), (1, 1)):
        value, power = _mean_in_scaled_units(sampling[:, i, j])
        values[i, j] = values[j, i] = value
        powers[i, j] = powers[j, i] = power
    return values, powers


def _trial_moments(effects: NDArray[np.float64], sampling: NDArray[np.float64]) -> _TrialMoments:
    # A power-of-two change of units avoids squaring raw offsets and preserves
    # differences between adjacent floats before centering.
    powers = np.frexp(np.abs(effects).max(axis=0))[1]
    with np.errstate(under="ignore"):
        centered = np.ldexp(effects, -powers)
        centered -= centered[0].copy()
        centered -= centered.mean(axis=0)
        observed = (centered.T @ centered) / (len(effects) - 1)
    noise, noise_powers = _sampling_mean(sampling)
    observed_r = _correlation(observed)
    if observed_r is not None:
        observed_r = min(1.0, max(-1.0, observed_r))
    observed_exponents = powers[:, None] + powers[None, :]
    corrected, corrected_r = _corrected(observed, noise, observed_exponents, noise_powers)
    return _TrialMoments(
        _in_effect_units(observed, observed_exponents),
        _in_effect_units(noise, noise_powers),
        corrected,
        observed_r,
        corrected_r,
    )
