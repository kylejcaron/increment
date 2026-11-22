"""Centered moment estimates for two noisy effects per independent trial."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import ldexp, sqrt
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

_Matrix2 = tuple[tuple[float, float], tuple[float, float]]
_UpperTriangle = tuple[Fraction, Fraction, Fraction]
_TOL = Fraction(1, 1 << 47)
_MAX_CORRECTED_R2 = (1 - _TOL) ** 2


@dataclass(frozen=True, slots=True)
class _TrialMoments:
    observed: _Matrix2
    sampling: _Matrix2
    corrected: _Matrix2 | None
    observed_correlation: float | None
    corrected_correlation: float | None


def _in_effect_units(matrix: _UpperTriangle) -> _Matrix2:
    a, b, c = (float(value) for value in matrix)
    if any(value and rounded == 0 for value, rounded in zip(matrix, (a, b, c), strict=True)):
        raise ArithmeticError("Trial covariance cannot be represented in the metric units")
    return (a, b), (b, c)


def _correlation(matrix: _UpperTriangle, *, corrected: bool = False) -> float | None:
    a, b, c = matrix
    if min(a, c) <= 0:
        return None
    squared = b * b / (a * c)
    if corrected and squared >= _MAX_CORRECTED_R2:
        return None
    if not squared:
        return 0.0
    # Scale the squared correlation before conversion: the square root may
    # be representable when the square itself is not.
    power = (squared.numerator.bit_length() - squared.denominator.bit_length()) // 2
    magnitude = ldexp(sqrt(float(squared / Fraction(2) ** (2 * power))), power)
    if magnitude == 0:
        raise ArithmeticError("Trial correlation cannot be represented")
    return -magnitude if b < 0 else magnitude


def _components(
    effects: NDArray[np.float64], sampling: NDArray[np.float64]
) -> tuple[_UpperTriangle, _UpperTriangle]:
    # Binary floats are exact rationals. Round only after centering, summing
    # signed terms and subtracting noise so cancellation cannot erase signal.
    x0, y0 = (Fraction(float(value)) for value in effects[0])
    sx = sy = sxx = sxy = syy = nxx = nxy = nyy = Fraction()
    for (x_raw, y_raw), within in zip(effects, sampling, strict=True):
        x = Fraction(float(x_raw)) - x0
        y = Fraction(float(y_raw)) - y0
        sx += x
        sy += y
        sxx += x * x
        sxy += x * y
        syy += y * y
        nxx += Fraction(float(within[0, 0]))
        nxy += Fraction(float(within[0, 1]))
        nyy += Fraction(float(within[1, 1]))
    n = len(effects)
    denominator = n * (n - 1)
    return (
        (
            (n * sxx - sx * sx) / denominator,
            (n * sxy - sx * sy) / denominator,
            (n * syy - sy * sy) / denominator,
        ),
        (nxx / n, nxy / n, nyy / n),
    )


def _trial_moments(effects: NDArray[np.float64], sampling: NDArray[np.float64]) -> _TrialMoments:
    observed, noise = _components(effects, sampling)
    a, b, c = observed
    aa, bb, cc = noise
    corrected = (a - aa, b - bb, c - cc)
    resolved = corrected[0] > _TOL * max(a, aa) and corrected[2] > _TOL * max(c, cc)
    corrected_r = _correlation(corrected, corrected=True) if resolved else None
    return _TrialMoments(
        _in_effect_units(observed),
        _in_effect_units(noise),
        _in_effect_units(corrected) if corrected_r is not None else None,
        _correlation(observed),
        corrected_r,
    )
