"""Centered moment estimates for noisy effects from independent trials."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import ldexp, sqrt

_Matrix = tuple[tuple[float, ...], ...]
_ExactTriangle = tuple[tuple[Fraction, ...], ...]


@dataclass(frozen=True, slots=True)
class _TrialMoments:
    observed: _Matrix
    sampling: _Matrix
    corrected: _Matrix | None
    observed_correlation: _Matrix | None
    corrected_correlation: _Matrix | None


def _symmetric_matrix(upper: _Matrix) -> _Matrix:
    return tuple(
        tuple(upper[min(i, j)][abs(i - j)] for j in range(len(upper))) for i in range(len(upper))
    )


def _in_effect_units(matrix: _ExactTriangle) -> _Matrix:
    rounded = tuple(tuple(map(float, row)) for row in matrix)
    if any(
        value and stored == 0
        for exact_row, rounded_row in zip(matrix, rounded, strict=True)
        for value, stored in zip(exact_row, rounded_row, strict=True)
    ):
        raise ArithmeticError("Trial covariance cannot be represented in the metric units")
    return _symmetric_matrix(rounded)


def _correlation(a: Fraction, b: Fraction, c: Fraction) -> float:
    squared = b * b / (a * c)
    if not squared:
        return 0.0
    # Scale the squared correlation before conversion: the square root may
    # be representable when the square itself is not.
    power = (squared.numerator.bit_length() - squared.denominator.bit_length()) // 2
    magnitude = ldexp(sqrt(float(squared / Fraction(2) ** (2 * power))), power)
    if magnitude == 0:
        raise ArithmeticError("Trial correlation cannot be represented")
    return -magnitude if b < 0 else magnitude


def _correlations(matrix: _ExactTriangle) -> _Matrix | None:
    variances = tuple(row[0] for row in matrix)
    if any(variance <= 0 for variance in variances):
        return None
    return _symmetric_matrix(
        tuple(
            (
                1.0,
                *(
                    _correlation(variances[i], row[j - i], variances[j])
                    for j in range(i + 1, len(matrix))
                ),
            )
            for i, row in enumerate(matrix)
        )
    )


def _is_positive_semidefinite(matrix: _ExactTriangle) -> bool:
    # Eliminate positive pivots via symmetric Schur complements. For a
    # zero pivot, a nonzero entry in the row would make a principal minor negative.
    schur = [list(row) for row in matrix]
    for i, row in enumerate(schur):
        pivot = row[0]
        if pivot < 0:
            return False
        if not pivot:
            if any(row):
                return False
            continue
        for j in range(i + 1, len(schur)):
            if value := row[j - i]:
                scale = value / pivot
                for k in range(j, len(schur)):
                    schur[j][k - j] -= scale * row[k - i]
    return True


def _components(
    effects: Sequence[tuple[float, ...]], sampling: Sequence[_Matrix]
) -> tuple[_ExactTriangle, _ExactTriangle]:
    # Binary floats are exact rationals. Round only after centering, summing
    # signed terms and subtracting noise so cancellation cannot erase signal.
    anchor = tuple(map(Fraction, effects[0]))
    dimension = len(anchor)
    totals = [Fraction()] * dimension
    products = [[Fraction()] * (dimension - i) for i in range(dimension)]
    noise = [[Fraction()] * (dimension - i) for i in range(dimension)]
    for point, within in zip(effects, sampling, strict=True):
        centered = tuple(Fraction(x) - base for x, base in zip(point, anchor, strict=True))
        for i, x in enumerate(centered):
            totals[i] += x
            for j in range(i, dimension):
                products[i][j - i] += x * centered[j]
                noise[i][j - i] += Fraction(within[i][j])
    n = len(effects)
    denominator = n * (n - 1)
    observed = tuple(
        tuple(
            (n * value - totals[i] * totals[j]) / denominator
            for j, value in enumerate(row, start=i)
        )
        for i, row in enumerate(products)
    )
    return observed, tuple(tuple(value / n for value in row) for row in noise)


def _trial_moments(
    effects: Sequence[tuple[float, ...]], sampling: Sequence[_Matrix]
) -> _TrialMoments:
    observed, noise = _components(effects, sampling)
    corrected = tuple(
        tuple(value - error for value, error in zip(values, errors, strict=True))
        for values, errors in zip(observed, noise, strict=True)
    )
    corrected_r = _correlations(corrected) if _is_positive_semidefinite(corrected) else None
    return _TrialMoments(
        _in_effect_units(observed),
        _in_effect_units(noise),
        _in_effect_units(corrected) if corrected_r is not None else None,
        _correlations(observed),
        corrected_r,
    )
