"""Exact, mergeable centered sums of finite binary64 observations."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from itertools import repeat, zip_longest
from math import isfinite

from increment._overlap_refusals import NUMERIC_RANGE
from increment.errors import refuse

_MAX_COUNT = 2**53 - 1
_GRID_EXPONENT = 1074


def _coordinate(value: float, *, metric: str) -> int:
    if not isfinite(value):
        refuse(NUMERIC_RANGE, metric=metric, quantity="observation")
    numerator, denominator = value.as_integer_ratio()
    return numerator << (_GRID_EXPONENT - (denominator.bit_length() - 1))


@dataclass(frozen=True, slots=True)
class ExactCenteredState:
    """Minimum and unrounded residual powers on the binary64 integer grid."""

    n: int
    anchor_integer: int
    residual_integer: int
    squared_residual_integer: int

    def combine(self, other: ExactCenteredState, *, metric: str) -> ExactCenteredState:
        """Merge centered powers without rounding or expanding frequencies."""
        if not self.n:
            return other
        if not other.n:
            return self
        n = self.n + other.n
        if n > _MAX_COUNT:
            refuse(NUMERIC_RANGE, metric=metric, quantity="observation_count")
        anchor = min(self.anchor_integer, other.anchor_integer)
        left = self.anchor_integer - anchor
        right = other.anchor_integer - anchor
        return ExactCenteredState(
            n,
            anchor,
            self.residual_integer + self.n * left + other.residual_integer + other.n * right,
            self.squared_residual_integer
            + 2 * left * self.residual_integer
            + self.n * left * left
            + other.squared_residual_integer
            + 2 * right * other.residual_integer
            + other.n * right * right,
        )


@dataclass(frozen=True, slots=True)
class ExactPowerBin:
    """Integer first and split second powers at one binary exponent."""

    exponent: int
    signed_sum: int
    square_low: int
    square_cross: int
    square_high: int


def centered_from_values(
    values: Iterable[float],
    *,
    frequencies: Iterable[int] | None = None,
    metric: str,
) -> ExactCenteredState:
    """Reduce occupied finite values with optional integer multiplicities."""
    state = ExactCenteredState(0, 0, 0, 0)
    if frequencies is None:
        pairs = zip(values, repeat(1), strict=False)
    else:
        pairs = zip_longest(values, frequencies)
    for value, frequency in pairs:
        if value is None or type(frequency) is not int or not 0 <= frequency <= _MAX_COUNT:
            refuse(NUMERIC_RANGE, metric=metric, quantity="observation_count")
        coordinate = _coordinate(value, metric=metric)
        if frequency:
            state = state.combine(ExactCenteredState(frequency, coordinate, 0, 0), metric=metric)
    return state


def centered_from_power_bins(
    *, n: int, anchor: float, bins: Iterable[ExactPowerBin], metric: str
) -> ExactCenteredState:
    """Recover exact centered powers from bounded integer exponent bins."""
    if type(n) is not int or not 0 <= n <= _MAX_COUNT:
        refuse(NUMERIC_RANGE, metric=metric, quantity="observation_count")
    a = _coordinate(anchor, metric=metric)
    total = square = 0
    for item in bins:
        powers = (item.signed_sum, item.square_low, item.square_cross, item.square_high)
        if (
            type(item.exponent) is not int
            or not -1074 <= item.exponent <= 971
            or any(type(value) is not int or abs(value).bit_length() > 107 for value in powers)
            or min(powers[1:]) < 0
        ):
            refuse(NUMERIC_RANGE, metric=metric, quantity="power_bins")
        shift = item.exponent + _GRID_EXPONENT
        total += item.signed_sum << shift
        square += (item.square_low + (item.square_cross << 26) + (item.square_high << 52)) << (
            2 * shift
        )
    residual = total - n * a
    centered_square = square - 2 * a * total + n * a * a
    if (
        residual < 0
        or centered_square < 0
        or n * centered_square < residual * residual
        or (not residual and centered_square)
        or (n <= 1 and (residual or centered_square))
    ):
        refuse(NUMERIC_RANGE, metric=metric, quantity="m2")
    return ExactCenteredState(n, a if n else 0, residual, centered_square)


def rounded_centered_ss(state: ExactCenteredState, *, metric: str) -> float:
    """Round exact centered SS once, refusing lost or overflowing variation."""
    if not state.n:
        return 0.0
    numerator = state.n * state.squared_residual_integer - state.residual_integer**2
    if numerator < 0:
        refuse(NUMERIC_RANGE, metric=metric, quantity="m2")
    exact = Fraction(numerator, state.n << (2 * _GRID_EXPONENT))
    rounded = float(exact)
    if not isfinite(rounded) or (exact and not rounded):
        raise ArithmeticError("Centered sum of squares exceeds the binary64 range")
    return rounded
