"""Numbers held exactly, and the binomial check of a realised order split (§2.2, §10)."""

import math
from bisect import bisect_left
from collections.abc import Callable
from dataclasses import dataclass, replace
from decimal import MAX_PREC, Context, Decimal, localcontext
from fractions import Fraction

import narwhals as nw
import numpy as np

from increment.numerics import exact, rounded

SPLIT_FLOOR = 1e-6  # an order split with a binomial p-value below this is refused (§2.2)


@dataclass(frozen=True, slots=True, eq=False)
class Exact:
    """Numbers held exactly: Python integers in `values`, each times `unit`.

    Sums and products of the integers never round, however large, so an estimate is rounded once.
    """

    values: np.ndarray
    unit: Fraction = Fraction(1)
    # How much coarser than a float's the rounding was that each number had before it was held: 1 for
    # floats of 64 bits, 2^29 for those of 32, 0 for whole numbers and decimals.
    coarse: int = 0

    def least(self, square: Fraction) -> Fraction:
        """The most variance that rounding leaves in numbers with this mean square."""
        return rounded(self.coarse) * square

    def fractions(self) -> list[Fraction]:
        """The numbers, in row-major order."""
        return [value * self.unit for value in self.values.flat]

    def floats(self) -> list[float]:
        """The numbers, each correctly rounded; OverflowError past the floats."""
        top, bottom = self.unit.numerator, self.unit.denominator
        return [value * top / bottom for value in self.values.flat]


def whole(column: nw.Series, missing: np.ndarray, read: Callable = exact) -> Exact:
    """A column of finite numbers held exactly, 0 where `missing`.

    `read` gives the Fraction of a cell for a column no array holds exactly: an object.
    """
    kind = column.dtype
    if kind.is_float():
        values = column.cast(nw.Float64).to_numpy()
        held = _binary(np.where(missing, 0.0, values) if missing.any() else values)
        return replace(held, coarse=2**29) if kind == nw.Float32 else held
    if kind.is_integer() or kind == nw.Boolean:
        filled = column.fill_null(0 if kind.is_integer() else False) if missing.any() else column
        values = filled.to_numpy()
        return Exact((values if kind.is_integer() else values.astype(np.int8)).astype(object))
    if kind == nw.Decimal:
        held = [cell or Decimal(0) for cell in column.to_list()]
        places = -min((cell.as_tuple().exponent for cell in held), default=0)
        with localcontext(Context(prec=MAX_PREC)):
            digits = [int(cell.scaleb(places)) for cell in held]
        return Exact(np.array(digits, object), Fraction(10) ** -places)
    cells = zip(column.to_list(), missing, strict=True)
    found = [Fraction(0) if gone else read(cell) for cell, gone in cells]
    scale = math.lcm(*{value.denominator for value in found})
    return Exact(np.array([int(value * scale) for value in found], object), Fraction(1, scale))


def _binary(values: np.ndarray) -> Exact:
    """Floats as odd integers shifted to one common power of two."""
    fraction, exponent = np.frexp(values)
    digits = (fraction * 2.0**53).astype(np.int64)
    zeros = np.frexp((digits & -digits).astype(np.float64))[1] - 1  # trailing, by the lowest bit
    zeros = np.where(digits == 0, 0, zeros)
    power = exponent.astype(np.int64) - 53 + zeros
    least = int(power[digits != 0].min(initial=2000))
    shift = np.where(digits == 0, 0, power - least)
    held = (digits >> zeros).astype(object) << shift.astype(object)
    return Exact(held, Fraction(2) ** least, coarse=1)


def split_p(control_first: int, draws: int, probability: float) -> float:
    """The two-sided exact binomial p-value of a count of control-first cycles (§2.2)."""
    from scipy.stats import binomtest  # slow to load, and only this check needs it

    return float(binomtest(control_first, draws, probability).pvalue)


def accepted_counts(draws: int, probability: float) -> tuple[int, int]:
    """The least and the greatest control-first count the split check accepts (§10.4).

    The accepted counts are one run that holds the most likely count.
    """
    mode = min(draws, math.floor((draws + 1) * Fraction(probability)))

    def accepted(count: int) -> bool:
        return split_p(count, draws, probability) >= SPLIT_FLOOR

    above = range(mode + 1, draws + 1)
    least = bisect_left(range(mode), True, key=accepted)
    return least, mode + bisect_left(above, True, key=lambda count: not accepted(count))
