"""Each replicate's treated and control level under one assignment: the statistic every switchback
test reads (§3). It imports the types and numbers alone, so estimates and redraws share it.
"""

from fractions import Fraction

import numpy as np

from increment.switchback.numeric import Exact
from increment.switchback.types import Law


def code(law: Law, arm: str) -> int:
    """The code of an arm in an array of arms: 0 is control, then the treatments in name order."""
    return 0 if arm == law.control else law.treatments.index(arm) + 1


def levels(
    law: Law, arms: np.ndarray, arm: str, grid: Exact
) -> tuple[np.ndarray, np.ndarray, Fraction]:
    """The treated and the control level of each replicate, as whole numbers of one unit (§3).

    `arms` has shape (..., units, cycles, periods) and `grid.values` the last three axes; the
    values are whole numbers or floats. Periods are summed first, then cycles (own orders, one
    replicate per unit) or units (a shared schedule, one per cycle), along the negative axes.
    """
    at, values = code(law, arm), grid.values
    treated = np.where(arms == at, values, 0).sum(axis=-1)
    control = np.where(arms == 0, values, 0).sum(axis=-1)
    axis = -2 if law.shared else -1
    count = values.shape[-3 if law.shared else -2]
    if not law.paired:
        periods = law.treated_periods[arm]
        unit = grid.unit / (periods * law.controls * count)
        return treated.sum(axis=axis) * law.controls, control.sum(axis=axis) * periods, unit
    # A cycle is weighted by one over twice the chance of its order: n/d is the chance of control
    # first, so over the common unit d / (2n(d - n)) the weights are d - n and n.
    chance = Fraction(law.probability_ct)
    first, second = chance.numerator, chance.denominator - chance.numerator
    # Whole numbers keep whole weights; the redraws' floats take float ones, or every sum is slow.
    kind = object if values.dtype == object else float
    weights = np.array([second, first], kind)[arms[..., 0]]
    unit = grid.unit * chance.denominator / (2 * first * second * count)
    return (treated * weights).sum(axis=axis), (control * weights).sum(axis=axis), unit


def square(values: np.ndarray) -> Fraction:
    """The mean square of whole numbers. Each is rounded in proportion to its own size, so a few
    large ones decide how much rounding leaves."""
    return Fraction(int((values * values).sum()), values.size)


def spreadless(top: np.ndarray, bottom: np.ndarray, unit: Fraction, held: Exact) -> bool:
    """Whether the replicates' contrasts differ by less than rounding leaves: a row without spread
    is tested all the same, and its interval is the estimate."""
    contrasts, n = top - bottom, len(top)
    total = int(contrasts.sum())
    spread = n * int((contrasts * contrasts).sum()) - total * total
    variance = unit * unit * Fraction(spread, n * n * (n - 1))
    return variance <= held.least(unit**2 * (square(top) + square(bottom))) / n
