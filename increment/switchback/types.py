"""What the switchback modules pass to each other.

A table becomes a Panel, one metric and arm of it a SwitchbackEstimate, a test of that a row.
Section numbers in this folder are those of docs/development/methods/switchback.md.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from typing import NamedTuple

import numpy as np

from increment.switchback.numeric import Exact


@dataclass(frozen=True, slots=True)
class Law:
    """An assignment law with its arms named: all a draw, an estimate or a plan needs of it (§2)."""

    scheme: str  # independent_bernoulli_order, shared_schedule, fixed_count or bernoulli_window
    shared: bool  # True: one draw per cycle for the whole roster; False: a draw per unit
    periods: int  # periods per cycle: 2 for the paired orders, 1 for a coin per window
    control: str
    treatments: tuple[str, ...]  # in name order; several only on a law with a share for each
    probability_ct: float | None = None  # paired orders: the chance a cycle is control-first
    treated_periods: Mapping[str, int] | None = None  # fixed count: periods of each treatment
    probability_treated: Mapping[str, float] | None = None  # coin per window: chance of each

    @property
    def paired(self) -> bool:
        """Whether a cycle is control then treatment, or the reverse."""
        return self.probability_ct is not None

    @property
    def uneven(self) -> bool:
        """Whether one order of a cycle is likelier than the other."""
        return self.paired and self.probability_ct != 0.5

    @property
    def chance(self) -> Fraction:
        """The order chance as the user typed it: 0.2 is 1/5, not the float nearest to it."""
        return Fraction(str(self.probability_ct))

    @property
    def coin(self) -> bool:
        """Whether every window draws its own arm."""
        return self.probability_treated is not None

    @property
    def controls(self) -> int:
        """Control periods in a cycle of a fixed count."""
        return self.periods - sum(self.treated_periods.values())

    @property
    def control_chance(self) -> float:
        """The chance a window of a coin is control."""
        return 1 - sum(self.probability_treated.values())


class Gap(NamedTuple):
    """Steps that count and were not measured: how many, and the first in key order."""

    steps: int
    unit: int  # its place in the roster
    cycle: int
    period: int
    step: int


@dataclass(frozen=True, slots=True, eq=False)
class PeriodValues:
    """One metric as exact period values, each an array over unit, cycle and period (§1.2, §3)."""

    name: str
    kind: str  # "mean", "conversion" or "ratio"
    outcome: Exact | None  # kept total; 1 or 0 for a conversion. None: unobserved on two arms
    denominator: Exact | None = None  # of a ratio
    covariate: str | None = None  # the forecast's column, of an adjusted mean
    forecast: Exact | None = None  # the forecast of each period
    unforecast: np.ndarray | None = None  # the periods without a forecast
    unobserved: Mapping[str, Gap] = field(default_factory=dict)  # arm -> what it lacks (§7)

    def reads(self, *arms: str) -> bool:
        """Whether every step that counts was measured in these arms."""
        return not self.unobserved.keys() & set(arms)


@dataclass(frozen=True, slots=True, eq=False)
class Panel:
    """A switchback's data reduced to periods: what every estimate and count reads."""

    law: Law
    units: tuple[str, ...]  # the roster in text order
    cycles: int  # per unit
    arms: np.ndarray  # of each unit, cycle and period: 0 is control, i is treatments[i - 1]
    measures: tuple[PeriodValues, ...] = ()  # in declared order
    outside: tuple[int, int] | None = None  # events before the first step and after the last
    source: str | None = None  # the warehouse tables read; None for tables in memory

    def holds(self, arm: str) -> np.ndarray:
        """Which periods hold an arm."""
        at = 0 if arm == self.law.control else self.law.treatments.index(arm) + 1
        return self.arms == at


class Control(NamedTuple):
    """Control's level beside the effect, for the lift (§4.5)."""

    level: Fraction
    df: float
    var_effect: Fraction
    var_level: Fraction
    covariance: Fraction


class PairedLevel(NamedTuple):
    """Control's mean over every window of an arm and control, and the arm's share of them (§4.5)."""

    mean: Fraction
    share: Fraction  # the windows of the arm over all of them: 1/2 for paired orders


class Pieces(NamedTuple):
    """Per-schedule pieces of the adjusted statistic of one estimate, for the redraws (§5)."""

    p: np.ndarray  # per schedule: mean of P over replicates, in units of `scale`, shape (S,)
    q: np.ndarray  # per schedule: mean of Q
    pp: np.ndarray  # centred cross sums of P with itself, shape (S,)
    pq: np.ndarray  # centred cross sums of P with Q
    qq: np.ndarray  # centred cross sums of Q with itself
    classes: np.ndarray | None  # per schedule: its class of equal chance; None when drawn
    chances: tuple[Fraction, ...]  # the exact chance of one schedule of each class
    scale: Fraction  # what P is measured in: no float holds every metric's own unit
    n: int  # replicates
    centre: Fraction  # the estimate the pieces are taken at
    recheck: Callable[
        [int, Fraction], bool
    ]  # whether schedule i has no spread at effect tau, exactly
    ends: dict  # the ends already found, by side, level and standard error
    far: np.ndarray | None = None  # per schedule: as far out as any, on every side (§3.2)


@dataclass(frozen=True, slots=True)
class SwitchbackEstimate:
    """One metric and arm against control, before it is known at which level it is tested."""

    method: str
    point: float | None = None
    centre: Fraction | None = None  # the point before rounding: what is tested
    se: float | None = None  # 0.0 when the contrasts do not vary
    df: float | None = None
    reason: str | None = None  # why there is no point, or no test of it (§5)
    control: Control | None = None  # None: the construction gives no level
    denominators: tuple[tuple[str, Fraction, float], ...] = ()
    # of a ratio, by arm: the relative variance of the mean denominator and its df
    adjusts: bool = False  # a ratio or a forecast-adjusted mean: neither gives a lift
    pieces: Pieces | None = None  # for the redraws of a mean or a conversion without a covariate
    least: Mapping[str, float] | None = None  # the smallest p-value by side, from the redraws
    paired: PairedLevel | None = None  # paired orders or a fixed count: the lift's level (§4.5)
