"""What the switchback modules pass to each other, and the refusals only a switchback makes.

A table becomes a Panel, one metric and arm of it an Estimate, and a test of that a row. Section
numbers in this folder are those of pilot/switchback-method.md.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from typing import NamedTuple, NoReturn

import numpy as np

from incr import errors
from incr.errors import IncrError, InvalidData, OutOfRange
from incr.switchback.numeric import Exact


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
    unit: int  # its place in the roster: a refusal or a note never names a unit
    cycle: int
    period: int
    step: int


@dataclass(frozen=True, slots=True, eq=False)
class Measure:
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
    """A switchback's data reduced to periods: what every estimate and count reads (§12)."""

    law: Law
    units: tuple[str, ...]  # the roster in text order
    cycles: int  # per unit
    arms: np.ndarray  # of each unit, cycle and period: 0 is control, i is treatments[i - 1]
    measures: tuple[Measure, ...] = ()  # in declared order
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


@dataclass(frozen=True, slots=True)
class Estimate:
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


# The refusals the core has no code for: code -> class. Each names what the data must hold.
CODES: dict[str, type[IncrError]] = {
    "invalid_labels": InvalidData,  # a unit or arm label is null, empty or not text
    "invalid_steps": InvalidData,  # cycles, periods or steps are not the expected whole numbers
    "invalid_schedule": InvalidData,  # periods repeated, missing, or a cycle with the wrong arms
    "missing_assignment": InvalidData,  # the log lacks the arm of a declared period
    "unmatched_rows": InvalidData,  # rows off the schedule, repeated, or with another arm
    "invalid_times": InvalidData,  # event times are null, no timestamps or all off the calendar
    "invalid_forecast": InvalidData,  # not one number per period, made before the assignment
    "too_few_units": InvalidData,  # one unit, where units are what is independent
    "implausible_split": InvalidData,  # the realised orders contradict the declared probability
    "unsupported_schedule": InvalidData,  # the schedule cannot support the comparison
    "too_many_orders": OutOfRange,  # a cycle has more orders than one draw can address
}


def refuse(
    code: str,
    *,
    field: str,
    value: object,
    route: str,
    reason: str | None = None,
    details: Mapping[str, object] | None = None,
) -> NoReturn:
    """Refuse with a code of this unit, or of the core; the rules of `errors.refuse` hold."""
    if code not in CODES:
        errors.refuse(code, field=field, value=value, route=route, reason=reason, details=details)
    shown = errors.plain(value)
    raise CODES[code](code, field=field, value=shown, route=route, reason=reason, details=details)
