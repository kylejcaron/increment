"""What a simulated study draws from: a pilot as it would have been without treatment.

Section numbers in this and the other files of sizing by simulation are those of
pilot/features/sbplan_sim/method.md.
"""

import math
from dataclasses import dataclass
from fractions import Fraction

from incr.errors import check_number
from incr.switchback.estimate import replicates
from incr.switchback.numeric import Exact
from incr.switchback.schedule import WORD, arrangements, unsupported_positions
from incr.switchback.types import Law, Measure, Panel, refuse

WITHOUT = "without simulate="


@dataclass(frozen=True, slots=True, eq=False)
class Pilot:
    """The untreated periods of a pilot of a mean, or the untreated rate of a conversion."""

    law: Law
    units: int
    cycles: int  # per unit
    totals: Exact | None = None  # by unit, cycle and period, each arm's fitted effect removed
    rate: float | None = None  # the chance of a conversion in one period

    def windows(self, units: int, cycles: int) -> int:
        """The periods drawn for one study of this size, once for each treatment arm (§2.7)."""
        averaged = self.law.shared and self.rate is None  # a block is its units' mean
        drawn = cycles if averaged else units * cycles
        return drawn * self.law.periods * len(self.law.treatments)


def untreated(panel: Panel) -> Pilot:
    """The pilot of the one measure of a panel, refused where no simulation is known (§1.2)."""
    law, measure = panel.law, panel.measures[0]
    if measure.kind == "ratio" or measure.covariate is not None:
        what = "covariate" if measure.covariate is not None else "metric"
        value = measure.covariate or measure.name
        route = "metric=incr.mean('<column>') or incr.conversion('<column>'), without covariate="
        reason = "studies are simulated for plain means and conversions"
        refuse("unsupported", field=what, value=value, route=route, reason=reason)
    _check_law(law, conversion=measure.kind == "conversion")
    if measure.unobserved:
        reason = "a period that counts was not measured"
        route = "data with every step that counts, or missing='zero' where no row means zero"
        refuse("missing_values", field="metric", value=measure.name, route=route, reason=reason)
    for arm in law.treatments if len(law.treatments) > 1 else ():
        if positions := unsupported_positions(panel, arm):
            reason = f"at positions {positions} of the cycle this arm or control never ran"
            route = "a pilot with every arm at every position"
            refuse("unsupported_schedule", field="data", value=arm, route=route, reason=reason)
    size = len(panel.units), panel.cycles
    if measure.kind == "conversion":
        return Pilot(law, *size, rate=_control_rate(panel, measure))
    return Pilot(law, *size, totals=_without_effects(panel, measure))


def rate(law: Law, units: int, cycles: int, rate: float) -> Pilot:
    """The pilot of a conversion whose untreated rate per period is known, 0 and 1 included."""
    _check_law(law, conversion=True)
    route = "rate=<a number from 0 to 1>"
    found = check_number("rate", rate, route=route)
    if not 0.0 <= found <= 1.0:
        refuse("out_of_range", field="rate", value=found, route=route)
    return Pilot(law, units, cycles, rate=found)


def _check_law(law: Law, *, conversion: bool) -> None:
    if law.coin or (law.paired and not conversion):
        what = "a coin per window is" if law.coin else "a mean under paired orders is"
        reason = f"{what} sized by its formula"
        refuse("unsupported", field="simulate", value=law.scheme, route=WITHOUT, reason=reason)
    if len(law.treatments) > 1 and arrangements(law) > WORD:
        reason = "a cycle has more possible orders than one draw can address"
        route = "fewer periods per cycle, or fewer arms"
        refuse("too_many_orders", field="periods", value=law.periods, route=route, reason=reason)


def _without_effects(panel: Panel, measure: Measure) -> Exact:
    """Every period's total less the effect the analysis finds for its arm, exactly."""
    outcome, effects = measure.outcome, {}
    try:
        outcome.floats()
        for arm in panel.law.treatments:
            contrasts = replicates(panel, measure, arm).contrasts
            effects[arm] = Fraction(float(sum(contrasts) / len(contrasts)))
    except OverflowError:
        reason = "a total or an effect of the pilot is past what a floating-point number can hold"
        route = f"data with {measure.name!r} divided by a power of ten"
        refuse("not_representable", field="metric", value=measure.name, route=route, reason=reason)
    parts = [outcome.unit, *effects.values()]
    unit = Fraction(1, math.lcm(*(part.denominator for part in parts)))
    values = outcome.values * int(outcome.unit / unit)
    for arm, effect in effects.items():
        held = panel.holds(arm)
        values[held] = values[held] - int(effect / unit)
    return Exact(values, unit)


def _control_rate(panel: Panel, measure: Measure) -> float:
    """The share of control's periods with a conversion, each position weighted alike (§1.2)."""
    law, control = panel.law, panel.holds(panel.law.control)
    held = control.sum(axis=(0, 1)).tolist()
    hits = (control & (measure.outcome.values != 0)).sum(axis=(0, 1)).tolist()
    if not law.paired:
        return sum(hits) / sum(held)
    # A position is weighted by the inverse of its chance of control: p at the first, 1 - p after.
    chance = Fraction(law.probability_ct)
    weights = 1 - chance, chance
    return float(math.sumprod(weights, hits) / math.sumprod(weights, held))
