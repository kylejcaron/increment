"""What a switchback is sized from: a pilot, past windows without treatment, or numbers you know."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import timedelta
from fractions import Fraction
from typing import ClassVar

import numpy as np

from increment.errors import check_fraction, check_number, refuse
from increment.metrics import Metric
from increment.numerics import rounded, scaled_root
from increment.pilot import raised, size_of
from increment.spec import Spec
from increment.switchback import levels
from increment.switchback.api import reduced
from increment.switchback.declare import Declared, check_law, named
from increment.switchback.estimate import estimate, replicates, window_spreads
from increment.switchback.planning.closed import Noise, Orders, Windows
from increment.switchback.planning.unusable import CONTROL, check_size
from increment.switchback.schedule import unsupported_positions
from increment.switchback.types import Law, Panel, PeriodValues

LAW_WORDS = {"bernoulli_window": "coin per window", "fixed_count": "fixed count"}
ByArm = float | Mapping[str, float]  # one number for every treatment arm, or arm -> number


@dataclass(frozen=True, slots=True, kw_only=True, repr=False)
class Baseline:
    """How a metric varies over a switchback under one law, before the experiment.

    `incr.Baseline.from_data(pilot, metric, design=schedule)` reads one from a pilot, and
    `windows`, `orders`, `conversion` and `from_history` make one without. The variance of a coin's
    windows is raised a little, for the number it comes from; that of paired orders and of a fixed
    count is taken as measured, and a plan from a small pilot says how far off that can be.

    `incr.sample_size(baseline, lift=0.05, units=10)` finds how many cycles ten units need, and with
    `cycles=20` in place of `units=` how many units; a schedule that units share needs neither. A
    law with a `step_length` lets the plan say how long that takes.
    """

    law: Law
    spreads: Mapping[str, Orders | Windows]  # treatment arm -> what the formula needs
    units: int | None = None  # that share the schedule; None: each draws its own, or not known
    cycles: int | None = None  # that each unit ran, where the noise is known for so many only
    metric: Metric | None = None  # the pilot's; None: typed
    pilot_units: int | None = None  # what the noise was measured on: units with a schedule of
    pilot_cycles: int | None = None  # their own, or cycles of one they share; None: typed
    cycle_length: timedelta | None = None  # None: the law does not say how long a step is

    kind: ClassVar[str] = "switchback"

    @property
    def treatments(self) -> tuple[str, ...]:
        """The treatment arms, which share the level of a primary metric."""
        return self.law.treatments

    def __repr__(self) -> str:
        """The numbers a planner knows the metric by; the rest are fields."""
        what = LAW_WORDS.get(self.law.scheme, "paired orders")
        what += f" of {self.metric.name!r}" if self.metric is not None else ""
        arms = {arm: _described(spread) for arm, spread in self.spreads.items()}
        texts = [f"{arm!r} {text}" if len(arms) > 1 else text for arm, text in arms.items()]
        if self.law.shared:
            texts.append(f"{self.units or 'all'} units on one schedule")
        return f"Baseline({what}: {', '.join(texts)})"

    @classmethod
    def windows(
        cls,
        law: Declared,
        sd: ByArm,
        *,
        sd_treated: ByArm | None = None,
        mean_control: ByArm | None = None,
    ) -> "Baseline":
        """A coin per window, from the standard deviation of one unit's windows under control.

        `sd_treated` is the same under treatment, `sd` when left out. With a control average the
        plan also gives the lift. Any of the three may be a number per treatment arm.

        With few windows a unit the formula promises too much: at 20 windows, 30% of them treated,
        a claimed power of 0.815 was found to be 0.754. Such a plan carries the note `few_windows`.
        """
        named_law = _law(law, "coin", "a coin per window")
        arms, shares = named_law.treatments, named_law.probability_treated
        sds = _by_arm("sd", sd, arms, least=0.0)
        treated = sds if sd_treated is None else _by_arm("sd_treated", sd_treated, arms, least=0.0)
        levels = dict.fromkeys(arms)
        if mean_control is not None:
            levels = _by_arm("mean_control", mean_control, arms, above=0.0)
        spreads = {
            arm: Windows(
                shared=law.shared,
                chance=shares[arm],
                control=named_law.control_chance,
                sd=sds[arm],
                sd_treated=treated[arm],
                level=levels[arm],
            )
            for arm in arms
        }
        return cls(law=named_law, spreads=spreads, cycle_length=_cycle_length(law))

    @classmethod
    def orders(
        cls,
        law: Declared,
        sd: float,
        *,
        cycles: int | None = None,
        mean_control: float | None = None,
    ) -> "Baseline":
        """Paired orders, from how much treated less control differs when nothing is done.

        `sd` is its standard deviation between units that each ran `cycles` cycles or, on a schedule
        they share, between cycles, each averaged over the units. It is noise, not how much the
        effect differs. With a control average the plan also gives the lift.
        """
        named_law = _law(law, "paired", "paired orders")
        if law.shared and cycles is not None:
            route, reason = "without cycles=", "on a shared schedule `sd` is between cycles"
            refuse("conflicting_option", field="cycles", value=cycles, route=route, reason=reason)
        if not law.shared:
            cycles = check_size(named_law, "cycles", cycles)
        still = Fraction(_at_least("sd", sd, 0.0)) ** 2
        if mean_control is not None:
            mean_control = check_number("mean_control", mean_control, above=0.0)
        spread = Orders(
            shared=law.shared,
            noise=Noise(still, curve=(_order_weight(named_law) - 1) / (cycles or 1)),
            chance=law.probability,
            cycles=cycles,
            level=mean_control,
        )
        spreads = dict.fromkeys(named_law.treatments, spread)
        length = _cycle_length(law)
        return cls(law=named_law, spreads=spreads, cycles=cycles, cycle_length=length)

    @classmethod
    def conversion(cls, law: Declared, rate: float, *, units: int | None = None) -> "Baseline":
        """The share of periods with a conversion, under paired orders or a fixed count.

        Its noise follows from the rate, if periods convert independently of each other. Units that
        share a schedule are averaged, so it takes how many they are.
        """
        named_law = _law(law, None, "")
        rate = check_fraction("rate", rate, 0.1)
        if law.shared:
            units = check_size(named_law, "units", units)
        elif units is not None:
            route, reason = "without units=", "every unit draws its own schedule"
            refuse("conflicting_option", field="units", value=units, route=route, reason=reason)
        still = Fraction(rate) * (1 - Fraction(rate)) / (units or 1)
        if named_law.coin:
            route = f"incr.switchback.Baseline.windows(law, {math.sqrt(still):.4g})"
            reason = "a coin is sized from the standard deviation of a window, which is this one"
            refuse("unsupported", field="law", value=law.name, route=route, reason=reason)
        spreads = {}
        for arm in named_law.treatments:
            control, treated, curve = _rate_parts(named_law, arm)
            # Treated periods vary as (rate + effect) (1 - rate - effect).
            tilt = treated * (1 - 2 * Fraction(rate)) / (units or 1)
            noise = Noise((control + treated) * still, tilt, curve - treated / (units or 1))
            spreads[arm] = Orders(
                shared=law.shared,
                noise=noise,
                cycles=None if law.shared else 1,
                by_cycle=None if law.shared else noise,
                level=rate,
                effects=(-rate, 1.0 - rate),
                **_schedule(named_law, arm),
            )
        length = _cycle_length(law)
        return cls(law=named_law, spreads=spreads, units=units, cycle_length=length)

    @classmethod
    def from_history(
        cls,
        law: Declared,
        values: Sequence[Sequence[float]],
        *,
        cycles: int | None = None,
        denominators: Sequence[Sequence[float]] | None = None,
    ) -> "Baseline":
        """A coin per window, from past windows without any treatment: a row per unit.

        A row is cut into stretches as long as the planned experiment, `cycles` windows, or taken
        whole; what varies slowly over a longer history then adds no noise. For a ratio `values`
        holds the numerators. The variance is raised a little, for the windows it comes from.
        """
        _law(law, "coin", "a coin per window")
        tops = _matrix("values", values)
        bottoms = None if denominators is None else _matrix("denominators", denominators)
        if bottoms is not None and bottoms.shape != tops.shape:
            route = "denominators=<a number for every one of values=>"
            refuse("invalid_option", field="denominators", value=bottoms.size, route=route)
        length = tops.shape[1] if cycles is None else cycles
        length = check_size(named(law, CONTROL), "cycles", length)
        if length > tops.shape[1]:
            reason = f"each unit has {tops.shape[1]} windows of history"
            route = f"cycles=<at most {tops.shape[1]}>"
            refuse("out_of_range", field="cycles", value=length, route=route, reason=reason)
        found = cls.windows(law, _past_sd(tops, bottoms, length, shared=law.shared))
        used = tops.shape[1] // length * length
        return replace(found, **_measured_on(len(tops), used, shared=law.shared))


def _measured_on(units: int, cycles: int, *, shared: bool) -> dict[str, int]:
    return {"pilot_cycles": cycles} if shared else {"pilot_units": units}


def _cycle_length(law: Declared) -> timedelta | None:
    return law.step_length and law.step_length * law.steps * law.periods


def _described(spread: Orders | Windows) -> str:
    """Control's average, where it is known, and the noise of what is independent."""
    level = "" if spread.level is None else f"control averages {spread.level:.4g}, "
    if isinstance(spread, Orders):
        repeat = "cycles"
        if not spread.shared:
            repeat = f"units of {spread.cycles} cycle{'s' * (spread.cycles != 1)}"
        sd = scaled_root(spread.noise.still) if spread.noise.still else 0.0
        return f"{level}treated less control varies by {sd:.4g} (sd) between {repeat}"
    window = "window's mean" if spread.shared else "window"
    return f"{level}sd of a {window} {spread.sd:.4g} in control and {spread.sd_treated:.4g} treated"


def _order_weight(law: Law) -> Fraction:
    """The mean square of a paired cycle's weight, one over twice the chance of its order."""
    chance = Fraction(law.probability_ct)
    return (1 / chance + 1 / (1 - chance)) / 4


def _rate_parts(law: Law, arm: str) -> tuple[Fraction, Fraction, Fraction]:
    """What a control and a treated period's variance count for in a cycle, and an effect's square."""
    if law.paired:
        weight = _order_weight(law)
        return weight, weight, weight - 1
    return Fraction(1, law.controls), Fraction(1, law.treated_periods[arm]), Fraction(0)


def _schedule(law: Law, arm: str) -> dict[str, object]:
    """What decides whether a schedule of paired orders or of a fixed count can be analysed."""
    if law.paired:
        return {"chance": law.probability_ct}
    count = law.treated_periods[arm]
    return {"periods": (law.controls, count, law.periods - law.controls - count)}


# From a pilot (§1.3, §1.4)


def baseline(data: object, metric: Metric, spec: Spec) -> Baseline:
    """The baseline of a pilot that ran under a schedule: what `incr.Baseline.from_data` gives."""
    panel = reduced(data, metric, spec)
    law, measure = panel.law, panel.measures[0]
    if measure.covariate is not None:
        route = f"metric=incr.mean({metric.outcome!r}), whose size is enough for the adjusted one"
        reason, value = "a forecast's gain is not known before the experiment", measure.covariate
        refuse("unsupported", field="covariate", value=value, route=route, reason=reason)
    if measure.kind == "ratio" and not law.coin:
        route = f"metric=incr.mean({metric.outcome!r})"
        reason = "a ratio is sized under a coin per window only"
        refuse("unsupported", field="metric", value=measure.name, route=route, reason=reason)
    if measure.unobserved:
        reason = "a step that counts was not measured"
        route = "data with every step that counts, or missing='zero' where no row means zero"
        refuse("missing_values", field="metric", value=measure.name, route=route, reason=reason)
    read = _windows if law.coin else _orders
    return Baseline(
        law=law,
        spreads={arm: read(panel, measure, arm) for arm in law.treatments},
        units=len(panel.units) if law.shared else None,
        cycles=1 if panel.cycles == 1 and not law.shared else None,
        metric=metric,
        cycle_length=_cycle_length(spec.design.law),
        **_measured_on(len(panel.units), panel.cycles, shared=law.shared),
    )


def _orders(panel: Panel, measure: PeriodValues, arm: str) -> Orders:
    """The spread of the pilot's own contrasts, exactly and as it was measured (§1.3)."""
    law = panel.law
    if len(law.treatments) > 1 and (positions := unsupported_positions(panel, arm)):
        reason = f"at positions {positions} of the cycle this arm or control never ran"
        route = "a pilot with every arm at every position"
        refuse("unsupported_schedule", field="data", value=arm, route=route, reason=reason)
    contrasts, weights, controls = replicates(panel, measure, arm)
    repeats, by_cycle = len(contrasts), None
    try:
        treated = [one + base for one, base in zip(contrasts, controls, strict=True)]
        least = measure.outcome.least(sum(one * one for one in treated + controls) / repeats)
        noise = _noise(contrasts, weights, least)
        if not law.shared and panel.cycles > 1:
            by_cycle = _noise(*_cycles_apart(panel, measure, arm), least, groups=repeats)
        centre = sum(contrasts) / repeats
        paired = levels.pair_level(law, panel.arms, arm, measure.outcome)
        at, level = float(centre), float(levels.control_level(paired, centre))
        scaled_root(noise.still or Fraction(1))
    except OverflowError:
        name, route = measure.name, f"data with {measure.name!r} divided by a power of ten"
        reason = "its effect or spread is past what a floating-point number can hold"
        refuse("not_representable", field="metric", value=name, route=route, reason=reason)
    limits = {}
    if measure.kind == "conversion":
        limits = {"effects": (-level, 1.0 - level)}
        rate = (sum(contrasts) + sum(controls)) / repeats
        noise = _with_rate(noise, law, arm, rate, len(panel.units) if law.shared else panel.cycles)
        by_cycle = by_cycle and _with_rate(by_cycle, law, arm, rate, 1)
    return Orders(
        shared=law.shared,
        noise=noise,
        at=at,
        cycles=None if law.shared else panel.cycles,
        by_cycle=by_cycle,
        level=level if level > 0.0 else None,
        **limits,
        **_schedule(law, arm),
    )


def _with_rate(noise: Noise, law: Law, arm: str, rate: Fraction, averaged: int) -> Noise:
    """The noise of a conversion, which also moves as the treated `rate` does with the effect.

    A period varies as rate (1 - rate), and a repeat averages this many cycles or units.
    """
    treated = _rate_parts(law, arm)[1] / averaged
    return Noise(noise.still, noise.slope + treated * (1 - 2 * rate), noise.curve - treated)


def _cycles_apart(
    panel: Panel, measure: PeriodValues, arm: str
) -> tuple[list[Fraction], list[float]]:
    """The contrast and the weight of every cycle, unit after unit."""
    units, cycles, periods = panel.arms.shape
    shape = units * cycles, 1, periods
    apart = replace(panel, units=panel.units * cycles, cycles=1, arms=panel.arms.reshape(shape))
    outcome = replace(measure.outcome, values=measure.outcome.values.reshape(shape))
    return replicates(apart, replace(measure, outcome=outcome), arm)[:2]


def _noise(
    contrasts: Sequence[Fraction], weights: Sequence[float], least: Fraction, groups: int = 1
) -> Noise:
    """The pooled variance of contrasts about their group's mean, as the effect moves them; none
    up to `least`, which rounding explains.
    """
    # The first is taken off exactly, so that a large offset costs no digits.
    x = np.array([float(one - contrasts[0]) for one in contrasts]).reshape(groups, -1)
    scale, df = float(abs(x).max()) or 1.0, x.size - groups
    x, g = (
        one - one.mean(axis=1, keepdims=True) for one in (x / scale, np.reshape(weights, x.shape))
    )
    square, across, weight = (
        Fraction(float((a * b).sum())) / df for a, b in ((x, x), (x, g), (g, g))
    )
    still = square * Fraction(scale) ** 2
    if still <= least:
        return Noise(Fraction(0), Fraction(0), weight)
    return Noise(still, 2 * across * Fraction(scale), weight)


def _windows(panel: Panel, measure: PeriodValues, arm: str) -> Windows:
    """The spread of the pilot's windows about their own series' mean, by arm (§1.4)."""
    found = estimate(panel, measure, arm, None)
    if found.reason == "too_few_windows":
        reason = "no unit has two windows of this arm and two of control"
        route = "a pilot with more windows per unit"
        refuse("unsupported_schedule", field="data", value=arm, route=route, reason=reason)
    sds = [
        _pooled_sd(sum((n - 1) * variance for n, variance in side), sum(n - 1 for n, _ in side))
        for side in window_spreads(panel, measure, arm)
    ]
    level = None if found.control is None else found.control.level
    return Windows(
        shared=panel.law.shared,
        chance=panel.law.probability_treated[arm],
        control=panel.law.control_chance,
        sd=sds[1],
        sd_treated=sds[0],
        level=level if level is not None and level > 0.0 else None,
    )


def _pooled_sd(squares: float | Fraction, df: int) -> float:
    """The upper confidence bound of a standard deviation, from centred squares."""
    try:
        return math.sqrt(raised(float(squares / df), df))
    except OverflowError:
        reason = "the spread is past what a floating-point number can hold"
        route = "the metric divided by a power of ten"
        refuse("not_representable", field="metric", value=None, route=route, reason=reason)


def _past_sd(tops: np.ndarray, bottoms: np.ndarray | None, length: int, *, shared: bool) -> float:
    """The spread of windows within stretches of history (§1.4)."""
    size = size_of(tops)
    tops = tops - tops[0, 0] if bottoms is None else tops  # so that a large offset costs no digits
    if shared:  # one draw decides a window of every unit, so their mean is what varies
        tops = tops.mean(axis=0, keepdims=True)
        bottoms = None if bottoms is None else bottoms.mean(axis=0, keepdims=True)
    stretches = tops.shape[1] // length
    # By unit, stretch and window.
    tops = tops[:, : stretches * length].reshape(len(tops), stretches, length)
    if bottoms is not None:
        bottoms = bottoms[:, : stretches * length].reshape(tops.shape)
        below = bottoms.mean(axis=(0, 2), keepdims=True)
        if not below.all():
            route = "denominators= whose mean is not zero in any stretch of `cycles` windows"
            refuse("out_of_range", field="denominators", value=0.0, route=route)
        tops = (tops - tops.mean(axis=(0, 2), keepdims=True) / below * bottoms) / below
        size = 2.0 * size / np.abs(below).min()
    offsets = tops - tops.mean(axis=2, keepdims=True)
    squares, df = float((offsets**2).sum()), offsets.size - offsets.shape[0] * stretches
    if df > 0 and Fraction(squares) / df <= rounded(Fraction(float(size))):
        squares = 0.0
    return _pooled_sd(squares, df)


# Numbers typed by hand


def _law(law: object, name: str | None, what: str) -> Law:
    """The law with its arms named, refused when it is of another kind than `name`."""
    check_law(law)
    if name not in (None, law.name):
        others = {
            "coin": "Baseline.windows(law, <sd>)",
            "paired": "Baseline.orders(law, <sd>, cycles=<number>)",
            "fixed_count": "incr.Baseline.from_data(<a pilot>, <metric>, design=<its schedule>)",
        }
        reason = f"these numbers describe {what}"
        refuse("unsupported", field="law", value=law.name, route=others[law.name], reason=reason)
    return named(law, CONTROL)


def _by_arm(
    name: str,
    given: object,
    arms: Sequence[str],
    *,
    least: float = -math.inf,
    above: float = -math.inf,
) -> dict[str, float]:
    """A number for every treatment arm, from one for all or from arm -> number."""
    if not isinstance(given, Mapping):
        given = dict.fromkeys(arms, given)
    if set(given) != set(arms):
        route = f"{name}={{{', '.join(f'{arm!r}: <number>' for arm in arms)}}}"
        value = ", ".join(map(str, given))
        refuse("invalid_option", field=name, value=value, route=route)
    return {
        arm: _at_least(name, check_number(name, given[arm], above=above), least) for arm in arms
    }


def _at_least(name: str, value: object, least: float) -> float:
    """The value as a float, refused below the least that is allowed."""
    found = check_number(name, value)
    if found < least:
        refuse("out_of_range", field=name, value=found, route=f"{name}=<at least {least:g}>")
    return found


def _matrix(name: str, given: object) -> np.ndarray:
    """A row of finite numbers per unit, all of one length."""
    route = f"{name}=[[<a number per window>], ...], a row per unit"
    try:
        found = np.asarray(given)
    except ValueError:  # rows of several lengths
        found = np.empty(0)
    if found.ndim != 2 or not found.size or found.dtype.kind not in "iuf":
        refuse("invalid_option", field=name, value=given, route=route)
    found = found.astype(float)
    if not np.isfinite(found).all():
        refuse("missing_values", field=name, value=int((~np.isfinite(found)).sum()), route=route)
    return found
