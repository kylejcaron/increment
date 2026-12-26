"""What a switchback is sized from: a pilot, past windows without treatment, or numbers you know."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import ClassVar

import numpy as np

from incr.errors import check_number
from incr.metrics import Metric
from incr.numerics import scaled_root
from incr.planning import raised
from incr.spec import Spec
from incr.switchback.declare import LAWS, Declared, named
from incr.switchback.estimate import estimate, replicates, window_spreads
from incr.switchback.planning import pilot
from incr.switchback.planning.closed import Orders, Windows
from incr.switchback.planning.unusable import CONTROL, check_size
from incr.switchback.types import Law, Measure, Panel, refuse

ByArm = float | Mapping[str, float]  # one number for every treatment arm, or arm -> number


@dataclass(frozen=True, slots=True, kw_only=True)
class Baseline:
    """How a metric varies over a switchback under one law, before the experiment.

    `incr.Baseline.from_data(pilot, metric, design=schedule)` reads one from a pilot, and
    `windows`, `orders`, `conversion` and `from_history` make one without.
    """

    law: Law
    spreads: Mapping[str, Orders | Windows] = field(default_factory=dict)
    # treatment arm -> what the formula needs; empty: there is none, and studies are simulated
    simulated: pilot.Pilot | None = field(default=None, repr=False)  # what those are drawn from
    units: int | None = None  # that share the schedule; None: each draws its own, or not known
    cycles: int | None = None  # that each unit ran, where its noise is known for so many only
    metric: Metric | None = field(default=None, repr=False)  # the pilot's; None: typed

    kind: ClassVar[str] = "switchback"

    @property
    def treatments(self) -> tuple[str, ...]:
        """The treatment arms, which share the level of a primary metric."""
        return self.law.treatments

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
        return cls(law=named_law, spreads=spreads)

    @classmethod
    def orders(
        cls,
        law: Declared,
        sd: float,
        *,
        cycles: int | None = None,
        at: float = 0.0,
        sd_weight: float | None = None,
        correlation: float = 0.0,
        mean_control: float | None = None,
        sd_control: float = 0.0,
        effects: tuple[float, float] | None = None,
    ) -> "Baseline":
        """Paired orders, from the standard deviation of the effect over units, each on its own.

        For a shared schedule it is over cycles, each the effect over all units; otherwise `cycles`
        says how many each unit ran. The rest matters when control does not run first half the time:
        `at` is the effect when `sd` was measured, `sd_weight` the standard deviation of the units'
        mean inverse-probability weights, which otherwise follows from the law, and `correlation`
        that of the two. `mean_control` and `sd_control` are of the units' control averages, for
        the lift, and `effects` is the range of effects this holds for.
        """
        named_law = _law(law, "paired", "paired orders")
        if law.shared and cycles is not None:
            reason = "each cycle of a shared schedule is one draw, and `sd` is over cycles"
            refuse(
                "conflicting_option",
                field="cycles",
                value=cycles,
                route="without cycles=",
                reason=reason,
            )
        if not law.shared:
            cycles = check_size(named_law, "cycles", cycles)
        chance = law.probability
        if sd_weight is None:
            apart = abs(0.5 / chance - 0.5 / (1.0 - chance))
            sd_weight = apart * math.sqrt(chance * (1.0 - chance) / (cycles or 1))
        spread = Orders(
            shared=law.shared,
            chance=chance,
            sd=_at_least("sd", sd, 0.0),
            sd_weight=_at_least("sd_weight", sd_weight, 0.0),
            correlation=_at_least("correlation", correlation, -1.0, most=1.0),
            at=check_number("at", at),
            level=None
            if mean_control is None
            else check_number("mean_control", mean_control, above=0.0),
            sd_level=_at_least("sd_control", sd_control, 0.0),
            effects=None if effects is None else _range(effects, at),
        )
        return cls(
            law=named_law, spreads=dict.fromkeys(named_law.treatments, spread), cycles=cycles
        )

    @classmethod
    def conversion(cls, law: Declared, rate: float, *, units: int, cycles: int) -> "Baseline":
        """The share of periods with a conversion, over as many units and cycles as you may run.

        Paired orders or a fixed count: these are sized by simulation.
        """
        named_law = _law(law, None, "")
        units, cycles = (
            check_size(named_law, *one) for one in (("units", units), ("cycles", cycles))
        )
        found = pilot.rate(named_law, units, cycles, rate)
        return cls(law=named_law, simulated=found, units=units if law.shared else None)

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
        return cls.windows(law, _past_sd(tops, bottoms, length, shared=law.shared))


# From a pilot (§1.3, §1.4)


def baseline(data: object, metric: Metric, spec: Spec) -> Baseline:
    """The baseline of a pilot that ran under a schedule: what `incr.Baseline.from_data` gives."""
    from incr.switchback.api import reduced  # which has this function for the core to find

    panel = reduced(data, metric, spec)
    law, measure = panel.law, panel.measures[0]
    known = {"law": law, "metric": metric, "units": len(panel.units) if law.shared else None}
    by_formula = law.paired and measure.kind == "mean" and measure.covariate is None
    if not (law.coin or by_formula):
        return Baseline(simulated=pilot.untreated(panel), **known)
    if measure.covariate is not None:
        route = f"metric=incr.mean({metric.outcome!r}), whose size is enough for the adjusted one"
        reason = "a forecast's gain is not known before the experiment"
        refuse(
            "unsupported", field="covariate", value=measure.covariate, route=route, reason=reason
        )
    if measure.unobserved:
        reason = "a step that counts was not measured"
        route = "data with every step that counts, or missing='zero' where no row means zero"
        refuse("missing_values", field="metric", value=measure.name, route=route, reason=reason)
    if law.coin:
        spreads = {arm: _windows(panel, measure, arm) for arm in law.treatments}
        return Baseline(spreads=spreads, **known)
    (arm,) = law.treatments
    cycles = None if law.shared else panel.cycles
    return Baseline(spreads={arm: _orders(panel, measure, arm)}, cycles=cycles, **known)


def _orders(panel: Panel, measure: Measure, arm: str) -> Orders:
    """The spread of the pilot's own contrasts, exactly (§1.3)."""
    found = replicates(panel, measure, arm)
    at, contrasts = _centred(found.contrasts)
    _, weights = _centred(list(map(Fraction, found.weights)))
    level, controls = _centred(found.controls)
    try:
        sd, sd_weight, sd_level = map(_sd, (contrasts, weights, controls))
        at, level = float(at), float(level)
    except OverflowError:
        name, route = measure.name, f"data with {measure.name!r} divided by a power of ten"
        reason = "its effect or spread is past what a floating-point number can hold"
        refuse("not_representable", field="metric", value=name, route=route, reason=reason)
    correlation = 0.0
    if sd and sd_weight:
        across = sum(map(Fraction.__mul__, contrasts, weights)) / (len(contrasts) - 1)
        correlation = float(across / (Fraction(sd) * Fraction(sd_weight)))
    return Orders(
        shared=panel.law.shared,
        chance=panel.law.probability_ct,
        sd=sd,
        sd_weight=sd_weight,
        correlation=max(-1.0, min(1.0, correlation)),
        at=at,
        level=level if level > 0.0 else None,
        sd_level=sd_level,
    )


def _centred(values: Sequence[Fraction]) -> tuple[Fraction, list[Fraction]]:
    mean = sum(values) / len(values)
    return mean, [value - mean for value in values]


def _sd(offsets: Sequence[Fraction]) -> float:
    return scaled_root(sum(one * one for one in offsets) / (len(offsets) - 1))


def _windows(panel: Panel, measure: Measure, arm: str) -> Windows:
    """The spread of the pilot's windows about their own series' mean, by arm (§1.4)."""
    found = estimate(panel, measure, arm)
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
    offsets = tops - tops.mean(axis=2, keepdims=True)
    return _pooled_sd(float((offsets**2).sum()), offsets.size - offsets.shape[0] * stretches)


# Numbers typed by hand


def _law(law: object, name: str | None, what: str) -> Law:
    """The law with its arms named, refused when it is of another kind than `name`."""
    if type(law) not in LAWS.values():
        route = "law=incr.switchback.FixedCount(...), Paired(...) or Coin(...)"
        refuse("invalid_option", field="law", value=law, route=route)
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


def _at_least(name: str, value: object, least: float, *, most: float = math.inf) -> float:
    """The value as a float, refused outside a range whose ends are allowed."""
    found = check_number(name, value)
    if not least <= found <= most:
        ends = f"at least {least:g}" + (f" and at most {most:g}" if most < math.inf else "")
        refuse("out_of_range", field=name, value=found, route=f"{name}=<a number {ends}>")
    return found


def _range(effects: object, at: float) -> tuple[float, float]:
    """The range of effects a baseline holds for, which has the one it was measured at."""
    if not isinstance(effects, tuple | list) or len(effects) != 2:
        refuse("invalid_option", field="effects", value=effects, route="effects=(<least>, <most>)")
    low, high = (check_number("effects", end) for end in effects)
    if not low <= at <= high:
        reason = f"`sd` was measured at an effect of {at:g}, which must lie in the range"
        route = f"effects=(<at most {at:g}>, <at least {at:g}>)"
        refuse("conflicting_option", field="effects", value=low, route=route, reason=reason)
    return low, high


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
