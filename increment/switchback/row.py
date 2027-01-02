"""From an estimate and a test to a row, and the cautions a switchback comes with (§4, §5, §11)."""

import math
from collections.abc import Iterable, Mapping
from dataclasses import replace
from fractions import Fraction

from increment.cells import Effect, Key, Note, Row, Test
from increment.metrics import Metric
from increment.numerics import fieller_set, interval, p_value, t_quantile
from increment.switchback.redraw import Redraws
from increment.switchback.schedule import counts, kept
from increment.switchback.types import Control, Gap, Panel, PeriodValues, SwitchbackEstimate

FEW_WINDOWS = 40  # an arm with fewer windows than this is warned about
FEW_REPEATS = 20  # and so is a test on fewer units or blocks
FEW_EVENTS = 10  # and so is a conversion, where one arm has under two thirds of the other's windows
WITHOUT_POINT = "unsupported_construction"
TOO_FEW = "too_few_schedules"
OVER_SCHEDULES = {
    "switchback_unit_t": "switchback_unit_schedule",
    "switchback_block_t": "switchback_block_schedule",
}


def cut(
    key: Key,
    found: SwitchbackEstimate,
    level: float | None,
    extra: Mapping[str, int],
    test: Test,
    *,
    redraws: Redraws | None = None,
) -> Row:
    """The row of an estimate under a test: always of the difference, with the lift beside it.

    `level` is control's average, where the design gives one. With `redraws`, the test is the
    schedules' own beside Student's (§2.6), and the lift follows from it.
    """
    reason = untested(found, test)
    lift, unlifted = _lift(found, test, tested=reason is None)
    known = {"key": key, "method": found.method, "scale": "diff", "control": level, "lift": lift}
    if reason is None and found.adjusts:
        reason, unlifted = WITHOUT_POINT, None  # it explains control's average too, which is shown
    elif reason is not None:
        unlifted = None
    # Why a sound row's lift lacks a number stands beside the lift, in full detail only.
    known |= {"reason": reason, "extra": {**extra, "lift_reason": unlifted}}
    if found.point is None or reason not in (None, WITHOUT_POINT):
        return Row(diff=None if found.point is None else Effect(found.point), **known)
    spent = test.spent(tested=True)
    lower, upper = interval(found.point, found.se, found.df, spent / 2.0)
    # The null is subtracted before anything is rounded: a margin may lie next to the estimate.
    off = found.centre - Fraction(test.null)
    try:
        p = p_value(float(off / Fraction(found.se)), found.df, test.side)
    except OverflowError:
        p = p_value(math.inf if off > 0 else -math.inf, found.df, test.side)
    if redraws is not None:
        known["method"] = OVER_SCHEDULES[found.method]
        p = max(p, redraws.p_value(float(test.null), test.side))
        ends = _redrawn_ends(redraws, test, lower, upper)
        if ends is None:  # no finding, and no interval to show
            known |= {"lift": lift and Effect(lift.point), "reason": TOO_FEW}
            known["extra"] = {**extra, "lift_reason": None}
            diff = Effect(found.point, found.se, found.df)
            return Row(diff=diff, p_value=p, rejected=False, **known)
        lower, upper = ends
        if unlifted in (None, "one_sided"):
            lift, unlifted = _widened(lift, float(found.control.level), redraws, ends, test)
            known |= {"lift": lift, "extra": {**extra, "lift_reason": unlifted}}
    sure = test.confidence(lower, upper, spent)
    diff = Effect(found.point, found.se, found.df, lower, upper, sure)
    rejected = p < test.level if redraws is None else _outside(test, lower, upper)
    direction = ("higher" if off > 0 else "lower") if rejected else None
    return Row(diff=diff, p_value=p, rejected=rejected, direction=direction, **known)


def _redrawn_ends(
    redraws: Redraws, test: Test, lower: float, upper: float
) -> tuple[float | None, float | None] | None:
    """The ends where the schedules stop ruling effects out, searched outward from Student's;
    None where they rule out none on a side that the test looks at (§2.6)."""
    two = test.side == "two-sided"
    low = redraws.end(lower, "two-sided" if two else "greater", test.level)
    high = redraws.end(upper, "two-sided" if two else "less", test.level)
    needed = {"two-sided": (low, high), "greater": (low,), "less": (high,)}[test.side]
    return None if None in needed else (low, high)


def _outside(test: Test, lower: float | None, upper: float | None) -> bool:
    """Whether the null lies beyond an end that the test looks at."""
    below = lower is not None and test.null < lower
    above = upper is not None and test.null > upper
    return {"two-sided": below or above, "greater": below, "less": above}[test.side]


def _widened(
    lift: Effect,
    level: float,
    redraws: Redraws,
    ends: tuple[float | None, float | None],
    test: Test,
) -> tuple[Effect, str | None]:
    """The lift with each end as far out as that of the difference (§2.6): under an effect d
    control's level in these windows is `level` and the arm's share of what d falls short by."""
    shown = []
    for end, own, farther in zip(ends, (lift.lower, lift.upper), (min, max), strict=True):
        base = level if end is None else level + redraws.share * (redraws.centre - end)
        if base <= 0:
            return Effect(lift.point), "disconnected_interval"
        shown.append(None if end is None or own is None else farther(own, end / base))
    lower, upper = shown
    sure = test.confidence(lower, upper, test.spent())
    lift = replace(lift, lower=lower, upper=upper, confidence=sure)
    return lift, "one_sided" if test.opens else None


def untested(found: SwitchbackEstimate, test: Test) -> str | None:
    """Why the estimate has no test; at this level an arm's mean denominator may be too close to
    zero for its own error (§3.1)."""
    for _, relative, df in found.denominators:
        if relative and Fraction(t_quantile(test.level / 2.0, df)) ** 2 * relative >= 1:
            return "weak_denominator"
    return found.reason


def _lift(
    found: SwitchbackEstimate, test: Test, *, tested: bool
) -> tuple[Effect | None, str | None]:
    """The effect over control's level, with the values of it that are not ruled out (§4.5)."""
    if found.adjusts:
        return None, WITHOUT_POINT
    if found.point is None or found.control is None:
        return None, found.reason
    level = found.control.level
    if level <= 0:
        return None, "nonpositive_mean"
    try:
        point = float(found.centre / level)
    except OverflowError:
        return None, "not_representable"
    if not tested:
        return Effect(point), found.reason
    if reason := _singular(found.centre, found.control):
        return Effect(point), reason
    _, df, effect, base, both = found.control
    quantile = t_quantile(test.tail, df)
    try:
        pieces = fieller_set(found.centre, level, effect, base, both, quantile)
    except ArithmeticError:  # an end is past the floats
        return Effect(point), "not_representable"
    if len(pieces) != 1 or None in pieces[0]:
        return Effect(point), "disconnected_interval"
    lift = Effect(point, None, df, *test.shown(*pieces[0]), 1.0 - test.spent())
    return lift, "one_sided" if test.opens else None


def _singular(point: Fraction, control: Control) -> str | None:
    """Why the effect and the level have no joint error to set the lift's ends by."""
    level, _, effect, base, both = control
    if effect > 0 and not base:
        return "zero_variance"
    determinant = effect * base - both * both
    flat = not determinant and effect * level**2 + base * point**2 == 2 * both * point * level
    return "zero_relative_variance" if determinant < 0 or flat else None


# Cautions


def notes(panel: Panel, tested: Mapping[str, Iterable[str]]) -> tuple[Note, ...]:
    """What a reader must know beside every row of the call (§11.1).

    `tested` has, for each treatment arm with a test, the methods of its tests.
    """
    rests = {arm: counts(panel, arm) for arm in panel.law.treatments}
    control = panel.law.control
    read = [arm for arm in rests if any(m.reads(arm, control) for m in panel.measures)]
    few = _few_windows(panel, {arm: rests[arm] for arm in read})
    return (*_approximate(panel, tested, rests), *few)


def _approximate(
    panel: Panel, tested: Mapping[str, Iterable[str]], rests: Mapping
) -> Iterable[Note]:
    """Every test here is a t approximation: on how many independent repeats the thinnest rests."""
    law = panel.law
    what = "windows" if law.coin else "blocks" if law.shared else "units"
    if tested:
        repeats = min(_repeats(rests[arm], what) for arm in tested)
        message = f"tests are t approximations on {repeats} independent {what}"
        if repeats < FEW_REPEATS and not law.coin:
            message += ": so few that intervals can be too narrow and false alarms too frequent"
        methods = ", ".join(sorted(set().union(*tested.values())))
        yield Note(
            "approximate_t", message, details={"methods": methods, "repeats": repeats, "of": what}
        )


def _repeats(rests: Mapping[str, int], what: str) -> int:
    pair = "windows_control", "windows_treatment"
    return sum(rests[name] for name in pair) if what == "windows" else rests[what]


def _few_windows(panel: Panel, rests: Mapping) -> Iterable[Note]:
    """Of a coin per window: an arm with few windows, and the units that no estimate uses."""
    held = {arm: one for arm, one in rests.items() if one.get("windows_control")}
    held = {arm: one for arm, one in held.items() if one["windows_treatment"]}
    if not held:
        return
    least = {
        arm: min(one["windows_control"], one["windows_treatment"]) for arm, one in held.items()
    }
    arm = min(least, key=least.get)
    if least[arm] < FEW_WINDOWS:
        fewer = held[arm]["windows_treatment"] < held[arm]["windows_control"]
        name = arm if fewer else panel.law.control
        message = (
            f"{name!r} has {least[arm]} windows, fewer than {FEW_WINDOWS}: intervals can be off"
        )
        yield Note("few_windows", message, arm=arm, details={"arm": name, "windows": least[arm]})
    arm = max(held, key=lambda one: held[one]["units_left_out"])
    if left := held[arm]["units_left_out"]:
        message = (
            f"{left} of {len(panel.units)} units have fewer than two windows of an arm: left out"
        )
        details = {"left_out": left, "units": len(panel.units)}
        yield Note("units_left_out", message, arm=arm, details=details)


def few_events(panel: Panel, measure: PeriodValues, arm: str) -> Iterable[Note]:
    """Of a conversion under an uneven coin: the rarer arm has few windows with an event, or few
    without one, and then the interval misses on one side."""
    if measure.kind != "conversion" or not panel.law.coin:
        return
    rows = kept(panel, arm)
    sizes = {one: int(panel.holds(one)[rows].sum()) for one in (panel.law.control, arm)}
    fewer, more = sorted(sizes, key=sizes.get)
    events = int(measure.outcome.values[rows][panel.holds(fewer)[rows]].sum())
    least, what = min((events, "an event"), (sizes[fewer] - events, "no event"))
    if least < FEW_EVENTS and 3 * sizes[fewer] < 2 * sizes[more]:
        message = (
            f"only {least} of the {sizes[fewer]} windows of {fewer!r} have {what}: the interval can "
            "miss more often than it says, and mostly on one side"
        )
        details = {"arm": fewer, "windows": least}
        yield Note("few_events", message, measure.name, arm, details=details)


def gap_note(metric: Metric, arm: str, gap: Gap, panel: Panel) -> Note:
    """Where a metric lacks a measurement."""
    count = "1 step that counts has" if gap.steps == 1 else f"{gap.steps} steps that count have"
    message = (
        f"{count} no value under {arm!r}, the first of {panel.units[gap.unit]!r} in "
        f"cycle {gap.cycle}, period {gap.period}, step {gap.step}"
    )
    if metric.missing != "zero":
        message += "; if the data has a row only where something happened, missing='zero' says so"
    return Note("unobserved_response", message, metric.name, details={"arm": arm, **gap._asdict()})
