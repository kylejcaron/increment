"""From an estimate and a test to a row, and the cautions a switchback comes with (§4, §5, §11)."""

import math
from collections.abc import Iterable, Mapping
from dataclasses import replace
from fractions import Fraction

from increment.cells import Effect, Key, Note, Row, Test
from increment.compare import weak
from increment.metrics import Metric
from increment.numerics import fieller_set, interval, p_value, t_quantile
from increment.switchback import levels, redraw
from increment.switchback.schedule import counts, kept
from increment.switchback.types import (
    Control,
    Gap,
    Law,
    Panel,
    PeriodValues,
    SwitchbackEstimate,
)

FEW_WINDOWS = 40  # an arm with fewer windows than this is warned about
FEW_REPEATS = 20  # and so is a test on fewer units or blocks
FEW_EVENTS = 10  # and so is a conversion, where one arm has under two thirds of the other's windows
WITHOUT_POINT = "unsupported_construction"
NOT_ENDED = ("too_few_schedules", "common_schedule")  # what the next experiment can mend


def cut(
    key: Key,
    found: SwitchbackEstimate,
    level: float | None,
    extra: Mapping[str, int],
    law: Law,
    size: tuple[int | None, int],
    test: Test,
) -> Row:
    """The row of an estimate under a test: always of the difference, with the lift beside it, and
    its columns of the schedules (§5).

    `level` is control's average, where the design gives one; `size` is the units (None for a
    shared schedule) and the cycles.
    """
    row = _cut(key, found, level, extra, law, test)
    return replace(row, extra={**row.extra, **_columns(row, found, key, law, size, test)})


def _cut(
    key: Key,
    found: SwitchbackEstimate,
    level: float | None,
    extra: Mapping[str, int],
    law: Law,
    test: Test,
) -> Row:
    """The row without its columns of the schedules."""
    reason = untested(found, test, law)
    if reason is None and found.adjusts:
        reason = WITHOUT_POINT  # it explains control's average too, which is shown
    known = {"key": key, "method": found.method, "scale": "diff", "control": level}
    if found.point is None or reason not in (None, WITHOUT_POINT):
        diff = None if found.point is None else Effect(found.point)
        lift = _lift(found, test, None)[0]
        extra = {**extra, "lift_reason": None}
        return Row(diff=diff, lift=lift, reason=reason, extra=extra, **known)
    spent = test.spent(tested=True)
    # The null is subtracted before anything is rounded: a margin may lie next to the estimate.
    off = found.centre - Fraction(test.null)
    lower, upper = interval(found.point, found.se, found.df, spent / 2.0)
    p, decisive = _student_p(found, test), (lower, upper)  # a ratio or a forecast: as before
    if found.pieces is not None:
        # An effect is ruled out only where the schedules and Student's t both rule it out: taking
        # one effect out of every treated window breaks the ties of rare events in line with the
        # schedule that ran, where the t still holds (§5).
        p = max(p, redraw.p_value(found.pieces, found.se, off, test.side))
        low, high = redraw.ends(found.pieces, found.se, test.side, test.level)
        lower = None if low is None else _snapped(min(low, lower), p, found.se, test)
        upper = None if high is None else _snapped(max(high, upper), p, found.se, test)
        decisive = {"two-sided": (lower, upper), "greater": (lower,), "less": (upper,)}[test.side]
    if None in decisive:  # the interval is open where the test needs it
        reason = _without_end(law, found, test)
        diff = Effect(found.point, found.se, found.df)
    else:
        diff = Effect(found.point, found.se, found.df, lower, upper, 1.0 - spent)
    # Why a sound row's lift lacks a number stands beside the lift, in full detail only.
    lift, unlifted = _lift(found, test, diff)
    rejected = p < test.level
    direction = ("higher" if off > 0 else "lower") if rejected else None
    if found.pieces is not None and rejected and _holds(lower, upper, test):
        # The test rules out the null itself, but not every effect on either side of it: the
        # interval runs to the outermost effects not ruled out, so the direction is not settled.
        direction = None
    return Row(
        diff=diff,
        p_value=p,
        rejected=rejected,
        direction=direction,
        lift=lift,
        reason=reason,
        extra={**extra, "lift_reason": unlifted},
        **known,
    )


def _columns(
    row: Row,
    found: SwitchbackEstimate,
    key: Key,
    law: Law,
    size: tuple[int | None, int],
    test: Test,
) -> dict[str, float | int | None]:
    """How exactly a drawn p-value is known (§5), and what the next experiment needs where a row
    has no interval end."""
    p_se = None
    drawn = found.pieces is not None and found.pieces.classes is None
    # Only a p-value of drawn schedules has an error of its own, not the t's when it is larger.
    if drawn and row.p_value is not None and row.p_value > _student_p(found, test):
        p_se = math.sqrt(row.p_value * (1 - row.p_value) / len(found.pieces.p))
    plan = dict.fromkeys(("probability", "units", "cycles"))
    if row.reason in NOT_ENDED:
        plan = redraw.advice(law, key.arm, *size, test.side, test.level)
    return {"p_se": p_se, **{f"next_{name}": value for name, value in plan.items()}}


def _student_p(found: SwitchbackEstimate, test: Test) -> float:
    """The p-value of Student's t at the test's null, the null subtracted before any rounding."""
    off = found.centre - Fraction(test.null)
    try:
        return p_value(float(off / Fraction(found.se)), found.df, test.side)
    except OverflowError:
        return p_value(math.inf if off > 0 else -math.inf, found.df, test.side)


def _snapped(end: float, p: float, se: float, test: Test) -> float:
    """An end within rounding of a null the test does not rule out is that null: the p-value of a
    schedule changes where a shifted value ties, and its root is found to about 1e-9 of the error."""
    near = abs(end - test.null) <= redraw.TOL * max(se, abs(test.null))
    return test.null if near and p >= test.level else end


def _holds(lower: float | None, upper: float | None, test: Test) -> bool:
    """Whether the ends the test shows hold its null; a missing end is open."""
    low = lower is None or lower <= test.null or test.side == "less"
    high = upper is None or test.null <= upper or test.side == "greater"
    return low and high


def _without_end(law: Law, found: SwitchbackEstimate, test: Test) -> str:
    """Why an end the test needs is missing: too few schedules can stop the effects, or the law's
    schedules tie at every size the row has (§5)."""
    few_units = not law.shared and found.pieces.n < 3
    if few_units or found.least[test.side] >= test.level or not law.uneven:
        return "too_few_schedules"
    return "common_schedule"


def untested(found: SwitchbackEstimate, test: Test, law: Law) -> str | None:
    """Why the estimate has no test; at this level an arm's mean denominator may be too close to
    zero for its own error (§3.1). A t row whose smallest p-value is above the level has too few
    schedules to reach it (§5)."""
    for _, relative, df in found.denominators:
        if relative and weak(relative, Fraction(t_quantile(test.level / 2.0, df)) ** 2):
            return "weak_denominator"
    if found.reason is None and found.pieces is None and not law.coin:
        if found.least is not None and found.least[test.side] >= test.level:
            return "too_few_schedules"
    return found.reason


def _lift(
    found: SwitchbackEstimate, test: Test, diff: Effect | None
) -> tuple[Effect | None, str | None]:
    """The effect over control's level, with the values of it that are not ruled out (§4.5).

    `diff` is None for a row without a test. A coin keeps its Fieller set: its windows are not
    paired, so the lift has no single level to map the difference through.
    """
    if found.adjusts:
        return None, None
    if found.point is None or (found.control is None and found.paired is None):
        return None, None
    if found.paired is not None:
        return _mapped(found, test, diff)
    level = found.control.level
    if level <= 0:
        return None, "nonpositive_mean"
    try:
        point = float(found.centre / level)
    except OverflowError:
        return None, "not_representable"
    if diff is None:
        return Effect(point), None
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


def _mapped(
    found: SwitchbackEstimate, test: Test, diff: Effect | None
) -> tuple[Effect | None, str | None]:
    """Each shown end of the difference, through control's level at that end, so the lift agrees
    with the difference; the level uses every window, as the design holds all of them (§4.5)."""
    paired = found.paired
    level = levels.control_level(paired, found.centre)
    if level <= 0:
        return None, "nonpositive_mean"
    try:
        point = float(found.centre / level)
        if diff is None:
            return Effect(point), None
        ends = []
        for end in test.shown(diff.lower, diff.upper):
            if end is None:
                ends.append(None)
                continue
            over = levels.control_level(paired, Fraction(end))
            if over <= 0:  # the level is gone by this end: the lift runs to infinity there
                return Effect(point), "disconnected_interval"
            ends.append(float(Fraction(end) / over))
    except OverflowError:
        return None, "not_representable"
    lower, upper = ends
    if paired.mean < 0:  # the level falls as the effect grows, so the map runs down
        lower, upper = upper, lower
    lift = Effect(point, None, found.df, lower, upper, 1.0 - test.spent())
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


def notes(panel: Panel, tested: Mapping[str, Mapping[str, Iterable[str]]]) -> tuple[Note, ...]:
    """What a reader must know beside every row of the call (§11.1).

    `tested` has, for each treatment arm with a test, the metrics tested there and their methods.
    """
    rests = {arm: counts(panel, arm) for arm in panel.law.treatments}
    control = panel.law.control
    read = [arm for arm in rests if any(m.reads(arm, control) for m in panel.measures)]
    few = _few_windows(panel, {arm: rests[arm] for arm in read})
    return (*_approximate(panel, tested, rests), *few)


def _approximate(
    panel: Panel, tested: Mapping[str, Mapping[str, Iterable[str]]], rests: Mapping
) -> Iterable[Note]:
    """Every test here is a t approximation: on how many independent repeats the thinnest rests."""
    law = panel.law
    what = "windows" if law.coin else "blocks" if law.shared else "units"
    if tested:
        repeats = min(_repeats(rests[arm], what) for arm in tested)
        names = ", ".join(sorted({name for by_metric in tested.values() for name in by_metric}))
        message = f"tests of {names} are t approximations on {repeats} independent {what}"
        if repeats < FEW_REPEATS and not law.coin:
            message += ": so few that intervals can be too narrow and false alarms too frequent"
        every = {one for by_metric in tested.values() for ms in by_metric.values() for one in ms}
        methods = ", ".join(sorted(every))
        details = {"methods": methods, "repeats": repeats, "of": what, "metrics": names}
        yield Note("approximate_t", message, details=details)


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
    """Of a conversion whose arms hold uneven shares of the windows, an uneven coin or a fixed
    count: the rarer arm has few windows with an event, or few without one, and then the interval
    misses on one side. Only a coin leaves units out (§2.5); paired orders hold even shares."""
    if measure.kind != "conversion":
        return
    rows = kept(panel, arm) if panel.law.coin else slice(None)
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
