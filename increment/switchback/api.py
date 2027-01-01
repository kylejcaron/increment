"""What the core calls of a switchback: its rules on a spec, reader, cells, sizing and loader."""

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from fractions import Fraction
from functools import cache, partial

from narwhals.dependencies import is_ibis_table

from increment.cells import Arms, Cell, Key, Needs, Note, Reading, Row, Test
from increment.columns import open_table
from increment.errors import refuse
from increment.metrics import Metric, written
from increment.numerics import nearest
from increment.plan import first_test
from increment.spec import Spec
from increment.switchback import levels, redraw, row, schedule
from increment.switchback.declare import named
from increment.switchback.estimate import METHODS, estimate
from increment.switchback.panel import read_panel, with_forecasts
from increment.switchback.schedule import Schedule, admit, counts, windows
from increment.switchback.types import Law, Panel, SwitchbackEstimate

SCHEDULED = {METHODS["units"], METHODS["blocks"]}  # tested over the schedules their law could draw

# Columns of a default frame that no switchback ever fills (docs/api.md journey 6).
unfilled = ("treatment",)

# Keywords of `analyze` that ask for an analysis no switchback has.
UNUSED = ("by", "exposed", "date", "trend", "sequential", "segment_correction", "segment_fdr")
OPTIONS = {"covariate_missing": "refuse", "prior": None, "days": None, "cap": None, "floor": None}
OPTIONS |= {"method": None}


def check(spec: Spec) -> None:
    """Refuse what a switchback does not combine with, before any data is read (§6)."""
    for name in UNUSED:
        value = getattr(spec, name)
        if value is not None:
            reason = "a switchback is analysed once, as a whole"
            shown = value if isinstance(value, str | float) else getattr(value, "kind", None)
            refuse("unsupported", field=name, value=shown, route=f"without {name}=", reason=reason)
    for metric in spec.metrics or ():
        _check_metric(metric, spec.design)
    _check_levels(spec)


def _check_levels(spec: Spec) -> None:
    """Refuse an alpha that no drawn schedule can reach: a metric read by redrawing has the least
    p-value FLOOR, so its level must lie above it (§5). A ratio, a covariate, a coin and a wide
    fixed count keep Student's t, which has no such floor."""
    law = named(spec.design.law, spec.design.control)
    metrics = spec.metrics or ()
    check_levels(spec, law, ((m, first_test(m, spec, len(law.treatments)).level) for m in metrics))


def check_levels(spec: Spec, law: Law, tests: Iterable[tuple[Metric | None, float]]) -> None:
    """Refuse where a metric read by redrawing has its level at the floor. The route's alpha is
    large enough for the lowest of those levels, so that it is not refused again."""
    if law.coin or all(redraw.wide(law, arm) for arm in law.treatments):
        return
    level = min(
        (
            level
            for metric, level in tests
            if metric is None or not (metric.kind == "ratio" or metric.adjusted)
        ),
        default=math.inf,
    )
    if level > redraw.FLOOR:
        return
    reason = "no schedule gives a p-value this small, so a test at this level cannot reject"
    alpha = _smallest_alpha(round(spec.alpha / level))
    route = f"alpha={alpha:g} or more, for the primary metrics and for each arm"
    refuse("out_of_range", field="alpha", value=spec.alpha, route=route, reason=reason)


def _smallest_alpha(count: int) -> float:
    """The least two-digit alpha whose level, split `count` ways, lies above the floor."""
    floor = Fraction(str(redraw.FLOOR)) * count
    top = math.floor(math.log10(float(floor)))
    sizes = (digits * Fraction(10) ** (k - 1) for k in (top, top + 1) for digits in range(10, 100))
    return float(next(size for size in sizes if size > floor))


def _check_metric(metric: Metric, design: Schedule) -> None:
    call = written(metric)
    if metric.kind not in ("mean", "conversion", "ratio") or metric.band is not None:
        reason = "a switchback compares means, conversions and ratios"
        refuse(
            "unsupported",
            field="metrics",
            value=metric.name,
            route=f"without {call}",
            reason=reason,
        )
    for name, unset in OPTIONS.items():
        if (value := getattr(metric, name)) != unset:
            reason = "a switchback has no estimate with it"
            route, shown = f"{call} without {name}=", getattr(value, "kind", value)
            refuse("unsupported", field=name, value=shown, route=route, reason=reason)
    check_judged(metric)
    if metric.adjusted and (metric.kind != "mean" or len(metric.covariates) > 1):
        reason = "a forecast adjusts a mean, one forecast each"
        value, route = ", ".join(metric.covariates), f"{call} without covariate="
        refuse("unsupported", field="covariate", value=value, route=route, reason=reason)
    if metric.kind == "ratio" and metric.outcome == metric.denominator:
        reason, route = (
            "a column over itself is always 1",
            written(metric, other=metric.denominator),
        )
        refuse(
            "conflicting_option", field="metrics", value=metric.outcome, route=route, reason=reason
        )
    _check_missing(metric, design)
    used = {design.unit: "unit", design.arm: "arm"}
    used |= {design.time: "time"} if design.time else {v: k for k, v in design.places().items()}
    for column in metric.columns:
        if column in used:
            reason, route = f"it is the {used[column]} column", written(metric, other=column)
            refuse("conflicting_option", field="metrics", value=column, route=route, reason=reason)


def check_judged(metric: Metric) -> None:
    """Refuse a role or a margin that no switchback has a test for."""
    if metric.margin_lift is not None:
        route = written(metric, "margin_diff=<a loss in its units>") + " without margin_lift="
        reason, value = "a switchback is tested on the difference", metric.margin_lift
        refuse("unsupported", field="margin_lift", value=value, route=route, reason=reason)
    if metric.role == "secondary":
        reason = "a switchback selects no metrics together"
        route = f"{written(metric)} without role=, or as a primary"
        refuse("unsupported", field="role", value=metric.role, route=route, reason=reason)


def _check_missing(metric: Metric, design: Schedule) -> None:
    """An absent row can mean zero only where a log says that its period was run (§7)."""
    call, code = f"{written(metric)} without missing=", "unsupported"
    if metric.missing == "skip":
        reason = "a period cannot be left out of a schedule"
        refuse(code, field="missing", value="skip", route=call, reason=reason)
    if metric.missing == "zero" and design.log is design.arms is None:
        reason = "without a log an absent row may be a period that was not run"
        refuse(code, field="missing", value="zero", route=call, reason=reason)


def panel_of(data: object, design: Schedule, metrics: Sequence[Metric]) -> Panel:
    """The data as a Panel, forecasts included, after every refusal of its schedule."""
    source = outside = folded = None
    if is_ibis_table(data):
        from increment.switchback.warehouse import gathered  # Ibis takes most of a second to load

        data, metrics, source, outside, folded = gathered(data, design, metrics)
    panel = read_panel(data, design, metrics, folded)
    admit(panel)
    panel = replace(panel, source=source, outside=outside or panel.outside)
    return with_forecasts(panel, data, design)


def reduced(data: object, metric: Metric, spec: Spec) -> Panel:
    """A pilot reduced to one metric's exact period values, after every refusal of its data."""
    spec.names()  # refuses a column declared twice, or a call without a metric
    return panel_of(data, spec.design, (metric,))


def read(data: object, spec: Spec, needs: Mapping[str, Needs]) -> Reading:
    """The table on its schedule, with every estimate made: a number no float holds is refused
    here, before any test.
    """
    spec.names()  # refuses a column declared twice, or a call without a metric
    panel = panel_of(data, spec.design, spec.metrics)
    law = panel.law
    # Each arm's schedules are drawn once, at the first metric whose estimate needs them.
    draws = {
        arm: None if law.coin else cache(partial(redraw.draw, panel, arm)) for arm in law.treatments
    }
    found = {
        (m.name, arm): estimate(panel, m, arm, draws[arm])
        for m in panel.measures
        for arm in law.treatments
    }
    # Only the t-tests are named as approximations; a schedule's test is exact.
    t_methods = {METHODS[kind] for kind in ("windows", "ratio", "forecast", "units_t", "blocks_t")}
    tested: dict[str, dict[str, set[str]]] = {}
    for metric in spec.metrics:
        test = first_test(metric, spec, len(law.treatments))
        for arm in law.treatments:
            one = found[metric.name, arm]
            if one.method in t_methods and row.untested(one, test, law) is None:
                tested.setdefault(arm, {}).setdefault(metric.name, set()).add(one.method)
    remote = is_ibis_table(data)
    return Reading(
        metrics=spec.metrics,
        control=law.control,
        arms=_arms(panel),
        moments={},
        notes=row.notes(panel, tested),
        backend=None if remote else str(open_table(data).implementation),
        source=panel.source,
        payload=(panel, found),
    )


def sql(data: object, spec: Spec) -> str:
    """The statement that `read` sends for a table in a warehouse."""
    from increment.switchback.warehouse import statement  # as in `panel_of`

    return statement(data, spec)


def _arms(panel: Panel) -> Arms:
    """What the arm-size check reads: only a coin leaves the number of windows to chance."""
    law = panel.law
    names = (law.control, *law.treatments)
    sizes = {arm: windows(panel, arm)[: 1 if law.shared else None] for arm in names}
    held = {arm: int(size.sum()) for arm, size in sizes.items()}
    if not law.coin:
        return Arms(held, unchecked="fixed_by_design")
    return Arms(
        held,
        shares={law.control: law.control_chance, **law.probability_treated},
        scheme="independent",
    )


def cells(reading: Reading, metric: Metric | None, spec: Spec) -> list[Cell]:
    """A metric's comparison of every treatment arm with control; none belongs to the whole call."""
    if metric is None:
        return []
    panel, estimates = reading.payload
    (measure,) = (one for one in panel.measures if one.name == metric.name)
    found = []
    for arm in panel.law.treatments:
        one = estimates[metric.name, arm]
        lacks = [name for name in (panel.law.control, arm) if name in measure.unobserved]
        notes = [row.gap_note(metric, name, measure.unobserved[name], panel) for name in lacks]
        if one.reason is None:
            notes += row.few_events(panel, measure, arm)
        size = (None if panel.law.shared else len(panel.units), panel.cycles)
        key = Key(metric.name, arm)
        cut = partial(row.cut, key, one, _level(one), counts(panel, arm), panel.law, size)
        test = first_test(metric, spec, len(panel.law.treatments))
        notes += _near_level(cut, one, test, metric.name, arm)
        notes += _unsettled(cut, one, test, metric.name, arm)
        found.append(Cell(key, cut, notes=tuple(notes)))
    return found


def _near_level(
    cut: Callable[[Test], Row], found: SwitchbackEstimate, test: Test, metric: str, arm: str
) -> list[Note]:
    """A p-value within twice its standard error of the level is borderline: it is known only to
    that error, which the note names (§5)."""
    if found.pieces is None:
        return []
    one = cut(test)
    se = one.extra.get("p_se")
    if one.p_value is None or se is None or abs(one.p_value - test.level) >= 2 * float(se):
        return []
    message = (
        f"the p-value, {one.p_value:.4f}, comes from {len(found.pieces.p):,} drawn schedules, and "
        f"the level lies within twice its standard error, {float(se):.4f}, of it: borderline"
    )
    details = {"p_value": one.p_value, "p_se": float(se)}
    return [Note("draws_near_level", message, metric, arm, details=details)]


def remarks(rows: Sequence[Row]) -> list[Note]:
    """Notes on the finished rows: the next experiment that a row without an interval end needs."""
    return _plans(rows)


NOT_ENDED = ("too_few_schedules", "common_schedule")


def _plans(rows: Sequence[Row]) -> list[Note]:
    """For each arm and reason, the metrics that lack an interval end, with their shared advice."""
    groups: dict[tuple[str | None, str, bool, bool, tuple[object, ...]], list[str]] = {}
    for one in rows:
        if one.reason not in NOT_ENDED:
            continue
        keys = ("next_probability", "next_units", "next_cycles")
        plan = tuple(one.extra.get(name) for name in keys)
        # Only a shared schedule counts blocks, and only paired orders which arm came first.
        shared, paired = (one.extra.get(name) is not None for name in ("blocks", "control_first"))
        names = groups.setdefault((one.key.arm, str(one.reason), shared, paired, plan), [])
        if one.key.metric not in names:
            names.append(one.key.metric)
    notes = []
    for (arm, reason, shared, paired, plan), names in groups.items():
        details = {
            "metrics": ", ".join(names),
            "probability": plan[0],
            "units": plan[1],
            "cycles": plan[2],
        }
        message = _plan_message(" or ".join(names), plan, shared=shared, paired=paired)
        notes.append(Note(reason, message, None, arm, details=details))
    return notes


def _plan_message(listed: str, plan: tuple[object, ...], *, shared: bool, paired: bool) -> str:
    """The note's advice for the next experiment, leading with what to run, of the parts set."""
    what = f"{next_run(plan, shared=shared, paired=paired)} next time"
    if plan[1] == 3:  # what two units are told (`redraw.advice`)
        return f"two units are too few for an interval for {listed} here: run {what}"
    message = f"to get an interval for {listed}, run {what}"
    if paired:
        return message
    return f"{message}; the fewest is not always enough, as that depends on the schedule drawn"


def next_run(plan: tuple[object, ...], *, shared: bool, paired: bool) -> str:
    """The parts of an advice that are set, as what to run: probability, units, cycles. A fixed
    count's sizes are the least that can do."""
    parts, least = [], "" if paired else "at least "
    if plan[0] is not None:
        parts.append(f"control first with probability {plan[0]}")
    if plan[1] is not None:
        parts.append(f"{least}{plan[1]} units")
    if plan[2] is not None:
        parts.append(f"{least}{plan[2]} {'shared blocks' if shared else 'cycles for each unit'}")
    return " and ".join(parts)


def _unsettled(
    cut: Callable[[Test], Row], found: SwitchbackEstimate, test: Test, metric: str, arm: str
) -> list[Note]:
    """Where the test rules out its null but the interval holds it, the direction is not settled:
    the note names the null ruled out (§5)."""
    if found.pieces is None:
        return []
    one = cut(test)
    if one.method not in SCHEDULED or not one.rejected or one.direction is not None:
        return []
    message = (
        f"for {metric}, the test rules out an effect of exactly {test.null:g}, but not every effect "
        "above and below it, so the data do not settle which way the effect goes"
    )
    details = {"metrics": metric, "null": test.null}
    return [Note("direction_not_settled", message, metric, arm, details=details)]


def _level(found: SwitchbackEstimate) -> float | None:
    """Control's average, where the estimate comes with one that a float holds: over all windows
    for a paired or fixed-count lift, which is what the lift divides by (§4.5)."""
    if found.point is None:
        return None
    if found.paired is not None:
        return nearest(levels.control_level(found.paired, found.centre))
    return None if found.control is None else nearest(found.control.level)


def baseline(data: object, metric: Metric, spec: Spec) -> object:
    """A pilot on a schedule as what sizing plans from."""
    from increment.switchback import planning  # an analysis does not load the solvers

    return planning.baseline(data, metric, spec)


def solve(request: object) -> object:
    """The size, the power or the smallest effect of a switchback."""
    from increment.switchback import planning

    return planning.solve(request)


def load(saved: Mapping[str, object]) -> Schedule:
    """A schedule inside a saved spec or result."""
    return schedule.from_dict(saved)
