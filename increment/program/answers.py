"""A programme's track record: the experiments of a table, read from a store and averaged."""

import math
import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from decimal import Decimal
from typing import Any

import numpy as np

from increment import cells
from increment.cells import Note
from increment.columns import missing, open_table
from increment.design import label
from increment.errors import IncrementError, check_instant, check_text, hidden, one_of, refuse
from increment.numerics import lift_interval
from increment.program import averages, effects, reading
from increment.tables import Piece, Printed, as_frame, as_text

FEW = 10  # fewer on a scale: noted, and monitored experiments enter as measured
SHOWN, NOTED = 0.05, 0.15  # leftover lean of lifts: range shown, shown with a note, or withheld
FINDINGS = ("better", "worse", "no_worse", "inconclusive")  # the findings that judge an experiment
NOTES = {
    "few_experiments": "there are fewer than ten experiments, so the average is noisy",
    "skewed_lifts": "the arms are skewed enough that a range of the average lift may hold less often than stated",
    "monitored_corrected": "these experiments had looks, so they enter the average by the model's estimate of their effects, not as measured",
    "lifts_uncorrected": "the result keeps no arm errors, so its lift is averaged without a correction for skew",
    "no_lift": "there is no lift, so the experiment counts on differences alone",
    "launched_without_units": "the experiment launched but has no units, so it adds nothing to the total",
    "launched_left_out": "the experiment launched with units but has no difference to count, so it adds nothing to the total",
    "model_not_integrated": "the model of the effects could not be integrated to the precision it needs",
}
REASONS = (
    reading.REASONS
    | reading.NOTES
    | {"not_randomized": cells.NOTES["not_randomized"]}
    | {code: cells.DECISION_REASONS[code] for code in ("allocation_mismatch", "trigger_mismatch")}
    | NOTES
    | {
        "no_run": "the store holds no run of this experiment, or none before the day asked",
        "too_few_experiments": "fewer than two experiments have an estimate on this scale",
        "lifts_too_skewed": "no range is given for the average lift, because the arms are too skewed",
        "no_launches": "no launched experiment has units and a difference to count, so there is no total",
    }
)
# What `to_frame()` gives
COLUMNS = (
    "experiment",
    "diff",
    "diff_se",
    "lift",
    "log_lift_se",
    "finding",
    "monitored",
    "plain",
    "launched",
    "units",
    "corrected",
    "reason",
)
# What `estimates()` gives, under the names that `incr.heterogeneity.test` reads.
ESTIMATES = (
    "experiment",
    "diff",
    "diff_se",
    "lift",
    "log_lift_se",
    "n_control",
    "n_treatment",
    "control",
)


@dataclass(frozen=True, slots=True, kw_only=True)
class RecordLine:
    """The record on one scale, "lift" or "diff"."""

    scale: str
    experiments: int  # in the table
    included: int
    average: float | None = None  # a lift on "lift"
    average_lower: float | None = None
    average_upper: float | None = None
    measured: float | None = None  # the plain mean, where monitored ones were corrected
    chance_above_zero: float | None = None
    next_lower: float | None = None
    next_upper: float | None = None
    wins: int = 0
    losses: int = 0
    judged: int = 0
    reason: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ExperimentLine:
    """One experiment of the table, with its estimates as used."""

    experiment: str
    diff: float | None = None  # before any correction, like the next three
    diff_se: float | None = None
    lift: float | None = None
    log_lift_se: float | None = None
    n_control: int | None = None
    n_treatment: int | None = None
    control: float | None = None
    monitored: bool = False
    plain: bool = False
    finding: str | None = None
    launched: bool | None = None
    units: float | None = None
    corrected: float | None = None
    reason: str | None = None  # only where it has no estimate on either scale


@dataclass(frozen=True, slots=True, kw_only=True)
class Shipped:
    """What the launched experiments added in all."""

    total: float | None = None  # sum of units times the model's effect, differences only
    lower: float | None = None
    upper: float | None = None
    measured: float | None = None  # sum of units times the measured difference
    launched: int = 0  # the experiments that launched
    counted: int = 0  # those launched with units above zero, included on diff
    days: int | None = None  # the days the included results say, where they say one
    reason: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True, repr=False)
class TrackRecord(Printed):
    """How a programme's experiments did: one line per scale, and one per experiment."""

    metric: str
    lines: tuple[RecordLine, ...]
    experiments: tuple[ExperimentLine, ...]
    shipped: Shipped
    notes: tuple[Note, ...] = field(default=(), hash=False)
    backend: str | None = None  # the library the experiments table came in

    def to_frame(self, backend: str | None = None) -> Any:
        """One row per experiment of the table, as a dataframe."""
        return as_frame(self.experiments, COLUMNS, backend or self.backend, ExperimentLine)

    def estimates(self, backend: str | None = None) -> Any:
        """The experiments that may be pooled, as the table `incr.heterogeneity.test` reads.

        Those without an estimate, and those with looks, are not in it.
        """
        rows = [
            one
            for one in self.experiments
            if not one.monitored and (one.diff is not None or one.lift is not None)
        ]
        return as_frame(rows, ESTIMATES, backend or self.backend, ExperimentLine)

    def _parts(self) -> list[Piece]:
        counted = " and ".join(
            f"{line.included} of {line.experiments} experiments on {line.scale}"
            for line in self.lines
        )
        names = ["scale", "average", "average_lower", "average_upper"]
        names += ["wins", "losses", "judged", "reason"]
        parts: list[Piece] = [
            f"metric {self.metric!r}: {counted}",
            "",
            as_text(self.lines, names),
            "average_lower and average_upper are a 95% range",
        ]
        parts += [_forecast(line) for line in self.lines if line.chance_above_zero is not None]
        shipped = self.shipped
        if shipped.reason is None:
            parts.append(_total(shipped))
        elif shipped.launched or any(line.units is not None for line in self.experiments):
            parts.append(f"shipped: {REASONS[shipped.reason]}")
        parts += [
            f"{line.scale}: {REASONS[line.reason]}"
            for line in self.lines
            if line.reason is not None
        ]
        parts += _left_out(self.experiments)
        return parts + [f"{note}: {_named(note.details)}" for note in self.notes]


def record(
    store: object,
    experiments: object,
    metric: str,
    *,
    arm: object = None,
    before: str | date | datetime | None = None,
) -> TrackRecord:
    """The track record of the experiments in a table, from the results a store holds.

    `store` is an `incr.Store`. `experiments` is a dataframe with a column `experiment`, the names
    used at `store.save`. It may also hold `units`, the units that got the change in the period
    reported (numbers at least 0, or missing), and `launched`, true or false: without it, an
    experiment launched where its units are above zero. `shipped` is what the launched
    experiments added up to. `arm` is the treatment arm to read, needed where there are several.
    `before`, a day or a moment, reads each experiment as last saved before it.
    """
    if not all(callable(getattr(store, name, None)) for name in ("runs", "load")):
        route = "store=incr.Store(<the folder of results>)"
        value = store if isinstance(store, str) else hidden(store)
        refuse("invalid_option", field="store", value=value, route=route)
    if before is not None:
        check_instant("before", before)
    check_text("metric", metric, "a metric's name")
    if arm is not None:
        check_text("arm", label(arm), "an arm's name")
        arm = label(arm)
    table = _table(experiments)
    reads = {}
    treated: set[str] = set()
    for name in table.names:
        result = _load(store, name, before)
        if result is not None:
            reads[name] = reading.read(result, metric, arm)
            if arm is not None:
                treated.update(row.arm for row in result.rows)
    if reads and not any(metric in one.metrics for one in reads.values()):
        declared = sorted({name for one in reads.values() for name in one.metrics})
        refuse(
            "unknown_metric",
            field="metric",
            value=metric,
            allowed=declared,
            route=one_of("metric", declared),
        )
    if reads and arm is not None and arm not in treated:
        arms = sorted(treated)
        refuse(
            "invalid_option",
            field="arm",
            value=arm,
            allowed=arms,
            route=one_of("arm", arms),
            reason="none of the results read has this treatment arm",
        )
    reads = reading.agree(reads)
    found = tuple(
        _line(name, reads.get(name), launched=launched, units=units)
        for name, launched, units in zip(table.names, table.launched, table.units, strict=True)
    )
    scales = [_scale(scale, table.names, reads) for scale in reading.SCALES]
    shipped, corrected = _shipped(found, scales[reading.SCALES.index("diff")], reads)
    found = tuple(replace(line, corrected=corrected.get(line.experiment)) for line in found)
    return TrackRecord(
        metric=metric,
        lines=tuple(scale.line for scale in scales),
        experiments=found,
        shipped=shipped,
        notes=_notes(found, reads, [scale.made for scale in scales]),
        backend=table.backend,
    )


@dataclass(frozen=True, slots=True)
class _Inputs:
    """The experiments of a table, with the units each launched and whether it launched."""

    names: list[str]
    units: list[float | None]  # None where missing, and everywhere where there is no column
    launched: list[bool | None]  # None where the table can say neither
    backend: str  # the library the table came in


def _table(experiments: object) -> _Inputs:
    """The table's experiments, refused where a name is missing or repeated, a unit is negative or
    not finite, or a launch is neither true nor false."""
    frame = open_table(experiments, "experiments")
    names = _names(frame)
    has_units = "units" in frame.columns
    units: list[float | None] = _units(frame["units"], names) if has_units else [None] * len(names)
    launched: list[bool | None]
    if "launched" in frame.columns:
        launched = _launches(frame["launched"], names)
    elif has_units:
        launched = [one is not None and one > 0 for one in units]
    else:
        launched = [None] * len(names)
    return _Inputs(names=names, units=units, launched=launched, backend=str(frame.implementation))


def _unit(value: Any) -> float:
    """A unit as a float; an integer too large for one is infinite, and so refused."""
    try:
        return float(value)
    except OverflowError:
        return math.inf if value > 0 else -math.inf


def _shown(value: Any) -> str:
    """A unit as the user gave it, for a reason; an integer too large for a float says so."""
    try:
        return f"{value:g}"
    except OverflowError:
        return "a number too large for a float"


SHOWN_ROWS = 5  # offending values a refusal of the table shows; the rest are counted in its reason


def _as_written(value: Any) -> object:
    """A cell as the user wrote it: a Decimal as a float, numbers and text as they are."""
    if isinstance(value, Decimal):
        return _unit(value)
    return value if isinstance(value, str | numbers.Real) else hidden(value)


def _offending(values: Sequence[Any], rows: Sequence[int]) -> object:
    """The offending values: the one value, or the first five in the table's order."""
    shown = tuple(_as_written(values[row - 1]) for row in rows[:SHOWN_ROWS])
    return shown[0] if len(rows) == 1 else shown


def _who(names: Sequence[str], rows: Sequence[int]) -> str:
    """The experiments of some rows, at most five, then how many more."""
    return _capped([repr(names[row - 1]) for row in rows])


def _details(names: Sequence[str], rows: Sequence[int]) -> dict[str, object]:
    return {"rows": list(rows), "experiments": [names[row - 1] for row in rows]}


def _units(column: Any, names: Sequence[str]) -> list[float | None]:
    """The units each experiment launched, None where missing; refused, all at once, where one is
    not a number, or is negative or not finite."""
    values = column.to_list()
    gone = missing(column)
    text = [
        row
        for row, (value, absent) in enumerate(zip(values, gone, strict=True), 1)
        if not absent and (isinstance(value, bool) or not isinstance(value, numbers.Real | Decimal))
    ]
    if text:
        refuse(
            "invalid_option",
            field="units",
            value=_offending(values, text),
            allowed="numbers at least 0, or missing",
            route="experiments=<the table with units as numbers at least 0, or missing>",
            reason=f"the units of {_who(names, text)} are not numbers",
            details=_details(names, text),
        )
    units = [None if absent else _unit(value) for value, absent in zip(values, gone, strict=True)]
    bad = [
        row
        for row, value in enumerate(units, 1)
        if value is not None and not (math.isfinite(value) and value >= 0)
    ]
    if bad:
        said = _capped([f"{names[row - 1]!r} has {_shown(values[row - 1])}" for row in bad])
        refuse(
            "out_of_range",
            field="units",
            value=_offending(values, bad),
            route="experiments=<the table with units as numbers at least 0, or missing>",
            reason=said,
            details=_details(names, bad),
        )
    return units


def _launches(column: Any, names: Sequence[str]) -> list[bool | None]:
    """Whether each experiment launched: a missing value is not launched; any other value
    that is not true or false is refused, with every such experiment named."""
    values = column.to_list()
    gone = missing(column)
    bad = [
        row
        for row, (value, absent) in enumerate(zip(values, gone, strict=True), 1)
        if not absent and not isinstance(value, (bool, np.bool_))
    ]
    if bad:
        refuse(
            "invalid_option",
            field="launched",
            value=_offending(values, bad),
            allowed="true, false or missing",
            route="experiments=<the table with launched as true, false or missing>",
            reason=f"the launch of {_who(names, bad)} is neither true nor false",
            details=_details(names, bad),
        )
    return [not absent and bool(value) for value, absent in zip(values, gone, strict=True)]


def _names(frame: Any) -> list[str]:
    """The table's experiments, refused where a name is missing or repeated."""
    if "experiment" not in frame.columns:
        route = "experiments=<a table with a column experiment, one row for each experiment>"
        allowed = frame.columns
        refuse(
            "unknown_column", field="experiments", value="experiment", allowed=allowed, route=route
        )
    column = frame["experiment"]
    names = [
        None if gone else label(value)
        for value, gone in zip(column.to_list(), missing(column), strict=True)
    ]
    held: dict[str, list[int]] = {}
    for number, name in enumerate(names, 1):
        held.setdefault(name if name and name.strip() else "", []).append(number)
    bad = {name: rows for name, rows in held.items() if not name or len(rows) > 1}
    if bad:
        said = "; ".join(
            f"{'no name' if not name else repr(name)} in row{'s' if len(rows) > 1 else ''} {' and '.join(map(str, rows))}"
            for name, rows in bad.items()
        )
        refuse(
            "ambiguous_labels",
            field="experiment",
            value=", ".join(filter(None, bad)) or None,
            route="experiments=<the table with one row, with its name, for each experiment>",
            reason=said,
            details={"rows": sorted(number for rows in bad.values() for number in rows)},
        )
    return names


def _load(store: Any, name: str, before: object) -> Any:
    """The experiment's last run before the day, or None; no other experiment is read."""
    if not len(store.runs(name)):
        return None
    try:
        return store.load(name, before=before)
    except IncrementError as refused:
        if refused.code != "unknown_run":
            raise
        return None


def _line(
    name: str, read: reading.Read | None, *, launched: bool | None, units: float | None
) -> ExperimentLine:
    if read is None:
        return ExperimentLine(experiment=name, launched=launched, units=units, reason="no_run")
    diff, lift = read.estimates["diff"], read.estimates["lift"]
    row = read.row
    return ExperimentLine(
        experiment=name,
        diff=diff.y,
        diff_se=None if diff.v is None else math.sqrt(diff.v),
        lift=None if lift.y is None else math.expm1(lift.y),
        log_lift_se=None if lift.v is None else math.sqrt(lift.v),
        n_control=None if row is None else row.n_control,
        n_treatment=None if row is None else row.n_treatment,
        control=None if row is None else row.control,
        monitored=diff.monitored or lift.monitored,
        plain=diff.plain or lift.plain,
        finding=None if row is None else row.finding,
        launched=launched,
        units=units,
        reason=diff.reason if diff.y is None and lift.y is None else None,
    )


@dataclass(frozen=True, slots=True)
class _Scale:
    """One scale as made: its line, the experiments it names by note, and the model fitted to it."""

    line: RecordLine
    made: dict[str, list[str]]
    names: list[str]  # the experiments of the scale, in the order the model holds them
    model: effects.ProgramEffects | None = None


def _scale(scale: str, names: Sequence[str], reads: Mapping[str, reading.Read]) -> _Scale:
    """The line of one scale, and by note the experiments that it gives cause to name."""
    used = {
        name: (read.row, read.estimates[scale])
        for name, read in reads.items()
        if read.estimates[scale].y is not None
    }
    findings = [row.finding for name, (row, _) in used.items() if reads[name].directed]
    counts = {
        "scale": scale,
        "experiments": len(names),
        "included": len(used),
        "wins": findings.count("better"),
        "losses": findings.count("worse"),
        "judged": sum(one in FINDINGS for one in findings),
    }
    estimates = [one for _, one in used.values()]
    flags = [one.monitored for one in estimates]
    monitored = [name for name, flag in zip(used, flags, strict=True) if flag]
    if len(used) < 2:
        line = RecordLine(**counts, reason="too_few_experiments")
        return _Scale(line=line, made={"monitored": monitored}, names=list(used))
    y, v, df = (
        [one.y for one in estimates],
        [one.v for one in estimates],
        [one.df for one in estimates],
    )
    armed = {}
    if scale == "lift":
        armed = {
            name: (averages.corrected(one.y, one.q_control, one.q_treatment), one)
            for name, (_, one) in used.items()
            if one.q_control is not None and one.q_treatment is not None
        }
        y = [armed[name][0] if name in armed else one.y for name, (_, one) in used.items()]
    correct = bool(monitored) and len(used) >= FEW
    fit, forecast, model, unresolved = _model(y, v, flags if correct else None)

    mean, _, lower, upper = averages.plain_mean(y, v, df)
    error, degrees, measured = None, averages.reference(v, df), None
    if model is not None:
        measured, (mean, error, lower, upper) = mean, model
        degrees = None
    made = {"monitored_corrected": monitored} if model is not None else {"monitored": monitored}
    reason = "model_not_integrated" if unresolved else None
    if scale == "lift":
        lifts = [lift for lift, _ in armed.values()]
        q = [(one.q_control, one.q_treatment) for _, one in armed.values()]
        if error is None:
            error = averages.average_error(lifts, q, v)
        else:
            error = math.hypot(error, math.sqrt(averages.excess(lifts, q) / len(y)))
        lean = averages.leftover(lifts, error, q)
        mean, lower, upper = lift_interval(mean, error, degrees, 0.025)
        measured = None if measured is None else math.expm1(measured)
        if lean > NOTED:
            lower = upper = None
            if (
                reason == "model_not_integrated"
            ):  # the range is withheld; the model's failure says so
                made["model_not_integrated"] = list(used)
            reason = "lifts_too_skewed"
        elif lean > SHOWN:
            made["skewed_lifts"] = list(armed)
    line = RecordLine(
        **counts,
        average=mean,
        average_lower=lower,
        average_upper=upper,
        measured=measured,
        reason=reason,
        **_next(scale, forecast),
    )
    return _Scale(line=line, made=made, names=list(used), model=fit)


def _model(
    y: Sequence[float], v: Sequence[float], monitored: Sequence[bool] | None
) -> tuple[
    effects.ProgramEffects | None,
    effects.NextEffect | None,
    tuple[float, float, float, float] | None,
    bool,
]:
    """The fitted model, its forecast, the average corrected for `monitored` where given, and
    whether the model failed to integrate either."""
    try:
        fit = effects.fit(y, [math.sqrt(one) for one in v])
    except ArithmeticError:
        return None, None, None, True
    forecast = average = None
    unresolved = False
    try:
        forecast = fit.next_effect()
    except ArithmeticError:
        unresolved = True
    if monitored is not None:
        try:
            average = fit.average_with_monitored(monitored)
        except ArithmeticError:
            unresolved = True
    return fit, forecast, average, unresolved


def _next(scale: str, forecast: effects.NextEffect | None) -> dict[str, float]:
    """The forecast's fields of a line, turned back into lifts on "lift"."""
    if forecast is None:
        return {}
    ends = (forecast.lower, forecast.upper)
    lower, upper = map(math.expm1, ends) if scale == "lift" else ends
    return {
        "chance_above_zero": min(max(forecast.chance_above_zero, 0.0), 1.0),
        "next_lower": lower,
        "next_upper": upper,
    }


def _percent(chance: float) -> str:
    """A chance to the nearest whole percent, never 0% or 100%."""
    return f"{max(1, min(99, round(100 * chance)))}%"


def _forecast(line: RecordLine) -> str:
    form = "+.1%" if line.scale == "lift" else "+.3g"
    return (
        f"{line.scale}: the next experiment's true effect is above zero with a chance of "
        f"{_percent(line.chance_above_zero)}, and lies between "
        f"{line.next_lower:{form}} and {line.next_upper:{form}} with a chance of 95%"
    )


def _shipped(
    lines: Sequence[ExperimentLine], scale: _Scale, reads: Mapping[str, reading.Read]
) -> tuple[Shipped, dict[str, float]]:
    """What the launched experiments added, from the model of the differences, and the model's
    effect of each experiment counted."""
    by_name = {line.experiment: line for line in lines}
    launched = sum(line.launched is True for line in lines)
    counted: dict[str, float] = {}
    measured = 0.0
    for name in scale.names:
        line = by_name[name]
        if line.launched and line.units and line.diff is not None:
            counted[name] = line.units
            measured += line.units * line.diff
    if not counted:
        return Shipped(reason="no_launches", launched=launched), {}
    base: dict[str, Any] = {
        "launched": launched,
        "counted": len(counted),
        "measured": measured,
        "days": _days(scale.names, reads),
    }
    if len(scale.names) < 2:
        return Shipped(reason="too_few_experiments", **base), {}
    if scale.model is None:
        return Shipped(reason="model_not_integrated", **base), {}
    weights = [counted.get(name, 0.0) for name in scale.names]
    try:
        total = scale.model.weighted_total(weights)
    except ArithmeticError:
        return Shipped(reason="model_not_integrated", **base), {}
    corrected = {
        name: effect
        for name, effect in zip(scale.names, total.effects, strict=True)
        if name in counted
    }
    return Shipped(total=total.total, lower=total.lower, upper=total.upper, **base), corrected


def _days(names: Sequence[str], reads: Mapping[str, reading.Read]) -> int | None:
    """The one whole number of days the included results say they were read over, or None where
    they say none, or disagree."""
    whole = {
        days for days in (reads[name].definition.get("days") for name in names) if type(days) is int
    }
    return next(iter(whole)) if len(whole) == 1 else None


def _amount(value: float) -> str:
    """An amount to three significant digits, with thousands separated from 1,000 up."""
    rounded = float(f"{value:.3g}")
    if abs(rounded) < 1000:
        return f"{rounded:+.3g}"
    return f"{rounded:+,.0f}"


def _total(shipped: Shipped) -> str:
    """The total of what was launched, its range, the plain sum, and how much of it was counted."""
    days = "" if shipped.days is None else f", over {shipped.days} days"
    return (
        "shipped: units times each launched experiment's modelled difference add up to "
        f"{_amount(shipped.total)} in all, with a 95% range between {_amount(shipped.lower)} and "
        f"{_amount(shipped.upper)}; units times measured difference add up to "
        f"{_amount(shipped.measured)}; {shipped.counted} of {shipped.launched} launched "
        f"experiments are counted{days}"
    )


def _notes(
    lines: Sequence[ExperimentLine],
    reads: Mapping[str, reading.Read],
    scales: Sequence[Mapping[str, list[str]]],
) -> tuple[Note, ...]:
    named: dict[str, list[str]] = {code: [] for code in (*NOTES, *reading.NOTES)}
    included = {scale: [] for scale in reading.SCALES}
    reasons = {}
    left: dict[str, str | None] = {}
    for line in lines:
        name = line.experiment
        read = reads.get(name)
        if line.launched and (line.units or 0.0) <= 0:
            named["launched_without_units"].append(name)
        elif line.launched and (read is None or read.estimates["diff"].y is None):
            named["launched_left_out"].append(name)
            left[name] = line.reason or (read.estimates["diff"].reason if read else None)
        if read is None:
            continue
        diff, lift = read.estimates["diff"], read.estimates["lift"]
        for scale, one in read.estimates.items():
            if one.y is not None:
                included[scale].append(name)
        for code in dict.fromkeys((*lift.notes, *diff.notes)):
            if code != "monitored":  # each scale says whether it was corrected
                named[code].append(name)
        if lift.y is not None and (lift.q_control is None or lift.q_treatment is None):
            named["lifts_uncorrected"].append(name)
        if lift.y is None and diff.y is not None:
            named["no_lift"].append(name)
            reasons[name] = lift.reason
    few = {name for names in included.values() if 2 <= len(names) < FEW for name in names}
    named["few_experiments"] = [line.experiment for line in lines if line.experiment in few]
    few_on = [scale for scale, names in included.items() if 2 <= len(names) < FEW]
    for code in ("monitored", "monitored_corrected", "skewed_lifts", "model_not_integrated"):
        held = {name for made in scales for name in made.get(code, ())}
        named[code] = [line.experiment for line in lines if line.experiment in held]
    notes = []
    for code, names in named.items():
        if not names:
            continue
        details: dict[str, object] = {"experiments": names}
        if code == "no_lift":
            details["reasons"] = reasons
        if code == "launched_left_out":
            details["reasons"] = left
        if code == "few_experiments":
            details["scales"] = few_on
        if code in ("monitored", "monitored_corrected", "model_not_integrated"):  # per scale
            details["scales"] = [
                scale for scale, made in zip(reading.SCALES, scales, strict=True) if made.get(code)
            ]
        notes.append(Note(code, REASONS[code], details=details))
    return tuple(notes)


def _named(details: Mapping[str, Any]) -> str:
    """A note's experiments, at most five, each with why it has no lift where the note says so."""
    why = details.get("reasons", {})
    said = cells.REASONS | REASONS
    named = _capped(
        [
            f"{name!r} ({said[why[name]]})" if name in why else repr(name)
            for name in details["experiments"]
        ]
    )
    scales = details.get("scales", ())
    return f"{named} (on {scales[0]} alone)" if len(scales) == 1 else named


def _capped(items: Sequence[str]) -> str:
    """The items, at most five, and how many more there are."""
    named = ", ".join(items[:5])
    return named if len(items) <= 5 else f"{named} and {len(items) - 5} more"


def _left_out(lines: Sequence[ExperimentLine]) -> list[str]:
    """One line per reason that leaves experiments with no estimate on either scale."""
    said = cells.REASONS | REASONS
    by_reason: dict[str, list[str]] = {}
    for line in lines:
        if line.reason is not None:
            by_reason.setdefault(line.reason, []).append(repr(line.experiment))
    return [f"left out: {said[reason]}: {_capped(names)}" for reason, names in by_reason.items()]
