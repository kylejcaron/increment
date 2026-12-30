"""A programme's track record: the experiments of a table, read from a store and averaged."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from increment import cells
from increment.cells import Note
from increment.columns import missing, open_table
from increment.design import label
from increment.errors import IncrementError, check_text, hidden, refuse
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
}
REASONS = (
    reading.REASONS
    | reading.NOTES
    | NOTES
    | {
        "no_run": "the store holds no run of this experiment, or none before the day asked",
        "too_few_experiments": "fewer than two experiments have an estimate on this scale",
        "lifts_too_skewed": "no range is given for the average lift, because the arms are too skewed",
        "model_not_integrated": "the model of the effects could not be integrated to the precision it needs",
        "no_launches": "the table has no launched experiment with units, so there is no total",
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

    total: float | None = None
    lower: float | None = None
    upper: float | None = None
    measured: float | None = None
    launched: int = 0
    counted: int = 0
    days: int | None = None
    reason: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True, repr=False)
class TrackRecord(Printed):
    """How a programme's experiments did: one line per scale, and one per experiment."""

    metric: str
    lines: tuple[RecordLine, ...]
    experiments: tuple[ExperimentLine, ...]
    shipped: Shipped
    notes: tuple[Note, ...] = field(default=(), hash=False)

    def to_frame(self, backend: str | None = None) -> Any:
        """One row per experiment of the table, as a dataframe."""
        return as_frame(self.experiments, COLUMNS, backend, ExperimentLine)

    def estimates(self, backend: str | None = None) -> Any:
        """The experiments that may be pooled, as the table `incr.heterogeneity.test` reads.

        Those without an estimate, and those with looks, are not in it.
        """
        rows = [
            one
            for one in self.experiments
            if not one.monitored and (one.diff is not None or one.lift is not None)
        ]
        return as_frame(rows, ESTIMATES, backend, ExperimentLine)

    def _parts(self) -> list[Piece]:
        counted = " and ".join(
            f"{line.included} of {line.experiments} experiments on {line.scale}"
            for line in self.lines
        )
        names = ["scale", "average", "average_lower", "average_upper"]
        names += ["wins", "losses", "judged", "reason"]
        parts: list[Piece] = [f"metric {self.metric!r}: {counted}", "", as_text(self.lines, names)]
        parts += [_forecast(line) for line in self.lines if line.chance_above_zero is not None]
        parts += [
            f"{line.scale}: {REASONS[line.reason]}"
            for line in self.lines
            if line.reason is not None
        ]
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
    used at `store.save`. `arm` is the treatment arm to read, needed where there are several.
    `before`, a day or a moment, reads each experiment as last saved before it.
    """
    if not all(callable(getattr(store, name, None)) for name in ("runs", "load")):
        route = "store=incr.Store(<the folder of results>)"
        value = store if isinstance(store, str) else hidden(store)
        refuse("invalid_option", field="store", value=value, route=route)
    check_text("metric", metric, "a metric's name")
    if arm is not None:
        check_text("arm", label(arm), "an arm's name")
        arm = label(arm)
    names = _names(experiments)
    reads = {}
    for name in names:
        result = _load(store, name, before)
        if result is not None:
            reads[name] = reading.read(result, metric, arm)
    reads = reading.agree(reads)
    found = tuple(_line(name, reads.get(name)) for name in names)
    scales = [_scale(scale, names, reads) for scale in reading.SCALES]
    return TrackRecord(
        metric=metric,
        lines=tuple(line for line, _ in scales),
        experiments=found,
        shipped=Shipped(reason="no_launches"),
        notes=_notes(found, reads, [made for _, made in scales]),
    )


def _names(experiments: object) -> list[str]:
    """The table's experiments, refused where a name is missing or repeated."""
    frame = open_table(experiments, "experiments")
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


def _line(name: str, read: reading.Read | None) -> ExperimentLine:
    if read is None:
        return ExperimentLine(experiment=name, reason="no_run")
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
        reason=diff.reason if diff.y is None and lift.y is None else None,
    )


def _scale(
    scale: str, names: Sequence[str], reads: Mapping[str, reading.Read]
) -> tuple[RecordLine, dict[str, list[str]]]:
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
        return RecordLine(**counts, reason="too_few_experiments"), {"monitored": monitored}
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
    forecast, model, unresolved = _model(y, v, flags if correct else None)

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
    return line, made


def _model(
    y: Sequence[float], v: Sequence[float], monitored: Sequence[bool] | None
) -> tuple[effects.NextEffect | None, tuple[float, float, float, float] | None, bool]:
    """The forecast, the average corrected for `monitored` where given, and whether the model
    failed to integrate either."""
    try:
        fit = effects.fit(y, [math.sqrt(one) for one in v])
    except ArithmeticError:
        return None, None, True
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
    return forecast, average, unresolved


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
        f"{line.scale}: the next experiment's effect is above zero with a chance of "
        f"{_percent(line.chance_above_zero)}, and is expected between "
        f"{line.next_lower:{form}} and {line.next_upper:{form}}"
    )


def _notes(
    lines: Sequence[ExperimentLine],
    reads: Mapping[str, reading.Read],
    scales: Sequence[Mapping[str, list[str]]],
) -> tuple[Note, ...]:
    named: dict[str, list[str]] = {code: [] for code in (*NOTES, *reading.NOTES)}
    included = {scale: [] for scale in reading.SCALES}
    reasons = {}
    for line in lines:
        name = line.experiment
        if (read := reads.get(name)) is None:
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
    for code in ("monitored", "monitored_corrected", "skewed_lifts"):
        held = {name for made in scales for name in made.get(code, ())}
        named[code] = [line.experiment for line in lines if line.experiment in held]
    notes = []
    for code, names in named.items():
        if not names:
            continue
        details: dict[str, object] = {"experiments": names}
        if code == "no_lift":
            details["reasons"] = reasons
        if code == "few_experiments":
            details["scales"] = few_on
        if code in ("monitored", "monitored_corrected"):  # each scale is corrected on its own
            details["scales"] = [
                scale for scale, made in zip(reading.SCALES, scales, strict=True) if made.get(code)
            ]
        notes.append(Note(code, REASONS[code], details=details))
    return tuple(notes)


def _named(details: Mapping[str, Any]) -> str:
    """A note's experiments, each with why it has no lift where that is what the note says."""
    why = details.get("reasons", {})
    said = cells.REASONS | REASONS
    named = ", ".join(
        f"{name!r} ({said[why[name]]})" if name in why else repr(name)
        for name in details["experiments"]
    )
    scales = details.get("scales", ())
    return f"{named} (on {scales[0]} alone)" if len(scales) == 1 else named
