"""A programme's track record: the experiments of a table, read from a store and averaged."""

import math
import numbers
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from decimal import Decimal
from itertools import chain
from typing import Any

import numpy as np

from increment import cells
from increment.cells import Note
from increment.columns import as_values, open_table
from increment.design import label
from increment.errors import (
    IncrementError,
    check_instant,
    hidden,
    one_of,
    refuse,
    to_float,
)
from increment.numerics import interval, lift_interval
from increment.program import effects, reading
from increment.tables import Piece, Printed, as_frame, as_text

FEW = 10  # fewer on a scale: noted as noisy
FINDINGS = ("better", "worse", "no_worse", "inconclusive")  # the findings that judge an experiment
NOTES = {
    "few_experiments": "there are fewer than ten experiments, so the average is noisy",
    "no_lift": "there is no lift, so the experiment counts on differences alone",
    "launched_without_units": "the experiment launched but has no units, so it adds nothing to the total",
    "launched_left_out": "the experiment launched with units but has no difference to count, so it adds nothing to the total",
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
        "no_launches": "no launched experiment has units and a difference to count, so there is no total",
        "model_not_integrated": "the model of the effects could not be integrated to the precision it needs",
    }
)
SAID = cells.REASONS | REASONS  # a result's own reasons too


@dataclass(frozen=True, slots=True, kw_only=True)
class RecordLine:
    """The record on one scale, "lift" or "diff"."""

    scale: str
    experiments: int  # in the table
    included: int
    average: float | None = None  # a lift on "lift"
    average_lower: float | None = None
    average_upper: float | None = None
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
    finding: str | None = None
    monitored: bool = False
    plain: bool = False
    launched: bool | None = None
    units: float | None = None
    corrected: float | None = None
    reason: str | None = None  # only where it has no estimate on either scale


# `estimates()` gives the columns that `incr.heterogeneity.test` reads, `to_frame()` all but the
# last three of those.
FIELDS = tuple(ExperimentLine.__dataclass_fields__)
ESTIMATES = FIELDS[: FIELDS.index("control") + 1]
COLUMNS = tuple(name for name in FIELDS if name not in ("n_control", "n_treatment", "control"))


@dataclass(frozen=True, slots=True, kw_only=True)
class Shipped:
    """What the launched experiments added in all."""

    total: float | None = None  # sum of units times the model's effect, differences only
    lower: float | None = None
    upper: float | None = None
    measured: float | None = None  # sum of units times the measured difference
    launched: int = 0  # the experiments that launched
    counted: int = 0  # those launched with units above zero, included on diff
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
    asked = arm
    arm = None if asked is None else label(asked)
    frame = open_table(experiments, "experiments")
    names, units, launched = _table(frame)
    reads = {}
    treated: set[str] = set()
    for name in names:
        result = _load(store, name, before)
        if result is not None:
            reads[name] = reading.read(result, metric, arm)
            if asked is not None:
                treated.update(row.arm for row in result.rows)
    declared = sorted({name for one in reads.values() for name in one.metrics})
    if reads and metric not in declared:
        refuse(
            "unknown_metric",
            field="metric",
            value=metric,
            allowed=declared,
            route=one_of("metric", declared),
        )
    if reads and asked is not None and arm not in treated:
        arms = sorted(treated)
        refuse(
            "invalid_option",
            field="arm",
            value=asked,
            allowed=arms,
            route=one_of("arm", arms),
            reason="none of the results read has this treatment arm",
        )
    found = tuple(
        _line(name, reads.get(name), launched=did, units=size)
        for name, did, size in zip(names, launched, units, strict=True)
    )
    counted = {
        line.experiment: line
        for line in found
        if line.launched and line.units and line.diff is not None
    }
    scales = [_scale(scale, names, reads, counted) for scale in reading.SCALES]
    shipped, corrected = _shipped(found, counted, scales[-1])
    found = tuple(replace(line, corrected=corrected.get(line.experiment)) for line in found)
    return TrackRecord(
        metric=metric,
        lines=tuple(scale.line for scale in scales),
        experiments=found,
        shipped=shipped,
        notes=_notes(found, reads, scales),
        backend=str(frame.implementation),
    )


def _table(frame: Any) -> tuple[list[str], list[float | None], list[bool | None]]:
    """The table's experiments, the units each launched (None where missing) and whether it
    launched (None where the table can say neither); a column with a bad cell is refused.
    """
    names = _names(frame)
    units: list[float | None] = [None] * len(names)
    launched: list[bool | None] = [None] * len(names)
    if "units" in frame.columns:
        given = as_values(frame["units"])
        route = "experiments=<the table with units as numbers at least 0, or missing>"
        bad = [
            one is not None
            and (isinstance(one, bool) or not isinstance(one, numbers.Real | Decimal))
            for one in given
        ]
        _check(names, bad, "invalid_option", "units", "the units of {} are not numbers", route)
        units = [None if one is None else to_float(one) for one in given]
        bad = [one is not None and not 0 <= one < math.inf for one in units]
        said = "the units of {} are negative or not finite"
        _check(names, bad, "out_of_range", "units", said, route)
        launched = [one is not None and one > 0 for one in units]
    if "launched" in frame.columns:
        given = as_values(frame["launched"])
        route = "experiments=<the table with launched as true, false or missing>"
        bad = [one is not None and not isinstance(one, bool | np.bool_) for one in given]
        said = "the launches of {} are neither true nor false"
        _check(names, bad, "invalid_option", "launched", said, route)
        launched = [bool(one) for one in given]
    return names, units, launched


def _check(
    names: Sequence[str], bad: Sequence[bool], code: str, column: str, said: str, route: str
) -> None:
    """Refuse a column of the table where a cell is bad, naming the experiments at fault."""
    if any(bad):
        faulty = _capped([repr(name) for name, one in zip(names, bad, strict=True) if one])
        refuse(code, field="experiments", value=column, route=route, reason=said.format(faulty))


def _names(frame: Any) -> list[str]:
    """The table's experiments, refused where a name is missing or repeated."""
    if "experiment" not in frame.columns:
        route = "experiments=<a table with a column experiment, one row for each experiment>"
        allowed = frame.columns
        refuse(
            "unknown_column", field="experiments", value="experiment", allowed=allowed, route=route
        )
    names = [label(one) for one in as_values(frame["experiment"])]
    named = [one for one in names if one and one.strip()]
    repeated = [repr(name) for name, count in Counter(named).items() if count > 1]
    faults = ["a row has no name"] if len(named) < len(names) else []
    if repeated:
        faults.append(f"the names of {_capped(repeated)} are repeated")
    if faults:
        refuse(
            "ambiguous_labels",
            field="experiments",
            value="experiment",
            route="experiments=<the table with one row, with its name, for each experiment>",
            reason="; ".join(faults),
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
    kept = ("n_control", "n_treatment", "control", "finding")
    return ExperimentLine(
        experiment=name,
        diff=diff.y,
        diff_se=None if diff.v is None else math.sqrt(diff.v),
        lift=None if lift.y is None else math.expm1(lift.y),
        log_lift_se=None if lift.v is None else math.sqrt(lift.v),
        monitored=diff.monitored or lift.monitored,
        plain=diff.plain or lift.plain,
        launched=launched,
        units=units,
        reason=diff.reason if diff.y is None and lift.y is None else None,
        **{name: getattr(read.row, name, None) for name in kept},
    )


@dataclass(frozen=True, slots=True)
class _Scale:
    """One scale as made: its line, its experiments and the model fitted to them, in one order."""

    line: RecordLine
    names: list[str]
    model: effects.ProgramEffects | None = None


def _scale(
    scale: str,
    names: Sequence[str],
    reads: Mapping[str, reading.Read],
    counted: Mapping[str, ExperimentLine],
) -> _Scale:
    """The line of one scale, from the experiments with an estimate on it."""
    used = {name: read for name, read in reads.items() if read.estimates[scale].y is not None}
    findings = [read.row.finding for read in used.values() if read.directed]
    line = RecordLine(
        scale=scale,
        experiments=len(names),
        included=len(used),
        wins=findings.count("better"),
        losses=findings.count("worse"),
        judged=sum(one in FINDINGS for one in findings),
    )
    if len(used) < 2:
        return _Scale(replace(line, reason="too_few_experiments"), list(used))
    estimates = [read.estimates[scale] for read in used.values()]
    # A lift loses the lean of its arms first (Lajeunesse 2015; method note, section 3).
    y = [one.y if one.q is None else one.y - (one.q[0] - one.q[1]) / 2 for one in estimates]
    v = [one.v for one in estimates]

    mean = math.fsum(y) / len(y)
    error = math.sqrt(math.fsum(v)) / len(y)
    degrees = _degrees(v, [one.df for one in estimates])
    if scale == "lift":
        mean, lower, upper = lift_interval(mean, error, degrees, 0.025)
    else:
        lower, upper = interval(mean, error, degrees, 0.025)
    line = replace(line, average=mean, average_lower=lower, average_upper=upper)

    weights = None  # the total counts the launches that are counted, on the difference alone
    if scale == "diff" and counted:
        weights = [counted[name].units if name in counted else 0.0 for name in used]
    try:
        fit = effects.fit(y, [math.sqrt(one) for one in v], weights)
    except ArithmeticError:
        return _Scale(replace(line, reason="model_not_integrated"), list(used))
    shown = math.expm1 if scale == "lift" else float
    line = replace(
        line,
        chance_above_zero=min(fit.chance_above_zero, 1.0),  # rounding can put it just above
        next_lower=shown(fit.next_lower),
        next_upper=shown(fit.next_upper),
    )
    return _Scale(line, list(used), fit)


def _degrees(v: Sequence[float], df: Sequence[float | None]) -> float | None:
    """Satterthwaite's degrees of freedom of a sum of variances; None: Normal.

    A variance without its own `df` adds nothing to the denominator.
    """
    largest = max(v)
    spread = math.fsum((one / largest) ** 2 / d for one, d in zip(v, df, strict=True) if d)
    return math.fsum(one / largest for one in v) ** 2 / spread if spread else None


def _forecast(line: RecordLine) -> str:
    percent = max(1, min(99, round(100 * line.chance_above_zero)))  # never 0% or 100%
    form = "+.1%" if line.scale == "lift" else "+.3g"
    return (
        f"{line.scale}: the next experiment's true effect is above zero with a chance of "
        f"{percent}%, and lies between "
        f"{line.next_lower:{form}} and {line.next_upper:{form}} with a chance of 95%"
    )


def _shipped(
    lines: Sequence[ExperimentLine], counted: Mapping[str, ExperimentLine], scale: _Scale
) -> tuple[Shipped, dict[str, float]]:
    """What the launched experiments added, from the model of the differences, and the model's
    effect of each experiment counted."""
    launched = sum(line.launched is True for line in lines)
    if not counted:
        return Shipped(reason="no_launches", launched=launched), {}
    measured = 0.0
    for line in counted.values():
        measured += line.units * line.diff
    found = Shipped(launched=launched, counted=len(counted), measured=measured)
    model = scale.model
    if model is None or model.total is None:
        return replace(found, reason=scale.line.reason or "model_not_integrated"), {}
    corrected = dict(zip(scale.names, model.effects, strict=True))
    return (
        replace(found, total=model.total, lower=model.total_lower, upper=model.total_upper),
        {name: corrected[name] for name in counted},
    )


def _amount(value: float) -> str:
    """An amount to three significant digits, with thousands separated from 1,000 up."""
    rounded = float(f"{value:.3g}")
    if abs(rounded) < 1000:
        return f"{rounded:+.3g}"
    return f"{rounded:+,.0f}"


def _total(shipped: Shipped) -> str:
    """The total of what was launched, its range, the plain sum, and how much of it was counted."""
    return (
        "shipped: units times each launched experiment's modelled difference add up to "
        f"{_amount(shipped.total)} in all, with a 95% range between {_amount(shipped.lower)} and "
        f"{_amount(shipped.upper)}; units times measured difference add up to "
        f"{_amount(shipped.measured)}; {shipped.counted} of {shipped.launched} launched "
        "experiments are counted"
    )


def _notes(
    lines: Sequence[ExperimentLine], reads: Mapping[str, reading.Read], scales: Sequence[_Scale]
) -> tuple[Note, ...]:
    # By code, the experiments named, each with why where the note says so.
    named: dict[str, dict[str, str | None]] = {code: {} for code in (*NOTES, *reading.NOTES)}
    # Each scale has its own: it may be few, or have looks, where the other does not.
    on: dict[str, list[str]] = {"few_experiments": [], "monitored": []}
    for scale in scales:
        if 2 <= len(scale.names) < FEW:
            on["few_experiments"].append(scale.line.scale)
        if any(reads[name].estimates[scale.line.scale].monitored for name in scale.names):
            on["monitored"].append(scale.line.scale)
    for line in lines:
        name = line.experiment
        read = reads.get(name)
        if line.launched and not line.units:
            named["launched_without_units"][name] = None
        elif line.launched and line.diff is None:
            why = line.reason or read.estimates["diff"].reason
            named["launched_left_out"][name] = why
        if read is None:
            continue
        for code in chain.from_iterable(one.notes for one in read.estimates.values()):
            named[code][name] = None
        if any(read.estimates[scale].y is not None for scale in on["few_experiments"]):
            named["few_experiments"][name] = None
        if line.lift is None and line.diff is not None:
            named["no_lift"][name] = read.estimates["lift"].reason
    notes = []
    for code, held in named.items():
        if held:
            details: dict[str, object] = {"experiments": list(held)}
            if any(held.values()):
                details["reasons"] = held
            if code in on:
                details["scales"] = on[code]
            notes.append(Note(code, REASONS[code], details=details))
    return tuple(notes)


def _named(details: Mapping[str, Any]) -> str:
    """A note's experiments, at most five, each with why it has no lift where the note says so."""
    why = details.get("reasons", {})
    named = _capped(
        [
            f"{name!r} ({SAID[why[name]]})" if name in why else repr(name)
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
    by_reason: dict[str, list[str]] = {}
    for line in lines:
        if line.reason is not None:
            by_reason.setdefault(line.reason, []).append(repr(line.experiment))
    return [f"left out: {SAID[reason]}: {_capped(names)}" for reason, names in by_reason.items()]
