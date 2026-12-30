"""A programme's track record: the experiments of a table, read from a store and averaged."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from datetime import date, datetime
from typing import Any

from increment import cells
from increment.cells import Note
from increment.columns import missing, open_table
from increment.design import label
from increment.errors import IncrementError, check_text, refuse
from increment.numerics import lift_interval
from increment.program import averages, reading
from increment.tables import Piece, Printed, as_frame, as_text

FEW = 10  # fewer experiments than this on a scale are noted
SHOWN, NOTED = 0.05, 0.15  # leftover lean of lifts: range shown, shown with a note, or withheld
FINDINGS = ("better", "worse", "no_worse", "inconclusive")  # the findings that judge an experiment
NOTES = {
    "few_experiments": "there are fewer than ten experiments, so the average is noisy",
    "skewed_lifts": "the arms are skewed enough that a range of the average lift may hold less often than stated",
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
        "no_launches": "the table has no launched experiment with units, so there is no total",
    }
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
        names = [one.name for one in fields(ExperimentLine)]
        return as_frame(self.experiments, names, backend, ExperimentLine)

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
        notes=_notes(found, reads, [skewed for _, skewed in scales]),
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
) -> tuple[RecordLine, list[str]]:
    """The line of one scale, and the experiments to note where its lifts lean."""
    used = {
        name: (read.row, read.estimates[scale])
        for name, read in reads.items()
        if read.estimates[scale].y is not None
    }
    findings = [row.finding for row, _ in used.values()]
    counts = {
        "scale": scale,
        "experiments": len(names),
        "included": len(used),
        "wins": findings.count("better"),
        "losses": findings.count("worse"),
        "judged": sum(one in FINDINGS for one in findings),
    }
    if len(used) < 2:
        return RecordLine(**counts, reason="too_few_experiments"), []
    estimates = [one for _, one in used.values()]
    v, df = [one.v for one in estimates], [one.df for one in estimates]
    if scale == "diff":
        mean, _, lower, upper = averages.plain_mean([one.y for one in estimates], v, df)
        line = RecordLine(**counts, average=mean, average_lower=lower, average_upper=upper)
        return line, []

    armed = {
        name: (averages.corrected(one.y, one.q_control, one.q_treatment), one)
        for name, (_, one) in used.items()
        if one.q_control is not None and one.q_treatment is not None
    }
    y = [armed[name][0] if name in armed else one.y for name, (_, one) in used.items()]
    lifts = [lift for lift, _ in armed.values()]
    q = [(one.q_control, one.q_treatment) for _, one in armed.values()]
    error = averages.average_error(lifts, q, v)
    lean = averages.leftover(lifts, error, q)
    mean = math.fsum(y) / len(y)
    average, lower, upper = lift_interval(mean, error, averages.reference(v, df), 0.025)
    if lean > NOTED:
        return RecordLine(**counts, average=average, reason="skewed_lifts"), []
    line = RecordLine(**counts, average=average, average_lower=lower, average_upper=upper)
    return line, list(armed) if lean > SHOWN else []


def _notes(
    lines: Sequence[ExperimentLine],
    reads: Mapping[str, reading.Read],
    skewed: Sequence[list[str]],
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
            named[code].append(name)
        if lift.y is not None and (lift.q_control is None or lift.q_treatment is None):
            named["lifts_uncorrected"].append(name)
        if lift.y is None and diff.y is not None:
            named["no_lift"].append(name)
            reasons[name] = lift.reason
    few = {name for names in included.values() if 2 <= len(names) < FEW for name in names}
    named["few_experiments"] = [line.experiment for line in lines if line.experiment in few]
    named["skewed_lifts"] = [name for names in skewed for name in names]
    notes = []
    for code, names in named.items():
        if not names:
            continue
        details: dict[str, object] = {"experiments": names}
        if code == "no_lift":
            details["reasons"] = reasons
        notes.append(Note(code, REASONS[code], details=details))
    return tuple(notes)


def _named(details: Mapping[str, Any]) -> str:
    """A note's experiments, each with why it has no lift where that is what the note says."""
    why = details.get("reasons", {})
    said = cells.REASONS | REASONS
    return ", ".join(
        f"{name!r} ({said[why[name]]})" if name in why else repr(name)
        for name in details["experiments"]
    )
