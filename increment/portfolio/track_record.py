"""A program's track record: what its experiments achieved, what the next one may do, and
what the launched ones added up to."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from numbers import Real
from typing import TYPE_CHECKING, Literal, cast

import increment.synthesis as synthesis
from increment._canonical import canonical_json_bytes
from increment._frame_validation import eager_frame, require_eager_frame
from increment._literals import Backend, default_frame_backend
from increment._replication_evidence import (
    EvidenceReason,
    Member,
    Replication,
    ReplicationSet,
    Scale,
    admit,
    is_cuped_record,
    recorded_caps,
)
from increment.errors import MODEL_FIELD_REFUSALS, refuse
from increment.estimation.program_effects import ProgramEffects, fit_program_effects
from increment.estimation.replication import IncludedAverage, average_of_included, widened
from increment.portfolio._archive_frames import (
    DUPLICATE_ENTRY,
    MISSING_ENTRY,
    FrameRow,
    check_rows,
    frame_rows,
)
from increment.synthesis import (
    _effect,
    _native_frame,
    _unfinished_units,
    percent_average_excess,
    percent_range_reason,
    record_hazards,
    track_record_outcome,
    unequal_cuped_kept,
)

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame

    from increment.errors import CodedError
    from increment.portfolio.ledger import DecisionSummary, DeploymentEvent

Launch = Literal["launched", "not_launched", "unknown"]
# An estimate, its standard error and t degrees of freedom (None for a Normal reference).
_Estimate = tuple[float, float, float | None]
# A CUPED run's unadjusted estimate, with each group's relative variance on the percent scale.
_Unadjusted = tuple[float, float, float | None, tuple[float, float] | None]
# From this many experiments the average corrects the monitored ones; below it, few.
_ENOUGH = 10
_NOT_CHECKED = "synthesis.assignment_not_checked"
_MONITORED = "synthesis.monitored"
_UNFINISHED = "synthesis.unfinished_units"
_SMALL_GROUP = "track_record.small_group"
_IMBALANCE = "track_record.covariate_imbalance"
_CUPED_UNEQUAL = "track_record.cuped_unequal_groups"
_CUPED_UNADJUSTED = "track_record.cuped_unadjusted"
_STOPPED = "track_record.recorded_stop"
_UNDATED = "track_record.summary_row_undated"
_PERCENT_CORRECTED = "track_record.percent_corrected"
# The order experiment cautions are listed in, on a line and on the record.
_EXPERIMENT_CAUTIONS = (
    _NOT_CHECKED,
    _SMALL_GROUP,
    _IMBALANCE,
    _CUPED_UNEQUAL,
    _CUPED_UNADJUSTED,
    _MONITORED,
    _UNFINISHED,
    _STOPPED,
    _UNDATED,
)
_FRAME_COLUMNS = (
    "row_kind",
    "scale",
    "experiment_id",
    "status",
    "estimate",
    "se",
    "lower",
    "upper",
    "measured",
    "probability_increase",
    "n_included",
    "n_selected",
    "reason_code",
    "reason_context",
    "cautions",
    "launch_status",
    "launch_date",
)
_FLOAT_COLUMNS = frozenset({"estimate", "se", "lower", "upper", "measured", "probability_increase"})
_COUNT_COLUMNS = frozenset({"n_included", "n_selected"})
_IMPACT = "TrackRecord.shipped_impact"
_EXPOSURE_COLUMNS = ("experiment_id", "units")


@dataclass(frozen=True, slots=True)
class AverageLine:
    """The average effect of the included experiments, including losses; not a forecast.

    ``lower`` and ``upper`` bound a 95% range for the mean true effect of these
    experiments. From 10 experiments, those checked as they ran or stopped early are
    taken from the model behind ``next_experiment``, which corrects their lean towards
    good results, and ``measured`` keeps the plain average of what was measured. When
    unavailable, every number is None and ``reason`` says why; when only the range is
    withheld, ``lower`` and ``upper`` are None and ``reason`` says why.
    """

    estimate: float | None
    lower: float | None
    upper: float | None
    measured: float | None
    n_included: int
    n_selected: int
    reason: EvidenceReason | None


@dataclass(frozen=True, slots=True)
class NextLine:
    """The chance that the next similar experiment's true effect is an increase, and a
    central 95% range for that effect, from a model of these experiments' effects.

    When unavailable, every number is None and ``reason`` says why.
    """

    probability_increase: float | None
    lower: float | None
    upper: float | None
    reason: EvidenceReason | None


@dataclass(frozen=True, slots=True)
class ExperimentLine:
    """One selected experiment: included with the estimate used, or left out with why.

    ``cautions`` lists the codes of the record's cautions that name it. ``launch`` is its
    recorded launch status at the record's date and ``launch_date`` when the fact it rests
    on occurred: a launch, or the latest confirmation that it was not launched.
    """

    experiment_id: str
    status: Literal["included", "left_out"]
    estimate: float | None
    se: float | None
    reason: EvidenceReason | None
    cautions: tuple[str, ...]
    launch: Launch
    launch_date: datetime | None


@dataclass(frozen=True, slots=True)
class TrackRecord:
    """What a program's experiments achieved, what the next similar one may do, and how
    often they won, as the archive stood at ``as_of``.

    ``average`` and ``next_experiment`` use the included experiments; ``experiments`` has
    one line per selected experiment; ``decisions`` counts the decisions and launches of
    the selected experiments with a decision rule; ``cautions`` names what the numbers
    assume or could not check. Recomputed from the archive, never saved.

    On the ``percent`` ``scale`` every effect, range and standard error is a log ratio,
    log(treatment mean / control mean), as in ``SynthesisResult``;
    ``increment.tables.track_record_table`` shows each as a percent change. The two lines
    then use each unadjusted lift less its small-sample bias, and each experiment's line
    keeps its own estimate; the caution ``track_record.percent_corrected`` names them.
    """

    average: AverageLine
    next_experiment: NextLine
    decisions: DecisionSummary
    experiments: tuple[ExperimentLine, ...]
    cautions: tuple[EvidenceReason, ...]
    as_of: datetime
    scale: Scale = "difference"
    # The fitted model of the included experiments, and the program's observation window
    # and randomization unit.
    _fit: ProgramEffects | None = field(default=None, repr=False, compare=False)
    _window: str = field(default="", repr=False, compare=False)
    _unit: str = field(default="", repr=False, compare=False)

    def shipped_impact(self, exposure: IntoDataFrame) -> ShippedImpact:
        """What the launched experiments added up to: the sum over them of the units that
        got each change times its true effect per unit, over one observation window each.

        ``exposure`` has one row per launched experiment: ``experiment_id``, and ``units``,
        how many units got its change in the period reported; other columns are ignored.
        Listing an experiment says it launched, and a launch recorded by the record's date
        without a row is listed and left out. Left out by name: an experiment the record
        left out, one whose latest recorded launch fact confirms it was not launched, and
        one with no units. Zero units add zero. IDs that are not experiments of this
        record are ignored and named in a caution. A repeated ID, negative or infinite
        units, or a table with rows but no experiment of this record refuses, naming every
        refusing row. Reads only what the record holds, so later archive changes do not
        alter it. A percent record refuses: units times a percent change do not add up to a
        total; take the record with ``scale="difference"``.
        """
        if self.scale != "difference":
            refuse(
                MODEL_FIELD_REFUSALS["model.field.literal"],
                model=_IMPACT,
                field="scale",
                value=self.scale,
                constraint='"difference": take the track record with scale="difference"',
            )
        selected = {line.experiment_id for line in self.experiments}
        return _shipped(self, _read_exposure(exposure, selected), selected)

    def to_frame(self, *, backend: Backend | None = None) -> IntoDataFrame:
        """One row per experiment, then the ``average`` and ``next_experiment`` rows.

        ``cautions`` joins caution codes with semicolons: those naming the experiment on
        its row, and every caution of the record on the two summary rows. Each
        ``reason_code`` and ``reason_context`` pair explains its row's null numbers.
        """
        rows = [_experiment_row(line) | {"scale": self.scale} for line in self.experiments]
        cautions = ";".join(caution.code for caution in self.cautions) or None
        average, upcoming = self.average, self.next_experiment
        rows.append(
            _summary_row("average", average.reason, cautions, available=average.estimate)
            | {
                "scale": self.scale,
                "estimate": average.estimate,
                "lower": average.lower,
                "upper": average.upper,
                "measured": average.measured,
                "n_included": average.n_included,
                "n_selected": average.n_selected,
            }
        )
        rows.append(
            _summary_row("next_experiment", upcoming.reason, cautions, available=upcoming.lower)
            | {
                "scale": self.scale,
                "lower": upcoming.lower,
                "upper": upcoming.upper,
                "probability_increase": upcoming.probability_increase,
            }
        )
        return _native_frame(
            rows, default_frame_backend(backend), _FRAME_COLUMNS, _FLOAT_COLUMNS, _COUNT_COLUMNS
        )


@dataclass(frozen=True, slots=True)
class ShippedRow:
    """One launched experiment: counted with its units and effects per unit, or left out
    with why.

    ``measured`` is the effect the track record used and ``corrected`` the model's estimate
    of its true effect, each per unit over one observation window.
    """

    experiment_id: str
    status: Literal["counted", "left_out"]
    units: float | None
    measured: float | None
    corrected: float | None
    reason: EvidenceReason | None


@dataclass(frozen=True, slots=True)
class ShippedImpact:
    """What a program's launched experiments added up to, as the record stood at ``as_of``.

    ``lower`` and ``upper`` bound a 95% range for the sum over counted experiments of
    units times true effect, ``label`` says over which window, and ``total`` is the best
    guess. They come from the model of every included experiment's effect, which corrects
    the high reading of experiments launched for their good results;
    ``unadjusted_total`` adds up the measured effects instead. Effects are assumed to add
    up without overlapping; a holdout measured with ``measure_impact`` is stronger
    evidence. When unavailable, the four numbers are None and ``reason`` says why.
    """

    total: float | None
    lower: float | None
    upper: float | None
    unadjusted_total: float | None
    unit: str
    window: str
    rows: tuple[ShippedRow, ...]
    cautions: tuple[EvidenceReason, ...]
    reason: EvidenceReason | None
    as_of: datetime

    @property
    def label(self) -> str:
        """The window the total covers, as in "over each account's first 28 days"."""
        return f"over each {self.unit}'s {self.window}"


def _read_exposure(exposure: IntoDataFrame, known: Collection[str]) -> dict[str, float | None]:
    """Each listed experiment's units, None when missing, in table order."""
    require_eager_frame(exposure, constructor=_IMPACT)
    table = eager_frame(exposure)
    used = [name for name in table.columns if name in _EXPOSURE_COLUMNS]
    rows = frame_rows(
        table.select(used).to_native(),
        method=_IMPACT,
        columns=_EXPOSURE_COLUMNS,
        required=_EXPOSURE_COLUMNS,
    )
    listed: dict[str, float | None] = {}

    def check(model: str, row: FrameRow, refused: Collection[str]) -> None:
        del refused  # a repeat is caught by ``listed``, which also holds refused rows
        eid, units = row.cells.get("experiment_id"), row.cells.get("units")
        if not isinstance(eid, str) or not eid:
            refuse(
                MODEL_FIELD_REFUSALS["model.field.type"],
                model=model,
                field="experiment_id",
                value=eid,
                constraint="an experiment ID",
            )
        if eid in listed:
            refuse(
                DUPLICATE_ENTRY,
                model=model,
                field="experiment_id",
                kind="exposure row for experiment",
                name=eid,
                action="remove the repeated row",
            )
        listed[eid] = None
        if units is None:
            return
        if not isinstance(units, Real) or isinstance(units, bool):
            refuse(
                MODEL_FIELD_REFUSALS["model.field.type"],
                model=model,
                field="units",
                value=units,
                constraint="a number of units",
            )
        value = float(units)
        if not (math.isfinite(value) and value >= 0):
            refuse(
                MODEL_FIELD_REFUSALS["model.field.range"],
                model=model,
                field="units",
                value=units,
                constraint="a finite number of units, at least 0",
            )
        listed[eid] = value

    check_rows(_IMPACT, rows, check, kept="counted")
    if listed and not listed.keys() & known:
        refuse(
            MISSING_ENTRY,
            model=_IMPACT,
            field="experiment_id",
            kind="experiment in this track record named",
            name=next(iter(listed)),
            action="no ID in the exposure table is one of its experiments, so check that column",
        )
    return listed


def _left_out(line: ExperimentLine, listed: Mapping[str, float | None]) -> EvidenceReason | None:
    """Why a listed or recorded launch does not count, or None when it counts."""
    eid = line.experiment_id
    if line.status == "left_out":
        return line.reason
    if eid not in listed:
        return EvidenceReason(code="shipped_impact.not_in_exposure", context={"experiment_id": eid})
    if line.launch != "launched" and line.launch_date is not None:
        # The fact behind any other status with a date is a no-launch confirmation.
        confirmed = line.launch_date.astimezone(UTC).isoformat()
        return EvidenceReason(
            code="shipped_impact.not_launched",
            context={"experiment_id": eid, "confirmed_at": confirmed},
        )
    if listed[eid] is None:
        return EvidenceReason(code="shipped_impact.units_missing", context={"experiment_id": eid})
    return None


def _shipped(
    record: TrackRecord, listed: Mapping[str, float | None], selected: Collection[str]
) -> ShippedImpact:
    """The shipped total of ``record``'s launched experiments with ``listed`` units."""
    rows = [
        (line, listed.get(line.experiment_id), _left_out(line, listed))
        for line in record.experiments
        if line.experiment_id in listed or line.launch == "launched"
    ]
    counted = {
        line.experiment_id: (units, line.estimate)
        for line, units, reason in rows
        if reason is None and units is not None and line.estimate is not None
    }
    included = [line.experiment_id for line in record.experiments if line.status == "included"]
    # Weights follow the fit's order: the included experiments in record order.
    weights = [counted[eid][0] if eid in counted else 0.0 for eid in included]
    reason = record.average.reason
    if reason is None and not any(weights):
        reason = EvidenceReason(code="shipped_impact.no_units", context={"counted": len(counted)})
    named = {
        "shipped_impact.launch_from_exposure": tuple(
            line.experiment_id
            for line, _, row_reason in rows
            if row_reason is None and line.launch != "launched"
        ),
        "shipped_impact.launches_not_in_exposure": tuple(
            line.experiment_id
            for line, _, row_reason in rows
            if row_reason is not None and row_reason.code == "shipped_impact.not_in_exposure"
        ),
        "shipped_impact.not_in_record": tuple(eid for eid in listed if eid not in selected),
    }
    cautions = [
        EvidenceReason(
            code=code,
            context={"experiment_ids": ids}
            if code != "shipped_impact.launches_not_in_exposure"
            else {"launches": len(ids), "experiment_ids": ids},
        )
        for code, ids in named.items()
        if ids
    ]
    effects: dict[str, float] = {}
    total = lower = upper = unadjusted = None
    if reason is None:
        assert record._fit is not None  # a record whose average is available has its fit
        result = record._fit.weighted_total(weights)
        total, lower, upper = result.total, result.lower, result.upper
        effects = dict(zip(included, result.effects, strict=True))
        unadjusted = math.fsum(units * measured for units, measured in counted.values())
        if len(included) < _ENOUGH:
            cautions.append(
                EvidenceReason(
                    code="track_record.few_experiments", context={"experiments": len(included)}
                )
            )
        if lower <= 0 <= upper:
            cautions.append(EvidenceReason(code="shipped_impact.range_includes_zero"))
    return ShippedImpact(
        total=total,
        lower=lower,
        upper=upper,
        unadjusted_total=unadjusted,
        unit=record._unit,
        window=record._window,
        rows=tuple(
            ShippedRow(
                experiment_id=line.experiment_id,
                status="left_out" if row_reason is not None else "counted",
                units=units,
                measured=None if row_reason is not None else line.estimate,
                corrected=effects.get(line.experiment_id),
                reason=row_reason,
            )
            for line, units, row_reason in rows
        ),
        cautions=tuple(cautions),
        reason=reason,
        as_of=record.as_of,
    )


def _reason_pair(reason: EvidenceReason | None) -> dict[str, object]:
    if reason is None:
        return {"reason_code": None, "reason_context": None}
    context = canonical_json_bytes(reason.context).decode()
    return {"reason_code": reason.code, "reason_context": context}


def _experiment_row(line: ExperimentLine) -> dict[str, object]:
    return dict.fromkeys(_FRAME_COLUMNS) | {
        "row_kind": "experiment",
        "experiment_id": line.experiment_id,
        "status": line.status,
        "estimate": line.estimate,
        "se": line.se,
        "cautions": ";".join(line.cautions) or None,
        "launch_status": line.launch,
        "launch_date": None
        if line.launch_date is None
        else line.launch_date.astimezone(UTC).isoformat(),
        **_reason_pair(line.reason),
    }


def _summary_row(
    kind: str, reason: EvidenceReason | None, cautions: str | None, *, available: float | None
) -> dict[str, object]:
    return dict.fromkeys(_FRAME_COLUMNS) | {
        "row_kind": kind,
        "status": "unavailable" if available is None else "available",
        "cautions": cautions,
        **_reason_pair(reason),
    }


def needs_unadjusted(record: Replication) -> bool:
    """Whether a record's CUPED estimate may give way to its unadjusted one."""
    return (
        is_cuped_record(record)
        and record.status == "available"
        and any(
            track_record_outcome(hazard) in ("cuped_unequal", "unadjusted")
            for hazard in record_hazards(record)
        )
    )


def _refused(member: Member, record: Replication | CodedError, scale: str) -> Replication:
    """A member's record, or the refusal that replaced it as an unavailable one."""
    if isinstance(record, Replication):
        return record
    context = {**record.context, "message": str(record)}
    return Replication.model_validate(
        {
            "member": member,
            "scale": scale,
            "status": "unavailable",
            "reason": EvidenceReason(code=record.code, context=context),
        }
    )


def _failed_check(record: Replication) -> EvidenceReason:
    """The reason an experiment whose assignment check failed is left out."""
    check = record.integrity
    assert check is not None  # a failed check is a recorded one
    return EvidenceReason(
        code=check.code or "synthesis.assignment_integrity_failed",
        context={
            "experiment_id": record.member.experiment_id,
            "observed": check.observed,
            "expected": check.expected,
            **check.context,
        },
    )


def _set_aside_other_caps(records: Sequence[Replication]) -> list[Replication]:
    """Leave out each record capped unlike most records with an estimate.

    No cap counts as one cap. With no single most common cap the records are returned
    unchanged, and ``admit`` refuses them.
    """
    caps = recorded_caps(records)
    counts = Counter(caps.values()).most_common(2)
    if len(counts) < 2 or counts[0][1] == counts[1][1]:
        return list(records)
    used = counts[0][0]
    no_estimate = dict.fromkeys(("y", "se", "reference", "reference_df"))
    return [
        record
        if caps.get(eid := record.member.experiment_id, used) == used
        else record.model_copy(
            update=no_estimate
            | {
                "status": "unavailable",
                "reason": EvidenceReason(
                    code="track_record.different_cap",
                    context={
                        "experiment_id": eid,
                        "caps": caps[eid] or (None, None),
                        "caps_used": used or (None, None),
                    },
                ),
            }
        )
        for record in records
    ]


@dataclass(slots=True)
class _Judged:
    """One record's line while the set is judged."""

    record: Replication
    estimate: _Estimate | None
    reason: EvidenceReason | None = None
    cautions: set[str] = field(default_factory=set)
    # Each group's relative variance, for an unadjusted percent estimate.
    relative: tuple[float, float] | None = None


def _judge(
    record: Replication, stopped: frozenset[str], undated: frozenset[str]
) -> tuple[_Judged, set[synthesis.TrackOutcome]]:
    """A record's line before the CUPED rule, and the outcomes of its hazards."""
    if record.status != "available":
        return _Judged(record, None, record.reason), set()
    outcomes = {track_record_outcome(hazard) for hazard in record_hazards(record)}
    if "left_out" in outcomes:
        return _Judged(record, None, _failed_check(record)), set()
    assert record.y is not None and record.se is not None  # an available record
    judged = _Judged(
        record, (record.y, record.se, record.reference_df), relative=record.relative_variances
    )
    named = {
        _NOT_CHECKED: "not_checked" in outcomes,
        _SMALL_GROUP: "small_group" in outcomes,
        _IMBALANCE: "covariate_imbalance" in outcomes,
        _MONITORED: record.monitored,
        _UNFINISHED: _unfinished_units(record) is not None,
        _STOPPED: record.member.experiment_id in stopped,
        _UNDATED: record.member.experiment_id in undated,
    }
    judged.cautions.update(code for code, applies in named.items() if applies)
    return judged, {outcome for outcome in outcomes if outcome is not None}


def _apply_cuped_rule(
    judged: Mapping[str, _Judged],
    outcomes: Mapping[str, set[synthesis.TrackOutcome]],
    alternatives: Mapping[str, tuple[bool, _Unadjusted | None]],
    scale: Scale,
) -> None:
    """Keep or replace each CUPED estimate fitted to unequal groups, in place.

    K counts the experiments included before any estimate is replaced; one replaced
    without an unadjusted estimate is left out. Keeping one was measured on the difference
    scale only, so on the percent scale each is replaced.
    """
    k = sum(line.estimate is not None for line in judged.values())
    unequal: dict[str, int | None] = {}
    forced: set[str] = set()
    for eid, found in outcomes.items():
        fitted = alternatives.get(eid, (True, None))[0]
        if "unadjusted" in found:
            forced.add(eid)
        elif "cuped_unequal" in found and fitted:
            record = judged[eid].record
            counts = (record.n_control, record.n_treat)
            unequal[eid] = None if None in counts else min(c for c in counts if c is not None)
    kept = unequal_cuped_kept(unequal, k) if scale == "difference" else frozenset()
    for eid in unequal.keys() & kept:
        judged[eid].cautions.add(_CUPED_UNEQUAL)
    for eid in (unequal.keys() - kept) | forced:
        line = judged[eid]
        replacement = alternatives.get(eid, (True, None))[1]
        if replacement is None:
            line.estimate = None
            line.reason = EvidenceReason(
                code="track_record.no_unadjusted_estimate", context={"experiment_id": eid}
            )
            line.cautions.clear()
        else:
            line.estimate, line.relative = replacement[:3], replacement[3]
            line.cautions.discard(_IMBALANCE)
            line.cautions.add(_CUPED_UNADJUSTED)


def _named_cautions(lines: Sequence[_Judged]) -> list[EvidenceReason]:
    """Each experiment caution with the included experiments it names, in set order."""
    included = [line for line in lines if line.estimate is not None]
    cautions = []
    groups: dict[str, list[str]] = {}
    for line in included:
        binding = line.record.binding
        if binding is not None and (key := binding.identity.metric_hash) is not None:
            groups.setdefault(key, []).append(line.record.member.experiment_id)
    if len(groups) >= 2:
        cautions.append(
            EvidenceReason(
                code="synthesis.metric_definitions_differ",
                context={"experiment_groups": tuple(tuple(ids) for ids in groups.values())},
            )
        )
    for code in _EXPERIMENT_CAUTIONS:
        named = [line.record for line in included if code in line.cautions]
        if not named:
            continue
        if code == _UNFINISHED:
            context: dict[str, object] = {"experiments": tuple(map(_unfinished_units, named))}
        else:
            context = {"experiment_ids": tuple(r.member.experiment_id for r in named)}
            if code == _SMALL_GROUP:
                context["smaller_group_below"] = synthesis.SMALL_GROUP
        cautions.append(EvidenceReason(code=code, context=context))
    return cautions


def _as_used(line: _Judged) -> Replication:
    """An included line's record, holding the estimate the line uses."""
    assert line.estimate is not None  # an included line
    y, se, df = line.estimate
    return line.record.model_copy(
        update={"y": y, "se": se, "reference_df": df, "relative_variances": line.relative}
    )


def _percent_range(
    used: Sequence[Replication], shown: IncludedAverage, cautions: list[EvidenceReason]
) -> tuple[IncludedAverage, EvidenceReason | None]:
    """The percent average widened for the extra variance of skewed log ratios, and the
    reason its range is withheld, if it is; adds the percent cautions in place."""
    if corrected := tuple(r.member.experiment_id for r in used if r.relative_variances is not None):
        cautions.append(
            EvidenceReason(code=_PERCENT_CORRECTED, context={"experiment_ids": corrected})
        )
    shown = widened(shown, percent_average_excess(used))
    skew = percent_range_reason(used, shown.se)
    if skew is None or skew.code != "synthesis.percent_skew":
        return shown, skew
    cautions.append(skew)
    return shown, None


def summarize_track_record(
    roster: ReplicationSet,
    records: Sequence[Replication | CodedError],
    *,
    alternatives: Mapping[str, tuple[bool, _Unadjusted | None]],
    decisions: DecisionSummary,
    launches: Mapping[str, tuple[Launch, DeploymentEvent | None]],
    stopped: Sequence[str],
    without_rule: Sequence[str],
    undated: Sequence[str],
    window: str,
    unit: str,
    as_of: datetime,
) -> TrackRecord:
    """Judge each experiment of a read set alone and summarize the included ones.

    ``records`` holds one record per member, or the refusal that replaced it;
    ``alternatives`` holds, for a CUPED record that may give way, whether its slope was
    fitted and its unadjusted estimate, with each group's relative variance on the percent
    scale; ``stopped`` names experiments with a recorded
    stop, ``without_rule`` those without a decision rule and ``undated`` those taken from
    an undated summary row. An experiment capped unlike most of those with an estimate is
    left out; other problems of the whole set, and caps with no single most common one,
    refuse as ``combine`` refuses them.
    """
    ordered = admit(
        roster,
        _set_aside_other_caps(
            [
                _refused(member, record, roster.scale)
                for member, record in zip(roster.members, records, strict=True)
            ]
        ),
    )
    judged: dict[str, _Judged] = {}
    outcomes: dict[str, set[synthesis.TrackOutcome]] = {}
    for record in ordered:
        eid = record.member.experiment_id
        judged[eid], outcomes[eid] = _judge(record, frozenset(stopped), frozenset(undated))
    _apply_cuped_rule(judged, outcomes, alternatives, roster.scale)
    lines = list(judged.values())
    cautions = _named_cautions(lines)
    included = [line for line in lines if line.estimate is not None]
    k = len(included)
    first = roster.members[0] if roster.members else None
    metric = None if first is None else first.metric
    finite_variance = True if first is None else first.finite_variance
    # Whether the metric is on a ratio scale matters for percent changes only.
    ratio_scale = True if first is None or roster.scale != "percent" else first.positive_ratio_scale
    reason = None
    if finite_variance is False:
        reason = EvidenceReason(code="track_record.infinite_variance", context={"metric": metric})
    elif ratio_scale is False:
        reason = EvidenceReason(
            code="track_record.not_positive_ratio_scale", context={"metric": metric}
        )
    elif k < 2:
        reason = EvidenceReason(code="track_record.too_few", context={"experiments": k})
    fit = None
    if reason is None:
        used = [_as_used(line) for line in included]
        y = [_effect(record) for record in used]
        se = [cast(float, record.se) for record in used]
        df = [record.reference_df for record in used]
        plain = average_of_included(y, se, df)
        fit = fit_program_effects(y, se)
        upcoming = fit.next_effect()
        monitored = [line.record.monitored for line in included]
        shown = plain
        if k >= _ENOUGH and any(monitored):
            shown = fit.average_with_monitored(monitored)
            corrected = tuple(
                line.record.member.experiment_id for line in included if line.record.monitored
            )
            cautions.append(
                EvidenceReason(
                    code="track_record.average_corrected", context={"experiment_ids": corrected}
                )
            )
            m = len(corrected)
            if m * m > synthesis.MANY_MONITORED_LOAD * k:
                cautions.append(
                    EvidenceReason(
                        code="track_record.many_monitored",
                        context={"monitored": m, "experiments": k},
                    )
                )
        range_reason = None
        if roster.scale == "percent":
            shown, range_reason = _percent_range(used, shown, cautions)
        for declared, code in (
            (finite_variance, "track_record.finite_variance_assumed"),
            (ratio_scale, "track_record.positive_ratio_scale_assumed"),
        ):
            if declared is None:
                cautions.append(EvidenceReason(code=code, context={"metric": metric}))
        if k < _ENOUGH:
            cautions.append(
                EvidenceReason(code="track_record.few_experiments", context={"experiments": k})
            )
        lower, upper = (shown.lower, shown.upper) if range_reason is None else (None, None)
        average = AverageLine(
            shown.estimate, lower, upper, plain.estimate, k, len(lines), range_reason
        )
        next_line = NextLine(upcoming.probability_increase, upcoming.lower, upcoming.upper, None)
    else:
        average = AverageLine(None, None, None, None, k, len(lines), reason)
        next_line = NextLine(None, None, None, reason)
    if without_rule:
        cautions.append(
            EvidenceReason(
                code="track_record.no_decision_rule",
                context={"experiment_ids": tuple(without_rule)},
            )
        )
    experiment_lines = []
    for line in lines:
        eid = line.record.member.experiment_id
        launch, fact = launches[eid]
        estimate = line.estimate
        experiment_lines.append(
            ExperimentLine(
                experiment_id=eid,
                status="left_out" if estimate is None else "included",
                estimate=None if estimate is None else estimate[0],
                se=None if estimate is None else estimate[1],
                reason=line.reason if estimate is None else None,
                cautions=tuple(code for code in _EXPERIMENT_CAUTIONS if code in line.cautions),
                launch=launch,
                launch_date=None if fact is None else fact.occurred_at,
            )
        )
    return TrackRecord(
        average=average,
        next_experiment=next_line,
        decisions=decisions,
        experiments=tuple(experiment_lines),
        cautions=tuple(cautions),
        as_of=as_of,
        scale=roster.scale,
        _fit=fit,
        _window=window,
        _unit=unit,
    )
