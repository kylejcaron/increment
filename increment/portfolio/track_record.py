"""A program's track record: what its experiments achieved and what the next one may do."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal

import increment.synthesis as synthesis
from increment._canonical import canonical_json_bytes
from increment._literals import Backend, default_frame_backend
from increment._replication_evidence import (
    EvidenceReason,
    Member,
    Replication,
    ReplicationSet,
    admit,
    is_cuped_record,
    recorded_caps,
)
from increment.estimation.program_effects import ProgramEffects, fit_program_effects
from increment.estimation.replication import average_of_included
from increment.synthesis import (
    _native_frame,
    _unfinished_units,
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


@dataclass(frozen=True, slots=True)
class AverageLine:
    """The average effect of the included experiments, including losses; not a forecast.

    ``lower`` and ``upper`` bound a 95% range for the mean true effect of these
    experiments. From 10 experiments, those checked as they ran or stopped early are
    taken from the model behind ``next_experiment``, which corrects their lean towards
    good results, and ``measured`` keeps the plain average of what was measured. When
    unavailable, every number is None and ``reason`` says why.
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
    """

    average: AverageLine
    next_experiment: NextLine
    decisions: DecisionSummary
    experiments: tuple[ExperimentLine, ...]
    cautions: tuple[EvidenceReason, ...]
    as_of: datetime
    # The fitted model of the included experiments and the program's observation window.
    _fit: ProgramEffects | None = field(default=None, repr=False, compare=False)
    _window: str = field(default="", repr=False, compare=False)

    def to_frame(self, *, backend: Backend | None = None) -> IntoDataFrame:
        """One row per experiment, then the ``average`` and ``next_experiment`` rows.

        ``cautions`` joins caution codes with semicolons: those naming the experiment on
        its row, and every caution of the record on the two summary rows. Each
        ``reason_code`` and ``reason_context`` pair explains its row's null numbers.
        """
        rows = [_experiment_row(line) for line in self.experiments]
        cautions = ";".join(caution.code for caution in self.cautions) or None
        average, upcoming = self.average, self.next_experiment
        rows.append(
            _summary_row("average", average.reason, cautions)
            | {
                "estimate": average.estimate,
                "lower": average.lower,
                "upper": average.upper,
                "measured": average.measured,
                "n_included": average.n_included,
                "n_selected": average.n_selected,
            }
        )
        rows.append(
            _summary_row("next_experiment", upcoming.reason, cautions)
            | {
                "lower": upcoming.lower,
                "upper": upcoming.upper,
                "probability_increase": upcoming.probability_increase,
            }
        )
        return _native_frame(
            rows, default_frame_backend(backend), _FRAME_COLUMNS, _FLOAT_COLUMNS, _COUNT_COLUMNS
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
    kind: str, reason: EvidenceReason | None, cautions: str | None
) -> dict[str, object]:
    return dict.fromkeys(_FRAME_COLUMNS) | {
        "row_kind": kind,
        "status": "unavailable" if reason is not None else "available",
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
    judged = _Judged(record, (record.y, record.se, record.reference_df))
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
    alternatives: Mapping[str, tuple[bool, _Estimate | None]],
) -> None:
    """Keep or replace each CUPED estimate fitted to unequal groups, in place.

    K counts the experiments included before any estimate is replaced; one replaced
    without an unadjusted estimate is left out.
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
    kept = unequal_cuped_kept(unequal, k)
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
            line.estimate = replacement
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


def summarize_track_record(
    roster: ReplicationSet,
    records: Sequence[Replication | CodedError],
    *,
    alternatives: Mapping[str, tuple[bool, _Estimate | None]],
    decisions: DecisionSummary,
    launches: Mapping[str, tuple[Launch, DeploymentEvent | None]],
    stopped: Sequence[str],
    without_rule: Sequence[str],
    undated: Sequence[str],
    window: str,
    as_of: datetime,
) -> TrackRecord:
    """Judge each experiment of a read set alone and summarize the included ones.

    ``records`` holds one record per member, or the refusal that replaced it;
    ``alternatives`` holds, for a CUPED record that may give way, whether its slope was
    fitted and its unadjusted estimate; ``stopped`` names experiments with a recorded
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
    _apply_cuped_rule(judged, outcomes, alternatives)
    lines = list(judged.values())
    cautions = _named_cautions(lines)
    included = [line for line in lines if line.estimate is not None]
    estimates = [line.estimate for line in included if line.estimate is not None]
    k = len(included)
    metric = roster.members[0].metric if roster.members else None
    finite_variance = roster.members[0].finite_variance if roster.members else True
    reason = None
    if finite_variance is False:
        reason = EvidenceReason(code="track_record.infinite_variance", context={"metric": metric})
    elif k < 2:
        reason = EvidenceReason(code="track_record.too_few", context={"experiments": k})
    fit = None
    if reason is None:
        y, se = [e[0] for e in estimates], [e[1] for e in estimates]
        df = [e[2] for e in estimates]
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
        if finite_variance is None:
            cautions.append(
                EvidenceReason(
                    code="track_record.finite_variance_assumed", context={"metric": metric}
                )
            )
        if k < _ENOUGH:
            cautions.append(
                EvidenceReason(code="track_record.few_experiments", context={"experiments": k})
            )
        average = AverageLine(
            shown.estimate, shown.lower, shown.upper, plain.estimate, k, len(lines), None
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
        _fit=fit,
        _window=window,
    )
