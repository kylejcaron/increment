"""Convert archive rows into the ledger's records; reads no store and refuses nothing."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import TYPE_CHECKING, Literal, NamedTuple

from increment.historical_prior_evidence import PinnedRun
from increment.portfolio.ledger import (
    DecisionEvidence,
    DeploymentEvent,
    ExperimentStop,
    IntegrityFinding,
    PortfolioExperiment,
    TerminalDecision,
    _Timeline,
)
from increment.portfolio.program_report import TrialAvailability

if TYPE_CHECKING:
    from increment.decide.evaluator import ProgramVerdict
    from increment.portfolio.archive import _Entry, _Exclusion, _Program, _RemovedRun, _RunRow
    from increment.store import Run


class _OnRecord(NamedTuple):
    rows: tuple[_RunRow, ...]
    exclusion: _Exclusion | None
    removal: _RemovedRun | None


def _on_record(entry: _Entry, at: datetime | None, *, inclusive: bool) -> _OnRecord:
    """Resolve the runs, exclusion and latest removal visible at a cutoff."""
    if at is None:
        return _OnRecord(
            () if entry.run is None else (entry.run,),
            entry.excluded,
            entry.removed_runs[-1] if entry.removed_runs else None,
        )

    def visible(value: datetime) -> bool:
        return value <= at if inclusive else value < at

    rows = tuple(
        row
        for row in (*entry.removed_runs, *((entry.run,) if entry.run is not None else ()))
        if visible(row.pinned_at)
        and (
            (removed_at := getattr(row, "removed_at", None)) is None
            or (removed_at > at if inclusive else removed_at >= at)
        )
    )
    exclusion = (
        entry.excluded if entry.excluded is not None and visible(entry.excluded.at) else None
    )
    removals = tuple(row for row in entry.removed_runs if visible(row.removed_at))
    removal = max(removals, key=lambda row: (row.removed_at, row.run_id)) if removals else None
    return _OnRecord(rows, exclusion, removal)


def _pinned_run(row: _RunRow, run: Run) -> PinnedRun:
    """Build a receipt from the archive's immutable run pin."""
    return PinnedRun(
        run,
        expected_manifest=row.manifest_hash,
        available_at=row.pinned_at,
    )


def _trial_availability(
    experiment_id: str, resolved: _OnRecord, run: Run | None
) -> TrialAvailability | None:
    """The dated entry ``summarize_program`` reads for what is on record at a cutoff.

    An exclusion, else the run on record (``run``, opened from ``resolved.rows[0]``),
    else the latest removal; ``None`` for an experiment that never had a run.
    """
    if resolved.exclusion is not None:
        return TrialAvailability(
            experiment_id=experiment_id,
            available_at=resolved.exclusion.at,
            unavailable_reason=resolved.exclusion.reason,
        )
    if run is not None:
        row = resolved.rows[0]
        return TrialAvailability(
            experiment_id=experiment_id,
            available_at=row.pinned_at,
            pinned_at=row.pinned_at,
            manifest_hash=row.manifest_hash,
            run=run,
        )
    if resolved.removal is not None:
        return TrialAvailability(
            experiment_id=experiment_id,
            available_at=resolved.removal.removed_at,
            unavailable_reason=resolved.removal.note,
        )
    return None


type _DerivedOutcome = Literal["win", "loss", "inconclusive"]
_DERIVED_REASONS: Mapping[str, str] = {
    "win": "The run's decision plan passed: the primary metrics improved and every guardrail was cleared.",
    "loss": "A primary metric moved in the harmful direction.",
    "inconclusive": (
        "The run's decision plan did not reach a decision: a primary metric showed no clear effect "
        "or a guardrail was not cleared."
    ),
}
_INCONCLUSIVE_CODES = frozenset(
    {
        "decision.primary.not_rejected",
        "decision.primary.direction_not_established",
        "decision.guardrail.not_certified",
    }
)


def _derived_outcome(
    verdict: ProgramVerdict,
) -> tuple[_DerivedOutcome, str] | None:
    """Map only the verdict cases the archive declares to a terminal decision."""
    if any(code.startswith("integrity.") for code in verdict.reason_codes):
        return None
    if verdict.status == "pass":
        outcome: _DerivedOutcome = "win"
    elif verdict.status == "block" and "decision.primary.adverse" in verdict.reason_codes:
        outcome = "loss"
    elif (
        verdict.status == "block"
        and verdict.reason_codes
        and set(verdict.reason_codes) <= _INCONCLUSIVE_CODES
    ):
        outcome = "inconclusive"
    else:
        return None
    return outcome, _DERIVED_REASONS[outcome]


def _effective_rule(entry: _Entry, program: _Program) -> tuple[str, str, datetime] | None:
    """The experiment's decision rule ``(rule_id, rule_version, rule_available_at)``.

    Its own override, else its program's, else ``None``.
    """
    for record in (entry, program):
        if (
            record.rule_id is not None
            and record.rule_version is not None
            and record.rule_available_at is not None
        ):
            return record.rule_id, record.rule_version, record.rule_available_at
    return None


def _declared_availability(entry: _Entry) -> datetime:
    """The declared ``registration_available_at``, else ``registered_at``."""
    if entry.registration_available_at is None:
        return entry.registered_at
    return entry.registration_available_at


def _derivable(
    entry: _Entry, program: _Program, row: _RunRow | None, at: datetime | None = None
) -> bool:
    """Whether an undecided run can provide a decision under an effective rule.

    ``at`` counts only the recorded facts and exclusion visible at that cutoff, as
    ``ledger`` does; ``None`` counts them all.
    """

    def recorded(available_at: datetime) -> bool:
        return at is None or available_at <= at

    return (
        not (entry.decision is not None and recorded(entry.decision.available_at))
        and not any(recorded(stop.available_at) for stop in entry.stops)
        and not any(recorded(finding.available_at) for finding in entry.integrity_findings)
        and not (entry.excluded is not None and recorded(entry.excluded.at))
        and row is not None
        and _effective_rule(entry, program) is not None
    )


def _decision_arms_match(run: Run, control: str, treatment: str) -> bool:
    """Whether run-scope decision cells and their rosters match the registered comparison."""
    cells = tuple(
        cell
        for cell in run.cells
        if cell.identity.key.method_role == "decision"
        and cell.identity.key.estimand != "compliance"
        and (cell.identity.scope is None or cell.identity.scope.view in {"run", "switchback"})
    )
    if any(
        (cell.identity.key.treatment_group or cell.identity.key.group_id) != treatment
        or cell.identity.key.control_group not in (None, control)
        for cell in cells
    ):
        return False
    if run.metadata is None:
        return True
    for cell in cells:
        if cell.identity.key.control_group is not None:
            continue
        source = run.metadata.scope.by_source.get(cell.identity.source_snapshot_id)
        if source is not None and any(roster.control_group != control for roster in source.rosters):
            return False
    return True


def _derived_at(entry: _Entry, program: _Program, row: _RunRow) -> datetime:
    """The earliest ledger-admissible date for a decision derived from this run."""
    rule = _effective_rule(entry, program)
    if rule is None:
        raise ValueError("a derived decision requires an effective rule")
    dates = [row.pinned_at, rule[2]]
    if not entry.backfilled:
        dates.append(_declared_availability(entry))
    return max(dates)


def _derived_decision(
    experiment_id: str,
    entry: _Entry,
    program: _Program,
    row: _RunRow,
    run: Run,
    outcome: _DerivedOutcome,
    reason: str,
) -> TerminalDecision:
    """Build the ledger decision and evidence reference for the run's decision plan."""
    rule = _effective_rule(entry, program)
    if rule is None or run.decision_plan is None:
        raise ValueError("a derived decision requires a run decision plan and effective rule")
    available_at = _derived_at(entry, program, row)
    committed_at = run.committed_at
    evidence = DecisionEvidence(
        experiment_id=experiment_id,
        digest="sha256:" + run.decision_plan.registration_hash,
        occurred_at=committed_at,
        available_at=committed_at,
    )
    return TerminalDecision(
        outcome=outcome,
        rule_id=rule[0],
        rule_version=rule[1],
        occurred_at=available_at,
        available_at=available_at,
        reason=reason,
        evidence=(evidence,),
    )


type _RecordedEvent = TerminalDecision | ExperimentStop | IntegrityFinding | DeploymentEvent


def _ledger_events(
    entry: _Entry,
) -> tuple[
    tuple[TerminalDecision, ...],
    tuple[ExperimentStop, ...],
    tuple[IntegrityFinding, ...],
    tuple[DeploymentEvent, ...],
]:
    """The recorded decisions, stops, findings and deployments as ledger events."""
    decision = () if entry.decision is None else (entry.decision,)
    return (
        tuple(TerminalDecision.model_validate(row.model_dump()) for row in decision),
        tuple(ExperimentStop.model_validate(row.model_dump()) for row in entry.stops),
        tuple(
            IntegrityFinding.model_validate(row.model_dump()) for row in entry.integrity_findings
        ),
        tuple(DeploymentEvent.model_validate(row.model_dump()) for row in entry.deployments),
    )


def _recorded_events(entry: _Entry) -> tuple[_RecordedEvent, ...]:
    """The decision, then stops, findings and deployments, each in file order."""
    return tuple(event for events in _ledger_events(entry) for event in events)


def _timeline(experiment_id: str, entry: _Entry, program: _Program) -> _Timeline:
    """The experiment's recorded facts, with its exclusion as a stop."""
    available_at = _declared_availability(entry)
    rule = _effective_rule(entry, program)
    if rule is not None:
        available_at = max(available_at, rule[2])
    decisions, stops, findings, deployments = _ledger_events(entry)
    if entry.excluded is not None:
        at = entry.excluded.at
        stops += (ExperimentStop(occurred_at=at, available_at=at, reason=entry.excluded.reason),)
    return _Timeline(
        experiment_id=experiment_id,
        registered_at=entry.registered_at,
        registration_available_at=available_at,
        backfilled=entry.backfilled,
        decisions=decisions,
        stops=stops,
        integrity_findings=findings,
        deployments=deployments,
    )


def _portfolio_experiment(
    experiment_id: str,
    entry: _Entry,
    program: _Program,
    derived: tuple[TerminalDecision, str] | None = None,
) -> PortfolioExperiment:
    """The experiment as a roster entry; its callers refuse an experiment without a rule."""
    rule = _effective_rule(entry, program)
    if rule is None:
        message = f"experiment {experiment_id!r} has no decision rule"
        raise ValueError(message)
    timeline = dict(_timeline(experiment_id, entry, program))
    if derived is not None:
        timeline["decisions"] = (derived[0],)
        timeline["decision_derived_from"] = derived[1]
    return PortfolioExperiment(
        **timeline,
        intervention_class=program.intervention_class,
        rule_id=rule[0],
        rule_version=rule[1],
    )
