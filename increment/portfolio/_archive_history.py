"""Convert archive rows into the ledger's records; reads no store and refuses nothing."""

from __future__ import annotations

from typing import TYPE_CHECKING

from increment.portfolio.ledger import (
    DeploymentEvent,
    ExperimentStop,
    IntegrityFinding,
    PortfolioExperiment,
    TerminalDecision,
    _Timeline,
)

if TYPE_CHECKING:
    from datetime import datetime

    from increment.portfolio.archive import _Entry, _Program

type _RecordedEvent = TerminalDecision | ExperimentStop | IntegrityFinding | DeploymentEvent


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


def _ledger_events(
    entry: _Entry,
) -> tuple[
    tuple[TerminalDecision, ...],
    tuple[ExperimentStop, ...],
    tuple[IntegrityFinding, ...],
    tuple[DeploymentEvent, ...],
]:
    """The recorded decision, stops, integrity findings and deployments as ledger events."""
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
    """The decision, then stops, integrity findings and deployments, each in file order."""
    return tuple(event for events in _ledger_events(entry) for event in events)


def _timeline(experiment_id: str, entry: _Entry, program: _Program) -> _Timeline:
    """The experiment's recorded facts, with its exclusion as a stop.

    The registration counts as available once it was declared available and its
    decision rule was adopted.
    """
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
    experiment_id: str, entry: _Entry, program: _Program
) -> PortfolioExperiment:
    """The experiment as a roster entry; its callers refuse an experiment without a rule."""
    rule = _effective_rule(entry, program)
    if rule is None:
        message = f"experiment {experiment_id!r} has no decision rule"
        raise ValueError(message)
    return PortfolioExperiment(
        **dict(_timeline(experiment_id, entry, program)),
        intervention_class=program.intervention_class,
        rule_id=rule[0],
        rule_version=rule[1],
    )
