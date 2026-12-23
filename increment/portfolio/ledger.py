"""Report experiment declarations and observed launches without rereading evidence."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from typing import Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    StringConstraints,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError

from increment._pin_refusals import (
    INVALID_CHRONOLOGY,
    NEEDS_TIME_ZONE,
    on_or_after,
    on_or_before,
    utc_iso,
)
from increment.errors import InvalidRequestError, raiser, refusals

_REFUSALS = refusals(
    InvalidRequestError,
    {
        "portfolio.roster.duplicate_experiment": (
            "Experiment {experiment_id!r} appears twice in the eligible roster. Supply one entry."
        ),
        "portfolio.decision.conflicting_terminal": (
            "Experiment {experiment_id!r} has different terminal declarations at the cutoff."
            " Supply the designated declaration."
        ),
        "portfolio.decision.rule_mismatch": (
            "The terminal declaration for {experiment_id!r} uses rule {actual_rule!r},"
            " not its registered rule {registered_rule!r}."
        ),
        INVALID_CHRONOLOGY.code: INVALID_CHRONOLOGY,
        "portfolio.decision.evidence_unavailable_at_decision": (
            "Evidence {digest!r} for {experiment_id!r} was not available at the decision time."
            " Use the reference the decision actually relied on."
        ),
        "portfolio.decision.evidence_experiment_mismatch": (
            "Evidence for {evidence_experiment_id!r} cannot support a declaration for"
            " {experiment_id!r}. Supply evidence from the declared experiment."
        ),
        "portfolio.deployment.conflicting_history": (
            "A no-launch confirmation for {experiment_id!r} covers a date"
            " when a launch already occurred. Check the deployment records."
        ),
    },
)
_raise = raiser(_REFUSALS)


def _in_utc(value: datetime) -> datetime:
    return value.astimezone(UTC)


_Time = Annotated[AwareDatetime, AfterValidator(_in_utc)]
_Text = Annotated[str, StringConstraints(min_length=1)]
_Digest = Annotated[
    str, StringConstraints(min_length=71, max_length=71, pattern=r"sha256:[0-9a-f]{64}")
]
_Outcome = Literal["win", "loss", "inconclusive"]
_DecisionStatus = Literal["win", "loss", "inconclusive", "stopped", "missing"]
_DeploymentStatus = Literal["launched", "not_launched", "unknown"]


class _Record(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class _TimedEvent(_Record):
    occurred_at: _Time
    available_at: _Time


class DecisionEvidence(_TimedEvent):
    """Optional reference to material that was available to the decision maker."""

    experiment_id: _Text
    digest: _Digest
    family_id: _Text | None = None
    run_id: _Text | None = None

    @model_validator(mode="after")
    def _match_native_keys(self) -> Self:
        if (self.family_id is None) != (self.run_id is None):
            raise PydanticCustomError(
                "native_reference_pair", "Supply both the family ID and run ID, or neither"
            )
        return self


def _evidence_key(reference: DecisionEvidence) -> tuple[datetime, datetime, str, str, str, str]:
    return (
        reference.occurred_at,
        reference.available_at,
        reference.digest,
        reference.experiment_id,
        reference.family_id or "",
        reference.run_id or "",
    )


class TerminalDecision(_TimedEvent):
    """The experiment's original final declaration under its registered rule."""

    rule_id: _Text
    rule_version: _Text
    outcome: _Outcome
    evidence: tuple[DecisionEvidence, ...] = ()
    reason: _Text | None = None
    validation_link: _Text | None = None

    @field_validator("evidence")
    @classmethod
    def _order_evidence(cls, values: tuple[DecisionEvidence, ...]) -> tuple[DecisionEvidence, ...]:
        return tuple(sorted(set(values), key=_evidence_key))


class ExperimentStop(_TimedEvent):
    """A recorded stop, separate from a final declaration."""

    reason: _Text


class IntegrityFinding(_TimedEvent):
    """A recorded integrity failure with its own first availability time."""

    reason: _Text


class DeploymentEvent(_TimedEvent):
    """An observed launch or a confirmation of no launch through ``occurred_at``."""

    launched: bool


class _RegistrationFact(_Record):
    experiment_id: _Text
    intervention_class: _Text
    registered_at: _Time
    registration_available_at: _Time
    rule_id: _Text
    rule_version: _Text
    # Registered after its results: facts before the registration are not refused.
    backfilled: bool = False


class PortfolioExperiment(_RegistrationFact):
    """One experiment in the eligible roster, with its archived observations."""

    decisions: tuple[TerminalDecision, ...] = ()
    decision_derived_from: _Text | None = None
    stops: tuple[ExperimentStop, ...] = ()
    integrity_findings: tuple[IntegrityFinding, ...] = ()
    deployments: tuple[DeploymentEvent, ...] = ()

    @model_validator(mode="after")
    def _derived_decision_is_unique(self) -> Self:
        if self.decision_derived_from is not None and len(self.decisions) != 1:
            raise PydanticCustomError(
                "derived_decision_count",
                "A derived decision source requires exactly one decision",
            )
        return self


class DecisionRow(_RegistrationFact):
    """What was declared and observed for one experiment by the cutoff."""

    status: _DecisionStatus
    reason: str | None
    decision: TerminalDecision | None
    decision_derived_from: str | None = None
    stop: ExperimentStop | None
    integrity_finding: IntegrityFinding | None
    deployment_status: _DeploymentStatus
    deployment: DeploymentEvent | None


class DecisionSummary(_Record):
    """Declared-win fractions and separate deployment counts for the eligible roster."""

    as_of: _Time
    rows: tuple[DecisionRow, ...]
    n_win: int
    n_loss: int
    n_inconclusive: int
    n_stopped: int
    n_missing: int
    n_launched: int
    n_not_launched: int
    n_launch_unknown: int
    observed_win_fraction: float | None
    observed_win_fraction_reason: Literal["no_eligible_experiments"] | None
    completed_win_fraction: float | None
    completed_win_fraction_reason: Literal["no_completed_experiments"] | None

    @property
    def n_eligible(self) -> int:
        """Number of eligible experiments known by the cutoff."""
        return len(self.rows)

    @property
    def n_completed(self) -> int:
        """Number of experiments with a published terminal declaration."""
        return self.n_win + self.n_loss + self.n_inconclusive


# A roster entry's fields that are not part of its timeline.
_NOT_TIMELINE_FIELDS = frozenset(
    {"intervention_class", "rule_id", "rule_version", "decision_derived_from"}
)


class _Timeline(_Record):
    """An experiment's registration and recorded facts, without its class and decision rule."""

    experiment_id: _Text
    registered_at: _Time
    registration_available_at: _Time
    backfilled: bool = False
    decisions: tuple[TerminalDecision, ...] = ()
    stops: tuple[ExperimentStop, ...] = ()
    integrity_findings: tuple[IntegrityFinding, ...] = ()
    deployments: tuple[DeploymentEvent, ...] = ()


def _timeline_of(entry: PortfolioExperiment) -> _Timeline:
    return _Timeline(**{name: value for name, value in entry if name not in _NOT_TIMELINE_FIELDS})


def _registered_by(entry: _Timeline | PortfolioExperiment, cutoff: datetime) -> bool:
    """Whether a cutoff sees the experiment: its registration was available by then."""
    return entry.registration_available_at <= cutoff


def _check_registration(
    *, experiment_id: str, registered_at: datetime, registration_available_at: datetime
) -> None:
    if registered_at > registration_available_at:
        _raise(
            INVALID_CHRONOLOGY.code,
            event="registration",
            occurred_at=utc_iso(registered_at),
            experiment_id=experiment_id,
            limit=on_or_before(registration_available_at, "when the registration became available"),
        )


def _check_event(
    event: _TimedEvent,
    *,
    experiment_id: str,
    registered_at: datetime,
    kind: str,
    backfilled: bool,
) -> None:
    """Refuse an event before the registration, unless backfilled, or available before it occurred."""
    if event.occurred_at < registered_at and not backfilled:
        limit = on_or_after(registered_at, "when the experiment was registered")
    elif event.occurred_at > event.available_at:
        limit = on_or_before(event.available_at, "when it became available")
    else:
        return
    _raise(
        INVALID_CHRONOLOGY.code,
        event=kind,
        occurred_at=utc_iso(event.occurred_at),
        experiment_id=experiment_id,
        limit=limit,
    )


def _check_decision_time(
    decision: TerminalDecision, *, experiment_id: str, registration_available_at: datetime
) -> None:
    if decision.occurred_at < registration_available_at:
        _raise(
            INVALID_CHRONOLOGY.code,
            event="decision",
            occurred_at=utc_iso(decision.occurred_at),
            experiment_id=experiment_id,
            limit=on_or_after(registration_available_at, "when the registration became available"),
        )


def _check_claim(
    decision: TerminalDecision, *, experiment_id: str, registered_rule: tuple[str, str]
) -> None:
    """Refuse a decision under another rule or citing evidence it could not have used."""
    actual_rule = (decision.rule_id, decision.rule_version)
    if actual_rule != registered_rule:
        _raise(
            "portfolio.decision.rule_mismatch",
            experiment_id=experiment_id,
            registered_rule=registered_rule,
            actual_rule=actual_rule,
        )
    for reference in decision.evidence:
        if reference.experiment_id != experiment_id:
            _raise(
                "portfolio.decision.evidence_experiment_mismatch",
                experiment_id=experiment_id,
                evidence_experiment_id=reference.experiment_id,
            )
        if not reference.occurred_at <= reference.available_at <= decision.occurred_at:
            _raise(
                "portfolio.decision.evidence_unavailable_at_decision",
                experiment_id=experiment_id,
                digest=reference.digest,
            )


def _check_launches(
    launch: DeploymentEvent | None, confirmation: DeploymentEvent | None, experiment_id: str
) -> None:
    """Refuse a no-launch confirmation at or after the earliest launch."""
    if (
        launch is not None
        and confirmation is not None
        and confirmation.occurred_at >= launch.occurred_at
    ):
        _raise("portfolio.deployment.conflicting_history", experiment_id=experiment_id)


def _check_timeline(timeline: _Timeline) -> None:
    """Refuse every fact ``summarize_decisions`` would refuse at some cutoff, rule aside."""
    experiment_id = timeline.experiment_id
    _check_registration(
        experiment_id=experiment_id,
        registered_at=timeline.registered_at,
        registration_available_at=timeline.registration_available_at,
    )
    labeled: tuple[tuple[str, tuple[_TimedEvent, ...]], ...] = (
        ("decision", timeline.decisions),
        ("stop", timeline.stops),
        ("integrity finding", timeline.integrity_findings),
        ("deployment", timeline.deployments),
    )
    for kind, events in labeled:
        for event in events:
            _check_event(
                event,
                experiment_id=experiment_id,
                registered_at=timeline.registered_at,
                kind=kind,
                backfilled=timeline.backfilled,
            )
    if not timeline.backfilled:
        for decision in timeline.decisions:
            _check_decision_time(
                decision,
                experiment_id=experiment_id,
                registration_available_at=timeline.registration_available_at,
            )
    launches = [event for event in timeline.deployments if event.launched]
    confirmations = [event for event in timeline.deployments if not event.launched]
    _check_launches(
        min(launches, key=_occurred_at) if launches else None,
        max(confirmations, key=_occurred_at) if confirmations else None,
        experiment_id,
    )


def _occurred_at(event: _TimedEvent) -> datetime:
    return event.occurred_at


def _check_experiment(entry: PortfolioExperiment) -> None:
    """Check each decision's rule and evidence, then the experiment's timeline."""
    for decision in entry.decisions:
        _check_claim(
            decision,
            experiment_id=entry.experiment_id,
            registered_rule=(entry.rule_id, entry.rule_version),
        )
    _check_timeline(_timeline_of(entry))


def _visible[T: _TimedEvent](
    events: Iterable[T], entry: _Timeline | PortfolioExperiment, cutoff: datetime, kind: str
) -> Iterator[T]:
    for event in events:
        if event.available_at > cutoff:
            continue
        _check_event(
            event,
            experiment_id=entry.experiment_id,
            registered_at=entry.registered_at,
            kind=kind,
            backfilled=entry.backfilled,
        )
        yield event


def _terminal(entry: PortfolioExperiment, cutoff: datetime) -> TerminalDecision | None:
    decision = None
    for event in _visible(entry.decisions, entry, cutoff, "decision"):
        if decision is not None and decision != event:
            _raise("portfolio.decision.conflicting_terminal", experiment_id=entry.experiment_id)
        decision = event
    if decision is None:
        return None
    if not entry.backfilled:
        _check_decision_time(
            decision,
            experiment_id=entry.experiment_id,
            registration_available_at=entry.registration_available_at,
        )
    _check_claim(
        decision,
        experiment_id=entry.experiment_id,
        registered_rule=(entry.rule_id, entry.rule_version),
    )
    return decision


def deployment_status(
    timeline: _Timeline | PortfolioExperiment, cutoff: datetime
) -> tuple[_DeploymentStatus, DeploymentEvent | None]:
    """The launch status at ``cutoff`` and the fact it rests on; needs no decision rule.

    The fact is the earliest launch, else the latest no-launch confirmation of any age,
    which makes the status ``not_launched`` only when it reaches ``cutoff``.
    """
    launch = confirmation = None
    for event in _visible(timeline.deployments, timeline, cutoff, "deployment"):
        if event.launched:
            if launch is None or (event.occurred_at, event.available_at) < (
                launch.occurred_at,
                launch.available_at,
            ):
                launch = event
        elif (
            confirmation is None
            or event.occurred_at > confirmation.occurred_at
            or (
                event.occurred_at == confirmation.occurred_at
                and event.available_at < confirmation.available_at
            )
        ):
            confirmation = event
    _check_launches(launch, confirmation, timeline.experiment_id)
    if launch is not None:
        return "launched", launch
    if confirmation is not None and confirmation.occurred_at == cutoff:
        return "not_launched", confirmation
    return "unknown", confirmation


def _row(entry: PortfolioExperiment, cutoff: datetime) -> DecisionRow:
    decision = _terminal(entry, cutoff)
    stop = min(
        _visible(entry.stops, entry, cutoff, "stop"),
        key=lambda event: (event.occurred_at, event.available_at, event.reason),
        default=None,
    )
    finding = min(
        _visible(entry.integrity_findings, entry, cutoff, "integrity finding"),
        key=lambda event: (event.available_at, event.occurred_at, event.reason),
        default=None,
    )
    status: _DecisionStatus
    if decision is not None:
        status, reason = decision.outcome, decision.reason
    elif stop is not None:
        status, reason = "stopped", stop.reason
    else:
        status, reason = "missing", "decision_not_recorded"
    launch_status, deployment = deployment_status(entry, cutoff)
    return DecisionRow(
        experiment_id=entry.experiment_id,
        intervention_class=entry.intervention_class,
        registered_at=entry.registered_at,
        registration_available_at=entry.registration_available_at,
        rule_id=entry.rule_id,
        rule_version=entry.rule_version,
        backfilled=entry.backfilled,
        decision_derived_from=(entry.decision_derived_from if decision is not None else None),
        status=status,
        reason=reason,
        decision=decision,
        stop=stop,
        integrity_finding=finding,
        deployment_status=launch_status,
        deployment=deployment,
    )


def summarize_decisions(
    roster: Iterable[PortfolioExperiment], *, as_of: datetime
) -> DecisionSummary:
    """Count declared winners and observed launches by an inclusive cutoff.

    Args:
        roster: The organization's complete, eligible experiment roster. An entry with
            ``backfilled=True`` may hold facts from before its registration; it is still
            counted only from its registration on.
        as_of: Cutoff with a time zone. Later observations are excluded.

    Returns:
        DecisionSummary: One row per visible experiment, with separate decision and launch counts.
    """
    if as_of.tzinfo is None or as_of.utcoffset() is None:
        _raise(
            INVALID_CHRONOLOGY.code,
            event="cutoff",
            occurred_at=as_of.isoformat(),
            experiment_id="the report",
            limit=NEEDS_TIME_ZONE,
        )
    cutoff = _in_utc(as_of)
    by_id: dict[str, DecisionRow] = {}
    for entry in roster:
        if not _registered_by(entry, cutoff):
            continue
        _check_registration(
            experiment_id=entry.experiment_id,
            registered_at=entry.registered_at,
            registration_available_at=entry.registration_available_at,
        )
        if entry.experiment_id in by_id:
            _raise("portfolio.roster.duplicate_experiment", experiment_id=entry.experiment_id)
        by_id[entry.experiment_id] = _row(entry, cutoff)
    rows = tuple(by_id[key] for key in sorted(by_id))
    counts = Counter(row.status for row in rows)
    deployments = Counter(row.deployment_status for row in rows)
    completed = counts["win"] + counts["loss"] + counts["inconclusive"]
    return DecisionSummary(
        as_of=cutoff,
        rows=rows,
        n_win=counts["win"],
        n_loss=counts["loss"],
        n_inconclusive=counts["inconclusive"],
        n_stopped=counts["stopped"],
        n_missing=counts["missing"],
        n_launched=deployments["launched"],
        n_not_launched=deployments["not_launched"],
        n_launch_unknown=deployments["unknown"],
        observed_win_fraction=counts["win"] / len(rows) if rows else None,
        observed_win_fraction_reason=None if rows else "no_eligible_experiments",
        completed_win_fraction=counts["win"] / completed if completed else None,
        completed_win_fraction_reason=None if completed else "no_completed_experiments",
    )
