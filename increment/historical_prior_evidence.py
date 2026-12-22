"""Validate archived native runs for prospective prior evaluation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal

from increment._pin_refusals import INVALID_CHRONOLOGY, RUN_MISMATCH, on_or_after, utc_iso
from increment._replication_evidence import (
    _DEPENDENT,
    _IDENTITY,
    _SELECTION,
    _TARGET,
    _UNSUPPORTED,
    EvidenceReason,
    Member,
    Replication,
    ReplicationSet,
    Scale,
    _check_protocol,
    _declaration_context,
    _method_label,
    capture,
    is_unadjusted_decision,
    select_declared,
)
from increment.errors import CapabilityError, InvalidRequestError, RefusalSpec, refuse
from increment.result_envelope import AnalysisEnvelope
from increment.synthesis import _integrity_qualifications

if TYPE_CHECKING:
    from increment.store.types import Run

_Phase = Literal["training", "holdout", "target"]
_CHRONOLOGY = RefusalSpec(
    "portfolio.historical_prior.chronology",
    InvalidRequestError,
    template="Historical evidence for {experiment_id} violates the declared timing: {reason}.",
)
_ROLE_LABELS = {"decision": "decision", "sensitivity": "sensitivity analysis"}


def _render_working_likelihood(
    *,
    experiment_id: str,
    run_method: str,
    method_role: str,
    profile: str | None = None,
    scale: str | None = None,
    n_control: int | None = None,
    n_treat: int | None = None,
    sampling_basis_declared: bool | None = None,
) -> str:
    role = _ROLE_LABELS.get(method_role, method_role)
    return (
        f"The reported effect for {experiment_id} does not match a checked sampling design"
        f" (its estimator is {_method_label(run_method)}, used as a {role})."
    )


_WORKING_LIKELIHOOD = RefusalSpec(
    "portfolio.historical_prior.sampling_profile_unsupported",
    CapabilityError,
    render=_render_working_likelihood,
)
_PROFILE = "historical_independent_difference_400_v1"


def _check_one_look(member: Member) -> None:
    """A learned prior takes only experiments read once, at their planned end."""
    _check_protocol(member)
    if not member.fixed_terminal:
        refuse(_UNSUPPORTED, experiment_id=member.experiment_id, reason="requires one fixed look")


def _aware(value: datetime | None, experiment_id: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        refuse(_CHRONOLOGY, experiment_id=experiment_id, reason="missing time or time zone")
    return value.astimezone(UTC)


def _comparison(member: Member) -> tuple[str | None, ...]:
    return (
        member.intervention_class,
        member.comparator,
        member.metric_definition,
        member.metric_unit,
        member.observation_window,
        member.randomization_unit,
    )


@dataclass(frozen=True, slots=True)
class Cohort:
    """A preregistered set of comparable experiments and its registration time."""

    roster: ReplicationSet
    registered_at: datetime


@dataclass(frozen=True, slots=True)
class SamplingBasis:
    """A pre-enrollment basis for the equal-variance Gaussian outcome law."""

    declared_at: datetime
    rationale: str


@dataclass(frozen=True, slots=True)
class History:
    """Separate training, validation, and target experiments in time."""

    training: Cohort
    holdout: Cohort
    target: Member
    cutoff: datetime
    frozen_at: datetime
    sampling_basis: SamplingBasis | None = None

    def __post_init__(self) -> None:
        target = self.target
        _check_one_look(target)
        if not target.intervention_class:
            refuse(
                _TARGET, experiment_id=target.experiment_id, reason="no intervention class declared"
            )
        freeze = _aware(self.frozen_at, target.experiment_id)
        cutoff = _aware(self.cutoff, target.experiment_id)
        if cutoff > freeze:
            refuse(_CHRONOLOGY, experiment_id=target.experiment_id, reason="cutoff after freeze")
        target_enrollment = _aware(target.enrollment_start, target.experiment_id)
        basis = self.sampling_basis
        declared = _aware(basis.declared_at, target.experiment_id) if basis is not None else None
        _check_basis_time(declared, target_enrollment, target.experiment_id)
        if target_enrollment <= freeze:
            refuse(
                _CHRONOLOGY,
                experiment_id=target.experiment_id,
                reason="target begins before freeze",
            )
        experiments = {target.experiment_id}
        groups = {target.independence_group}
        for phase, cohort in (("training", self.training), ("holdout", self.holdout)):
            roster = cohort.roster
            if roster.selection != "outcome_independent":
                refuse(_SELECTION, selection=roster.selection)
            if roster.dependence != "independent":
                refuse(_DEPENDENT, experiment_id=phase, reason=roster.dependence)
            if roster.scale != self.training.roster.scale or (
                roster.target_settings != self.training.roster.target_settings
            ):
                refuse(_TARGET, experiment_id=phase, reason="different effect scale or population")
            registered = _aware(cohort.registered_at, phase)
            for member in roster.members:
                eid = member.experiment_id
                _check_one_look(member)
                if eid in experiments:
                    refuse(_IDENTITY, experiment_id=eid, reason="experiment appears more than once")
                if member.independence_group in groups:
                    refuse(_DEPENDENT, experiment_id=eid, reason="shared independence group")
                if not member.intervention_class or _comparison(member) != _comparison(target):
                    refuse(
                        _TARGET,
                        experiment_id=eid,
                        reason="different intervention class or comparison",
                    )
                enrollment = _aware(member.enrollment_start, eid)
                _check_basis_time(declared, enrollment, eid)
                if registered > enrollment or (
                    enrollment > cutoff if phase == "training" else enrollment <= freeze
                ):
                    refuse(
                        _CHRONOLOGY,
                        experiment_id=eid,
                        reason="enrollment outside the registered phase",
                    )
                experiments.add(eid)
                groups.add(member.independence_group)


def _check_basis_time(declared: datetime | None, enrollment: datetime, experiment_id: str) -> None:
    if declared is not None and declared > enrollment:
        refuse(
            _CHRONOLOGY,
            experiment_id=experiment_id,
            reason="sampling basis declared after enrollment",
        )


@dataclass(frozen=True, slots=True)
class PinnedRun:
    """A saved run, its independently archived hash, and when it became available."""

    run: Run
    expected_manifest: str
    available_at: datetime
    replay: Replication | None = None


@dataclass(frozen=True, slots=True)
class _Admission:
    member: Member
    record: Replication | None = None
    reason: EvidenceReason | None = None


def check_receipt_time(member: Member, available_at: datetime) -> None:
    """Check that a receipt uses the availability time declared by its member."""
    eid = member.experiment_id
    available = _aware(available_at, eid)
    if (
        member.evidence_available_at is not None
        and _aware(member.evidence_available_at, eid) != available
    ):
        refuse(
            _CHRONOLOGY,
            experiment_id=eid,
            reason="evidence_available_at differs from the archive pin",
        )


def phase_roster(
    history: History,
    phase: Literal["training", "holdout", "target"],
    *,
    qualification_at: datetime | None = None,
    update_at: datetime | None = None,
) -> tuple[tuple[Member, ...], datetime]:
    """Return a phase's registered members and inclusive receipt deadline."""
    target = history.target
    if phase == "training":
        return history.training.roster.members, _aware(history.cutoff, target.experiment_id)
    evaluated = _aware(qualification_at, target.experiment_id)
    freeze = _aware(history.frozen_at, target.experiment_id)
    if not freeze < evaluated < _aware(target.enrollment_start, target.experiment_id):
        refuse(
            _CHRONOLOGY,
            experiment_id=target.experiment_id,
            reason="qualification not between freeze and target",
        )
    if phase == "holdout":
        return history.holdout.roster.members, evaluated
    return (target,), _aware(update_at, target.experiment_id)


def _check_pinned_run(member: Member, receipt: PinnedRun, deadline: datetime) -> None:
    eid, run = member.experiment_id, receipt.run
    if run.experiment_id != eid or run.manifest_hash != receipt.expected_manifest:
        refuse(
            RUN_MISMATCH, experiment_id=eid, reason="the saved run does not match the archive pin"
        )
    available = _aware(receipt.available_at, eid)
    if _aware(run.captured_at, eid) < _aware(member.enrollment_start, eid):
        refuse(_CHRONOLOGY, experiment_id=eid, reason="run captured before enrollment began")
    committed = _aware(run.committed_at, eid)
    if available < committed:
        refuse(
            INVALID_CHRONOLOGY,
            event="archive availability",
            occurred_at=utc_iso(available),
            experiment_id=eid,
            limit=on_or_after(committed, "when the run was saved"),
        )
    if available > deadline:
        refuse(
            _CHRONOLOGY,
            experiment_id=eid,
            reason=f"available at {utc_iso(available)}, after the phase deadline {utc_iso(deadline)}",
        )
    check_receipt_time(member, available)


def _matches_sampling_profile(record: Replication, basis: SamplingBasis | None) -> bool:
    member = record.member
    nc, nt = record.n_control, record.n_treat
    check = record.integrity
    binding = record.binding
    return (
        binding is not None
        and is_unadjusted_decision(binding.identity)
        and basis is not None
        and bool(basis.rationale.strip())
        and record.scale == "difference"
        and member.finite_variance is True
        and member.planned_n_control == member.planned_n_treat == 200
        and nc is not None
        and nt is not None
        and nc + nt == 400
        and 160 <= min(nc, nt)
        and check is not None
        and check.expected == {member.control: 0.5, member.treatment: 0.5}
    )


def _admit_record(
    member: Member, receipt: PinnedRun, scale: Scale, basis: SamplingBasis | None
) -> _Admission:
    run = receipt.run
    envelope = AnalysisEnvelope(run.cells, run.metadata)
    # A learned prior takes only means.
    select_declared(member, envelope, means_only=True)
    record = capture(member, envelope, scale=scale)
    if record.monitored:
        refuse(_UNSUPPORTED, **_declaration_context(member, "monitored_run", None))
    if receipt.replay is not None and receipt.replay.to_json() != record.to_json():
        refuse(
            _IDENTITY,
            experiment_id=member.experiment_id,
            reason="archive pair differs from native run",
        )
    if record.reason is not None:
        return _Admission(member, reason=record.reason)
    reasons = _integrity_qualifications((record,))
    if reasons:
        return _Admission(member, reason=reasons[0])
    binding, check = record.binding, record.integrity
    assert binding is not None
    if (
        check is None
        or binding.assigned_roster.source != "declared_allocation"
        or not binding.assigned_roster.complete
        or not check.expected
        or check.randomization_grain != "unit"
        or check.context.get("allocation_scheme") != "independent"
        or check.observed != {member.control: record.n_control, member.treatment: record.n_treat}
        or check.context.get("unassigned_units", 0)
        or check.context.get("mixed_assignment_units", 0)
    ):
        return _Admission(
            member,
            reason=EvidenceReason(
                code="synthesis.unsupported_evidence",
                context={
                    "experiment_id": member.experiment_id,
                    "reason": "complete independent assigned counts are required",
                },
            ),
        )
    cell = next(cell for cell in run.cells if cell.identity == binding.identity)
    posterior, retained = cell.components["posterior"]
    if posterior.state != "unavailable" or retained is not None:
        return _Admission(
            member,
            reason=EvidenceReason(
                code="synthesis.unsupported_evidence",
                context={
                    "experiment_id": member.experiment_id,
                    "reason": "terminal evidence contains a posterior",
                },
            ),
        )
    if not _matches_sampling_profile(record, basis):
        return _Admission(
            member,
            reason=EvidenceReason(
                code=_WORKING_LIKELIHOOD.code,
                context={
                    "experiment_id": member.experiment_id,
                    "run_method": binding.identity.estimator_id,
                    "method_role": binding.identity.key.method_role,
                    "profile": _PROFILE,
                    "scale": record.scale,
                    "n_control": record.n_control,
                    "n_treat": record.n_treat,
                    "sampling_basis_declared": basis is not None and bool(basis.rationale.strip()),
                },
            ),
        )
    return _Admission(member, record=record)


def capture_phase(
    history: History,
    phase: Literal["training", "holdout", "target"],
    receipts: Mapping[str, PinnedRun],
    *,
    qualification_at: datetime | None = None,
    update_at: datetime | None = None,
) -> tuple[_Admission, ...]:
    """Validate due phase receipts after the roster has been checked without outcomes."""
    members, deadline = phase_roster(
        history, phase, qualification_at=qualification_at, update_at=update_at
    )
    extra = receipts.keys() - {member.experiment_id for member in members}
    if extra:
        refuse(_IDENTITY, experiment_id=min(extra), reason="not registered for this phase")
    for member in members:
        if (receipt := receipts.get(member.experiment_id)) is not None:
            _check_pinned_run(member, receipt, deadline)
    return tuple(
        _admit_record(member, receipt, history.training.roster.scale, history.sampling_basis)
        if (receipt := receipts.get(member.experiment_id)) is not None
        else _Admission(
            member,
            reason=EvidenceReason(
                code="synthesis.incomplete_roster",
                context={"experiment_ids": (member.experiment_id,)},
            ),
        )
        for member in members
    )
