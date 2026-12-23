"""Freeze comparable terminal sampling evidence without reopening a source."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC
from fractions import Fraction
from math import isfinite, sqrt
from typing import TYPE_CHECKING, Annotated, Final, Literal, Self, cast

from pydantic import (
    AwareDatetime,
    Field,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

from increment._canonical import canonical_json_bytes, canonical_json_loads
from increment.declarations import (
    IntegrityResult,
    Method,
    PopulationRoster,
    _ReadoutModel,
    thaw,
)
from increment.errors import (
    CapabilityError,
    CodedError,
    InvalidRequestError,
    RefusalSpec,
    WireFormatError,
    refuse,
)
from increment.estimation.advisory import ReadoutAdvisory
from increment.estimation.armstats import ArmStats, welch_satterthwaite_df
from increment.estimation.cuped.scalar import fit_cuped
from increment.estimation.diagnostics import (
    COVARIATE_BALANCE_ALPHA,
    COVARIATE_IMBALANCE,
    covariate_balance,
    null_nonfinite,
)
from increment.estimation.engine import fixed_log_lift
from increment.estimation.percent_effects import corrected_log_ratio
from increment.estimation.percent_effects import relative_variances as recovered_variances
from increment.kernel.contracts import (
    CellIdentity,
    contract_hash,
    method_estimator_id,
    scalar_cuped_config_hash,
)
from increment.semantics.models import CupedCovariate, CupedCovariateBinding
from increment.semantics.sequential import ScalarMeanModel

if TYPE_CHECKING:
    from increment.estimation.readout_types import CellRecord, ReadoutMetadata, SourceReadoutScope
    from increment.estimation.results import LiftEstimate
    from increment.result_envelope import AnalysisEnvelope, ResultCell
    from increment.sequential_state import SequentialArmState, SequentialCheckpoint

Scale = Literal["difference", "percent"]
Reference = Literal["normal", "t"]
Model = Literal["common", "exchangeable"]
_Text = Annotated[str, Field(min_length=1)]
_Count = Annotated[int, Field(ge=0, strict=True)]

# Declaration refusals name one of these reasons; each maps to its phrase and
# the route forward, so the context keys stay fixed.
_DECLARATION_REASONS: Mapping[str, tuple[str, str]] = {
    "declared_method_not_in_run": (
        "the run has no estimate made with the declared method",
        "Bind the declared method to the metric (for an unadjusted declaration, or add "
        "Method.unadjusted() as a sensitivity method) and rerun; in an archive, remove_run any "
        "recorded run, then add_run.",
    ),
    "recorded_before_cuped_hash_format": (
        "the CUPED estimate was saved by an earlier release whose record cannot confirm "
        "the declared covariate",
        "Rerun the experiment with this release; in an archive, remove_run any recorded run, "
        "then add_run.",
    ),
    "covariate_not_named": (
        "the run's CUPED estimate does not name its covariate",
        "Name the covariate in the metric's CUPED method (a measure binding with "
        "missing='zero' replaces n_pre_periods; for a moments file, analyze the data it was "
        "exported from), rerun, and declare that method if it is not declared yet: "
        "Member(method=...), or register(experiment, replace=True) for an archive experiment "
        "that has had no run. An archive experiment declared unadjusted that has had a run "
        "keeps that declaration: rerun with Method.unadjusted() as a sensitivity method "
        "instead, or register the rerun under a new experiment ID and leave this ID out of "
        "sets with experiments=. In an archive, remove_run any recorded run, then add_run.",
    ),
    "method_not_combinable": (
        "this method cannot be combined across experiments",
        "Declare Method.unadjusted(), or scalar CUPED with a named covariate.",
    ),
    "no_supported_comparison": (
        "no estimate for this metric is a whole-window mean of the assigned population",
        "A ratio metric, a clustered analysis, an outcome capped at a percentile, or a "
        "triggered population cannot be combined, and a learned prior takes only uncapped "
        "means. An outcome capped at a fixed value, Winsorization(upper_value=...) or "
        "lower_value=..., can be combined. Where the metric is a mean or a conversion, "
        "rerun it unadjusted or with scalar CUPED on a named covariate, and declare that "
        "method; otherwise leave the metric out of the synthesis. In an archive, register "
        "the experiment again with methods={} before its first run.",
    ),
    "monitored_run": (
        "the run was checked repeatedly as it ran, and a learned prior uses only runs "
        "read once at their planned end",
        "Leave the experiment out of the prior's history, or pin a run analyzed at one fixed look.",
    ),
    "no_cell_for_member": (
        "the run has no estimate for this metric and treatment",
        "Capture from a run of this experiment that analyzed this metric for this treatment; "
        "in an archive, remove_run any recorded run, then add_run that run.",
    ),
    "several_cells_match": (
        "more than one estimate matches the declared method",
        "Keep one such method in the run.",
    ),
    "several_reference_decision_cells": (
        "the run has more than one whole-window decision estimate for this metric",
        "Keep one such method in the run.",
    ),
}
_METHOD_LABELS = {
    "randomized.unadjusted": "unadjusted",
    "randomized.cuped": "CUPED",
    "randomized.cuped_multicovariate": "multicovariate CUPED",
}


def _method_label(estimator_id: str | None, covariate: str | None = None) -> str:
    label = _METHOD_LABELS.get(estimator_id or "", estimator_id or "an unrecognized method")
    return label if covariate is None else f"{label} on {covariate}"


def _declaration_text(
    lead: str,
    reason: str,
    metric: str | None,
    declared: str | None,
    covariate: str | None,
    run_method: str | None,
) -> str:
    """Render a declaration reason with its route, or any other reason as given."""
    if reason not in _DECLARATION_REASONS:
        return f"{lead}: {reason}."
    phrase, route = _DECLARATION_REASONS[reason]
    run = "" if run_method is None else f"; the run decided with {_method_label(run_method)}"
    method = _method_label(declared, covariate)
    return f"{lead} for {metric}: {phrase} (declared {method}{run}). {route}"


def _render_identity(
    *,
    experiment_id: str,
    reason: str,
    metric: str | None = None,
    declared: str | None = None,
    covariate: str | None = None,
    run_method: str | None = None,
) -> str:
    lead = f"Cannot bind replication {experiment_id}"
    return _declaration_text(lead, reason, metric, declared, covariate, run_method)


def _render_target(
    *,
    experiment_id: str,
    reason: str,
    metric: str | None = None,
    declared: str | None = None,
    covariate: str | None = None,
    run_method: str | None = None,
    model: str | None = None,
    field: str | None = None,
    caps: tuple[tuple[str, float | None, float | None], ...] | None = None,
) -> str:
    del model, field  # a table row's position, kept in context only
    lead = f"Replication {experiment_id} does not match the declared comparison"
    if caps is not None:
        held = "; ".join(f"{eid} {_held(lower, upper)}" for eid, lower, upper in caps)
        return (
            f"{lead}: {reason} ({held}). The caps are part of what is averaged: combine "
            "experiments whose outcome is capped at the same fixed values, choosing them "
            "with experiments= when reading an archive, and rerun the others with those caps "
            "or leave them out of the set. A summary-table row counts as not capped."
        )
    return _declaration_text(lead, reason, metric, declared, covariate, run_method)


def _held(lower: float | None, upper: float | None) -> str:
    if lower is None:
        return "is not capped" if upper is None else f"is capped at {upper:g}"
    if upper is None:
        return f"is held at or above {lower:g}"
    return f"is held between {lower:g} and {upper:g}"


def _render_unsupported(
    *,
    experiment_id: str,
    reason: str,
    metric: str | None = None,
    declared: str | None = None,
    covariate: str | None = None,
    run_method: str | None = None,
) -> str:
    lead = f"Replication {experiment_id} is not a supported terminal comparison"
    return _declaration_text(lead, reason, metric, declared, covariate, run_method)


_IDENTITY = RefusalSpec("synthesis.identity_conflict", InvalidRequestError, render=_render_identity)
_TARGET = RefusalSpec("synthesis.target_mismatch", InvalidRequestError, render=_render_target)
_DEPENDENT = RefusalSpec(
    "synthesis.dependent",
    CapabilityError,
    template="Independent replication is not established for {experiment_id}: {reason}.",
)
_SELECTION = RefusalSpec(
    "synthesis.outcome_selected",
    CapabilityError,
    template="Choose the replication roster without using results; selection is {selection}.",
)
_UNSUPPORTED = RefusalSpec(
    "synthesis.unsupported_evidence", CapabilityError, render=_render_unsupported
)
_PAIR = RefusalSpec(
    "synthesis.invalid_sampling_pair",
    InvalidRequestError,
    template="Invalid {scale} sampling evidence for {experiment_id}: {reason}.",
)
_WIRE = RefusalSpec(
    "synthesis.invalid_wire",
    WireFormatError,
    template="Cannot read the saved {record}: {reason}.",
)


class _WireRecord(_ReadoutModel):
    schema_version: Literal[1] = 1

    def to_json(self) -> str:
        """Encode this record as canonical JSON."""
        return canonical_json_bytes(self.model_dump(mode="json")).decode()

    @classmethod
    def from_json(cls, payload: str) -> Self:
        """Read and validate a saved version-one record."""
        try:
            value = canonical_json_loads(payload)
            if not isinstance(value, Mapping) or type(value.get("schema_version")) is not int:
                refuse(_WIRE, record=cls.__name__, reason="missing or invalid schema_version")
            return cls.model_validate_json(canonical_json_bytes(value), strict=True)
        except (CapabilityError, InvalidRequestError) as exc:
            if exc.code.startswith("synthesis."):
                raise
            refuse(_WIRE, record=cls.__name__, reason=exc.code)
        except (TypeError, ValueError) as exc:
            if isinstance(exc, WireFormatError):
                raise
            reason = exc.errors()[0]["type"] if isinstance(exc, ValidationError) else str(exc)
            refuse(_WIRE, record=cls.__name__, reason=reason)


class DeclaredMethod(_ReadoutModel):
    """A scalar CUPED method declared for synthesis, named by its covariate."""

    variance_reduction: Literal["cuped"]
    covariate: CupedCovariateBinding | CupedCovariate


_UNADJUSTED_NAMES = frozenset({"naive", "unadjusted"})


def classify_declaration(method: Method) -> DeclaredMethod | Literal["unadjusted"] | None:
    """Classify a declared method; ``None`` means synthesis cannot combine it.

    Unadjusted is the default unadjusted method. Scalar CUPED has one named
    covariate and every other field at its default; its name is not compared.
    """
    fields = type(method).model_fields
    changed = {
        name
        for name in fields
        if name != "name"
        and getattr(method, name)
        != fields[name].get_default(call_default_factory=True, validated_data={})
    }
    estimator = method_estimator_id(method)
    if estimator == "randomized.unadjusted" and not changed and method.name in _UNADJUSTED_NAMES:
        return "unadjusted"
    if (
        estimator == "randomized.cuped"
        and changed == {"variance_reduction", "covariates"}
        and method.covariates is not None
        and len(method.covariates) == 1
    ):
        return DeclaredMethod(variance_reduction="cuped", covariate=method.covariates[0])
    return None


def declare_method(
    method: Method | DeclaredMethod | None, *, experiment_id: str, metric: str
) -> DeclaredMethod | None:
    """Store a declaration: unadjusted as ``None``, scalar CUPED as its covariate."""
    if method is None or isinstance(method, DeclaredMethod):
        return method
    declared = classify_declaration(method)
    if declared is None:
        covariates = method.covariates
        refuse(
            _UNSUPPORTED,
            experiment_id=experiment_id,
            reason="method_not_combinable",
            metric=metric,
            declared=method_estimator_id(method),
            covariate=covariates[0].name if covariates else None,
            run_method=None,
        )
    return None if declared == "unadjusted" else declared


class Member(_WireRecord):
    """A prespecified experiment, contrast and outcome in a replication roster."""

    experiment_id: _Text
    metric: _Text
    method: DeclaredMethod | None = Field(default=None, exclude_if=lambda value: value is None)
    treatment: _Text
    control: _Text
    setting: _Text
    independence_group: _Text
    protocol_id: _Text | None = None
    intervention: _Text
    comparator: _Text
    metric_definition: _Text
    metric_unit: _Text
    observation_window: _Text
    randomization_unit: _Text
    fixed_terminal: bool
    independent_units: bool
    untransformed: bool
    finite_variance: bool | None = None
    positive_ratio_scale: bool | None = None
    planned_n_control: _Count | None = None
    planned_n_treat: _Count | None = None
    expected_source_snapshot_id: _Text | None = None
    enrollment_start: AwareDatetime | None = None
    evidence_available_at: AwareDatetime | None = None
    intervention_class: _Text | None = None

    @field_validator("method", mode="before")
    @classmethod
    def _declare_method(cls, value: object, info: ValidationInfo) -> object:
        if isinstance(value, Method) and {"experiment_id", "metric"} <= info.data.keys():
            return declare_method(
                value, experiment_id=info.data["experiment_id"], metric=info.data["metric"]
            )
        return value

    @model_validator(mode="after")
    def _validate_member(self) -> Self:
        if self.treatment == self.control:
            refuse(_TARGET, experiment_id=self.experiment_id, reason="same treatment and control")
        if (
            self.enrollment_start is not None
            and self.evidence_available_at is not None
            and self.evidence_available_at.astimezone(UTC) < self.enrollment_start.astimezone(UTC)
        ):
            refuse(_TARGET, experiment_id=self.experiment_id, reason="readout precedes enrollment")
        return self


class ReplicationSet(_WireRecord):
    """The frozen target, assumptions and complete list of replications."""

    members: tuple[Member, ...]
    model: Model
    scale: Scale
    target_settings: _Text
    inclusion_rule: _Text | None = None
    selection: Literal["outcome_independent", "outcome_selected", "unknown"]
    dependence: Literal["independent", "dependent", "unknown"] = "independent"
    independence_basis: _Text | None = None
    model_rationale: _Text | None = None
    # ``None``: not stated. An exchangeable set's intervals then assume roughly Normal
    # setting effects and a new setting drawn like these, and name the assumption.
    setting_effects: Literal["approximately_normal", "unspecified"] | None = None
    setting_effects_rationale: _Text | None = None
    new_setting_independent_draw: bool | None = None

    @model_validator(mode="after")
    def _validate_roster(self) -> Self:
        members = tuple(sorted(self.members, key=lambda member: member.experiment_id.encode()))
        seen: set[str] = set()
        for member in members:
            if member.experiment_id in seen:
                refuse(
                    _IDENTITY, experiment_id=member.experiment_id, reason="duplicate roster slot"
                )
            seen.add(member.experiment_id)
        if self.model == "common" and (
            self.setting_effects == "approximately_normal" or self.new_setting_independent_draw
        ):
            refuse(_TARGET, experiment_id="roster", reason="incompatible setting assumptions")
        object.__setattr__(self, "members", members)
        return self


class EvidenceReason(_ReadoutModel):
    code: _Text
    context: Mapping[str, object] = Field(default_factory=dict)


class _TerminalBinding(_ReadoutModel):
    identity: CellIdentity
    run_id: _Text
    execution_identity_hash: _Text
    created_at: AwareDatetime
    package_version: _Text
    source_reference: str | None = None
    source_content_digest: _Text | None = None
    artifact_manifest_sha256: _Text | None = None
    artifact_relation_digests: tuple[tuple[str, str], ...] = ()
    assigned_roster: PopulationRoster
    # The run's decision estimator, kept only when the captured cell is a
    # sensitivity cell: a record keeps no sibling cell to read it from.
    decision_estimator_id: Literal["randomized.cuped"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @field_validator("identity", mode="before")
    @classmethod
    def _restore_native_identity(cls, value: object) -> object:
        if isinstance(value, Mapping):
            identity = CellIdentity.from_payload(cast(Mapping[str, object], value))
            if canonical_json_bytes(value) != canonical_json_bytes(identity.canonical_payload()):
                refuse(_WIRE, record="terminal identity", reason="noncanonical fields")
            return identity
        return value


# A registered experiment with no recorded run; a removed run's date and note ride in context.
RUN_NOT_ADDED: Final = "run_not_added"
# With a summary table: no run read and no row given; a CUPED experiment's row, which
# holds no covariate.
SUMMARY_MISSING: Final = "summary_missing"
SUMMARY_NOT_ADJUSTED: Final = "summary_not_adjusted"


def run_not_added_reason(removed_at: str | None = None, note: str | None = None) -> EvidenceReason:
    """The reason for an experiment without a run, naming the latest removal when there is one."""
    if removed_at is None:
        return EvidenceReason(code=RUN_NOT_ADDED)
    return EvidenceReason(code=RUN_NOT_ADDED, context={"removed_at": removed_at, "note": note})


def removed_run_of(reason: EvidenceReason | None) -> tuple[str, str | None] | None:
    """The removal date and note a ``run_not_added`` reason carries, if any."""
    if reason is None or reason.code != RUN_NOT_ADDED or "removed_at" not in reason.context:
        return None
    note = reason.context.get("note")
    return str(reason.context["removed_at"]), None if note is None else str(note)


class Replication(_WireRecord):
    """One slot's retained terminal sampling evidence or an explicit absence.

    ``monitored`` marks a run checked repeatedly as it ran, or a run or summary row
    stopped early; its estimate is the ordinary one at its last look.
    ``unmeasured_only_while_open`` marks a run whose declaration shows that an assigned
    unit lacks an outcome only while its measurement window is open. ``caps`` holds the
    fixed (lower, upper) values a run's outcome was capped at, ``None`` when uncapped.
    ``relative_variances`` holds each arm's variance of its mean over its mean squared,
    (control, treatment), for an unadjusted percent estimate, and only for one; combining
    corrects that log ratio's small-sample bias with them.
    """

    member: Member
    scale: Scale
    binding: _TerminalBinding | None = None
    status: Literal["available", "unavailable", "missing"]
    reason: EvidenceReason | None = None
    y: float | None = None
    se: float | None = None
    reference: Reference | None = None
    reference_df: float | None = None
    n_control: _Count | None = None
    n_treat: _Count | None = None
    integrity: IntegrityResult | None = None
    advisories: tuple[ReadoutAdvisory, ...] = ()
    monitored: bool = Field(default=False, exclude_if=lambda value: not value)
    unmeasured_only_while_open: bool = Field(default=False, exclude_if=lambda value: not value)
    caps: tuple[float | None, float | None] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    relative_variances: tuple[float, float] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @classmethod
    def missing(cls, member: Member, *, scale: Scale, reason: str) -> Replication:
        """Represent a roster member with no archived terminal readout."""
        return cls(member=member, scale=scale, status="missing", reason=EvidenceReason(code=reason))

    @model_validator(mode="after")
    def _validate_record(self) -> Self:
        member = self.member
        if self.status == "available":
            if (
                self.y is None
                or not isfinite(self.y)
                or self.se is None
                or not isfinite(self.se)
                or self.se <= 0
                or self.reference is None
                or self.reason is not None
                or (self.reference == "t") != (self.reference_df is not None)
                or (
                    self.reference_df is not None
                    and (not isfinite(self.reference_df) or self.reference_df <= 0)
                )
            ):
                refuse(
                    _PAIR,
                    experiment_id=member.experiment_id,
                    scale=self.scale,
                    reason="expected a finite estimate, positive SE and matching reference",
                )
        elif self.reason is None or any(
            value is not None for value in (self.y, self.se, self.reference, self.reference_df)
        ):
            refuse(
                _PAIR,
                experiment_id=member.experiment_id,
                scale=self.scale,
                reason="unavailable sampling evidence needs a reason and null numbers",
            )
        relative = self.relative_variances
        if (relative is not None) != (
            self.scale == "percent" and self.status == "available" and member.method is None
        ) or (relative is not None and not all(isfinite(q) and q >= 0 for q in relative)):
            refuse(
                _PAIR,
                experiment_id=member.experiment_id,
                scale=self.scale,
                reason="an unadjusted percent estimate, and only one, needs each group's "
                "finite, non-negative relative variance",
            )
        if self.binding is None:
            if (
                self.status == "available"
                or self.integrity is not None
                or self.advisories
                or any(value is not None for value in (self.n_control, self.n_treat, self.caps))
            ):
                refuse(
                    _IDENTITY, experiment_id=member.experiment_id, reason="missing terminal binding"
                )
        elif self.status == "missing":
            refuse(
                _IDENTITY, experiment_id=member.experiment_id, reason="missing slot has a binding"
            )
        else:
            _check_identity(member, self.binding.identity, self.binding.decision_estimator_id)
            if self.binding.identity.key.inference != "fixed" and not self.monitored:
                refuse(
                    _IDENTITY,
                    experiment_id=member.experiment_id,
                    reason="monitored run not marked monitored",
                )
            _check_assigned_roster(member, self.binding.assigned_roster)
            if self.binding.identity.source_content_digest not in (
                None,
                self.binding.source_content_digest,
            ):
                refuse(
                    _IDENTITY,
                    experiment_id=member.experiment_id,
                    reason="conflicting source digest",
                )
            _check_protocol(member)
            _check_integrity(member, self.integrity)
        return self


def is_cuped_record(record: Replication) -> bool:
    """Whether a record holds a scalar CUPED estimate; a record without a binding does not."""
    return record.binding is not None and record.binding.identity.estimator_id == "randomized.cuped"


def _check_protocol(member: Member) -> None:
    """Refuse a declaration no record can be combined under; a run checked repeatedly
    is judged by its own record."""
    if not (member.independent_units and member.untransformed):
        refuse(
            _UNSUPPORTED,
            experiment_id=member.experiment_id,
            reason="requires independent randomized units and no transforms",
        )


def _whole_window_arm_cell(identity: CellIdentity) -> bool:
    key = identity.key
    scope = identity.scope
    return (
        key.kind == "arm"
        and key.estimand == "itt"
        and key.analysis_population == "assigned"
        and key.inference in _LOOKS
        and key.ds is None
        and identity.trigger_name is None
        and scope is not None
        and scope.view == "run"
        and scope.grain == "total"
        and scope.through_day is None
        and scope.population == "assigned"
        and not scope.segment
    )


_SUPPORTED_ESTIMATORS = frozenset({"randomized.unadjusted", "randomized.cuped"})
# One fixed look, or a run checked repeatedly as it ran.
_LOOKS = frozenset({"fixed", "asymptotic_mean", "always_valid"})
_COMBINED_METRIC_TYPES = frozenset({"mean", "conversion"})


def supported_identity(identity: CellIdentity) -> bool:
    """Whether a cell is a whole-window assigned ITT arm estimate synthesis can combine."""
    return _whole_window_arm_cell(identity) and identity.estimator_id in _SUPPORTED_ESTIMATORS


def is_unadjusted_decision(identity: CellIdentity) -> bool:
    """Whether a cell is an unadjusted decision estimate."""
    return (
        identity.estimator_id == "randomized.unadjusted" and identity.key.method_role == "decision"
    )


def admits(member: Member, identity: CellIdentity, decision_estimator_id: str | None) -> bool:
    """Whether a cell is the member's declared method.

    ``decision_estimator_id`` is the estimator of the run's decision cell when
    ``identity`` is a sensitivity cell, otherwise ``None``.
    """
    role = identity.key.method_role
    declared = member.method
    if declared is None:
        return identity.estimator_id == "randomized.unadjusted" and (
            (role == "decision" and decision_estimator_id is None)
            or (role == "sensitivity" and decision_estimator_id == "randomized.cuped")
        )
    return (
        identity.estimator_id == "randomized.cuped"
        and role == "decision"
        and decision_estimator_id is None
        and identity.method_config_hash == scalar_cuped_config_hash(declared.covariate)
    )


def _pre_fix_scalar_cuped_hash(covariate: CupedCovariate | CupedCovariateBinding) -> str:
    """The ``method_config`` hash runs saved before ``method_config_v2`` gave this covariate."""
    return contract_hash(
        "method_config",
        {
            "variance_reduction": "cuped",
            "conversion_inference": "auto",
            "covariates": [covariate.model_dump(mode="json")],
            "procedure": None,
            "propensity_learner": None,
            "outcome_learner": None,
            "folds": None,
        },
    )


def _mismatch_reason(member: Member, identities: Iterable[CellIdentity]) -> str:
    hashes = {
        identity.method_config_hash
        for identity in identities
        if identity.estimator_id == "randomized.cuped" and identity.key.method_role == "decision"
    }
    declared = member.method
    if declared is not None and _pre_fix_scalar_cuped_hash(declared.covariate) in hashes:
        return "recorded_before_cuped_hash_format"
    if scalar_cuped_config_hash(None) in hashes:
        return "covariate_not_named"
    return "declared_method_not_in_run"


def _declaration_context(member: Member, reason: str, run_method: str | None) -> dict[str, object]:
    declared = member.method
    return {
        "experiment_id": member.experiment_id,
        "reason": reason,
        "metric": member.metric,
        "declared": "randomized.unadjusted" if declared is None else "randomized.cuped",
        "covariate": None if declared is None else declared.covariate.name,
        "run_method": run_method,
    }


def _check_identity(
    member: Member, identity: CellIdentity, decision_estimator_id: str | None
) -> None:
    if (
        (identity.experiment_id, identity.key.metric, identity.key.group_id)
        != (member.experiment_id, member.metric, member.treatment)
        or (
            member.expected_source_snapshot_id is not None
            and identity.source_snapshot_id != member.expected_source_snapshot_id
        )
        or not all((identity.source_snapshot_id, identity.analysis_spec_hash, identity.metric_hash))
    ):
        refuse(_IDENTITY, experiment_id=member.experiment_id, reason="terminal identity mismatch")
    run_method = (
        identity.estimator_id if identity.key.method_role == "decision" else decision_estimator_id
    )
    if not supported_identity(identity):
        refuse(_UNSUPPORTED, **_declaration_context(member, "no_supported_comparison", run_method))
    if not admits(member, identity, decision_estimator_id):
        reason = _mismatch_reason(member, (identity,))
        refuse(_TARGET, **_declaration_context(member, reason, run_method))


def _check_integrity(member: Member, integrity: IntegrityResult | None) -> None:
    if integrity is None:
        return
    if integrity.analysis_population != "assigned":
        refuse(_IDENTITY, experiment_id=member.experiment_id, reason="wrong integrity population")
    if integrity.status in {"unsupported_assignment", "not_applicable"} or (
        integrity.randomization_grain not in {None, "unit"}
        or integrity.context.get("allocation_scheme") not in (None, "independent")
    ):
        refuse(
            _UNSUPPORTED,
            experiment_id=member.experiment_id,
            reason="recorded assignment is not independently randomized by unit",
        )


_EXPERIMENTAL_REFERENCE = "evidence.experimental_reference"


def _ordinary_mean(cell: ResultCell, *, means_only: bool) -> bool:
    """Whether a retained row, if any, is an unclustered mean or conversion, uncapped or
    capped at fixed values (an uncapped mean with ``means_only``), at one fixed look or at
    a combinable monitored last look."""
    status, state = cell.components["sampling"]
    if state is None:
        # A cap at a percentile leaves only an experimental confidence set, withheld with
        # this code; any other unavailable cell is judged on its identity.
        return status.code != _EXPERIMENTAL_REFERENCE
    try:
        row = cell.retained_row()
    except CodedError:
        # An unavailable cell may keep a row this build cannot restore; judge it
        # on its identity, as capture records it from its status.
        return True
    kinds = {"mean"} if means_only else _COMBINED_METRIC_TYPES
    capped = row.winsor_lower_bound is not None or row.winsor_upper_bound is not None
    return (
        row.metric_type in kinds
        and not (means_only and capped)
        and (row.sequential_result is None or _combinable_checkpoint(row) is not None)
        and all(
            value is None
            for value in (
                row.n_clusters,
                row.dof,
                row.winsor_lower_percentile,
                row.winsor_upper_percentile,
                row.confidence_set,
            )
        )
    )


def _combinable_checkpoint(row: LiftEstimate) -> SequentialCheckpoint | None:
    """A monitored row's saved last look when its moments give the ordinary estimate.

    The look is current or frozen, of the assigned population, and models the outcome's
    mean, its CUPED-adjusted mean, or a 0/1 outcome.
    """
    result = row.sequential_result
    if result is None:
        return None
    checkpoint = result.checkpoint
    model = checkpoint.model
    combinable = (
        model.law in ("scalar_mean", "adjusted_mean")
        if isinstance(model, ScalarMeanModel)
        else model.observable == "outcome" and model.law in ("bernoulli", "gaussian")
    )
    if combinable and checkpoint.population == "assigned" and checkpoint.status != "missing":
        return checkpoint
    return None


_PERCENTILE_CAPS = ("lower_percentile", "upper_percentile")


def declared_ordinary_mean(metric: Mapping[str, object], *, clustered: bool) -> bool:
    """Whether a declared metric and plan give the rows ``_ordinary_mean`` accepts.

    ``metric`` is the metric's recorded declaration; ``clustered`` says whether the
    analysis clusters units.
    """
    caps = cast("Mapping[str, object] | None", metric.get("winsorization"))
    return (
        metric.get("type") in _COMBINED_METRIC_TYPES
        and (caps is None or all(caps.get(side) is None for side in _PERCENTILE_CAPS))
        and not clustered
    )


def _is_reference_decision(cell: ResultCell) -> bool:
    return cell.identity.key.method_role == "decision" and _whole_window_arm_cell(cell.identity)


def select_declared(
    member: Member, envelope: AnalysisEnvelope, *, means_only: bool = False
) -> tuple[ResultCell, str | None]:
    """Select the member's declared cell and, for a sensitivity cell, the run's decision estimator.

    Refuses at the first failing step: no cell for the member or none a
    supported comparison, none the declared method, then more than one.
    ``means_only`` takes a mean and not a conversion.
    """
    cells = [
        cell
        for cell in envelope.cells
        if cell.identity.experiment_id in (member.experiment_id, None)
        and cell.identity.key.metric == member.metric
        and (cell.identity.key.group_id or cell.identity.key.treatment_group) == member.treatment
    ]
    references = [cell.identity.estimator_id for cell in cells if _is_reference_decision(cell)]
    run_method = references[0] if len(references) == 1 else None
    if not cells:
        refuse(_IDENTITY, **_declaration_context(member, "no_cell_for_member", run_method))
    if len(cells) == 1 and cells[0].row_kind == "lift_estimate":
        (cell,) = cells
        if cell.identity.scope is None or cell.identity.estimator_id is None:
            return cell, None
    supported = [
        cell
        for cell in cells
        if cell.row_kind == "lift_estimate"
        and supported_identity(cell.identity)
        and _ordinary_mean(cell, means_only=means_only)
    ]
    if not supported:
        refuse(_UNSUPPORTED, **_declaration_context(member, "no_supported_comparison", run_method))
    admitted: list[tuple[ResultCell, str | None]] = []
    for cell in supported:
        reference = None
        if cell.identity.key.method_role == "sensitivity":
            if len(references) > 1:
                refuse(
                    _IDENTITY,
                    **_declaration_context(member, "several_reference_decision_cells", run_method),
                )
            if not references:
                continue
            reference = references[0]
        if admits(member, cell.identity, reference):
            admitted.append((cell, reference))
    if not admitted:
        reason = _mismatch_reason(member, (cell.identity for cell in supported))
        refuse(_TARGET, **_declaration_context(member, reason, run_method))
    if len(admitted) > 1:
        refuse(_IDENTITY, **_declaration_context(member, "several_cells_match", run_method))
    return admitted[0]


def _check_assigned_roster(member: Member, roster: PopulationRoster) -> None:
    if roster.analysis_population != "assigned" or roster.control_group != member.control:
        refuse(
            _TARGET,
            experiment_id=member.experiment_id,
            reason="assigned control does not match the protocol",
        )
    if set(roster.arms) != {member.control, member.treatment}:
        refuse(
            _UNSUPPORTED, experiment_id=member.experiment_id, reason="requires a two-arm comparison"
        )


def _source_records(
    member: Member,
    cell: ResultCell,
    metadata: ReadoutMetadata,
    snapshot: str,
) -> tuple[SourceReadoutScope, CellRecord, PopulationRoster, IntegrityResult | None]:
    eid = member.experiment_id
    key = cell.identity.key
    source = metadata.scope.by_source.get(snapshot)
    records = [
        record
        for record in metadata.cells
        if record.source_snapshot_id == snapshot and record.cell == key
    ]
    if source is None or key not in source.cells or len(records) != 1:
        refuse(_IDENTITY, experiment_id=eid, reason="cell has no unique matching source record")
    rosters = [roster for roster in source.rosters if roster.analysis_population == "assigned"]
    if len(rosters) != 1:
        refuse(_IDENTITY, experiment_id=eid, reason="no unique assigned roster")
    (roster,) = rosters
    _check_assigned_roster(member, roster)
    checks = [item for item in source.integrity if item.analysis_population == "assigned"]
    if len(checks) > 1 or source.source_snapshot_id != snapshot:
        refuse(_IDENTITY, experiment_id=eid, reason="conflicting source or assigned integrity")
    integrity = checks[0] if checks else None
    _check_integrity(member, integrity)
    return source, records[0], roster, integrity


_INCOMPLETE_ASSIGNED_OUTCOMES = "synthesis.incomplete_assigned_outcomes"


def outcomes_incomplete(assigned: int, analyzed: int, *, unfinished: bool) -> bool:
    """Whether an arm that analyzed ``analyzed`` of its ``assigned`` units lacks outcomes.

    ``unfinished`` marks a run whose late-assigned units' measurement windows may not have
    ended: a monitored run, whose saved record cannot tell them from missing outcomes, or
    one whose declaration leaves an open window the only way to lack an outcome. Its arm
    lacks outcomes only when it analyzed more units than were assigned.
    """
    return analyzed > assigned if unfinished else analyzed != assigned


def _has_incomplete_outcomes(
    member: Member,
    counts: tuple[int | None, int | None],
    integrity: IntegrityResult | None,
    *,
    unfinished: bool,
) -> bool:
    """Whether an arm's analyzed count leaves assigned outcomes missing (``outcomes_incomplete``)."""
    if integrity is None or integrity.observed is None:
        return False
    return any(
        analyzed is not None and outcomes_incomplete(enrolled, analyzed, unfinished=unfinished)
        for arm, analyzed in zip((member.control, member.treatment), counts, strict=True)
        if (enrolled := integrity.observed.get(arm)) is not None
    )


def _sampling(
    member: Member,
    row: LiftEstimate,
    scale: Scale,
    integrity: IntegrityResult | None,
    advisories: tuple[ReadoutAdvisory, ...],
    *,
    unfinished: bool,
    relative: tuple[float, float] | None,
) -> dict[str, object]:
    checkpoint = _combinable_checkpoint(row)
    counts = (
        (row.n_control, row.n_treat)
        if checkpoint is None
        else (checkpoint.control.n, checkpoint.treatment.n)
    )
    count_fields = {"n_control": counts[0], "n_treat": counts[1]}
    if _has_incomplete_outcomes(member, counts, integrity, unfinished=unfinished):
        assert integrity is not None and integrity.observed is not None
        return {
            **count_fields,
            "status": "unavailable",
            "reason": EvidenceReason(
                code=_INCOMPLETE_ASSIGNED_OUTCOMES,
                context={"experiment_id": member.experiment_id, "assigned": integrity.observed},
            ),
        }
    if checkpoint is not None:
        return count_fields | _last_look(member, row, checkpoint, scale, advisories)
    if scale == "difference":
        y, se, reference, df = (
            row.abs_diff,
            row.abs_se,
            row.abs_reference_kind,
            row.abs_reference_df,
        )
        why = "additive_sampling_not_retained"
        if reference == "score" and se is not None:
            # A conversion's score interval keeps no df; its standard error is the Welch one.
            binomial = row.binomial_set
            assert binomial is not None
            reference, df = (
                "t",
                _bernoulli_welch_df((binomial.x_t, binomial.n_t), (binomial.x_c, binomial.n_c)),
            )
    elif (binomial := row.binomial_set) is not None:
        # An exact conversion interval keeps no log standard error; the counts give it.
        return count_fields | _log_lift(
            _outcome_stats(
                member, row.group_id, binomial.n_t, _bernoulli(binomial.x_t, binomial.n_t)
            ),
            _outcome_stats(
                member, member.control, binomial.n_c, _bernoulli(binomial.x_c, binomial.n_c)
            ),
            metric_type=row.metric_type,
            cuped=False,
            relative=member.method is None,
        )
    else:
        lift = row.lift if row.relative_confidence_set is None and row.scale == "log" else None
        y, se = (lift.log_mean, lift.log_se) if lift is not None else (None, None)
        reference, df = row.reference_kind, row.reference_df
        why = row.relative_unavailable_reason or "log_sampling_not_retained"
        if relative is None and y is not None and member.method is None:
            relative = _row_relative_variances(row)
            if relative is None:
                y, why = None, "relative_variances_not_retained"
    if y is None or se is None or reference not in {"normal", "t"}:
        return {
            **count_fields,
            "status": "unavailable",
            "reason": EvidenceReason(
                code=row.failure_code or "results.component.unavailable",
                context=thaw(row.failure_context) if row.failure_context else {"reason": why},
            ),
        }
    fields = {
        **count_fields,
        "status": "available",
        "y": y,
        "se": se,
        "reference": reference,
        "reference_df": df,
    }
    if scale == "percent" and member.method is None:
        fields["relative_variances"] = relative
    return fields


def _row_relative_variances(row: LiftEstimate) -> tuple[float, float] | None:
    """Each arm's relative variance recovered from an unadjusted row, or None when the row
    keeps no difference standard error, arm means or counts."""
    lift = row.lift
    abs_se, n_control, n_treat = row.abs_se, row.n_control, row.n_treat
    mean_control, mean_treat = row.mean_control, row.mean_treat
    if (
        lift is None
        or lift.log_se is None
        or abs_se is None
        or mean_control is None
        or mean_treat is None
        or n_control is None
        or n_treat is None
    ):
        return None
    return recovered_variances(abs_se, lift.log_se, mean_control, mean_treat, n_control, n_treat)


# The fixed-horizon estimators' code for an arm too small for a sample variance.
_ARM_BELOW_TWO = "estimation.armstats.arm_stats.least_compute_metric"


def _unavailable(code: str, context: Mapping[str, object]) -> dict[str, object]:
    return {"status": "unavailable", "reason": EvidenceReason(code=code, context=context)}


def _last_look(
    member: Member,
    row: LiftEstimate,
    checkpoint: SequentialCheckpoint,
    scale: Scale,
    advisories: tuple[ReadoutAdvisory, ...],
    *,
    adjust: bool = True,
) -> dict[str, object]:
    """The estimate a fixed-horizon analysis of a monitored run's last look gives.

    A difference of means with its Welch standard error and Welch-Satterthwaite df, or the
    log lift a fixed-horizon row keeps, after a CUPED fit of the saved outcome and
    covariate moments when the run fitted one and ``adjust`` is set. The run's own
    look-by-look covariate check is replaced by the fixed-horizon one.
    """
    control, treatment = checkpoint.control, checkpoint.treatment
    for arm in (control, treatment):
        if arm.n < 2:
            context = {"quantity": "ddof=1 variance", "group_id": arm.group_id}
            return _unavailable(
                _ARM_BELOW_TWO,
                context | {"metric": member.metric, "n": arm.n, "method": row.method},
            )
    if checkpoint.model.law == "adjusted_mean" and adjust:
        arms = [_covariate_stats(member, control), _covariate_stats(member, treatment)]
        try:
            fit = fit_cuped(arms)
            adjusted_control, adjusted_treatment = fit.adjust()
        except CodedError as error:
            return _unavailable(error.code, thaw(error.context))
        kept = tuple(item for item in advisories if item.code != COVARIATE_IMBALANCE.code)
        imbalance = _covariate_imbalance(member, arms, fit.theta)
        advisories = kept if imbalance is None else (*kept, imbalance)
        if scale == "percent":
            return _log_lift(
                arms[1],
                arms[0],
                metric_type=row.metric_type,
                cuped=True,
                relative=False,
                advisories=advisories,
            )
        y = adjusted_treatment.mean - adjusted_control.mean
        parts = (
            adjusted_treatment.var / treatment.n,
            adjusted_control.var / control.n,
        )
        se2 = parts[0] + parts[1]
    elif scale == "percent":
        # A CUPED run with a coefficient fixed in advance saved its adjusted outcome, which
        # keeps its CUPED estimate uncorrected.
        return _log_lift(
            *(
                _outcome_stats(member, arm.group_id, arm.n, _outcome_moments(arm))
                for arm in (treatment, control)
            ),
            metric_type=row.metric_type,
            cuped=False,
            relative=member.method is None or not adjust,
            advisories=advisories,
        )
    else:
        (mean_c, var_c), (mean_t, var_t) = map(_mean_and_variance, (control, treatment))
        y, se2, parts = float(mean_t - mean_c), float(var_t + var_c), (float(var_t), float(var_c))
    if se2 <= 0.0:
        return _unavailable(
            "results.component.unavailable", {"reason": "additive_sampling_not_retained"}
        )
    return {
        "status": "available",
        "y": y,
        "se": sqrt(se2),
        "reference": "t",
        "reference_df": welch_satterthwaite_df(parts[0], treatment.n - 1, parts[1], control.n - 1),
        "advisories": advisories,
    }


def _mean_and_variance(arm: SequentialArmState) -> tuple[Fraction, Fraction]:
    """An arm's exact mean and the variance of that mean, with n - 1 in the variance."""
    mean, scatter = _outcome_moments(arm)
    return mean, scatter / (arm.n * (arm.n - 1))


def _outcome_moments(arm: SequentialArmState) -> tuple[Fraction, Fraction]:
    """An arm's exact outcome mean and centered sum of squares."""
    if arm.successes is not None:
        return _bernoulli(arm.successes, arm.n)
    return Fraction(arm.mean[0]), Fraction(arm.scatter[0][0])


def _bernoulli(successes: int, n: int) -> tuple[Fraction, Fraction]:
    """A 0/1 arm's exact mean and centered sum of squares."""
    return Fraction(successes, n), Fraction(successes * (n - successes), n)


def _bernoulli_welch_df(treatment: tuple[int, int], control: tuple[int, int]) -> float:
    """Welch-Satterthwaite df of a difference of two 0/1 arms' ``(successes, n)``."""
    var_t, var_c = (_bernoulli(x, n)[1] / (n * (n - 1)) for x, n in (treatment, control))
    return welch_satterthwaite_df(float(var_t), treatment[1] - 1, float(var_c), control[1] - 1)


def _outcome_stats(
    member: Member, group_id: str, n: int, moments: tuple[Fraction, Fraction]
) -> ArmStats:
    """An arm's exact outcome mean and centered sum of squares as the estimators read them."""
    mean, scatter = moments
    ref = float(mean)
    return ArmStats(
        study_id=member.experiment_id,
        group_id=group_id,
        metric=member.metric,
        n=n,
        ref_y=ref,
        cy1=float(n * (mean - Fraction(ref))),
        cy2=float(scatter),
    )


def _log_lift(
    treatment: ArmStats,
    control: ArmStats,
    *,
    metric_type: str | None,
    cuped: bool,
    relative: bool,
    advisories: tuple[ReadoutAdvisory, ...] | None = None,
) -> dict[str, object]:
    """The log lift and standard error a fixed-horizon row of these arms keeps, or why it
    keeps none; with ``relative``, each arm's relative variance, which these arms give
    directly. ``advisories``, when given, replace the record's."""
    assert metric_type is not None  # select_declared takes only means and conversions
    try:
        lifted = fixed_log_lift(treatment, control, metric_type=metric_type, cuped=cuped)
    except CodedError as error:
        return _unavailable(error.code, thaw(error.context))
    if isinstance(lifted, str):
        return _unavailable("results.component.unavailable", {"reason": lifted})
    y, se, df = lifted
    fields = {"status": "available", "y": y, "se": se, "reference": "t", "reference_df": df}
    if relative:
        summaries = (control.to_summary(), treatment.to_summary())
        fields["relative_variances"] = tuple((sqrt(s.var / s.n) / s.mean) ** 2 for s in summaries)
    return fields if advisories is None else fields | {"advisories": advisories}


def _covariate_stats(member: Member, arm: SequentialArmState) -> ArmStats:
    """An arm's saved outcome and covariate means and centered sums of squares."""
    (mean_y, mean_x), scatter = arm.mean, arm.scatter
    return ArmStats(
        study_id=member.experiment_id,
        group_id=arm.group_id,
        metric=member.metric,
        n=arm.n,
        ref_y=float(mean_y),
        cy1=0.0,
        cy2=float(scatter[0][0]),
        x_role="covariate",
        ref_x=float(mean_x),
        cx1=0.0,
        cx2=float(scatter[1][1]),
        cxy=float(scatter[0][1]),
    )


def _covariate_imbalance(
    member: Member, arms: Sequence[ArmStats], theta: float
) -> ReadoutAdvisory | None:
    """The warning a fixed-horizon CUPED fit of these arms raises when the covariate means
    differ beyond the balance check's level; ``None`` otherwise."""
    control, treatment = arms
    balance = covariate_balance(
        n_control=control.n,
        mean_control=control.mean_x(),
        var_control=control.var_x(),
        n_treatment=treatment.n,
        mean_treatment=treatment.mean_x(),
        var_treatment=treatment.var_x(),
    )
    if balance is None or not balance.flagged:
        return None
    context = null_nonfinite(
        {
            "metric_name": member.metric,
            "control_group": control.group_id,
            "treatment_group": treatment.group_id,
            "covariate": None if member.method is None else member.method.covariate.name,
            "mean_control": control.mean_x(),
            "mean_treatment": treatment.mean_x(),
            "difference": balance.difference,
            "standard_error": balance.standard_error,
            "statistic": balance.statistic,
            "statistic_unavailable_reason": balance.statistic_unavailable_reason,
            "dof": balance.dof,
            "p_value": balance.p_value,
            "alpha": COVARIATE_BALANCE_ALPHA,
            "theta": theta,
            "adjustment_shift": theta * balance.difference,
            "constant_arms": tuple(arm.group_id for arm in arms if arm.var_x() <= 0.0),
        }
    )
    return ReadoutAdvisory(
        code=COVARIATE_IMBALANCE.code,
        context=context,
        message=COVARIATE_IMBALANCE.render(**context),
    )


def capture(member: Member, envelope: AnalysisEnvelope, *, scale: Scale) -> Replication:
    """Freeze a registered comparison from a retained terminal run envelope."""
    return capture_record(member, envelope, scale=scale, stopped_early=False)


def unadjusted_alternative(
    member: Member,
    envelope: AnalysisEnvelope,
    *,
    scale: Scale,
    stopped_early: bool = False,
    open_window_metric_hash: str | None = None,
) -> tuple[bool, tuple[float, float, float | None] | None]:
    """For a CUPED member whose record has an estimate: whether the run fitted its CUPED
    slope from the data, and the unadjusted estimate, standard error and t degrees of
    freedom of the same units, or None when the run keeps none.

    A monitored run gives it from the outcome moments of its last look, and one whose
    coefficient was fixed in advance fitted no slope; a run read at one fixed look gives
    its unadjusted cell, captured as ``capture_record`` would with the same flags. A
    percent estimate comes with its small-sample bias corrected, as combining corrects an
    unadjusted record.
    """
    cell, _ = select_declared(member, envelope)
    row = cell.retained_row()
    checkpoint = _combinable_checkpoint(row)
    if checkpoint is not None:
        if checkpoint.model.law != "adjusted_mean":
            return False, None
        fields = _last_look(member, row, checkpoint, scale, (), adjust=False)
    else:
        try:
            record = capture_record(
                member.model_copy(update={"method": None}),
                envelope,
                scale=scale,
                stopped_early=stopped_early,
                open_window_metric_hash=open_window_metric_hash,
            )
        except InvalidRequestError as error:
            # No unadjusted cell beside the CUPED decision.
            if error.code != _TARGET.code:
                raise
            return True, None
        fields = record.model_dump(
            include={"status", "y", "se", "reference_df", "relative_variances"}
        )
    if fields["status"] != "available":
        return True, None
    y = cast(float, fields["y"])
    if (relative := fields.get("relative_variances")) is not None:
        y = corrected_log_ratio(y, *cast("tuple[float, float]", relative))
    return True, cast(
        "tuple[float, float, float | None]",
        (y, fields["se"], fields["reference_df"]),
    )


def capture_record(
    member: Member,
    envelope: AnalysisEnvelope,
    *,
    scale: Scale,
    stopped_early: bool,
    open_window_metric_hash: str | None = None,
    relative_variances: tuple[float, float] | None = None,
) -> Replication:
    """``capture``, with a run ``stopped_early`` marked monitored like one checked as it ran:
    its assigned units without an outcome follow the monitored rule. So do those of a cell
    whose metric digest is ``open_window_metric_hash``, that of a registered definition
    whose assigned units lack an outcome only while their measurement window is open. A
    row observed for only some units has lost outcomes and never follows that rule.

    ``relative_variances``, each group's (control, treatment) when the caller holds the
    groups' variances, replace those an unadjusted percent record recovers from the row."""
    _check_protocol(member)
    cell, decision_estimator_id = select_declared(member, envelope)
    identity, provenance = cell.identity, cell.provenance
    snapshot, metadata = cell.source_snapshot_id, envelope.metadata
    if (
        member.expected_source_snapshot_id is not None
        and snapshot != member.expected_source_snapshot_id
    ):
        refuse(_IDENTITY, experiment_id=member.experiment_id, reason="source pin mismatch")
    if metadata is None or not all(
        (
            snapshot,
            identity.source_snapshot_id,
            identity.experiment_id,
            identity.analysis_spec_hash,
            identity.metric_hash,
            identity.estimator_id,
            identity.scope,
            provenance.run_id,
            provenance.execution_identity_hash,
            provenance.package_version,
        )
    ):
        return Replication(
            member=member,
            scale=scale,
            status="unavailable",
            reason=EvidenceReason(
                code="results.component.unavailable",
                context={"reason": "terminal_provenance_not_retained"},
            ),
            monitored=stopped_early,
        )
    assert snapshot is not None and provenance.run_id and provenance.execution_identity_hash
    _check_identity(member, identity, decision_estimator_id)
    source, record, roster, integrity = _source_records(member, cell, metadata, snapshot)
    digests = {
        digest
        for digest in (
            identity.source_content_digest,
            provenance.source_content_digest,
            record.source_content_digest,
        )
        if digest is not None
    }
    if (
        identity.source_snapshot_id != snapshot
        or len(digests) > 1
        or metadata.run_id not in (None, provenance.run_id)
        or metadata.analysis_spec_hash not in (None, identity.analysis_spec_hash)
    ):
        refuse(
            _IDENTITY, experiment_id=member.experiment_id, reason="conflicting terminal provenance"
        )
    binding = _TerminalBinding(
        identity=identity,
        run_id=provenance.run_id,
        execution_identity_hash=provenance.execution_identity_hash,
        created_at=provenance.created_at,
        package_version=provenance.package_version,
        source_reference=source.source if isinstance(source.source, str) else None,
        source_content_digest=next(iter(digests), None),
        artifact_manifest_sha256=provenance.artifact_manifest_sha256,
        artifact_relation_digests=provenance.artifact_relation_digests,
        assigned_roster=roster,
        # admits takes a sensitivity cell only beside a CUPED decision.
        decision_estimator_id=cast(Literal["randomized.cuped"] | None, decision_estimator_id),
    )
    monitored = identity.key.inference != "fixed" or stopped_early
    open_windows = open_window_metric_hash is not None and (
        open_window_metric_hash == identity.metric_hash
    )
    status, state = cell.components["sampling"]
    caps = None
    if record.failure is not None:
        fields: dict[str, object] = {
            "status": "unavailable",
            "reason": EvidenceReason(
                code=record.failure.code,
                context=thaw(record.failure.context),
            ),
        }
    elif status.state == "unavailable" or state is None:
        fields = {
            "status": "unavailable",
            "reason": EvidenceReason(
                code=status.code or "results.component.unavailable",
                context=thaw(status.context),
            ),
        }
    else:
        row = cell.retained_row()
        if row.source_snapshot_id != snapshot or type(identity.key).from_row(row) != identity.key:
            refuse(
                _IDENTITY,
                experiment_id=member.experiment_id,
                reason="retained sampling cell mismatch",
            )
        fields = _sampling(
            member,
            row,
            scale,
            integrity,
            record.advisories,
            unfinished=(monitored or open_windows) and row.population is None,
            relative=relative_variances,
        )
        bounds = (row.winsor_lower_bound, row.winsor_upper_bound)
        caps = None if bounds == (None, None) else bounds
    return Replication.model_validate(
        {
            "member": member,
            "scale": scale,
            "binding": binding,
            "integrity": integrity,
            "advisories": record.advisories,
            "monitored": monitored,
            "unmeasured_only_while_open": open_windows,
            "caps": caps,
            **fields,
        }
    )


def admit_roster(roster: ReplicationSet) -> None:
    """Refuse a set whose own declarations cannot be pooled, before any record is read."""
    if roster.selection != "outcome_independent":
        refuse(_SELECTION, selection=roster.selection)
    if roster.dependence != "independent":
        refuse(_DEPENDENT, experiment_id="roster", reason=roster.dependence)
    _check_roster_targets(roster)


def admit(roster: ReplicationSet, records: Sequence[Replication]) -> tuple[Replication, ...]:
    """Validate the complete outcome-blind roster and return records in slot order."""
    admit_roster(roster)
    registered = {member.experiment_id: member for member in roster.members}
    by_id: dict[str, Replication] = {}
    runs: set[tuple[str, str]] = set()
    cells: set[tuple[str, str, str]] = set()
    for record in records:
        eid = record.member.experiment_id
        if eid not in registered or eid in by_id:
            refuse(_IDENTITY, experiment_id=eid, reason="duplicate or unregistered experiment")
        if record.member != registered[eid] or record.scale != roster.scale:
            refuse(
                _TARGET, experiment_id=eid, reason="record does not match the frozen roster slot"
            )
        if (binding := record.binding) is not None:
            identity = binding.identity
            run = (binding.run_id, binding.execution_identity_hash)
            cell = (
                cast(str, identity.source_snapshot_id),
                cast(str, identity.metric_hash),
                identity.key.model_dump_json(),
            )
            if run in runs or cell in cells:
                refuse(
                    _IDENTITY,
                    experiment_id=eid,
                    reason="terminal run or sampling cell already used",
                )
            runs.add(run)
            cells.add(cell)
        by_id[eid] = record
    for member in roster.members:
        if member.experiment_id not in by_id:
            refuse(
                _IDENTITY,
                experiment_id=member.experiment_id,
                reason="no record; represent a missing run explicitly",
            )
    ordered = tuple(by_id[member.experiment_id] for member in roster.members)
    _check_roster_targets(roster, recorded_caps(ordered))
    return ordered


def recorded_caps(
    records: Sequence[Replication],
) -> dict[str, tuple[float | None, float | None] | None]:
    """The caps of each record with an estimate, ``None`` when uncapped.

    A monitored run saved before its row kept its caps has none; its metric hash covers
    the caps, so it takes those of a record with the same metric hash.
    """
    by_metric = {
        r.binding.identity.metric_hash: r.caps
        for r in records
        if r.binding is not None and r.caps is not None
    }
    return {
        r.member.experiment_id: r.caps
        if r.caps is not None or r.binding is None
        else by_metric.get(r.binding.identity.metric_hash)
        for r in records
        if r.status == "available"
    }


def _check_roster_targets(
    roster: ReplicationSet,
    caps: Mapping[str, tuple[float | None, float | None] | None] | None = None,
) -> None:
    """Refuse members that do not measure the same thing.

    ``caps`` maps each experiment with an estimate to the fixed values its outcome was
    capped at, ``None`` when uncapped; they are part of what is averaged.
    """
    held = {} if caps is None else caps
    groups: set[str] = set()
    targets: set[tuple[str, ...]] = set()
    seen_caps: set[tuple[float | None, float | None] | None] = set()
    for member in roster.members:
        eid = member.experiment_id
        _check_protocol(member)
        if member.independence_group in groups:
            refuse(_DEPENDENT, experiment_id=eid, reason="shared independence group")
        groups.add(member.independence_group)
        targets.add(
            (
                member.intervention,
                member.comparator,
                member.metric_definition,
                member.metric_unit,
                member.observation_window,
                member.randomization_unit,
            )
        )
        if eid in held:
            seen_caps.add(held[eid])
        if len(targets) > 1 or len(seen_caps) > 1:
            named = {
                "caps": tuple(
                    (m.experiment_id, *(held[m.experiment_id] or (None, None)))
                    for m in roster.members
                    if m.experiment_id in held
                )
            }
            refuse(
                _TARGET,
                experiment_id=eid,
                reason="incompatible intervention, metric, cap, window or unit",
                **(named if len(seen_caps) > 1 else {}),
            )
