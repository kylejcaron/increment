"""Keep paired sampling uncertainty attached to the run that observed it."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import fsum, isclose, isfinite, sqrt
from typing import TYPE_CHECKING, Annotated, Self, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)

from increment import RunResult
from increment._run import _events
from increment.errors import (
    CapabilityError,
    CodedError,
    CodedModel,
    InvalidRequestError,
    RefusalSpec,
    WireFormatError,
    refuse,
)
from increment.estimation.portfolio_joint import _PairedArm, joint_contrasts
from increment.estimation.portfolio_joint_nd import _PairedArmND, joint_contrasts_nd
from increment.kernel.contracts import Registration, contract_hash
from increment.portfolio._joint_capture import _CAPTURE, capture_joint_run
from increment.store import Run

if TYPE_CHECKING:
    from increment import Experiment, ExperimentReader
    from increment.store import DecisionLog, ResultsStore, RunHandle

_PROTOCOL = RefusalSpec(
    "portfolio.joint.protocol_invalid",
    InvalidRequestError,
    template="Choose two or more different mean outcomes, one planning standard error per outcome "
    "when provided, and list any planned arm counts once.",
)
_REPLAY = RefusalSpec(
    "portfolio.joint.replay_mismatch",
    WireFormatError,
    template="The paired outcomes do not match the original saved run: {reason}.",
)
_SENSITIVE = RefusalSpec(
    "portfolio.joint.payload_sensitive",
    CapabilityError,
    template="The paired statistics can reveal both units in arms {arms!r}. "
    "Use the capture locally or recapture with more assigned units.",
)

_Name = Annotated[str, StringConstraints(strict=True, min_length=1)]
_Count = Annotated[int, Field(strict=True, ge=2, le=2**53 - 1)]
_Number = Annotated[float, Field(strict=True, allow_inf_nan=False)]
_Positive = Annotated[float, Field(strict=True, gt=0, allow_inf_nan=False)]
_Version = Annotated[int, Field(strict=True, ge=1, le=2)]
_Digest = Annotated[str, StringConstraints(strict=True, pattern=r"^sha256:[0-9a-f]{64}$")]


class JointProtocol(CodedModel, BaseModel):
    """Name ordered outcomes and, when available, the prespecified enrollment by arm."""

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    metrics: Annotated[tuple[_Name, ...], Field(min_length=2)]
    planned_counts: tuple[tuple[_Name, _Count], ...] | None = None
    approximately_normal: bool = Field(
        default=False, strict=True, exclude_if=lambda value: not value
    )
    planning_standard_errors: tuple[_Positive, ...] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def _check_roster(self) -> Self:
        counts = self.planned_counts
        errors = self.planning_standard_errors
        if (
            len(set(self.metrics)) != len(self.metrics)
            or (
                counts is not None
                and (len(counts) not in (2, 3) or len(dict(counts)) != len(counts))
            )
            or (errors is not None and len(errors) != len(self.metrics))
        ):
            refuse(_PROTOCOL)
        if counts is not None:
            object.__setattr__(self, "planned_counts", tuple(sorted(counts)))
        return self


class _Arm(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: _Name
    count: _Count
    reference: tuple[_Number, ...]
    offset: tuple[_Number, ...]
    scatter: tuple[_Number, ...]

    def moments(self) -> _PairedArm | _PairedArmND:
        if len(self.reference) == 2:
            x, y = self.reference
            dx, dy = self.offset
            xx, xy, yy = self.scatter
            return _PairedArm(self.count, (x, y), (dx, dy), (xx, xy, yy))
        return _PairedArmND(self.count, self.reference, self.offset, self.scatter)

    @classmethod
    def from_moments(cls, name: str, arm: _PairedArm | _PairedArmND) -> Self:
        # The reduction may center on one participant's outcomes. Export only
        # the aggregate mean and its rounding residual, not that private reference.
        coordinates = tuple(zip(arm.reference, arm.offset, strict=True))
        try:
            reference = tuple(fsum((value, residual)) for value, residual in coordinates)
        except OverflowError:
            refuse(_CAPTURE, reason="paired arm means are outside the numeric range")
        return cls(
            name=name,
            count=arm.count,
            reference=reference,
            offset=tuple(
                fsum((value, -mean, residual))
                for (value, residual), mean in zip(coordinates, reference, strict=True)
            ),
            scatter=arm.scatter,
        )


def _require_portable_cohorts(arms: tuple[_Arm, ...]) -> None:
    # For two units, the centered scatter and mean identify the paired observations
    # up to a swap. This floor is not an anonymization guarantee at larger sizes.
    small = tuple(arm.name for arm in arms if arm.count == 2)
    if small:
        refuse(_SENSITIVE, arms=small)


class _JointEvidence(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: _Version
    protocol: JointProtocol
    source_snapshot_id: _Name
    source_content_digest: _Digest
    cell_hashes: tuple[_Name, ...]
    arms: tuple[_Arm, ...]

    @model_validator(mode="after")
    def _check_dimensions(self) -> Self:
        width = len(self.protocol.metrics)
        if self.version != (1 if width == 2 else 2) or any(
            len(arm.reference) != width
            or len(arm.offset) != width
            or len(arm.scatter) != width * (width + 1) // 2
            for arm in self.arms
        ):
            refuse(_CAPTURE, reason="portable evidence version and outcome dimensions do not match")
        return self

    def digest(self) -> str:
        return "sha256:" + contract_hash(
            f"portfolio_joint_evidence_v{self.version}", self.model_dump(mode="json")
        )


class _JointPayload(_JointEvidence):
    run_key: tuple[_Name, _Name, _Name]
    run_manifest_hash: _Digest
    joint_evidence_sha256: _Digest

    def evidence(self) -> _JointEvidence:
        return _JointEvidence.model_validate(
            self.model_dump(exclude={"run_key", "run_manifest_hash", "joint_evidence_sha256"})
        )


def _run_key(run: Run) -> tuple[str, str, str]:
    return run.experiment_id, run.analysis_spec_hash, run.run_id


def _native_roster(run: Run) -> tuple[str, tuple[str, ...], Mapping[str, int], str, str]:
    metadata = run.metadata
    if (
        metadata is None
        or metadata.partial
        or metadata.coherence != "captured"
        or metadata.source_content_digest is None
        or len(metadata.scope.by_source) != 1
    ):
        refuse(_CAPTURE, reason="complete results from one captured source are required")
    snapshot, source = next(iter(metadata.scope.by_source.items()))
    rosters = tuple(roster for roster in source.rosters if roster.analysis_population == "assigned")
    checks = tuple(
        check
        for check in source.integrity
        if check.analysis_population == "assigned" and check.randomization_grain == "unit"
    )
    if (
        len(rosters) != 1
        or not rosters[0].complete
        or len(checks) != 1
        or checks[0].status.value != "not_rejected"
        or checks[0].observed is None
    ):
        refuse(_CAPTURE, reason="the assigned unit roster or allocation check is unavailable")
    counts = checks[0].observed
    roster = rosters[0]
    control = roster.control_group
    if control is None or control not in counts or set(counts) != set(roster.arms):
        refuse(_CAPTURE, reason="assigned arms differ from the checked enrollment")
    alternatives = tuple(sorted(arm for arm in counts if arm != control))
    return control, alternatives, counts, snapshot, metadata.source_content_digest


def _cell_hashes(
    run: Run,
    evidence: _JointEvidence,
    effects: tuple[tuple[float, ...], ...],
    standard_errors: tuple[float, ...],
) -> tuple[str, ...]:
    control, *alternatives = (arm.name for arm in evidence.arms)
    cell_by_axis = {
        (cell.identity.key.group_id, cell.identity.key.metric): cell for cell in run.cells
    }
    expected = tuple((arm, name) for arm in alternatives for name in evidence.protocol.metrics)
    if set(cell_by_axis) != set(expected) or len(run.cells) != len(expected):
        refuse(_CAPTURE, reason="expected exactly one native result for every arm and outcome")
    count_by_arm = {arm.name: arm.count for arm in evidence.arms}
    hashes = []
    width = len(evidence.protocol.metrics)
    scope = run.cells[0].identity.scope
    for index, (arm, metric) in enumerate(expected):
        cell = cell_by_axis[arm, metric]
        identity = cell.identity
        key = identity.key
        if (
            not scope
            or scope.view != "run"
            or scope.segment
            or scope.values
            or identity.scope != scope
            or identity.source_snapshot_id != evidence.source_snapshot_id
            or identity.source_content_digest != evidence.source_content_digest
            or cell.row_kind != "lift_estimate"
            or key.kind != "arm"
            or key.estimand != "itt"
            or key.analysis_population != "assigned"
            or key.inference != "fixed"
            or key.method_role != "decision"
            or identity.estimator_id != "randomized.unadjusted"
        ):
            refuse(_CAPTURE, reason="native result identity or sampling method changed")
        row = cell.retained_row()
        if (
            row.absolute_error_code is not None
            or row.metric_type != "mean"
            or row.n_clusters is not None
            or row.weight_definition is not None
            or row.n_control != count_by_arm[control]
            or row.n_treat != count_by_arm[arm]
        ):
            refuse(_CAPTURE, reason="native mean result does not cover those assigned units")
        se = standard_errors[index]
        estimate = effects[index // width][index % width]
        if (
            row.abs_diff is None
            or not isfinite(row.abs_diff)
            or row.abs_se is None
            or not isclose(row.abs_se, se, rel_tol=1e-9)
            or abs(row.abs_diff - estimate) > 1e-9 * max(abs(estimate), se)
        ):
            refuse(
                _CAPTURE,
                reason="paired outcomes disagree with the native additive effect or standard error",
            )
        hashes.append(identity.hash())
    return tuple(hashes)


@dataclass(frozen=True, slots=True, init=False, repr=False)
class JointCapture:
    """A native run and checked paired uncertainty, in alternative then metric order."""

    run: Run
    effects: tuple[tuple[float, ...], ...]
    covariance: tuple[tuple[float, ...], ...]
    _evidence: _JointEvidence

    def __new__(cls) -> Self:
        refuse(_CAPTURE, reason="use capture_joint or replay against a trusted saved run")

    @property
    def protocol(self) -> JointProtocol:
        """The ordered metric coordinates and any planned counts."""
        return self._evidence.protocol

    @property
    def arms(self) -> tuple[str, ...]:
        """Control first, then alternative labels in sorted order."""
        return tuple(arm.name for arm in self._evidence.arms)

    @property
    def counts(self) -> tuple[tuple[str, int], ...]:
        """The number of complete assigned units per arm."""
        return tuple((arm.name, arm.count) for arm in self._evidence.arms)

    @classmethod
    def _bind(cls, run: Run, evidence: _JointEvidence, *, replay: bool) -> Self:
        control, alternatives, counts, snapshot, digest = _native_roster(run)
        arms = {arm.name: arm.moments() for arm in evidence.arms}
        if (
            tuple(arm.name for arm in evidence.arms) != (control, *alternatives)
            or {name: arm.count for name, arm in arms.items()} != counts
            or (snapshot, digest) != (evidence.source_snapshot_id, evidence.source_content_digest)
            or (
                evidence.protocol.planned_counts is not None
                and set(dict(evidence.protocol.planned_counts)) != set(counts)
            )
        ):
            refuse(_CAPTURE, reason="paired arms, unit counts or source do not match the run")
        if evidence.version == 1:
            points, matrix = joint_contrasts(
                cast("Mapping[str, _PairedArm]", arms), control=control, alternatives=alternatives
            )
        else:
            points, matrix = joint_contrasts_nd(
                cast("Mapping[str, _PairedArmND]", arms), control=control, alternatives=alternatives
            )
        effects = tuple(tuple(map(float, row)) for row in points)
        covariance = tuple(tuple(map(float, row)) for row in matrix)
        hashes = _cell_hashes(run, evidence, effects, tuple(map(sqrt, matrix.diagonal())))
        if replay:
            if hashes != evidence.cell_hashes:
                refuse(_REPLAY, reason="native result coordinates changed")
        else:
            evidence = evidence.model_copy(update={"cell_hashes": hashes})
            run = replace(run, manifest_version=4, joint_evidence_sha256=evidence.digest())
        result = object.__new__(cls)
        object.__setattr__(result, "run", run)
        object.__setattr__(result, "effects", effects)
        object.__setattr__(result, "covariance", covariance)
        object.__setattr__(result, "_evidence", evidence)
        return result

    def to_payload(self) -> dict[str, object]:
        """Export portable evidence; the payload alone does not verify a capture."""
        _require_portable_cohorts(self._evidence.arms)
        return {
            **self._evidence.model_dump(mode="json"),
            "run_key": list(_run_key(self.run)),
            "run_manifest_hash": self.run.manifest_hash,
            "joint_evidence_sha256": self.run.joint_evidence_sha256,
        }

    @classmethod
    def replay(cls, payload: Mapping[str, object], *, run: RunHandle) -> Self:
        """Verify against an independently opened, trusted handle to the expected run."""
        record = run.run
        try:
            portable = _JointPayload.model_validate(payload)
            evidence = portable.evidence()
            if (
                not isinstance(record, Run)
                or record.manifest_version != 4
                or record.joint_evidence_sha256 != portable.joint_evidence_sha256
                or record.joint_evidence_sha256 != evidence.digest()
                or _run_key(record) != portable.run_key
                or record.manifest_hash != portable.run_manifest_hash
            ):
                refuse(_REPLAY, reason="run identity or paired evidence digest changed")
            _require_portable_cohorts(evidence.arms)
            return cls._bind(record, evidence, replay=True)
        except CodedError as exc:
            if exc.code in {_REPLAY.code, _SENSITIVE.code}:
                raise
            refuse(_REPLAY, reason=exc.code)
        except (ValidationError, ValueError, TypeError, OverflowError):
            refuse(_REPLAY, reason="invalid portable paired evidence")

    def save(self, store: ResultsStore, *, decision_log: DecisionLog | None = None) -> RunHandle:
        """Save the paired run, reopening its exact key before logging any decisions."""
        binding = self.run.decision_plan
        if decision_log is not None and binding is None:
            refuse(_CAPTURE, reason="logging needs a registered decision plan")
        store.put(self.run)
        handle = store.open_run(*_run_key(self.run))
        if handle.run.manifest_hash != self.run.manifest_hash:
            refuse(_REPLAY, reason="the stored run was not the paired capture")
        if decision_log is not None and binding is not None:
            registration = Registration(registration_hash=binding.registration_hash)
            result = RunResult.from_handle(handle, registration=registration)
            for event in _events(handle.run, result.decisions, binding):
                decision_log.append(event)
        return handle


def capture_joint(
    experiment: Experiment, reader: ExperimentReader, *, protocol: JointProtocol
) -> JointCapture:
    """Run declared unadjusted means and capture their paired outcomes together."""
    if not isinstance(protocol, JointProtocol):
        refuse(_PROTOCOL)
    try:
        protocol = JointProtocol.model_validate(protocol)
    except ValidationError:
        refuse(_PROTOCOL)
    run, moments = capture_joint_run(experiment, reader, protocol)
    control, alternatives, _, snapshot, digest = _native_roster(run)
    if moments.keys() != {control, *alternatives}:
        refuse(_CAPTURE, reason="the paired result did not retain every assigned arm")
    evidence = _JointEvidence(
        version=1 if len(protocol.metrics) == 2 else 2,
        protocol=protocol,
        source_snapshot_id=snapshot,
        source_content_digest=digest,
        cell_hashes=(),
        arms=tuple(_Arm.from_moments(name, moments[name]) for name in (control, *alternatives)),
    )
    return JointCapture._bind(run, evidence, replay=False)
