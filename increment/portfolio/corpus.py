"""Original experiment evidence; build it from an archive with ``ExperimentArchive.corpus``."""

from __future__ import annotations

from math import isclose, sqrt
from typing import Annotated, Literal, Self

import numpy as np
from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    StringConstraints,
    model_validator,
)

from increment._canonical import canonical_json_bytes, canonical_json_loads
from increment._pin_refusals import RUN_MISMATCH
from increment.errors import CodedModel, RefusalSpec, WireFormatError, refuse
from increment.kernel.contracts import CellIdentity
from increment.portfolio.joint import _SENSITIVE, JointCapture
from increment.result_envelope import ResultCell, _restore_typed_report_row
from increment.store import Run

_Name = Annotated[str, StringConstraints(strict=True, min_length=1)]
_Hash = Annotated[str, StringConstraints(strict=True, pattern=r"^sha256:[0-9a-f]{64}$")]
_Value = Annotated[float, Field(strict=True, allow_inf_nan=False)]
_Error = Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)]
_Count = Annotated[int, Field(strict=True, ge=2)]
_Matrix = tuple[tuple[_Value, ...], ...]

_INVALID = RefusalSpec(
    "portfolio.corpus.invalid_evidence",
    WireFormatError,
    template="The experiment evidence cannot be used: {reason}.",
)


class _Record(CodedModel, BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class TrialRegistration(_Record):
    """Declare one experiment, its selected comparison, and its historical archive link."""

    experiment_id: _Name
    definition_version: _Name | None = None
    expected_manifest: _Hash | None = None
    intervention_class: _Name
    population: _Name
    observation_window: _Name
    independence_group: _Name
    control: _Name
    treatment: _Name

    @model_validator(mode="after")
    def _distinct_arms(self) -> Self:
        if self.control == self.treatment:
            refuse(_INVALID, reason="control and treatment must differ")
        return self


class TrialEffect(_Record):
    """One native additive estimate, its sampling error, or its recorded unavailability."""

    identity: CellIdentity
    estimate: _Value | None = None
    standard_error: _Error | None = None
    population: str | None = None
    advisories: tuple[str, ...] = ()
    reason_code: _Name | None = None
    reason: str | None = None
    reason_context_json: str | None = None

    @model_validator(mode="after")
    def _valid_effect(self) -> Self:
        if (self.estimate is None or self.standard_error is None) != (self.reason_code is not None):
            refuse(_INVALID, reason="an incomplete sampling estimate needs an unavailable code")
        if self.reason_context_json is not None:
            try:
                context = canonical_json_loads(self.reason_context_json)
                valid = (
                    isinstance(context, dict)
                    and canonical_json_bytes(context).decode() == self.reason_context_json
                )
            except ValueError:
                valid = False
            if not valid:
                refuse(_INVALID, reason="effect context must be a canonical JSON object")
        return self


class TrialEvidence(_Record):
    """A registration and original sampling evidence, including explicitly missing runs."""

    registration: TrialRegistration
    unavailable_reason: _Name | None = None
    run_id: _Name | None = None
    analysis_spec_hash: _Name | None = None
    execution_identity_hash: _Name | None = None
    captured_at: AwareDatetime | None = None
    committed_at: AwareDatetime | None = None
    scope_analysis_hashes: tuple[_Name, ...] = ()
    cell_scope_hashes: tuple[tuple[_Name, _Name], ...] = ()
    effects: tuple[TrialEffect, ...] = ()
    paired_metrics: tuple[_Name, ...] | None = None
    paired_arms: tuple[_Name, ...] = ()
    paired_counts: tuple[tuple[_Name, _Count], ...] = ()
    covariance: _Matrix | None = None
    # Runtime-only: metrics whose assigned units lack an outcome only while their window is
    # open, as the archive's registration shows for this run.
    _unmeasured_only_while_open: frozenset[str] = PrivateAttr(default=frozenset())

    @model_validator(mode="after")
    def _coherent(self) -> Self:
        fields = (
            self.run_id,
            self.analysis_spec_hash,
            self.execution_identity_hash,
            self.captured_at,
            self.committed_at,
        )
        if self.unavailable_reason is not None:
            if (
                any(value is not None for value in fields)
                or self.effects
                or self.scope_analysis_hashes
                or self.cell_scope_hashes
                or self.covariance is not None
            ):
                refuse(_INVALID, reason="an unavailable trial cannot contain run results")
        elif (
            any(value is None for value in fields)
            or self.registration.expected_manifest is None
            or (
                self.committed_at is not None
                and self.captured_at is not None
                and self.committed_at < self.captured_at
            )
        ):
            refuse(
                _INVALID,
                reason="a captured trial needs its complete archived run identity and timing",
            )
        self._validate_scope()
        self._validate_pairing()
        return self

    def _validate_scope(self) -> None:
        scopes = set(self.scope_analysis_hashes)
        if self.run_id is not None and (
            self.analysis_spec_hash not in scopes or len(scopes) != len(self.scope_analysis_hashes)
        ):
            refuse(_INVALID, reason="the archived run's view identities are inconsistent")
        lookup = dict(self.cell_scope_hashes)
        by_hash = {effect.identity.hash(): effect for effect in self.effects}
        if (
            len(lookup) != len(self.cell_scope_hashes)
            or lookup.keys() != by_hash.keys()
            or not set(lookup.values()) <= scopes
            or any(
                effect.identity.experiment_id != self.registration.experiment_id
                or effect.identity.analysis_spec_hash != lookup[key]
                for key, effect in by_hash.items()
            )
        ):
            refuse(_INVALID, reason="result cells do not match the archived views")
        if len(by_hash) != len(self.effects):
            refuse(_INVALID, reason="a native result cell appears twice")
        object.__setattr__(self, "effects", tuple(by_hash[key] for key in sorted(by_hash)))
        object.__setattr__(self, "scope_analysis_hashes", tuple(sorted(scopes)))
        object.__setattr__(self, "cell_scope_hashes", tuple(sorted(lookup.items())))

    def _validate_pairing(self) -> None:
        if self.covariance is None:
            if self.paired_metrics is not None or self.paired_arms or self.paired_counts:
                refuse(_INVALID, reason="pairing labels require a covariance matrix")
            return
        if (
            self.paired_metrics is None
            or len(self.paired_metrics) < 2
            or len(set(self.paired_metrics)) != len(self.paired_metrics)
            or not self.paired_arms
            or self.paired_arms != tuple(sorted(set(self.paired_arms)))
            or tuple(arm for arm, _ in self.paired_counts)
            != (self.registration.control, *self.paired_arms)
            or self.registration.control in self.paired_arms
            or self.registration.treatment not in self.paired_arms
        ):
            refuse(
                _INVALID,
                reason="paired metrics and arm counts do not match the declared comparison",
            )
        small = tuple(arm for arm, count in self.paired_counts if count == 2)
        if small:
            refuse(_SENSITIVE, arms=small)
        dimension = len(self.paired_arms) * len(self.paired_metrics)
        if len(self.covariance) != dimension or any(
            len(row) != dimension for row in self.covariance
        ):
            refuse(
                _INVALID,
                reason="paired covariance dimensions disagree with the declared coordinates",
            )
        errors = _paired_standard_errors(self.effects, self.paired_arms, self.paired_metrics)
        _validate_covariance(self.covariance, errors)

    @classmethod
    def capture(
        cls, registration: TrialRegistration, run: Run, *, joint: JointCapture | None = None
    ) -> Self:
        """Attach a saved run using the manifest hash from its original archive."""
        eid = registration.experiment_id
        if (
            not isinstance(run, Run)
            or run.experiment_id != eid
            or registration.expected_manifest is None
            or run.manifest_hash != registration.expected_manifest
        ):
            refuse(
                RUN_MISMATCH,
                experiment_id=eid,
                reason="supply the run with the expected manifest hash",
            )
        if not _matches_comparison(registration, run):
            refuse(
                RUN_MISMATCH,
                experiment_id=eid,
                reason="registered treatment or control does not match the run",
            )
        if joint is not None:
            if not isinstance(joint, JointCapture) or joint.run.manifest_hash != run.manifest_hash:
                refuse(
                    RUN_MISMATCH, experiment_id=eid, reason="pairing must come from this exact run"
                )
            # Preserve the paired export restriction even though this format stores only covariance.
            joint.to_payload()
            if (
                joint.arms[0] != registration.control
                or registration.treatment not in joint.arms[1:]
            ):
                refuse(
                    RUN_MISMATCH,
                    experiment_id=eid,
                    reason="paired evidence does not cover the comparison",
                )
        return cls(
            registration=registration,
            run_id=run.run_id,
            analysis_spec_hash=run.analysis_spec_hash,
            execution_identity_hash=run.execution_identity_hash,
            captured_at=run.captured_at,
            committed_at=run.committed_at,
            scope_analysis_hashes=run.scope_analysis_hashes,
            cell_scope_hashes=run.cell_scope_hashes,
            effects=tuple(_effect(cell) for cell in run.cells),
            paired_metrics=None if joint is None else joint.protocol.metrics,
            paired_arms=() if joint is None else joint.arms[1:],
            paired_counts=() if joint is None else joint.counts,
            covariance=None if joint is None else joint.covariance,
        )


def _matches_comparison(registration: TrialRegistration, run: Run) -> bool:
    control, treatment = registration.control, registration.treatment
    if any(
        (cell.identity.key.control_group, cell.identity.key.treatment_group) == (control, treatment)
        for cell in run.cells
    ):
        return True
    if run.metadata is None:
        return False
    return any(
        roster.control_group == control and control in roster.arms and treatment in roster.arms
        for source in run.metadata.scope.by_source.values()
        for roster in source.rosters
    )


_SCOPED_LIFTS = frozenset({"breakout", "daily_lift", "asof_lift"})
_DESIGN_CONTRASTS = frozenset(
    {
        "switchback_variance",
        "switchback_unit_t_approximation",
        "switchback_block_t",
        "switchback_unit_variance_envelope",
    }
)


def _effect(cell: ResultCell) -> TrialEffect:
    status, state = cell.components["sampling"]
    estimate = error = None
    population = None
    code, reason, context = status.code, status.reason, status.context
    if status.state in ("available", "advisory"):
        row = None
        if state is not None and state.kind == "lift_sampling" and cell.row_kind == "lift_estimate":
            row = cell.retained_row()
        elif cell.row_payload is not None:
            if cell.row_kind in _SCOPED_LIFTS:
                row = _restore_typed_report_row(cell.row_kind, cell.row_payload)
            elif cell.row_kind in _DESIGN_CONTRASTS:
                contrast = _restore_typed_report_row(cell.row_kind, cell.row_payload)
                estimate, error = contrast.estimate.value, contrast.standard_error
                if contrast.standard_error_unavailable_reason is not None:
                    reason = contrast.standard_error_unavailable_reason
        if row is not None:
            population = row.population
            estimate, error = row.abs_diff, row.abs_se
            if row.value_scale == "absolute" and row.lift is not None:
                estimate, error = row.lift.value, row.lift.log_se
            if row.absolute_error_code is not None:
                code, context = row.absolute_error_code, row.absolute_error_context or {}
    if estimate is not None and error is not None:
        return TrialEffect(
            identity=cell.identity,
            estimate=estimate,
            standard_error=error,
            population=population,
            advisories=status.advisories,
        )
    return TrialEffect(
        identity=cell.identity,
        estimate=estimate,
        standard_error=error,
        population=population,
        advisories=status.advisories,
        reason_code=code or "results.component.unavailable",
        reason=reason,
        reason_context_json=canonical_json_bytes(context).decode() if context else None,
    )


def _paired_standard_errors(
    effects: tuple[TrialEffect, ...], arms: tuple[str, ...], metrics: tuple[str, ...]
) -> tuple[float, ...]:
    matching: dict[tuple[str | None, str], TrialEffect] = {}
    for effect in effects:
        key = effect.identity.key
        if (
            key.group_id not in arms
            or key.metric not in metrics
            or not _is_paired_cell(effect.identity)
        ):
            continue
        coordinate = (key.group_id, key.metric)
        if coordinate in matching:
            refuse(_INVALID, reason="a paired coordinate matches more than one native result")
        matching[coordinate] = effect
    errors = []
    for arm in arms:
        for metric in metrics:
            effect = matching.get((arm, metric))
            if effect is None or effect.estimate is None or effect.standard_error is None:
                refuse(
                    _INVALID, reason="a paired coordinate is missing its native sampling estimate"
                )
            errors.append(effect.standard_error)
    return tuple(errors)


def _is_paired_cell(identity: CellIdentity) -> bool:
    key, scope = identity.key, identity.scope
    return (
        scope is not None
        and scope.view == "run"
        and not scope.segment
        and not scope.values
        and key.kind == "arm"
        and key.estimand == "itt"
        and key.analysis_population == "assigned"
        and key.inference == "fixed"
        and key.method_role == "decision"
        and identity.estimator_id == "randomized.unadjusted"
    )


def _validate_covariance(matrix: _Matrix, errors: tuple[float, ...]) -> None:
    for i, se in enumerate(errors):
        var = matrix[i][i]
        if var < 0 or not isclose(sqrt(var), se, rel_tol=1e-9):
            refuse(_INVALID, reason="covariance diagonal does not match native standard errors")
    normalized = np.eye(len(errors))
    for i, row in enumerate(matrix):
        for j in range(i):
            value = row[j]
            if value != matrix[j][i] or (min(errors[i], errors[j]) == 0 and value != 0):
                refuse(
                    _INVALID, reason="paired covariance must be symmetric with valid zero variances"
                )
            if value:
                ratio = (value / max(errors[i], errors[j])) / min(errors[i], errors[j])
                if not -1 - 1e-9 <= ratio <= 1 + 1e-9:
                    refuse(
                        _INVALID, reason="paired covariance is outside the bounds of the variances"
                    )
                normalized[i, j] = normalized[j, i] = ratio
    if np.linalg.eigvalsh(normalized)[0] < -1e-9:
        refuse(_INVALID, reason="paired covariance is not positive semidefinite")


class EvidenceCorpus(_Record):
    """Portable roster of original experiment results, not an authenticated run store."""

    trials: tuple[TrialEvidence, ...]
    selection: Literal["outcome_independent", "outcome_selected"]
    version: Annotated[int, Field(strict=True, ge=1, le=2)] = 1

    @model_validator(mode="after")
    def _coherent(self) -> Self:
        trials = tuple(sorted(self.trials, key=lambda trial: trial.registration.experiment_id))
        ids = {trial.registration.experiment_id for trial in trials}
        if len(ids) != len(trials):
            refuse(_INVALID, reason="a registered experiment appears twice")
        version = 2 if any(len(trial.paired_metrics or ()) > 2 for trial in trials) else 1
        if "version" in self.model_fields_set and self.version != version:
            refuse(_INVALID, reason="the corpus format version disagrees with the captured metrics")
        object.__setattr__(self, "version", version)
        object.__setattr__(self, "trials", trials)
        return self

    def to_json(self) -> str:
        """Encode the versioned corpus in stable experiment and cell order."""
        return canonical_json_bytes(self.model_dump(mode="json")).decode()

    @classmethod
    def from_json(cls, payload: str) -> Self:
        """Check portable evidence consistency without claiming archive authenticity."""
        try:
            parsed = canonical_json_loads(payload)
        except ValueError:
            refuse(_INVALID, reason="the corpus is not valid JSON")
        if not isinstance(parsed, dict) or "version" not in parsed:
            refuse(_INVALID, reason="the corpus needs an explicit format version")
        return cls.model_validate(parsed)
