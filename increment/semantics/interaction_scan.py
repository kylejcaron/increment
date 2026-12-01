"""Outcome-free interaction plans and bounded records for one fixed look."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from math import prod
from types import MappingProxyType
from typing import Annotated, Literal, NoReturn, Self

from pydantic import Field, PrivateAttr, StrictFloat

from increment._overlap_evidence import (
    FEED_ROLES,
    CellId,
    Count,
    FactorId,
    FeedRole,
    Identity,
    Instant,
    Ordered,
    OverlapCellValue,
    OverlapDeliveryCount,
    OverlapModel,
    Sha256,
    _CellMoments,
    _instant_json,
    overlap_digest,
)
from increment._overlap_refusals import SCAN_CUTOFF_MISMATCH, SCAN_INVALID
from increment.errors import refuse
from increment.semantics.overlap import (
    JointAssignmentEvidence,
    OverlapEvidence,
    OverlapFactor,
    OverlapMetric,
    OverlapPlan,
    OverlapStudy,
    OverlapTarget,
)

ScanCoverage = Literal["complete", "partial", "not_captured"]
ScanContrast = Literal["focal_given_other_off", "focal_given_other_on", "interaction"]
SCAN_CONTRASTS: tuple[ScanContrast, ...] = (
    "focal_given_other_off",
    "focal_given_other_on",
    "interaction",
)
ScanAvailability = Literal["unavailable", "point_only", "descriptive", "fitted_small", "decided"]
ScanDecision = Literal["detected", "none_detected"]
type _Finite = Annotated[StrictFloat, Field(allow_inf_nan=False)]
type _Positive = Annotated[_Finite, Field(gt=0)]


class _ScanModel(OverlapModel):
    @classmethod
    def _invalid_field(cls, field: str, reason: str) -> NoReturn:
        refuse(SCAN_INVALID, field=field, reason=reason)


class ExperimentIdentity(_ScanModel):
    """One archived revision, with names excluded from identity."""

    target: Identity
    experiment_id: Identity
    revision: Identity

    @property
    def sort_key(self) -> tuple[str, str, str]:
        """Scalar strings sort in the same order as their UTF-8 bytes."""
        return self.target, self.experiment_id, self.revision


CombinationKind = Literal["effect", "without", "with", "change"]


def _combination_assignments(candidate_count: int) -> tuple[str, ...]:
    width = candidate_count + 1
    return tuple(f"{index:0{width}b}" for index in range(1 << width))


def _combination_contrasts(candidate_count: int) -> tuple[tuple[CombinationKind, str | None], ...]:
    settings: tuple[tuple[CombinationKind, str | None], ...] = tuple(
        ("effect", f"{index:0{candidate_count}b}") for index in range(1 << candidate_count)
    )
    return (*settings, ("without", None), ("with", None), ("change", None))


class InteractionCombination(_ScanModel):
    """A registered comparison of the focal experiment and two to four others."""

    candidates: Annotated[
        Ordered[tuple[ExperimentIdentity, ...]], Field(min_length=2, max_length=4)
    ]
    joint_assignment: Literal["independent_unit_bernoulli"]

    def _validate_overlap(self) -> Self:
        if len(set(self.candidates)) != len(self.candidates):
            self._invalid_field("candidates", "duplicate_candidate")
        return self

    @property
    def assignments(self) -> tuple[str, ...]:
        """Exact assignment keys in focal-first order, including unobserved cells."""
        return _combination_assignments(len(self.candidates))

    @property
    def contrasts(self) -> tuple[tuple[CombinationKind, str | None], ...]:
        """Prespecified settings and three change comparisons."""
        return _combination_contrasts(len(self.candidates))


class CombinationCell(_CellMoments[str]):
    """Bounded moments for one assignment in a registered combination."""

    def _validate_overlap(self) -> Self:
        if not 3 <= len(self.cell) <= 5 or set(self.cell) - {"0", "1"}:
            self._invalid_field("cell", "invalid_assignment")
        return super()._validate_overlap()


@dataclass(frozen=True, slots=True)
class CombinationReason:
    """An unavailable or qualified comparison, with its affected assignment."""

    code: str
    cell: str | None = None


@dataclass(frozen=True, slots=True)
class CombinationRow:
    """One conditional effect or contrast on the metric's own scale."""

    kind: CombinationKind
    assignment: str | None
    estimate: float | None = None
    lower: float | None = None
    upper: float | None = None
    availability: ScanAvailability = "unavailable"
    reasons: tuple[CombinationReason, ...] = ()
    decision: ScanDecision | None = None


@dataclass(frozen=True, slots=True)
class CombinationResult:
    """One registered combination and metric at the frozen look."""

    declaration: InteractionCombination | ConfiguredSetKey
    metric: OverlapMetric
    rows: tuple[CombinationRow, ...]
    cells: tuple[CombinationCell, ...]
    family_size: int

    format: Literal[2] = 2


class InventoryEntry(_ScanModel):
    """Archived assignment regime; binary arms are in off, on order."""

    identity: ExperimentIdentity
    archive_sha256: Sha256 | None
    unit_namespace: Identity
    active_from: Instant
    active_until: Instant
    arms: Ordered[tuple[Identity, ...]]
    display_name: Identity
    reasons: Ordered[tuple[Identity, ...]] = ()

    def _validate_overlap(self) -> Self:
        if self.active_from >= self.active_until:
            self._invalid_field("active_until", "invalid_active_window")
        if len(set(self.arms)) != len(self.arms):
            self._invalid_field("arms", "duplicate_arm")
        return self


class FocalStudy(_ScanModel):
    """Outcome-free focal assignment and common-entry population declaration."""

    entry: InventoryEntry
    population_id: Identity
    eligibility_rule_sha256: Sha256
    enrollment_rule_sha256: Sha256
    target: OverlapTarget

    def _validate_overlap(self) -> Self:
        if self.entry.archive_sha256 is None or len(self.entry.arms) != 2:
            self._invalid_field("focal", "requires_archived_binary_assignment")
        return self


class ScanWindow(_ScanModel):
    """Half-open entry and outcome windows followed by one fixed data cutoff."""

    entry_open: Instant
    start: Instant
    end: Instant
    cutoff: Instant

    def _validate_overlap(self) -> Self:
        if not self.entry_open < self.start < self.end:
            self._invalid_field("window", "entry_or_outcome_window_out_of_order")
        if self.cutoff < self.end:
            self._invalid_field("cutoff", "cutoff_before_end")
        return self

    def require_cutoff(self, actual: datetime) -> None:
        """Refuse data from another look, even if its coverage is better."""
        if actual != self.cutoff:
            refuse(
                SCAN_CUTOFF_MISMATCH,
                expected_cutoff=_instant_json(self.cutoff),
                actual_cutoff=_instant_json(actual),
            )


class ScanScope(ScanWindow):
    """Named source, focal study, window and fixed family risk."""

    universe_id: Identity
    source_id: Identity
    focal: FocalStudy
    alpha: Annotated[StrictFloat, Field(gt=0, lt=1)]

    def _validate_overlap(self) -> Self:
        super()._validate_overlap()
        entry = self.focal.entry
        if entry.active_from > self.entry_open or entry.active_until < self.end:
            self._invalid_field("focal", "incompatible_window")
        return self


class CombinationRegistration(_ScanModel):
    """The complete outcome-free combination family published before entry."""

    registered_at: Instant
    scope: ScanScope
    metrics: Annotated[Ordered[tuple[OverlapMetric, ...]], Field(min_length=1)]
    combinations: Annotated[Ordered[tuple[InteractionCombination, ...]], Field(min_length=1)]

    def _validate_overlap(self) -> Self:
        if self.registered_at >= self.scope.entry_open:
            self._invalid_field("registered_at", "combination_not_registered_before_entry")
        ordered = tuple(
            sorted(self.metrics, key=lambda metric: (metric.definition_sha256, metric.name))
        )
        object.__setattr__(self, "metrics", ordered)
        return self

    @property
    def registration_id(self) -> str:
        """Hash the fixed scope, exact metric definitions and comparison order."""
        return overlap_digest(
            "plan",
            {
                "kind": "interaction_combinations.v1",
                "registration": self.model_dump(
                    mode="json", exclude={"scope": {"focal": {"entry": {"display_name"}}}}
                ),
            },
        )


class _InventoryRoster(_ScanModel):
    universe_id: Identity
    source_id: Identity
    version: Identity | None = None
    digest: Sha256 | None = None
    covered_from: Instant | None = None
    complete_through: Instant | None = None
    coverage: ScanCoverage = "not_captured"
    entries: Ordered[tuple[InventoryEntry, ...]]

    def _validate_overlap(self) -> Self:
        if len({entry.identity for entry in self.entries}) != len(self.entries):
            self._invalid_field("entries", "duplicate_identity")
        if self.coverage == "not_captured" and self.entries:
            self._invalid_field("coverage", "unrecorded_entries")
        if (
            self.covered_from is not None
            and self.complete_through is not None
            and self.covered_from > self.complete_through
        ):
            self._invalid_field("complete_through", "coverage_out_of_order")
        entries = sorted(self.entries, key=lambda entry: entry.identity.sort_key)
        object.__setattr__(self, "entries", tuple(entries))
        return self

    def _covers(self, scope: ScanScope) -> bool:
        return (
            self.coverage == "complete"
            and (self.universe_id, self.source_id) == (scope.universe_id, scope.source_id)
            and self.version is not None
            and self.digest is not None
            and self.covered_from is not None
            and self.covered_from <= scope.entry_open
            and self.complete_through is not None
            and self.complete_through >= scope.end
        )


class InteractionInventory(_InventoryRoster):
    """Source-declared schedule, not a receipt for observations at the look."""

    frozen_at: Instant | None = None

    def coverage_for(self, scope: ScanScope) -> ScanCoverage:
        """Return scoped roster coverage without claiming that data arrived."""
        if self.coverage == "not_captured":
            return "not_captured"
        if self._covers(scope) and self.frozen_at is not None and self.frozen_at < scope.entry_open:
            return "complete"
        return "partial"


class ObservedInventory(_InventoryRoster):
    """Independent outcome-free inventory receipt as of the predeclared look."""

    cutoff: Instant
    combination_registration_sha256: Sha256 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    def _validate_overlap(self) -> Self:
        super()._validate_overlap()
        if any(
            t is not None and t > self.cutoff for t in (self.covered_from, self.complete_through)
        ):
            self._invalid_field("cutoff", "coverage_after_cutoff")
        return self

    def _receipt_payload(self) -> dict[str, object]:
        return self.model_dump(mode="json", exclude={"entries": {"__all__": {"display_name"}}})

    @property
    def roster_sha256(self) -> str:
        """Identify the published roster, including its coverage, but not display names."""
        return overlap_digest(
            "evidence", {"kind": "observed_inventory.v1", "receipt": self._receipt_payload()}
        )

    def coverage_for(self, scope: ScanScope) -> ScanCoverage:
        """Return observed coverage for exactly this look; a later look is different."""
        scope.require_cutoff(self.cutoff)
        if self.coverage == "not_captured":
            return "not_captured"
        return "complete" if self._covers(scope) else "partial"


class PairKey(_ScanModel):
    """Directional focal/candidate identity in the named inventory source."""

    universe_id: Identity
    source_id: Identity
    focal: ExperimentIdentity
    candidate: ExperimentIdentity

    @property
    def pair_id(self) -> str:
        """Stable selection key, independent of names and observed results."""
        return overlap_digest(
            "plan", {"kind": "interaction_scan_pair.v1", **self.model_dump(mode="json")}
        )


class ScanReason(_ScanModel):
    """Machine-readable reason, optionally specific to an assignment cell."""

    code: Identity
    cell: CellId | None = None


class ScanCandidate(_ScanModel):
    """A visible pair and any exclusions determined without looking at outcomes."""

    key: PairKey
    entry: InventoryEntry
    reasons: Ordered[tuple[ScanReason, ...]]

    def _validate_overlap(self) -> Self:
        if self.key.candidate != self.entry.identity or self.key.candidate == self.key.focal:
            self._invalid_field("key", "incompatible_identity")
        return self


class ConfiguredExperimentRef(_ScanModel):
    """Saved declaration identity, without inventing an archived revision."""

    name: Identity
    definition_sha256: Sha256

    @property
    def sort_key(self) -> tuple[str, str]:
        """Canonical declaration ordering, independent of display labels."""
        return self.name, self.definition_sha256


class ConfiguredPairKey(_ScanModel):
    """Directional declared pair, including unresolved assignment histories."""

    universe_id: Identity
    source_id: Identity
    focal: ConfiguredExperimentRef
    candidate: ConfiguredExperimentRef

    def _validate_overlap(self) -> Self:
        if self.focal == self.candidate:
            self._invalid_field("key", "incompatible_identity")
        return self

    @property
    def pair_id(self) -> str:
        """Bind a declared pair without substituting a historical identity."""
        return overlap_digest(
            "plan", {"kind": "configured_interaction_pair.v1", **self.model_dump(mode="json")}
        )


class ConfiguredSetKey(_ScanModel):
    """Explicit focal-first declarations, including unresolved archived factors."""

    focal: ConfiguredExperimentRef
    candidates: Annotated[
        Ordered[tuple[ConfiguredExperimentRef, ...]], Field(min_length=2, max_length=4)
    ]

    def _validate_overlap(self) -> Self:
        if len({self.focal, *self.candidates}) != len(self.candidates) + 1:
            self._invalid_field("candidates", "duplicate_candidate")
        return self

    @property
    def assignments(self) -> tuple[str, ...]:
        """Keep every requested assignment, even without an archived identity."""
        return _combination_assignments(len(self.candidates))

    @property
    def contrasts(self) -> tuple[tuple[CombinationKind, str | None], ...]:
        """Use the same settings and changes as a resolved comparison."""
        return _combination_contrasts(len(self.candidates))


class UnresolvedScanCandidate(_ScanModel):
    """A saved candidate whose assignment identity cannot be reconstructed."""

    key: ConfiguredPairKey
    reasons: Annotated[Ordered[tuple[ScanReason, ...]], Field(min_length=1)]


def _same_candidate(
    left: ScanCandidate | UnresolvedScanCandidate,
    right: ScanCandidate | UnresolvedScanCandidate,
) -> bool:
    if left.key != right.key or left.reasons != right.reasons:
        return False
    if isinstance(left, ScanCandidate) and isinstance(right, ScanCandidate):
        return _same_regime(left.entry, right.entry) and left.entry.reasons == right.entry.reasons
    return isinstance(left, UnresolvedScanCandidate) and isinstance(right, UnresolvedScanCandidate)


class ScanMemberKey(_ScanModel):
    """One of three slots per candidate and planned metric."""

    pair: PairKey | ConfiguredPairKey
    metric: Identity
    contrast: ScanContrast


def _in_window(entry: InventoryEntry, start: datetime, end: datetime) -> bool:
    return entry.active_from < end and start < entry.active_until


def _regime(entry: InventoryEntry) -> tuple[str, str]:
    return entry.identity.target, entry.identity.experiment_id


def _same_regime(left: InventoryEntry, right: InventoryEntry) -> bool:
    fields = {"display_name", "reasons"}
    return left.model_dump(exclude=fields) == right.model_dump(exclude=fields)


def _keys(
    pair: PairKey | ConfiguredPairKey, metrics: tuple[OverlapMetric, ...]
) -> tuple[ScanMemberKey, ...]:
    return tuple(
        ScanMemberKey(pair=pair, metric=metric.name, contrast=contrast)
        for metric in metrics
        for contrast in SCAN_CONTRASTS
    )


class ConfiguredFactorLaw(_ScanModel):
    """Original assignment and admission facts for one configured factor."""

    factor: OverlapFactor
    archive_sha256: Sha256
    origin: Literal["sdk_v1", "external"]
    gate_basis: Literal["common_entry_archived_draws", "preassigned_roster"]
    admission: Literal["both_guaranteed", "joint_gate_required", "joint_gate_impossible"]
    rule_source_id: Identity
    rule_version: Identity
    independence_ref: Identity | None = None
    holdout_domain: Identity | None = None
    held_out_bps: Count = 0

    def _validate_overlap(self) -> Self:
        if self.held_out_bps > 10_000:
            self._invalid_field("held_out_bps", "invalid_value")
        return self


class ResolvedConfiguredAssignment(_ScanModel):
    """Actual archived assignment and its checked single-factor population rule."""

    entry: InventoryEntry
    admission_open: Instant
    law: ConfiguredFactorLaw
    population_id: Identity
    eligibility_rule_sha256: Sha256
    enrollment_rule_sha256: Sha256
    target: OverlapTarget

    def _validate_overlap(self) -> Self:
        if self.admission_open < self.entry.active_from:
            self._invalid_field("admission_open", "invalid_configured_window")
        factor = self.law.factor
        if self.entry.identity.sort_key != (factor.target, factor.experiment, factor.revision):
            self._invalid_field("law", "pair_identity_mismatch")
        if self.entry.archive_sha256 != self.law.archive_sha256:
            self._invalid_field("law", "archive_mismatch")
        if self.entry.arms != (factor.off, factor.on):
            self._invalid_field("law", "arm_mismatch")
        return self


class ConfiguredExperiment(_ScanModel):
    """Saved declaration, with original assignment facts only when resolved."""

    name: Identity
    definition_sha256: Sha256
    unit_namespace: Identity
    start: Instant
    end: Instant | None
    alpha: Annotated[StrictFloat, Field(gt=0, lt=1)]
    metrics: Ordered[tuple[OverlapMetric, ...]]
    metric_roles: Ordered[
        tuple[tuple[Identity, Literal["primary", "guardrail", "secondary", "unassigned"]], ...]
    ] = ()
    unsupported_metrics: Ordered[tuple[tuple[Identity, Identity], ...]] = ()
    assignment: ResolvedConfiguredAssignment | None = None
    archive_entry: InventoryEntry | None = None
    reasons: Ordered[tuple[ScanReason, ...]] = ()

    def _validate_overlap(self) -> Self:
        if self.end is not None and self.start >= self.end:
            self._invalid_field("window", "invalid_configured_window")
        names = tuple(metric.name for metric in self.metrics)
        unsupported = tuple(name for name, _ in self.unsupported_metrics)
        roles = tuple(name for name, _ in self.metric_roles)
        if len({*names, *unsupported}) != len(names) + len(unsupported):
            self._invalid_field("metrics", "duplicate_metric")
        if len(set(roles)) != len(roles):
            self._invalid_field("metric_roles", "duplicate_metric")
        if any(metric.role != "secondary" or metric.margin_abs != 0 for metric in self.metrics):
            self._invalid_field("metrics", "requires_exploratory_metric")
        if (
            self.archive_entry is not None
            and self.archive_entry.unit_namespace != self.unit_namespace
            and (
                self.assignment is not None
                or not any(reason.code == "unit_namespace_mismatch" for reason in self.reasons)
            )
        ):
            self._invalid_field("archive_entry", "unit_namespace_mismatch")
        if self.assignment is not None:
            entry = self.assignment.entry
            if entry.unit_namespace != self.unit_namespace:
                self._invalid_field("assignment", "unit_namespace_mismatch")
            if self.archive_entry is not None and (
                not _same_regime(entry, self.archive_entry)
                or entry.reasons != self.archive_entry.reasons
            ):
                self._invalid_field("archive_entry", "inventory_conflict")
        elif not self.reasons:
            self._invalid_field("reasons", "missing_unavailable_reason")
        object.__setattr__(
            self,
            "metrics",
            tuple(sorted(self.metrics, key=lambda metric: (metric.definition_sha256, metric.name))),
        )
        object.__setattr__(self, "metric_roles", tuple(sorted(self.metric_roles)))
        object.__setattr__(self, "unsupported_metrics", tuple(sorted(self.unsupported_metrics)))
        return self

    @property
    def ref(self) -> ConfiguredExperimentRef:
        """Retain the saved identity without requiring an assignment revision."""
        return ConfiguredExperimentRef(name=self.name, definition_sha256=self.definition_sha256)


class ConfiguredPairStudy(_ScanModel):
    """Exact directional pair scope, retained even when it cannot be measured."""

    declaration: ConfiguredPairKey
    key: PairKey | None = None
    entry_open: Instant | None = None
    study: OverlapStudy | None
    reasons: Ordered[tuple[ScanReason, ...]] = ()

    def _validate_overlap(self) -> Self:
        if self.key is not None and self.key.focal == self.key.candidate:
            self._invalid_field("key", "incompatible_identity")
        if self.study is None:
            if not self.reasons:
                self._invalid_field("reasons", "missing_unavailable_reason")
        elif (
            self.key is None or self.entry_open is None or self.study.entry_open != self.entry_open
        ):
            self._invalid_field("study", "incompatible_window")
        return self


class ConfiguredJointLaw(_ScanModel):
    """Original assignment-law references for three to five factors."""

    scheme: Literal["independent_unit_bernoulli"]
    origin: Literal["sdk_v1", "external"]
    archive_sha256: Annotated[Ordered[tuple[Sha256, ...]], Field(min_length=3, max_length=5)]
    gate_basis: Literal["common_entry_archived_draws", "preassigned_roster"]
    admission: Literal["both_guaranteed", "joint_gate_required", "joint_gate_impossible"]
    rule_source_id: Identity
    rule_version: Identity
    serving_barrier_id: Identity


class ConfiguredJointStudy(_ScanModel):
    """Claim-free population, fixed window, and actual ordered joint factors."""

    study_id: Identity
    unit_namespace: Identity
    population_id: Identity
    eligibility_rule_sha256: Sha256
    enrollment_rule_sha256: Sha256
    entry_open: Instant
    start: Instant
    end: Instant
    target: OverlapTarget
    factors: Annotated[Ordered[tuple[OverlapFactor, ...]], Field(min_length=3, max_length=5)]
    law: ConfiguredJointLaw
    metrics: Annotated[Ordered[tuple[OverlapMetric, ...]], Field(min_length=1)]

    def _validate_overlap(self) -> Self:
        if not self.entry_open < self.start < self.end:
            self._invalid_field("window", "window_out_of_order")
        if len(self.law.archive_sha256) != len(self.factors):
            self._invalid_field("law", "archive_count_mismatch")
        for values, reason in (
            (tuple(factor.target for factor in self.factors), "duplicate_target"),
            (tuple(factor.experiment for factor in self.factors), "duplicate_experiment"),
            (tuple(factor.arm_draw_id for factor in self.factors), "shared_arm_draw"),
            (
                tuple(factor.layer for factor in self.factors if factor.layer is not None),
                "same_layer",
            ),
        ):
            if len(set(values)) != len(values):
                self._invalid_field("factors", reason)
        law = self.law
        if law.admission == "joint_gate_impossible":
            self._invalid_field("law", "joint_gate_impossible")
        if self.target == "jointly_eligible" and law.admission != "both_guaranteed":
            self._invalid_field("target", "admission_not_guaranteed")
        if law.origin == "sdk_v1":
            if (law.gate_basis, law.rule_source_id, law.rule_version) != (
                "common_entry_archived_draws",
                "increment.assignment.protocol-v1",
                "1",
            ):
                self._invalid_field("law", "incompatible_sdk_law")
            if any(
                factor.target != (factor.layer or factor.experiment)
                or factor.off_weight + factor.on_weight != 10_000
                for factor in self.factors
            ):
                self._invalid_field("factors", "incompatible_sdk_factor")
        elif law.gate_basis != "preassigned_roster":
            self._invalid_field("law", "external_gates_not_preassigned")
        smallest_probability = prod(min(factor.arm_probabilities) for factor in self.factors)
        if float(smallest_probability) <= 0:
            self._invalid_field("law", "joint_probability_unrepresentable")
        if len({metric.name for metric in self.metrics}) != len(self.metrics):
            self._invalid_field("metrics", "duplicate_metric")
        if any(metric.role != "secondary" or metric.margin_abs != 0 for metric in self.metrics):
            self._invalid_field("metrics", "requires_exploratory_metric")
        object.__setattr__(
            self,
            "metrics",
            tuple(sorted(self.metrics, key=lambda metric: (metric.definition_sha256, metric.name))),
        )
        return self

    @property
    def study_sha256(self) -> str:
        """Bind the complete joint study, without any launch claim."""
        return overlap_digest("study", self.model_dump(mode="json"))


class ConfiguredSetStudy(_ScanModel):
    """One explicitly requested joint study in focal-first factor order."""

    request: ConfiguredSetKey
    focal: ExperimentIdentity | None = None
    declaration: InteractionCombination | ConfiguredSetKey
    entry_open: Instant | None = None
    study: ConfiguredJointStudy | None
    reasons: Ordered[tuple[ScanReason, ...]] = ()

    def _validate_overlap(self) -> Self:
        if isinstance(self.declaration, ConfiguredSetKey):
            if self.declaration != self.request:
                self._invalid_field("declaration", "scope_mismatch")
        elif self.focal is None or self.focal in self.declaration.candidates:
            self._invalid_field("declaration", "incompatible_identity")
        if self.study is None:
            if not self.reasons:
                self._invalid_field("reasons", "missing_unavailable_reason")
        elif (
            self.entry_open is None
            or self.study.entry_open != self.entry_open
            or isinstance(self.declaration, ConfiguredSetKey)
        ):
            self._invalid_field("study", "incompatible_window")
        return self


def _configured_entry(experiment: ConfiguredExperiment) -> InventoryEntry | None:
    if experiment.archive_entry is not None:
        return experiment.archive_entry
    return experiment.assignment.entry if experiment.assignment is not None else None


def _configured_concurrent(focal: ConfiguredExperiment, candidate: ConfiguredExperiment) -> bool:
    """Reserve unknown concurrency unless actual validity bounds exclude it."""
    entry = _configured_entry(candidate)
    if entry is None:
        return True
    return focal.start < entry.active_until and (focal.end is None or entry.active_from < focal.end)


class ConfiguredInteractionFamily(_ScanModel):
    """Outcome-independent configured pairs and separately requested joint sets."""

    source_id: Identity
    universe_id: Identity
    unit_namespace: Identity
    definitions_sha256: Sha256
    mapping_sha256: Sha256
    cutoff: Instant
    covered_from: Instant | None
    complete_through: Instant | None
    experiments: Annotated[Ordered[tuple[ConfiguredExperiment, ...]], Field(min_length=1)]
    pair_studies: Ordered[tuple[ConfiguredPairStudy, ...]]
    set_studies: Ordered[tuple[ConfiguredSetStudy, ...]] = ()

    _by_name_index: Mapping[str, ConfiguredExperiment] = PrivateAttr()
    _by_identity_index: Mapping[ExperimentIdentity, ConfiguredExperiment] = PrivateAttr()
    _pairs_index: Mapping[tuple[ExperimentIdentity, ExperimentIdentity], ConfiguredPairStudy] = (
        PrivateAttr()
    )
    _declared_pairs_index: Mapping[ConfiguredPairKey, ConfiguredPairStudy] = PrivateAttr()
    _sets_index: Mapping[ExperimentIdentity, tuple[ConfiguredSetStudy, ...]] = PrivateAttr()
    _family_members_cache: tuple[ScanMemberKey, ...] = PrivateAttr()
    _adjustment_family_id_cache: str = PrivateAttr()
    _combination_family_id_cache: str = PrivateAttr()
    _inventory_cache: InteractionInventory = PrivateAttr()

    def _validate_overlap(self) -> Self:
        if len({item.name for item in self.experiments}) != len(self.experiments):
            self._invalid_field("experiments", "duplicate_name")
        entries = tuple(
            entry for item in self.experiments if (entry := _configured_entry(item)) is not None
        )
        if len({entry.identity for entry in entries}) != len(entries):
            self._invalid_field("experiments", "duplicate_identity")
        if (
            self.covered_from is not None
            and self.complete_through is not None
            and self.covered_from > self.complete_through
        ):
            self._invalid_field("complete_through", "coverage_out_of_order")
        if any(
            bound is not None and bound > self.cutoff
            for bound in (self.covered_from, self.complete_through)
        ):
            self._invalid_field("cutoff", "coverage_after_cutoff")
        experiments = tuple(sorted(self.experiments, key=lambda item: item.ref.sort_key))
        object.__setattr__(self, "experiments", experiments)
        assert self.__pydantic_private__ is not None
        self.__pydantic_private__["_by_name_index"] = MappingProxyType(
            {item.name: item for item in experiments}
        )
        pairs = tuple(
            sorted(
                self.pair_studies,
                key=lambda item: (
                    item.declaration.focal.sort_key,
                    item.declaration.candidate.sort_key,
                ),
            )
        )
        object.__setattr__(self, "pair_studies", pairs)
        expected = {
            (focal.ref, candidate.ref)
            for focal in experiments
            for candidate in experiments
            if focal.name != candidate.name and _configured_concurrent(focal, candidate)
        }
        actual = {(item.declaration.focal, item.declaration.candidate) for item in pairs}
        if len(actual) != len(pairs) or actual != expected:
            self._invalid_field("pair_studies", "duplicate_or_missing_pair")
        for item in pairs:
            declaration = item.declaration
            if (declaration.source_id, declaration.universe_id) != (
                self.source_id,
                self.universe_id,
            ):
                self._invalid_field("pair_studies", "source_mismatch")
            focal = self._by_name[declaration.focal.name]
            candidate = self._by_name[declaration.candidate.name]
            focal_entry, candidate_entry = _configured_entry(focal), _configured_entry(candidate)
            expected_key = None
            if focal_entry is not None and candidate_entry is not None:
                expected_key = PairKey(
                    source_id=self.source_id,
                    universe_id=self.universe_id,
                    focal=focal_entry.identity,
                    candidate=candidate_entry.identity,
                )
            if item.key != expected_key:
                self._invalid_field("pair_studies", "pair_identity_mismatch")
            self._check_study(item.entry_open, item.study, (focal, candidate), pair=True)
        seen: set[tuple[ConfiguredExperimentRef, frozenset[ConfiguredExperimentRef]]] = set()
        for item in self.set_studies:
            references = (item.request.focal, *item.request.candidates)
            if any(
                reference.name not in self._by_name
                or self._by_name[reference.name].ref != reference
                for reference in references
            ):
                self._invalid_field("set_studies", "unknown_experiment")
            key = (item.request.focal, frozenset(item.request.candidates))
            if key in seen:
                self._invalid_field("set_studies", "duplicate_combination")
            seen.add(key)
            configured = tuple(self._by_name[reference.name] for reference in references)
            entries = tuple(_configured_entry(experiment) for experiment in configured)
            focal_entry = entries[0]
            if item.focal != (focal_entry.identity if focal_entry is not None else None):
                self._invalid_field("set_studies", "focal_identity_mismatch")
            if any(entry is None for entry in entries):
                if item.declaration != item.request:
                    self._invalid_field("set_studies", "requires_declared_combination")
            else:
                expected_declaration = InteractionCombination(
                    candidates=tuple(entry.identity for entry in entries[1:] if entry is not None),
                    joint_assignment="independent_unit_bernoulli",
                )
                if item.declaration != expected_declaration:
                    self._invalid_field("set_studies", "pair_identity_mismatch")
            self._check_study(item.entry_open, item.study, configured, pair=False)
        object.__setattr__(
            self,
            "set_studies",
            tuple(
                sorted(
                    self.set_studies,
                    key=lambda item: (
                        item.request.focal.sort_key,
                        tuple(reference.sort_key for reference in item.request.candidates),
                    ),
                )
            ),
        )
        self._cache_family()
        return self

    def _check_study(
        self,
        entry_open: datetime | None,
        study: OverlapStudy | ConfiguredJointStudy | None,
        configured: tuple[ConfiguredExperiment, ...],
        *,
        pair: bool,
    ) -> None:
        field = "pair_studies" if pair else "set_studies"
        assignments = tuple(item.assignment for item in configured)
        resolved = tuple(assignment for assignment in assignments if assignment is not None)
        expected_entry = (
            max(assignment.admission_open for assignment in resolved)
            if len(resolved) == len(configured)
            else None
        )
        if entry_open != expected_entry:
            self._invalid_field(field, "incompatible_window")
        if study is None:
            return
        focal = configured[0]
        if len(resolved) != len(configured) or focal.end is None:
            self._invalid_field(field, "assignment_law_unavailable")
        if (study.entry_open, study.start, study.end) != (entry_open, focal.start, focal.end):
            self._invalid_field(field, "incompatible_window")
        if study.unit_namespace != self.unit_namespace or any(
            item.unit_namespace != self.unit_namespace for item in configured
        ):
            self._invalid_field(field, "unit_namespace_mismatch")
        ordered = (
            tuple(sorted(resolved, key=lambda item: item.entry.identity.sort_key))
            if pair
            else resolved
        )
        originals = tuple(item.law for item in ordered)
        factors = (study.a, study.b) if isinstance(study, OverlapStudy) else study.factors
        if factors != tuple(law.factor for law in originals):
            self._invalid_field(field, "pair_identity_mismatch")
        if study.law.archive_sha256 != tuple(law.archive_sha256 for law in originals):
            self._invalid_field(field, "archive_mismatch")
        if study.metrics != focal.metrics or not focal.metrics:
            self._invalid_field(field, "metric_mismatch")
        if any(item.entry.active_until < study.end for item in resolved):
            self._invalid_field(field, "incompatible_experiment")
        if any(
            law.origin != study.law.origin or law.gate_basis != study.law.gate_basis
            for law in originals
        ):
            self._invalid_field(field, "law_mismatch")
        if any(law.admission == "joint_gate_impossible" for law in originals):
            admission = "joint_gate_impossible"
        elif all(law.admission == "both_guaranteed" for law in originals):
            admission = "both_guaranteed"
        else:
            admission = "joint_gate_required"
        if study.law.admission != admission:
            self._invalid_field(field, "law_mismatch")
        if study.law.origin == "external" and (
            originals[0].independence_ref is None
            or any(law.independence_ref != originals[0].independence_ref for law in originals)
        ):
            self._invalid_field(field, "independence_mismatch")

    def _cache_family(self) -> None:
        private = self.__pydantic_private__
        assert private is not None
        private["_by_identity_index"] = MappingProxyType(
            {
                entry.identity: item
                for item in self.experiments
                if (entry := _configured_entry(item)) is not None
            }
        )
        private["_pairs_index"] = MappingProxyType(
            {
                (item.key.focal, item.key.candidate): item
                for item in self.pair_studies
                if item.key is not None
            }
        )
        private["_declared_pairs_index"] = MappingProxyType(
            {item.declaration: item for item in self.pair_studies}
        )
        private["_sets_index"] = MappingProxyType(
            {
                entry.identity: tuple(
                    study for study in self.set_studies if study.request.focal == item.ref
                )
                for item in self.experiments
                if (entry := _configured_entry(item)) is not None
            }
        )
        private["_family_members_cache"] = tuple(
            member
            for item in self.pair_studies
            for member in _keys(
                item.declaration, self._by_name[item.declaration.focal.name].metrics
            )
        )
        private["_adjustment_family_id_cache"] = overlap_digest(
            "family",
            {
                "kind": "configured_interaction_pairs.v1",
                "family": self.model_dump(
                    mode="json",
                    exclude={
                        "set_studies": True,
                        "experiments": {
                            "__all__": {
                                "archive_entry": {"display_name"},
                                "assignment": {"entry": {"display_name"}},
                            }
                        },
                    },
                ),
                "members": [member.model_dump(mode="json") for member in self.family_members],
            },
        )
        private["_combination_family_id_cache"] = overlap_digest(
            "family",
            {
                "kind": "configured_interaction_sets.v1",
                "pair_family_id": self.adjustment_family_id,
                "sets": [item.model_dump(mode="json") for item in self.set_studies],
            },
        )
        entries = tuple(
            entry for item in self.experiments if (entry := _configured_entry(item)) is not None
        )
        complete = (
            len(entries) == len(self.experiments)
            and self.covered_from is not None
            and self.complete_through is not None
        )
        private["_inventory_cache"] = InteractionInventory(
            source_id=self.source_id,
            universe_id=self.universe_id,
            version=self.definitions_sha256,
            digest=self.mapping_sha256,
            covered_from=self.covered_from,
            complete_through=self.complete_through,
            coverage="complete" if complete else "partial",
            entries=entries,
        )

    @property
    def _by_name(self) -> Mapping[str, ConfiguredExperiment]:
        return self._by_name_index

    @property
    def _by_identity(self) -> Mapping[ExperimentIdentity, ConfiguredExperiment]:
        return self._by_identity_index

    @property
    def _pairs(self) -> Mapping[tuple[ExperimentIdentity, ExperimentIdentity], ConfiguredPairStudy]:
        return self._pairs_index

    @property
    def _declared_pairs(self) -> Mapping[ConfiguredPairKey, ConfiguredPairStudy]:
        return self._declared_pairs_index

    @property
    def _sets(self) -> Mapping[ExperimentIdentity, tuple[ConfiguredSetStudy, ...]]:
        return self._sets_index

    @property
    def alpha(self) -> float:
        """Respect every saved analysis budget without changing the saved plans."""
        return min(item.alpha for item in self.experiments)

    @property
    def family_members(self) -> tuple[ScanMemberKey, ...]:
        """All directed supported-metric slots, including unavailable pairs."""
        return self._family_members_cache

    @property
    def adjustment_family_size(self) -> int:
        """Protected pair count, independent of the displayed focal."""
        return len(self.family_members)

    @property
    def adjustment_family_id(self) -> str:
        """Scientific pair-family identity, independent of requested joint sets."""
        return self._adjustment_family_id_cache

    @property
    def combination_family_size(self) -> int:
        """Separate budget across every explicitly requested set and metric."""
        return sum(
            len(self._by_name[item.request.focal.name].metrics) * len(item.request.contrasts)
            for item in self.set_studies
        )

    @property
    def combination_family_id(self) -> str:
        """Bind the requested joint settings without changing the pair budget."""
        return self._combination_family_id_cache

    def scope_for(self, name: str) -> ScanScope:
        """Use valid pair bounds, or the focal opening, only for roster coverage."""
        focal = self.experiment_for(name)
        if not focal.metrics:
            self._invalid_field("metrics", "unsupported_metrics")
        if focal.end is None:
            self._invalid_field("focal", "missing_fixed_horizon")
        assignment = focal.assignment
        if assignment is None:
            self._invalid_field("focal", "assignment_law_unavailable")
        if assignment.admission_open >= focal.start:
            self._invalid_field("focal", "incompatible_window")
        entry_open = min(
            (
                item.entry_open
                for item in self.pair_studies
                if item.declaration.focal == focal.ref
                and item.entry_open is not None
                and item.entry_open < focal.start
            ),
            default=assignment.admission_open,
        )
        return ScanScope(
            source_id=self.source_id,
            universe_id=self.universe_id,
            focal=FocalStudy(
                entry=assignment.entry,
                population_id=assignment.population_id,
                eligibility_rule_sha256=assignment.eligibility_rule_sha256,
                enrollment_rule_sha256=assignment.enrollment_rule_sha256,
                target=assignment.target,
            ),
            entry_open=entry_open,
            start=focal.start,
            end=focal.end,
            cutoff=self.cutoff,
            alpha=self.alpha,
        )

    @property
    def _inventory(self) -> InteractionInventory:
        return self._inventory_cache

    def plan_for(self, name: str) -> InteractionScanPlan:
        """Prepare one focal view of the same configured discovery request."""
        scope = self.scope_for(name)
        return InteractionScanPlan(
            scope=scope,
            inventory=self._inventory,
            metrics=self._by_name[name].metrics,
            configured_family=self,
        )

    def pair_descriptor(self, key: PairKey | ConfiguredPairKey) -> ConfiguredPairStudy | None:
        """Resolve a displayed pair's actual or unresolved metadata."""
        if (key.source_id, key.universe_id) != (self.source_id, self.universe_id):
            return None
        if isinstance(key, ConfiguredPairKey):
            return self._declared_pairs.get(key)
        return self._pairs.get((key.focal, key.candidate))

    def study_for(
        self, focal: ExperimentIdentity, candidate: ExperimentIdentity
    ) -> OverlapStudy | None:
        """Return the exact expected pair, never the outer bookkeeping scope."""
        item = self._pairs.get((focal, candidate))
        return item.study if item is not None else None

    def combinations_for(
        self, focal: ExperimentIdentity
    ) -> tuple[InteractionCombination | ConfiguredSetKey, ...]:
        """Return the focal's explicit sets in canonical declaration order."""
        return tuple(item.declaration for item in self._sets.get(focal, ()))

    def experiment_for(self, name: str) -> ConfiguredExperiment:
        """Resolve the saved declaration used to construct a focal request."""
        item = self._by_name.get(name)
        if item is None:
            self._invalid_field("focal", "unknown_experiment")
        return item


class InteractionScanPlan(_ScanModel):
    """A canonical outcome-blind family, even when some pairs cannot be measured."""

    scope: ScanScope
    inventory: InteractionInventory
    metrics: Ordered[tuple[OverlapMetric, ...]]
    combination_registration: CombinationRegistration | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    configured_family: ConfiguredInteractionFamily | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    def _validate_overlap(self) -> Self:
        scope, inventory = self.scope, self.inventory
        if (scope.universe_id, scope.source_id) != (inventory.universe_id, inventory.source_id):
            self._invalid_field("inventory", "source_mismatch")
        if not self.metrics or len({metric.name for metric in self.metrics}) != len(self.metrics):
            self._invalid_field("metrics", "missing_or_duplicate_metric")
        focal = scope.focal.entry
        for entry in inventory.entries:
            if entry.identity == focal.identity and not _same_regime(focal, entry):
                self._invalid_field("focal", "inventory_conflict")
        ordered = sorted(self.metrics, key=lambda metric: (metric.definition_sha256, metric.name))
        object.__setattr__(self, "metrics", tuple(ordered))
        if self.combination_registration is not None:
            self._check_combinations(self.combination_registration)
        if self.configured_family is not None:
            self._check_configured_family(self.configured_family)
        return self

    def _check_configured_family(self, family: ConfiguredInteractionFamily) -> None:
        focal = family._by_identity.get(self.scope.focal.entry.identity)
        if focal is None:
            self._invalid_field("configured_family", "focal_identity_mismatch")
        expected = family.scope_for(focal.name)
        exclude_scope = {"focal": {"entry": {"display_name"}}}
        if self.scope.model_dump(exclude=exclude_scope) != expected.model_dump(
            exclude=exclude_scope
        ):
            self._invalid_field("configured_family", "scope_mismatch")
        exclude_roster = {"entries": {"__all__": {"display_name"}}}
        if self.inventory.model_dump(exclude=exclude_roster) != family._inventory.model_dump(
            exclude=exclude_roster
        ):
            self._invalid_field("configured_family", "inventory_conflict")
        if self.metrics != focal.metrics:
            self._invalid_field("configured_family", "metric_mismatch")
        if self.combination_registration is not None:
            self._invalid_field("combination_registration", "configured_family_has_no_registration")

    def _check_combinations(self, registration: CombinationRegistration) -> None:
        if registration.scope != self.scope or registration.metrics != self.metrics:
            self._invalid_field("combination_registration", "combination_scope_mismatch")
        allowed = {
            candidate.entry.identity
            for candidate in self.candidates
            if isinstance(candidate, ScanCandidate) and not candidate.reasons
        }
        focal = self.scope.focal.entry.identity
        seen: set[frozenset[ExperimentIdentity]] = set()
        for item in registration.combinations:
            others = frozenset(item.candidates)
            if not others <= allowed:
                self._invalid_field(
                    "combination_registration", "incompatible_combination_candidate"
                )
            identities = (focal, *item.candidates)
            if len({entry.target for entry in identities}) != len(identities) or len(
                {entry.experiment_id for entry in identities}
            ) != len(identities):
                self._invalid_field("combination_registration", "repeated_combination_regime")
            if others in seen:
                self._invalid_field("combination_registration", "duplicate_combination")
            seen.add(others)

    @property
    def combinations(self) -> tuple[InteractionCombination | ConfiguredSetKey, ...]:
        """Combination sets in their registered order."""
        if self.configured_family is not None:
            return self.configured_family.combinations_for(self.scope.focal.entry.identity)
        registration = self.combination_registration
        return registration.combinations if registration is not None else ()

    @property
    def combination_family_size(self) -> int:
        """Number of registered combination rows, including unavailable ones."""
        if self.configured_family is not None:
            return self.configured_family.combination_family_size
        return len(self.metrics) * sum(len(item.contrasts) for item in self.combinations)

    @property
    def roster_coverage(self) -> ScanCoverage:
        """Coverage of the frozen roster, separate from coverage at the look."""
        if self.configured_family is not None:
            return "complete" if self.inventory._covers(self.scope) else "partial"
        return self.inventory.coverage_for(self.scope)

    @property
    def candidates(self) -> tuple[ScanCandidate | UnresolvedScanCandidate, ...]:
        """All concurrent candidates, including incompatible assignment regimes."""
        return self.candidates_for(self.inventory)

    def candidates_for(
        self, inventory: InteractionInventory | ObservedInventory
    ) -> tuple[ScanCandidate | UnresolvedScanCandidate, ...]:
        """Apply the same outcome-free scope to the observed or the frozen roster."""
        scope, focal = self.scope, self.scope.focal.entry
        regimes: dict[tuple[str, str], set[str]] = {_regime(focal): {focal.identity.revision}}
        focal_reasons = focal.reasons
        for entry in inventory.entries:
            if _in_window(entry, scope.entry_open, scope.end):
                regimes.setdefault(_regime(entry), set()).add(entry.identity.revision)
            if entry.identity == focal.identity:
                focal_reasons += entry.reasons
        result: list[ScanCandidate | UnresolvedScanCandidate] = []
        for entry in inventory.entries:
            if entry.identity == focal.identity or not _in_window(entry, scope.start, scope.end):
                continue
            reasons = [*entry.reasons, *focal_reasons]
            key = PairKey(
                universe_id=scope.universe_id,
                source_id=scope.source_id,
                focal=focal.identity,
                candidate=entry.identity,
            )
            configured = self.configured_family
            declared = (
                configured._pairs.get((key.focal, key.candidate))
                if configured is not None
                else None
            )
            entry_open = declared.entry_open if declared is not None else scope.entry_open
            if (
                entry_open is not None and entry.active_from > entry_open
            ) or entry.active_until < scope.end:
                reasons.append("incompatible_window")
            if declared is not None:
                reasons.extend(reason.code for reason in declared.reasons)
            if len(regimes[_regime(entry)]) > 1 or len(regimes[_regime(focal)]) > 1:
                reasons.append("allocation_switch")
            if entry.unit_namespace != focal.unit_namespace:
                reasons.append("unit_namespace_mismatch")
            if len(entry.arms) != 2:
                reasons.append("unsupported_arms")
            if entry.archive_sha256 is None:
                reasons.append("archive_missing")
            result.append(
                ScanCandidate(
                    key=key,
                    entry=entry,
                    reasons=tuple(ScanReason(code=code) for code in dict.fromkeys(reasons)),
                )
            )
        if self.configured_family is not None:
            focal_ref = self.configured_family._by_identity[focal.identity].ref
            result.extend(
                UnresolvedScanCandidate(key=item.declaration, reasons=item.reasons)
                for item in self.configured_family.pair_studies
                if item.declaration.focal == focal_ref and item.key is None
            )
        return tuple(result)

    def matches_observed_roster(self, observed: ObservedInventory) -> bool:
        """Check for drift in candidate identity or declared scope, ignoring names."""
        if self.configured_family is not None:
            entries = tuple(
                entry
                for item in self.configured_family.experiments
                if (entry := _configured_entry(item)) is not None
            )
            if len(entries) != len(self.configured_family.experiments):
                return False
            expected = {entry.identity: entry for entry in entries}
            actual = {entry.identity: entry for entry in observed.entries}
            if expected.keys() != actual.keys() or any(
                not _same_regime(entry, actual[identity])
                or entry.reasons != actual[identity].reasons
                for identity, entry in expected.items()
            ):
                return False
            return True
        focal = self.scope.focal.entry
        if any(
            entry.identity == focal.identity and not _same_regime(focal, entry)
            for entry in observed.entries
        ):
            return False
        frozen, actual = self.candidates, self.candidates_for(observed)
        return len(frozen) == len(actual) and all(
            isinstance(a, ScanCandidate)
            and isinstance(b, ScanCandidate)
            and _same_regime(a.entry, b.entry)
            and a.reasons == b.reasons
            for a, b in zip(frozen, actual, strict=True)
        )

    @property
    def family_members(self) -> tuple[ScanMemberKey, ...]:
        """Canonical candidate, metric-definition and contrast order."""
        return tuple(
            key for candidate in self.candidates for key in _keys(candidate.key, self.metrics)
        )

    @property
    def family_size(self) -> int:
        """Fixed divisor, zero when the roster has no candidates."""
        return len(self.candidates) * len(self.metrics) * len(SCAN_CONTRASTS)

    @property
    def adjustment_size(self) -> int:
        """Protect the configured request, or the legacy focal-only family."""
        family = self.configured_family
        return family.adjustment_family_size if family is not None else self.family_size

    @property
    def adjustment_family_id(self) -> str:
        """Shared pair-family identity across configured focal views."""
        family = self.configured_family
        return family.adjustment_family_id if family is not None else self.family_id

    @property
    def combination_family_id(self) -> str | None:
        """Identify the separate configured or prospectively registered sets."""
        family = self.configured_family
        if family is not None:
            return family.combination_family_id
        registration = self.combination_registration
        return registration.registration_id if registration is not None else None

    @property
    def plan_id(self) -> str:
        """Bind the outcome-free declaration without binding presentation labels."""
        return overlap_digest(
            "plan",
            {
                "kind": "interaction_scan.v1",
                "scope": self.scope.model_dump(
                    mode="json", exclude={"focal": {"entry": {"display_name"}}}
                ),
                "inventory": self.inventory.model_dump(
                    mode="json", exclude={"entries": {"__all__": {"display_name"}}}
                ),
                "metrics": [metric.model_dump(mode="json") for metric in self.metrics],
                **(
                    {"combination_registration": self.combination_registration.registration_id}
                    if self.combination_registration is not None
                    else {}
                ),
                **(
                    {
                        "configured_family": {
                            "pair_family_id": self.configured_family.adjustment_family_id,
                            "combination_family_id": self.configured_family.combination_family_id,
                        }
                    }
                    if self.configured_family is not None
                    else {}
                ),
            },
        )

    @property
    def family_id(self) -> str:
        """Identify the whole fixed family, never an original pair family."""
        return overlap_digest(
            "family",
            {
                "kind": "interaction_scan.v1",
                "plan_id": self.plan_id,
                "members": [member.model_dump(mode="json") for member in self.family_members],
            },
        )


def freeze_interaction_scan(
    *,
    inventory: InteractionInventory,
    focal: FocalStudy,
    metrics: tuple[OverlapMetric, ...],
    entry_open: datetime,
    start: datetime,
    end: datetime,
    cutoff: datetime,
    alpha: float,
    combination_registration: CombinationRegistration | None = None,
) -> InteractionScanPlan:
    """Freeze a family from an inventory and study declaration, without outcomes."""
    scope = ScanScope(
        universe_id=inventory.universe_id,
        source_id=inventory.source_id,
        focal=focal,
        entry_open=entry_open,
        start=start,
        end=end,
        cutoff=cutoff,
        alpha=alpha,
    )
    return InteractionScanPlan(
        scope=scope,
        inventory=inventory,
        metrics=metrics,
        combination_registration=combination_registration,
    )


class MetricIssue(_ScanModel):
    """Reasons why a particular planned metric cannot use an otherwise matched pair."""

    metric: Identity
    reasons: Ordered[tuple[ScanReason, ...]]


def _metric_issues(
    scan: InteractionScanPlan, pair: OverlapPlan | OverlapStudy
) -> tuple[MetricIssue, ...]:
    by_name = {metric.name: metric for metric in pair.metrics}
    issues = []
    for metric in scan.metrics:
        actual = by_name.get(metric.name)
        if actual is None:
            code = "metric_missing"
        elif (actual.definition_sha256, actual.unit, actual.kind) != (
            metric.definition_sha256,
            metric.unit,
            metric.kind,
        ):
            code = "metric_mismatch"
        else:
            continue
        issues.append(MetricIssue(metric=metric.name, reasons=(ScanReason(code=code),)))
    return tuple(issues)


class CapturedPair(_ScanModel):
    """Validated bounded overlap evidence, with its original A/B orientation."""

    kind: Literal["captured"] = "captured"
    evidence: OverlapEvidence
    focal_side: FactorId
    metric_issues: Ordered[tuple[MetricIssue, ...]] = ()


class CapturedAssignmentPair(_ScanModel):
    """Claim-free bounded assignment evidence in its original A/B orientation."""

    kind: Literal["assignment"] = "assignment"
    evidence: JointAssignmentEvidence
    focal_side: FactorId
    metric_issues: Ordered[tuple[MetricIssue, ...]] = ()


class UnavailablePair(_ScanModel):
    """Local evidence gap, independent of the scope's inventory coverage."""

    kind: Literal["unavailable"] = "unavailable"
    reasons: Annotated[Ordered[tuple[ScanReason, ...]], Field(min_length=1)]


class PairInput(_ScanModel):
    """One visible candidate and its bounded evidence or typed unavailability."""

    candidate: ScanCandidate | UnresolvedScanCandidate
    value: Annotated[
        CapturedPair | CapturedAssignmentPair | UnavailablePair, Field(discriminator="kind")
    ]


def _pair_scope_issue(
    scope: ScanScope,
    candidate: ScanCandidate,
    *,
    pair_plan: OverlapPlan | OverlapStudy,
    focal_side: FactorId,
    configured_family: ConfiguredInteractionFamily | None = None,
) -> str | None:
    focal = scope.focal
    if focal_side == "A":
        focal_factor, other_factor = pair_plan.a, pair_plan.b
        focal_archive, other_archive = pair_plan.law.archive_sha256
    else:
        focal_factor, other_factor = pair_plan.b, pair_plan.a
        other_archive, focal_archive = pair_plan.law.archive_sha256
    factors = ((focal.entry, focal_factor), (candidate.entry, other_factor))
    if any(
        entry.identity.sort_key != (factor.target, factor.experiment, factor.revision)
        for entry, factor in factors
    ):
        return "pair_identity_mismatch"
    if any(entry.arms != (factor.off, factor.on) for entry, factor in factors):
        return "arm_mismatch"
    if (focal.entry.archive_sha256, candidate.entry.archive_sha256) != (
        focal_archive,
        other_archive,
    ):
        return "archive_mismatch"
    if not pair_plan.unit_namespace == focal.entry.unit_namespace == candidate.entry.unit_namespace:
        return "unit_namespace_mismatch"
    expected_study = None
    if configured_family is not None:
        expected_study = configured_family.study_for(focal.entry.identity, candidate.entry.identity)
        if expected_study is None:
            return "study_unavailable"
        if not isinstance(pair_plan, OverlapStudy):
            return "requires_claim_free_study"
    population = expected_study if expected_study is not None else focal
    for actual, expected, reason in (
        (pair_plan.population_id, population.population_id, "population_mismatch"),
        (
            pair_plan.eligibility_rule_sha256,
            population.eligibility_rule_sha256,
            "eligibility_rule_mismatch",
        ),
        (
            pair_plan.enrollment_rule_sha256,
            population.enrollment_rule_sha256,
            "enrollment_rule_mismatch",
        ),
        (pair_plan.target, population.target, "target_mismatch"),
    ):
        if actual != expected:
            return reason
    if expected_study is not None:
        if (
            (pair_plan.entry_open, pair_plan.start, pair_plan.end)
            != (expected_study.entry_open, scope.start, scope.end)
            or candidate.entry.active_from > expected_study.entry_open
            or candidate.entry.active_until < scope.end
        ):
            return "incompatible_window"
        return None if pair_plan == expected_study else "study_mismatch"
    if (
        (pair_plan.entry_open, pair_plan.start, pair_plan.end)
        != (scope.entry_open, scope.start, scope.end)
        or candidate.entry.active_from > scope.entry_open
        or candidate.entry.active_until < scope.end
    ):
        return "incompatible_window"
    return None


def _check_exchange(
    plan: InteractionScanPlan,
    observed: ObservedInventory | None,
    coverage: ScanCoverage,
    candidates: tuple[ScanCandidate | UnresolvedScanCandidate, ...],
) -> None:
    observed_coverage = "not_captured" if observed is None else observed.coverage_for(plan.scope)
    keys = tuple(candidate.key for candidate in candidates)
    actual = set(keys)
    frozen = {candidate.key: candidate for candidate in plan.candidates}
    expected = frozen.keys()
    if len(actual) != len(keys) or not expected <= actual:
        refuse(SCAN_INVALID, field="candidates", reason="duplicate_or_missing_candidate")
    scope = plan.scope
    for key in keys:
        expected_focal: ExperimentIdentity | ConfiguredExperimentRef | None = (
            scope.focal.entry.identity
        )
        if isinstance(key, ConfiguredPairKey):
            family = plan.configured_family
            if family is None or key not in family._declared_pairs:
                refuse(SCAN_INVALID, field="candidates", reason="scope_mismatch")
            expected_focal = family._by_identity[scope.focal.entry.identity].ref
        if (key.universe_id, key.source_id, key.focal) != (
            scope.universe_id,
            scope.source_id,
            expected_focal,
        ):
            refuse(SCAN_INVALID, field="candidates", reason="scope_mismatch")
    for candidate in candidates:
        original = frozen.get(candidate.key)
        if original is not None and not _same_candidate(original, candidate):
            refuse(SCAN_INVALID, field="candidates", reason="frozen_candidate_mismatch")
    if coverage == "complete" and (
        plan.roster_coverage != "complete"
        or observed_coverage != "complete"
        or expected != actual
        or observed is None
        or not plan.matches_observed_roster(observed)
    ):
        refuse(SCAN_INVALID, field="coverage", reason="unproved_complete")


class ScanCapture(_ScanModel):
    """One fixed-look exchange; no raw source rows, even when coverage is partial."""

    plan: InteractionScanPlan
    observed_inventory: ObservedInventory | None
    coverage: ScanCoverage
    pairs: Ordered[tuple[PairInput, ...]]

    def _validate_overlap(self) -> Self:
        _check_exchange(
            self.plan,
            self.observed_inventory,
            self.coverage,
            tuple(pair.candidate for pair in self.pairs),
        )
        for pair in self.pairs:
            if isinstance(pair.value, (CapturedPair, CapturedAssignmentPair)):
                if not isinstance(pair.candidate, ScanCandidate):
                    self._invalid_field("pairs", "unresolved_assignment_identity")
                self.plan.scope.require_cutoff(pair.value.evidence.capture.cutoff)
                if isinstance(pair.value, CapturedAssignmentPair):
                    if self.plan.configured_family is None:
                        self._invalid_field("pairs", "configured_family_missing")
                    study = pair.value.evidence.study
                else:
                    study = pair.value.evidence.plan
                issue = _pair_scope_issue(
                    self.plan.scope,
                    pair.candidate,
                    pair_plan=study,
                    focal_side=pair.value.focal_side,
                    configured_family=self.plan.configured_family,
                )
                if issue is not None:
                    self._invalid_field("pairs", issue)
                if pair.value.metric_issues != _metric_issues(self.plan, study):
                    self._invalid_field("metric_issues", "metric_issue_mismatch")
        return self

    @property
    def capture_id(self) -> str:
        """Bind this look to the observed roster and original bounded receipts."""
        observed = self.observed_inventory
        pairs = []
        for pair in self.pairs:
            value = pair.value
            pairs.append(
                {
                    "candidate": pair.candidate.model_dump(
                        mode="json", exclude={"entry": {"display_name"}}
                    ),
                    "input": value.model_dump(mode="json", exclude={"evidence"}),
                    "evidence_sha256": (
                        value.evidence.evidence_sha256
                        if isinstance(value, (CapturedPair, CapturedAssignmentPair))
                        else None
                    ),
                }
            )
        return overlap_digest(
            "evidence",
            {
                "kind": "interaction_scan.v1",
                "plan_id": self.plan.plan_id,
                "coverage": self.coverage,
                "observed": observed._receipt_payload() if observed is not None else None,
                "pairs": pairs,
            },
        )

    @property
    def no_candidates(self) -> bool:
        """Whether the named inventory supports a genuine empty result."""
        return self.coverage == "complete" and not self.pairs


class ScanCellCounts(_ScanModel):
    """Denominators associated with a contrast, without unit-level data."""

    cell: CellId
    n_assigned: Count
    n_observed: Count
    n_missing: Count
    n_pending: Count


class ScanRow(_ScanModel):
    """One raw-scale contrast with nullable numbers and cell-specific reasons."""

    key: ScanMemberKey
    estimate: _Finite | None
    se: _Positive | None
    df: _Positive | None
    lower: _Finite | None
    upper: _Finite | None
    availability: ScanAvailability
    reasons: Ordered[tuple[ScanReason, ...]]
    cells: Ordered[tuple[ScanCellCounts, ...]]
    evidence_sha256: Sha256 | None
    decision: ScanDecision | None

    def _validate_overlap(self) -> Self:
        if self.availability == "unavailable" and any(
            number is not None
            for number in (self.estimate, self.se, self.df, self.lower, self.upper)
        ):
            self._invalid_field("estimate", "numbers_on_unavailable_row")
        if (self.lower is None) != (self.upper is None):
            self._invalid_field("lower", "incomplete_interval")
        if self.decision is not None and (self.availability != "decided" or self.lower is None):
            self._invalid_field("decision", "unsupported_decision")
        return self


class PairEvidenceRef(_ScanModel):
    """Original pair identities, apart from the scan's plan and family IDs."""

    study_id: Identity
    generation_id: Identity
    plan_sha256: Sha256
    family_sha256: Sha256
    evidence_sha256: Sha256


class AssignmentEvidenceRef(_ScanModel):
    """Original claim-free study and its bounded assignment receipt."""

    kind: Literal["assignment"] = "assignment"
    study_id: Identity
    generation_id: Identity
    study_sha256: Sha256
    evidence_sha256: Sha256


class PairDetail(_ScanModel):
    """Bounded four-cell data and diagnostics for an expanded candidate."""

    candidate: ScanCandidate | UnresolvedScanCandidate
    status: Literal["captured", "unavailable"]
    reasons: Ordered[tuple[ScanReason, ...]]
    focal_side: FactorId | None
    evidence: PairEvidenceRef | AssignmentEvidenceRef | None
    eligibility_counts: Ordered[tuple[Count, Count, Count, Count]] | None
    gate_counts: Ordered[tuple[Count, ...]] | None
    delivery_counts: Ordered[tuple[OverlapDeliveryCount, ...]]
    cells: Ordered[tuple[OverlapCellValue, ...]]

    def _validate_overlap(self) -> Self:
        if isinstance(self.candidate, UnresolvedScanCandidate) and (
            self.status != "unavailable"
            or self.focal_side is not None
            or self.evidence is not None
            or self.eligibility_counts is not None
            or self.gate_counts is not None
            or self.delivery_counts
            or self.cells
        ):
            self._invalid_field("candidate", "unresolved_assignment_identity")
        return self


class InteractionScan(_ScanModel):
    """The in-memory readout, with the same frozen family for every view."""

    plan: InteractionScanPlan
    capture_id: Sha256
    observed_inventory: ObservedInventory | None
    coverage: ScanCoverage
    rows: Ordered[tuple[ScanRow, ...]]
    relative_rows: Ordered[tuple[ScanRow, ...]] = Field(
        default=(), exclude_if=lambda rows: not rows
    )
    details: Ordered[tuple[PairDetail, ...]]
    combinations: Ordered[tuple[CombinationResult, ...]] = Field(
        default=(), exclude_if=lambda value: not value
    )
    combination_evidence_sha256: Sha256 | None = Field(default=None, exclude_if=lambda v: v is None)

    def _validate_overlap(self) -> Self:
        candidates = tuple(detail.candidate for detail in self.details)
        _check_exchange(self.plan, self.observed_inventory, self.coverage, candidates)
        expected = tuple(
            key for candidate in candidates for key in _keys(candidate.key, self.plan.metrics)
        )
        for field, rows in (("rows", self.rows), ("relative_rows", self.relative_rows)):
            if (rows or field == "rows") and tuple(row.key for row in rows) != expected:
                self._invalid_field(field, "not_in_candidate_metric_contrast_order")
            if self.coverage != "complete" and any(row.lower is not None for row in rows):
                self._invalid_field(field, "interval_without_complete_coverage")
        return self

    @property
    def no_candidates(self) -> bool:
        """Whether the named inventory supports a genuine empty result."""
        return self.coverage == "complete" and not self.details


class SourceFact(_ScanModel):
    """One qualified (catalog, schema, relation) coordinate and content digest."""

    coordinate: Ordered[tuple[Identity, Identity, Identity]]
    content_sha256: Sha256


class StudyFeedFact(_ScanModel):
    """Map a logical pair feed to its sealed physical contents."""

    study_id: Identity
    role: FeedRole
    fact: SourceFact


@dataclass(frozen=True, slots=True)
class _PairAssignmentSource:
    """Redeemable native pair inputs, checked before any joint analysis."""

    plan: OverlapPlan
    focal_side: FactorId
    roster: SourceFact
    decisions: SourceFact


class CombinationFeed(_ScanModel):
    """Native joint roster and outcomes published for one ordered registration."""

    candidates: Annotated[
        Ordered[tuple[ExperimentIdentity, ...]], Field(min_length=2, max_length=4)
    ]
    roster: SourceFact
    outcomes: SourceFact


class SourceGenerationManifest(_ScanModel):
    """Source declaration of one sealed dataset, not proof or a saved scan."""

    source_id: Identity
    generation_id: Identity
    dataset_sha256: Sha256
    cutoff: Instant
    scan_plan_id: Sha256
    definition_sha256: Sha256
    focal_assignments: SourceFact
    focal_exposures: SourceFact | None = None
    focal_outcomes: Ordered[tuple[tuple[Identity, SourceFact], ...]]
    pair_feeds: Ordered[tuple[StudyFeedFact, ...]]
    observed_inventory_sha256: Sha256 | None = Field(default=None, exclude_if=lambda v: v is None)
    combination_feeds: Ordered[tuple[CombinationFeed, ...]] = Field(
        default=(), exclude_if=lambda value: not value
    )

    def _validate_overlap(self) -> Self:
        if len({metric for metric, _ in self.focal_outcomes}) != len(self.focal_outcomes):
            self._invalid_field("focal_outcomes", "duplicate_metric")
        object.__setattr__(self, "focal_outcomes", tuple(sorted(self.focal_outcomes)))
        if len({(feed.study_id, feed.role) for feed in self.pair_feeds}) != len(self.pair_feeds):
            self._invalid_field("pair_feeds", "duplicate_feed")
        feeds = sorted(
            self.pair_feeds, key=lambda feed: (feed.study_id, FEED_ROLES.index(feed.role))
        )
        object.__setattr__(self, "pair_feeds", tuple(feeds))
        combinations = self.combination_feeds
        if len({feed.candidates for feed in combinations}) != len(combinations):
            self._invalid_field("combination_feeds", "duplicate_combination_feed")
        object.__setattr__(
            self,
            "combination_feeds",
            tuple(
                sorted(combinations, key=lambda feed: tuple(i.sort_key for i in feed.candidates))
            ),
        )
        return self


@dataclass(frozen=True, slots=True)
class FocalSourceFacts:
    """Verified focal data and the planned metrics' effective input horizons."""

    generation_id: str
    dataset_sha256: str
    assignments: SourceFact
    exposures: SourceFact
    outcomes: tuple[tuple[str, SourceFact], ...]
    horizons: tuple[tuple[str, datetime | None, date, date | None], ...]


class FocalBindingReceipt(_ScanModel):
    """Focal binding values to be checked independently against the pinned reader."""

    scan_plan_id: Sha256
    capture_id: Sha256
    definition_sha256: Sha256
    metrics_sha256: Sha256
    identity: ExperimentIdentity
    arms: Ordered[tuple[Identity, Identity]]
    unit_namespace: Identity
    population: Literal["assigned"]
    window: ScanWindow
    source_id: Identity
    generation_id: Identity
    dataset_sha256: Sha256
    focal_assignment_sha256: Sha256
    focal_outcome_sha256: Sha256
    pair_evidence_sha256: Ordered[tuple[Sha256, ...]]

    def _validate_overlap(self) -> Self:
        if self.arms[0] == self.arms[1]:
            self._invalid_field("arms", "duplicate_arm")
        if len(set(self.pair_evidence_sha256)) != len(self.pair_evidence_sha256):
            self._invalid_field("pair_evidence_sha256", "duplicate_evidence")
        object.__setattr__(self, "pair_evidence_sha256", tuple(sorted(self.pair_evidence_sha256)))
        return self


class InteractionAttachment(_ScanModel):
    """The scan and focal receipt passed from binding to dashboard preparation."""

    scan: InteractionScan
    focal_receipt: FocalBindingReceipt

    def _validate_overlap(self) -> Self:
        receipt, plan = self.focal_receipt, self.scan.plan
        scope, focal = plan.scope, plan.scope.focal.entry
        scope.require_cutoff(receipt.window.cutoff)
        if (
            receipt.scan_plan_id != plan.plan_id
            or receipt.capture_id != self.scan.capture_id
            or (receipt.identity, receipt.arms, receipt.unit_namespace)
            != (focal.identity, focal.arms, focal.unit_namespace)
            or (receipt.window.entry_open, receipt.window.start, receipt.window.end)
            != (scope.entry_open, scope.start, scope.end)
        ):
            self._invalid_field("focal_receipt", "scope_mismatch")
        return self
