"""Bounded assignment-history requests, source receipts and captured values."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from pydantic import TypeAdapter

from increment._overlap_evidence import Identity, Instant, Sha256, overlap_digest
from increment.semantics.interaction_history import (
    HISTORY_ROLES,
    HistoryRole,
    InteractionHistory,
    _invalid,
    _validated,
)
from increment.semantics.interaction_scan import (
    CombinationCell,
    CombinationReason,
    ConfiguredSetKey,
    FocalSourceFacts,
    InteractionCombination,
    ScanCapture,
    SourceFact,
    SourceGenerationManifest,
)

_IDENTITY = TypeAdapter(Identity)
_SHA256 = TypeAdapter(Sha256)
_INSTANT = TypeAdapter(Instant)


@dataclass(frozen=True, slots=True)
class InteractionHistoryRequest:
    """One fixed-cutoff request against the reader's complete saved definitions."""

    focal_name: str
    focal_definition_sha256: str
    history: InteractionHistory
    cutoff: datetime
    combinations: tuple[tuple[str, ...], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "focal_name", _validated(_IDENTITY, self.focal_name, "focal_name"))
        object.__setattr__(
            self,
            "focal_definition_sha256",
            _validated(_SHA256, self.focal_definition_sha256, "focal_definition_sha256"),
        )
        object.__setattr__(self, "cutoff", _validated(_INSTANT, self.cutoff, "cutoff"))
        if not isinstance(self.history, InteractionHistory):
            _invalid("history", "invalid_value")
        if not isinstance(self.combinations, (list, tuple)):
            _invalid("combinations", "requires_ordered_sets")
        combinations = []
        seen = set()
        for item in self.combinations:
            if not isinstance(item, (list, tuple)) or not 3 <= len(item) <= 5:
                _invalid("combinations", "requires_three_to_five_experiments")
            names = tuple(_validated(_IDENTITY, name, "combinations") for name in item)
            if len(set(names)) != len(names) or names[0] != self.focal_name:
                _invalid("combinations", "duplicate_experiment_or_focal_not_first")
            key = frozenset(names)
            if key in seen:
                _invalid("combinations", "duplicate_combination")
            seen.add(key)
            combinations.append(names)
        object.__setattr__(self, "combinations", tuple(combinations))


@dataclass(frozen=True, slots=True)
class PublishedManifestProof:
    """The actual published generation required by legacy warehouse attachments."""

    manifest: SourceGenerationManifest
    kind: Literal["published_manifest"] = "published_manifest"


@dataclass(frozen=True, slots=True)
class PinnedHistoryProof:
    """Sealed source and projection identities, not a publisher's manifest."""

    source_id: str
    mapping_sha256: str
    definitions_sha256: str
    coverage_sha256: str
    cutoff: datetime
    focal: FocalSourceFacts
    history_facts: tuple[tuple[HistoryRole, SourceFact], ...]
    kind: Literal["pinned_history"] = "pinned_history"

    def __post_init__(self) -> None:
        if self.kind != "pinned_history":
            _invalid("proof", "invalid_kind")
        object.__setattr__(self, "cutoff", _validated(_INSTANT, self.cutoff, "cutoff"))
        for name in ("mapping_sha256", "definitions_sha256", "coverage_sha256"):
            object.__setattr__(self, name, _validated(_SHA256, getattr(self, name), name))
        object.__setattr__(self, "source_id", _validated(_IDENTITY, self.source_id, "source_id"))
        facts = tuple((role, fact) for role, fact in self.history_facts)
        if tuple(role for role, _ in facts) != tuple(HISTORY_ROLES):
            _invalid("history_facts", "missing_or_unordered_feed")
        if not isinstance(self.focal, FocalSourceFacts) or any(
            not isinstance(fact, SourceFact) for _, fact in facts
        ):
            _invalid("history_facts", "invalid_value")
        _validated(_IDENTITY, self.focal.generation_id, "generation_id")
        _validated(_SHA256, self.focal.dataset_sha256, "dataset_sha256")
        object.__setattr__(self, "history_facts", facts)

    @property
    def generation_id(self) -> str:
        """The identity recomputed from this fixed source acquisition."""
        return self.focal.generation_id

    @property
    def dataset_sha256(self) -> str:
        """The sealed file's SHA-256, independently rechecked when attaching."""
        return self.focal.dataset_sha256


def _combination_capture_sha256(
    declaration: InteractionCombination | ConfiguredSetKey,
    study_sha256: str | None,
    cells: tuple[CombinationCell, ...],
    reasons: tuple[CombinationReason, ...],
) -> str:
    return overlap_digest(
        "evidence",
        {
            "kind": "interaction_history.combination.v2",
            "declaration": declaration.model_dump(mode="json"),
            "study_sha256": study_sha256,
            "cells": [cell.model_dump(mode="json") for cell in cells],
            "reasons": [{"code": reason.code, "cell": reason.cell} for reason in reasons],
        },
    )


@dataclass(frozen=True, slots=True)
class CapturedCombinationCells:
    """Exact bounded cells for one explicitly requested factor set."""

    declaration: InteractionCombination | ConfiguredSetKey
    cells: tuple[CombinationCell, ...]
    evidence_sha256: str
    reasons: tuple[CombinationReason, ...] = ()
    study_sha256: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.declaration, (InteractionCombination, ConfiguredSetKey)):
            _invalid("combination_cells", "invalid_declaration")
        object.__setattr__(self, "cells", tuple(self.cells))
        object.__setattr__(self, "reasons", tuple(self.reasons))
        if any(not isinstance(cell, CombinationCell) for cell in self.cells) or any(
            not isinstance(reason, CombinationReason) for reason in self.reasons
        ):
            _invalid("combination_cells", "invalid_value")
        if len({(cell.metric, cell.cell) for cell in self.cells}) != len(self.cells):
            _invalid("combination_cells", "duplicate_cell")
        if self.study_sha256 is not None:
            object.__setattr__(
                self, "study_sha256", _validated(_SHA256, self.study_sha256, "study_sha256")
            )
        object.__setattr__(
            self, "evidence_sha256", _validated(_SHA256, self.evidence_sha256, "evidence_sha256")
        )
        expected = _combination_capture_sha256(
            self.declaration, self.study_sha256, self.cells, self.reasons
        )
        if self.evidence_sha256 != expected:
            _invalid("combination_cells", "evidence_hash_mismatch")


@dataclass(frozen=True, slots=True)
class InteractionHistoryCapture:
    """One pinned exchange containing no unit rows or live source objects."""

    request: InteractionHistoryRequest
    capture: ScanCapture
    combinations: tuple[CapturedCombinationCells, ...]
    proof: PinnedHistoryProof

    def __post_init__(self) -> None:
        if (
            not isinstance(self.request, InteractionHistoryRequest)
            or not isinstance(self.capture, ScanCapture)
            or not isinstance(self.proof, PinnedHistoryProof)
        ):
            _invalid("history_capture", "invalid_value")
        plan = self.capture.plan
        family = plan.configured_family
        if family is None:
            _invalid("history_capture", "configured_family_required")
        focal = family.experiment_for(self.request.focal_name)
        if (
            self.request.cutoff != plan.scope.cutoff
            or self.proof.cutoff != self.request.cutoff
            or self.proof.mapping_sha256 != self.request.history.mapping_sha256
            or self.proof.source_id != self.request.history.source_id
            or plan.scope.source_id != self.proof.source_id
            or family.mapping_sha256 != self.proof.mapping_sha256
            or family.definitions_sha256 != self.proof.definitions_sha256
            or focal.definition_sha256 != self.request.focal_definition_sha256
            or focal.assignment is None
            or focal.assignment.entry.identity != plan.scope.focal.entry.identity
        ):
            _invalid("history_capture", "scope_mismatch")
        for role, fact in self.proof.history_facts:
            if fact.coordinate != getattr(self.request.history, role).table:
                _invalid("history_facts", "coordinate_mismatch")
        combinations = tuple(self.combinations)
        if tuple(item.declaration for item in combinations) != plan.combinations:
            _invalid("combinations", "missing_or_unexpected_set")
        descriptors = tuple(
            item for item in family.set_studies if item.request.focal.name == focal.name
        )
        requested = {frozenset(names[1:]) for names in self.request.combinations}
        declared = {
            frozenset(candidate.name for candidate in item.request.candidates)
            for item in descriptors
        }
        if requested != declared:
            _invalid("combinations", "request_mismatch")
        for item, descriptor in zip(combinations, descriptors, strict=True):
            study = descriptor.study
            if study is None:
                if item.study_sha256 is not None or item.cells or not item.reasons:
                    _invalid("combination_cells", "unavailable_study_mismatch")
                continue
            if item.study_sha256 != study.study_sha256:
                _invalid("combination_cells", "study_mismatch")
            if not item.cells:
                if not item.reasons:
                    _invalid("combination_cells", "missing_cell")
                continue
            expected = {
                (metric.name, cell)
                for metric in study.metrics
                for cell in item.declaration.assignments
            }
            if {(cell.metric, cell.cell) for cell in item.cells} != expected:
                _invalid("combination_cells", "missing_or_unexpected_cell")
            metrics = {metric.name: metric for metric in study.metrics}
            assigned = {}
            for cell in item.cells:
                cell.validate_metric_kind(binary=metrics[cell.metric].kind == "binary_mean")
                count = assigned.setdefault(cell.cell, cell.n_assigned)
                if count != cell.n_assigned:
                    _invalid("combination_cells", "assignment_count_mismatch")
        object.__setattr__(self, "combinations", combinations)

    @property
    def capture_id(self) -> str:
        """Bind the complete bounded exchange to its sealed source projections."""
        proof = self.proof
        return overlap_digest(
            "evidence",
            {
                "kind": "interaction_history.capture.v1",
                "scan_capture_id": self.capture.capture_id,
                "source_id": proof.source_id,
                "generation_id": proof.generation_id,
                "dataset_sha256": proof.dataset_sha256,
                "mapping_sha256": proof.mapping_sha256,
                "definitions_sha256": proof.definitions_sha256,
                "coverage_sha256": proof.coverage_sha256,
                "history_facts": [
                    [role, fact.model_dump(mode="json")] for role, fact in proof.history_facts
                ],
                "combinations": [item.evidence_sha256 for item in self.combinations],
            },
        )

    @property
    def facts(self) -> FocalSourceFacts:
        """The focal projections qualified inside the same source pin."""
        return self.proof.focal
