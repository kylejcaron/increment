"""Bounded assignment-history requests, source receipts and captured values."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from pydantic import TypeAdapter

from increment._overlap_evidence import Identity, Instant, Sha256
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
        object.__setattr__(self, "history_facts", facts)

    @property
    def generation_id(self) -> str:
        """The identity recomputed from this fixed source acquisition."""
        return self.focal.generation_id

    @property
    def dataset_sha256(self) -> str:
        """The sealed file's SHA-256, independently rechecked when attaching."""
        return self.focal.dataset_sha256


@dataclass(frozen=True, slots=True)
class CapturedCombinationCells:
    """Exact bounded cells for one explicitly requested factor set."""

    declaration: InteractionCombination
    cells: tuple[CombinationCell, ...]
    evidence_sha256: str
    reasons: tuple[CombinationReason, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "cells", tuple(self.cells))
        object.__setattr__(self, "reasons", tuple(self.reasons))
        object.__setattr__(
            self, "evidence_sha256", _validated(_SHA256, self.evidence_sha256, "evidence_sha256")
        )


@dataclass(frozen=True, slots=True)
class InteractionHistoryCapture:
    """One pinned exchange containing no unit rows or live source objects."""

    request: InteractionHistoryRequest
    capture: ScanCapture
    combinations: tuple[CapturedCombinationCells, ...]
    proof: PinnedHistoryProof

    def __post_init__(self) -> None:
        if (
            self.request.cutoff != self.capture.plan.scope.cutoff
            or self.proof.cutoff != self.request.cutoff
            or self.proof.mapping_sha256 != self.request.history.mapping_sha256
            or self.proof.source_id != self.request.history.source_id
            or self.capture.plan.scope.source_id != self.proof.source_id
        ):
            _invalid("history_capture", "scope_mismatch")
        object.__setattr__(self, "combinations", tuple(self.combinations))

    @property
    def facts(self) -> FocalSourceFacts:
        """The focal projections qualified inside the same source pin."""
        return self.proof.focal
