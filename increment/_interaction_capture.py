"""Assemble bounded joint evidence at the interaction scan's fixed look."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import NoReturn

from increment._overlap_evidence import Count, FactorId, OverlapCellValue, OverlapDeliveryCount
from increment._overlap_refusals import SCAN_INVALID
from increment.errors import refuse
from increment.semantics.interaction_scan import (
    AssignmentEvidenceRef,
    CapturedAssignmentPair,
    CapturedPair,
    ConfiguredExperimentRef,
    ExperimentIdentity,
    InteractionScanPlan,
    MetricIssue,
    ObservedInventory,
    PairEvidenceRef,
    PairInput,
    ScanCandidate,
    ScanCapture,
    ScanCoverage,
    ScanReason,
    UnavailablePair,
    UnresolvedScanCandidate,
    _metric_issues,
    _pair_scope_issue,
)
from increment.semantics.overlap import OverlapEvidence, OverlapFactor


@dataclass(frozen=True, slots=True)
class PairInferenceInput:
    """Validated assignment and outcome values with their original provenance."""

    a: OverlapFactor
    b: OverlapFactor
    focal_side: FactorId
    reference: PairEvidenceRef | AssignmentEvidenceRef
    target_count: Count
    eligibility_counts: tuple[Count, Count, Count, Count]
    gate_counts: tuple[Count, ...]
    delivery_counts: tuple[OverlapDeliveryCount, ...]
    cells: tuple[OverlapCellValue, ...]
    metric_issues: tuple[MetricIssue, ...]


def _identity(factor: OverlapFactor) -> ExperimentIdentity:
    return ExperimentIdentity(
        target=factor.target, experiment_id=factor.experiment, revision=factor.revision
    )


def _invalid_evidence(reason: str) -> NoReturn:
    refuse(SCAN_INVALID, field="evidence_by_study", reason=reason)


def _match_pair(
    scan: InteractionScanPlan,
    candidate: ScanCandidate,
    evidence: OverlapEvidence,
    *,
    focal_side: FactorId,
) -> CapturedPair | UnavailablePair:
    pair = evidence.plan
    issue = _pair_scope_issue(
        scan.scope,
        candidate,
        pair_plan=pair,
        focal_side=focal_side,
        configured_family=scan.configured_family,
    )
    if issue is not None and issue != "incompatible_window":
        _invalid_evidence(issue)
    reasons = candidate.reasons
    if issue is not None:
        reasons = (*reasons, ScanReason(code=issue))
    if reasons:
        return UnavailablePair(reasons=tuple(dict.fromkeys(reasons)))
    return CapturedPair(
        evidence=evidence,
        focal_side=focal_side,
        metric_issues=_metric_issues(scan, pair),
    )


def _received_pairs(
    plan: InteractionScanPlan,
    candidates: Mapping[
        ExperimentIdentity | ConfiguredExperimentRef, ScanCandidate | UnresolvedScanCandidate
    ],
    evidence_by_study: Mapping[str, OverlapEvidence],
) -> dict[ExperimentIdentity | ConfiguredExperimentRef, CapturedPair | UnavailablePair]:
    focal = plan.scope.focal.entry.identity
    matched: dict[ExperimentIdentity | ConfiguredExperimentRef, CapturedPair | UnavailablePair] = {}
    for study_id, supplied in evidence_by_study.items():
        # Keep the pair's existing law, feed and cell validation on every input path.
        if not isinstance(supplied, OverlapEvidence):
            _invalid_evidence("invalid_evidence")
        evidence = OverlapEvidence.model_validate(supplied)
        pair = evidence.plan
        if study_id != pair.study_id:
            _invalid_evidence("study_id_mismatch")
        plan.scope.require_cutoff(evidence.capture.cutoff)
        left, right = _identity(pair.a), _identity(pair.b)
        if focal == left:
            identity = right
            focal_side: FactorId = "A"
        elif focal == right:
            identity = left
            focal_side = "B"
        else:
            _invalid_evidence("focal_identity_mismatch")
        candidate = candidates.get(identity)
        if not isinstance(candidate, ScanCandidate):
            _invalid_evidence("unknown_candidate")
        if identity in matched:
            _invalid_evidence("duplicate_pair")
        matched[identity] = _match_pair(plan, candidate, evidence, focal_side=focal_side)
    return matched


def capture_interaction_scan(
    plan: InteractionScanPlan,
    *,
    observed_inventory: ObservedInventory | None,
    evidence_by_study: Mapping[str, OverlapEvidence],
) -> ScanCapture:
    """Match each supplied study receipt to the named inventory at one cutoff.

    The inventory is published before entry and observed independently of the
    outcomes. Each measured pair needs its original configuration receipts,
    study-scoped eligibility roster at common entry, first decisions per
    target, delivery events, and finalized metric outcomes. Frame capture
    relies on the producer's coverage declaration; warehouse capture binds
    qualified native DuckDB tables to their contents. Neither establishes
    upstream inventory completeness or assignment independence from balance.
    """
    coverage: ScanCoverage = "not_captured"
    candidates = {candidate.key.candidate: candidate for candidate in plan.candidates}
    observed_exclusions: dict[
        ExperimentIdentity | ConfiguredExperimentRef, tuple[ScanReason, ...]
    ] = {}
    if observed_inventory is not None:
        observed_coverage = observed_inventory.coverage_for(plan.scope)
        if (observed_inventory.universe_id, observed_inventory.source_id) != (
            plan.scope.universe_id,
            plan.scope.source_id,
        ):
            refuse(SCAN_INVALID, field="observed_inventory", reason="source_mismatch")
        if observed_coverage != "not_captured":
            coverage = "partial"
            if (
                observed_coverage == "complete"
                and plan.roster_coverage == "complete"
                and plan.matches_observed_roster(observed_inventory)
            ):
                coverage = "complete"
        for candidate in plan.candidates_for(observed_inventory):
            identity = candidate.key.candidate
            candidates.setdefault(identity, candidate)
            if candidate.reasons:
                observed_exclusions[identity] = candidate.reasons
    matched = _received_pairs(plan, candidates, evidence_by_study)
    pairs = []
    for identity in sorted(candidates, key=lambda identity: identity.sort_key):
        candidate = candidates[identity]
        value = matched.get(identity)
        observed_reasons = observed_exclusions.get(identity, ())
        if value is None or observed_reasons:
            reasons = value.reasons if isinstance(value, UnavailablePair) else candidate.reasons
            reasons = tuple(dict.fromkeys((*reasons, *observed_reasons)))
            value = UnavailablePair(reasons=reasons or (ScanReason(code="pair_evidence_missing"),))
        pairs.append(PairInput(candidate=candidate, value=value))
    return ScanCapture(
        plan=plan, observed_inventory=observed_inventory, coverage=coverage, pairs=tuple(pairs)
    )


def _pair_inference_input(pair: PairInput) -> PairInferenceInput | None:
    value = pair.value
    if isinstance(value, UnavailablePair):
        return None
    reference: PairEvidenceRef | AssignmentEvidenceRef
    if isinstance(value, CapturedAssignmentPair):
        evidence = value.evidence
        study = evidence.study
        reference = AssignmentEvidenceRef(
            study_id=study.study_id,
            generation_id=evidence.capture.generation_id,
            study_sha256=study.study_sha256,
            evidence_sha256=evidence.evidence_sha256,
        )
    else:
        evidence = value.evidence
        study = evidence.plan
        reference = PairEvidenceRef(
            study_id=study.study_id,
            generation_id=evidence.capture.generation_id,
            plan_sha256=study.plan_sha256,
            family_sha256=study.family_sha256,
            evidence_sha256=evidence.evidence_sha256,
        )
    return PairInferenceInput(
        a=study.a,
        b=study.b,
        focal_side=value.focal_side,
        reference=reference,
        target_count=evidence.target_count,
        eligibility_counts=evidence.eligibility_counts,
        gate_counts=evidence.gate_counts,
        delivery_counts=evidence.delivery_counts,
        cells=evidence.cells,
        metric_issues=value.metric_issues,
    )
