"""Bounded source receipts bind the data later used for interaction results."""

from dataclasses import replace

import pytest

from increment._interaction_types import (
    CapturedCombinationCells,
    InteractionHistoryCapture,
    InteractionHistoryRequest,
    PinnedHistoryProof,
    _combination_capture_sha256,
)
from increment.errors import CodedError
from increment.semantics.interaction_scan import (
    CombinationCell,
    CombinationReason,
    ExperimentIdentity,
    FocalSourceFacts,
    InteractionCombination,
    PairInput,
    ScanCapture,
    ScanReason,
    SourceFact,
    UnavailablePair,
)
from tests.test_interaction_history_contract import _family, _history
from tests.test_interaction_scan_contract import observed_inventory


def test_joint_counts_cannot_change_while_reusing_the_original_receipt():
    declaration = InteractionCombination(
        candidates=tuple(
            ExperimentIdentity(target=name, experiment_id=name, revision="r1")
            for name in ("cards", "filters")
        ),
        joint_assignment="independent_unit_bernoulli",
    )
    cell = CombinationCell(
        metric="save_rate",
        cell="000",
        n_assigned=0,
        n_observed=0,
        n_missing=0,
        n_pending=0,
        n_success=0,
        anchor=None,
        residual_sum=None,
        m2=None,
    )
    study_sha256 = "a" * 64
    captured = CapturedCombinationCells(
        declaration=declaration,
        study_sha256=study_sha256,
        cells=(cell,),
        evidence_sha256=_combination_capture_sha256(declaration, study_sha256, (cell,), ()),
    )
    altered = cell.model_copy(update={"n_assigned": 1, "n_missing": 1})
    with pytest.raises(CodedError) as error:
        replace(captured, cells=(altered,))
    assert error.value.code == "overlap.scan.invalid"
    assert error.value.context["reason"] == "evidence_hash_mismatch"


def _history_capture(requested=(("A", "B", "C"), ("A", "B", "C", "D"))):
    history = _history()
    family = _family(history=history, combinations=requested)
    plan = family.plan_for("A")
    capture = ScanCapture(
        plan=plan,
        observed_inventory=observed_inventory(plan.inventory, cutoff=plan.scope.cutoff),
        coverage=plan.roster_coverage,
        pairs=tuple(
            PairInput(
                candidate=candidate,
                value=UnavailablePair(reasons=(ScanReason(code="pair_evidence_missing"),)),
            )
            for candidate in plan.candidates
        ),
    )
    facts = FocalSourceFacts(
        generation_id="sealed-test-generation",
        dataset_sha256="a" * 64,
        assignments=SourceFact(
            coordinate=("facts", "analytics", "assignment"), content_sha256="b" * 64
        ),
        exposures=SourceFact(
            coordinate=("facts", "analytics", "exposure"), content_sha256="c" * 64
        ),
        outcomes=(),
        horizons=(),
    )
    proof = PinnedHistoryProof(
        source_id=history.source_id,
        mapping_sha256=history.mapping_sha256,
        definitions_sha256=family.definitions_sha256,
        coverage_sha256="d" * 64,
        cutoff=plan.scope.cutoff,
        focal=facts,
        history_facts=tuple(
            (role, SourceFact(coordinate=getattr(history, role).table, content_sha256="e" * 64))
            for role in ("eligibility", "decisions", "deliveries", "archives")
        ),
    )
    combinations = []
    for descriptor in family.set_studies:
        assert descriptor.study is not None
        reasons = (CombinationReason(code="joint_feed_missing"),)
        declaration = descriptor.declaration
        study_sha256 = descriptor.study.study_sha256
        combinations.append(
            CapturedCombinationCells(
                declaration=declaration,
                study_sha256=study_sha256,
                cells=(),
                reasons=reasons,
                evidence_sha256=_combination_capture_sha256(declaration, study_sha256, (), reasons),
            )
        )
    return InteractionHistoryCapture(
        request=InteractionHistoryRequest(
            focal_name="A",
            focal_definition_sha256=family.experiment_for("A").definition_sha256,
            history=history,
            cutoff=plan.scope.cutoff,
            combinations=requested,
        ),
        capture=capture,
        combinations=tuple(combinations),
        proof=proof,
    )


def test_joint_capture_preserves_factor_order_but_not_outer_set_order():
    captured = _history_capture()
    reordered = replace(
        captured,
        request=replace(
            captured.request, combinations=tuple(reversed(captured.request.combinations))
        ),
    )
    assert reordered.capture_id == captured.capture_id
    different_order = _history_capture((("A", "B", "C"), ("A", "D", "C", "B")))
    assert different_order.capture_id != captured.capture_id
    with pytest.raises(CodedError) as caught:
        replace(
            captured,
            request=replace(
                captured.request,
                combinations=(("A", "B", "C"), ("A", "D", "C", "B")),
            ),
        )
    assert caught.value.code == "overlap.scan.invalid"
    assert caught.value.context == {"field": "combinations", "reason": "request_mismatch"}
