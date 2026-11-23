"""Bounded source receipts bind the data later used for interaction results."""

from dataclasses import replace

import pytest

from increment._interaction_types import CapturedCombinationCells, _combination_capture_sha256
from increment.errors import CodedError
from increment.semantics.interaction_scan import (
    CombinationCell,
    ExperimentIdentity,
    InteractionCombination,
)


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
