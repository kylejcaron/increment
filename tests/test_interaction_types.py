"""Bounded source receipts bind the data later used for interaction results."""

from dataclasses import replace

import pytest

from increment.errors import CodedError
from increment.overlap import prepare_interactions
from tests.query.test_interaction_history import capture_history
from tests.query.test_interaction_history import shared_source as shared_source

pytestmark = pytest.mark.integration


def test_joint_counts_cannot_change_while_reusing_the_original_receipt(shared_source):
    with shared_source(combinations=(("A", "B", "C"),)) as (source, request, _, _, _):
        acquired = capture_history(source, request)
    captured = acquired.combinations[0]
    cell = next(cell for cell in captured.cells if cell.metric == "spend")
    altered = cell.model_copy(
        update={"n_assigned": cell.n_assigned + 1, "n_observed": cell.n_observed + 1}
    )
    with pytest.raises(CodedError) as error:
        replace(captured, cells=tuple(altered if item is cell else item for item in captured.cells))
    assert error.value.code == "overlap.scan.invalid"
    assert error.value.context["reason"] == "evidence_hash_mismatch"


def test_joint_capture_preserves_factor_order_but_not_outer_set_order(shared_source):
    requested = (("A", "B", "C"), ("A", "B", "C", "D"))
    changed_order = (("A", "B", "C"), ("A", "D", "C", "B"))
    with shared_source(combinations=requested) as (source, request, _, _, _):
        captured = capture_history(source, request)
        attachment = prepare_interactions(
            request.experiment,
            request.reader,
            history=request.history,
            cutoff=request.cutoff,
            combinations=changed_order,
        )
        different_order = source.interaction_history(attachment.request)
    reordered = replace(
        captured,
        request=replace(captured.request, combinations=tuple(reversed(requested))),
    )
    assert reordered.capture_id == captured.capture_id
    assert different_order.proof.dataset_sha256 == captured.proof.dataset_sha256
    assert different_order.capture_id != captured.capture_id
    with pytest.raises(CodedError) as caught:
        replace(captured, request=replace(captured.request, combinations=changed_order))
    assert caught.value.code == "overlap.scan.invalid"
    assert caught.value.context == {"field": "combinations", "reason": "request_mismatch"}
