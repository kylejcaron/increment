"""The declared population, decision family and bounded replay contract."""

import copy
import json
import pickle
from datetime import UTC, timedelta
from fractions import Fraction
from hashlib import sha256
from math import nextafter
from pathlib import Path
from sys import float_info

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from increment.errors import CodedError
from increment.estimation.overlap import OverlapResult, analyze_overlap
from increment.power.overlap import prepare_overlap_scenario
from increment.semantics.overlap import (
    JointAssignmentEvidence,
    OverlapCapture,
    OverlapEvidence,
    OverlapFactor,
    OverlapPlan,
    OverlapStudy,
)


@pytest.fixture(scope="module")
def contract():
    path = Path(__file__).parent / "fixtures" / "overlap" / "contract_v1.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _study_payload(contract):
    raw = copy.deepcopy(contract["evidence"]["plan"])
    for field in ("registered_at", "claims", "alpha"):
        raw.pop(field)
    return raw


@pytest.mark.parametrize("model", (OverlapPlan, OverlapStudy), ids=("plan", "study"))
def test_same_layer_is_structurally_exclusive_before_reads(contract, model):
    spec = (
        copy.deepcopy(contract["evidence"]["plan"])
        if model is OverlapPlan
        else _study_payload(contract)
    )
    for factor in ("a", "b"):
        spec[factor].update(layer="shared", target="shared")
    with pytest.raises(CodedError) as caught:
        model.model_validate(spec)
    assert caught.value.code == "overlap.law.unsupported"
    assert caught.value.context == {"reason": "same_layer", "factors": ("A", "B")}
    for restored in (copy.deepcopy(caught.value), pickle.loads(pickle.dumps(caught.value))):
        assert restored.code == caught.value.code
        assert restored.context == caught.value.context
        with pytest.raises(TypeError):
            restored.context["reason"] = "changed"  # ty: ignore[invalid-assignment]


@pytest.mark.parametrize("model", (OverlapPlan, OverlapStudy), ids=("plan", "study"))
def test_all_eligible_cannot_have_partial_admission(contract, model):
    spec = (
        copy.deepcopy(contract["evidence"]["plan"])
        if model is OverlapPlan
        else _study_payload(contract)
    )
    spec.update(target="jointly_eligible")
    spec["law"]["admission"] = "joint_gate_required"
    with pytest.raises(CodedError) as caught:
        model.model_validate(spec)
    assert caught.value.code == "overlap.law.unsupported"
    assert caught.value.context == {"reason": "admission_not_guaranteed", "factors": ("A", "B")}
    spec.update(target="jointly_eligible_and_enrolled")
    assert model.model_validate(spec).law.admission == "joint_gate_required"


@pytest.mark.parametrize(
    ("change", "field", "reason"),
    [
        ("omit_guardrail", "claims", "incomplete_joint_launch"),
        ("wrong_joint_direction", "claims", "joint_primary_requires_benefit"),
        ("wrong_guardrail_direction", "claims", "alternative_incompatible_with_role"),
        ("duplicate_claim", "claims", "duplicate_claim"),
        ("zero_guardrail_margin", "margin_abs", "guardrail_requires_positive_margin"),
    ],
)
def test_claims_lock_direction_margin_and_family(contract, change, field, reason):
    spec = copy.deepcopy(contract["evidence"]["plan"])
    if change == "omit_guardrail":
        spec["claims"].pop()
    elif change == "wrong_joint_direction":
        spec["claims"][1]["alternative"] = "difference"
    elif change == "wrong_guardrail_direction":
        spec["claims"][-1]["alternative"] = "benefit"
    elif change == "duplicate_claim":
        spec["claims"].append(spec["claims"][0])
    else:
        spec["metrics"][-1]["margin_abs"] = 0
    with pytest.raises(CodedError) as caught:
        OverlapPlan.model_validate(spec)
    assert caught.value.code == "overlap.plan.invalid"
    assert caught.value.context == {"field": field, "reason": reason}


def _evidence_with_target_count(contract, n_target):
    raw = copy.deepcopy(contract["evidence"])
    raw.pop("evidence_sha256")
    raw["eligibility_counts"][3] = raw["gate_counts"][0] = n_target
    for index in (1, 5):  # Cell 10 for each metric; cell 01 retains one unit.
        raw["cells"][index].update(n_assigned=n_target - 1, n_observed=n_target - 1)
    for row in raw["delivery_counts"][2:4]:
        row["n_without_delivery"] = n_target - 1
    return raw


def test_maximum_exact_count_and_weight_round_trip(contract):
    limit = contract["numeric_domain"]["max_exact_integer"]
    raw = _evidence_with_target_count(contract, limit)
    raw["plan"]["a"].update(off_weight=1, on_weight=limit)
    plan = OverlapPlan.model_validate(raw["plan"])
    raw["capture"]["law_sha256"] = plan.law_sha256
    evidence = OverlapEvidence.model_validate(raw)
    replay = OverlapEvidence.from_json(evidence.to_json(), expected_sha256=evidence.evidence_sha256)
    assert replay.target_count == limit
    assert replay.plan.a.arm_probabilities == (Fraction(1, 1 + limit), Fraction(limit, 1 + limit))
    assert replay.plan.cell_probabilities[0] == Fraction(3, 4 * (1 + limit))
    assert sum(replay.plan.cell_probabilities) == 1


def test_weight_above_portable_integer_limit_is_refused(contract):
    raw = copy.deepcopy(contract["evidence"]["plan"])
    raw["a"]["on_weight"] = contract["numeric_domain"]["max_exact_integer"] + 1
    with pytest.raises(CodedError) as caught:
        OverlapPlan.model_validate(raw)
    assert caught.value.code == "overlap.plan.invalid"
    assert caught.value.context == {"field": "on_weight", "reason": "invalid_value"}


def test_boolean_weight_is_not_an_integer(contract):
    raw = {**contract["evidence"]["plan"]["a"], "off_weight": True}
    with pytest.raises(CodedError) as caught:
        OverlapFactor.model_validate(raw)
    assert caught.value.context == {"field": "off_weight", "reason": "invalid_value"}


@pytest.mark.parametrize("start", ["2026-01-01T00:00:03", "2026-01-01T00:00:03.0000001Z"])
def test_plan_rejects_ambiguous_timestamp_order(contract, start):
    raw = {**contract["evidence"]["plan"], "start": start}
    with pytest.raises(CodedError) as caught:
        OverlapPlan.model_validate(raw)
    assert caught.value.code == "overlap.plan.invalid"
    assert caught.value.context == {"field": "start", "reason": "invalid_value"}


def test_offset_instants_and_claim_order_have_one_registered_identity(contract):
    raw = copy.deepcopy(contract["evidence"]["plan"])
    raw["start"] = "2025-12-31T19:00:03.000001-05:00"
    raw["claims"].reverse()
    plan = OverlapPlan.model_validate(raw)
    assert plan.start.tzinfo is UTC
    assert plan.start.microsecond == 1
    assert plan.claims[0].contrast == "b_given_a_on"
    assert plan.plan_sha256 == contract["plan_sha256"]
    assert plan.family_sha256 == contract["family_sha256"]


def test_capture_archive_crossing_refuses_even_with_matching_law_hash(contract):
    raw = copy.deepcopy(contract["evidence"])
    raw["capture"]["archive_sha256"].reverse()
    plan = OverlapPlan.model_validate(raw["plan"])
    capture = OverlapCapture.model_validate(raw["capture"])
    with pytest.raises(CodedError) as caught:
        capture.validate_for(plan)
    assert caught.value.code == "overlap.capture.invalid"
    assert caught.value.context == {"role": "decisions", "reason": "archive_mismatch"}


def test_capture_requires_delivery_coverage_on_the_final_receipt(contract):
    raw = copy.deepcopy(contract["evidence"])
    plan = OverlapPlan.model_validate(raw["plan"])
    raw["capture"]["feeds"][2]["complete_through"] = plan.end - timedelta(microseconds=1)
    capture = OverlapCapture.model_validate(raw["capture"])
    with pytest.raises(CodedError) as caught:
        capture.validate_for(plan)
    assert caught.value.context == {"role": "deliveries", "reason": "incomplete_coverage"}


def _replay(contract, wire):
    return OverlapEvidence.from_json(wire, expected_sha256=contract["evidence"]["evidence_sha256"])


def test_golden_wire_replays_exact_bounded_centers(contract):
    evidence = _replay(contract, contract["wire"])
    assert evidence.to_json() == contract["wire"]
    assert evidence.evidence_sha256 == contract["evidence"]["evidence_sha256"]
    assert evidence.plan.plan_sha256 == contract["plan_sha256"]
    assert evidence.plan.family_sha256 == contract["family_sha256"]
    assert tuple(evidence.plan.model_dump()) == (
        "study_id",
        "unit_namespace",
        "population_id",
        "eligibility_rule_sha256",
        "enrollment_rule_sha256",
        "registered_at",
        "entry_open",
        "start",
        "end",
        "target",
        "a",
        "b",
        "law",
        "metrics",
        "claims",
        "alpha",
    )
    assert evidence.eligibility_counts == (0, 0, 1, 2)
    assert evidence.gate_counts[0] == 2
    assert evidence.replay_status == "not_certified"
    assert tuple(
        (cell.cell, cell.anchor, cell.mean_delta, cell.m2) for cell in evidence.cells[:4]
    ) == (
        ("00", None, None, None),
        ("10", 14.0, 0.0, 0.0),
        ("01", 13.0, 0.0, 0.0),
        ("11", None, None, None),
    )
    result = analyze_overlap(evidence)
    assert result.result_sha256 == (
        "8429926c5a0381d0aab1f6a37f2bc4229e5b7fedbede26391ff8643e2be715e3"
    )
    assert (
        OverlapResult.from_json(result.to_json(), expected_sha256=result.result_sha256).to_json()
        == result.to_json()
    )
    # Nonempty fixture cells are singletons, so their exact residual sums are zero.
    exact = json.loads(contract["wire"])
    exact.pop("evidence_sha256")
    exact["format"] = 2
    for cell in exact["cells"]:
        delta = cell.pop("mean_delta")
        assert delta in (None, 0)
        cell["residual_sum"] = None if delta is None else {"coefficient": "0", "exponent": 0}
    body = json.dumps(exact, sort_keys=True, separators=(",", ":"))
    digest = sha256(b"increment.overlap.v1\0evidence\0" + body.encode()).hexdigest()
    wire = json.dumps({**exact, "evidence_sha256": digest}, sort_keys=True, separators=(",", ":"))
    assert OverlapEvidence.from_json(wire, expected_sha256=digest).to_json() == wire


@pytest.mark.parametrize(
    ("damage", "field", "reason"),
    [
        ("repeat_cell", "cells", "cell_order"),
        ("future_version", "format", "unsupported_version"),
        ("repeat_key", "payload", "duplicate_key"),
    ],
)
def test_ordered_wire_rejects_repeated_cell_and_future_version(contract, damage, field, reason):
    raw = copy.deepcopy(contract["evidence"])
    if damage == "repeat_cell":
        raw["cells"][1] = raw["cells"][0]
    elif damage == "future_version":
        raw["format"] = 3
    wire = json.dumps(raw, separators=(",", ":"), sort_keys=True)
    if damage == "repeat_key":
        wire = '{"format":1,' + wire[1:]
    with pytest.raises(CodedError) as caught:
        _replay(contract, wire)
    assert caught.value.code == "overlap.format.invalid"
    assert caught.value.context == {"field": field, "reason": reason}


def test_replay_rejects_payload_changes_and_an_unpinned_digest(contract):
    wire = contract["wire"].replace('"anchor":14', '"anchor":15')
    with pytest.raises(CodedError) as caught:
        _replay(contract, wire)
    assert caught.value.context == {"field": "evidence_sha256", "reason": "digest_mismatch"}
    with pytest.raises(CodedError) as caught:
        OverlapEvidence.from_json(contract["wire"], expected_sha256="0" * 64)
    assert caught.value.context == {"field": "evidence_sha256", "reason": "digest_mismatch"}


def test_incomplete_cell_must_erase_the_survivors_center(contract):
    raw = copy.deepcopy(contract["evidence"])
    raw.pop("evidence_sha256")
    raw["cells"][1].update(n_observed=0, n_missing=1)
    with pytest.raises(CodedError) as caught:
        OverlapEvidence.model_validate(raw)
    assert caught.value.code == "overlap.evidence.invalid"
    assert caught.value.context == {"role": "cells", "reason": "unusable_moments", "count": 1}


def test_large_integral_float_center_round_trips_without_accepting_alternate_bytes(contract):
    raw = _evidence_with_target_count(contract, 3)
    center = dict(contract["numeric_domain"]["large_center"])
    anchor_token = center.pop("anchor_token")
    raw["cells"][1].update(center)
    evidence = OverlapEvidence.model_validate(raw)
    wire = evidence.to_json()
    assert f'"anchor":{anchor_token},' in wire
    replay = OverlapEvidence.from_json(wire, expected_sha256=evidence.evidence_sha256)
    assert {key: getattr(replay.cells[1], key) for key in center} == center

    alternate = wire.replace(f'"anchor":{anchor_token},', '"anchor":1e16,')
    with pytest.raises(CodedError) as caught:
        OverlapEvidence.from_json(alternate, expected_sha256=evidence.evidence_sha256)
    assert caught.value.context == {"field": "payload", "reason": "noncanonical_encoding"}


def test_count_above_portable_integer_limit_is_refused(contract):
    count = contract["numeric_domain"]["max_exact_integer"] + 1
    raw = _evidence_with_target_count(contract, count)
    with pytest.raises(CodedError) as caught:
        OverlapEvidence.model_validate(raw)
    assert caught.value.code == "overlap.evidence.invalid"
    assert caught.value.context == {
        "role": "eligibility_counts",
        "reason": "invalid_value",
        "count": 1,
    }


@pytest.mark.parametrize("m2", [0.25, 871.0])
def test_minimum_anchored_center_refuses_impossible_centered_ss(contract, m2):
    raw = _evidence_with_target_count(contract, 31)
    raw["cells"][1].update(mean_delta=1.0, m2=m2)
    with pytest.raises(CodedError) as caught:
        OverlapEvidence.model_validate(raw)
    assert caught.value.context == {"role": "cells", "reason": "inconsistent_moments", "count": 1}


@pytest.mark.parametrize(
    "offsets",
    [(0, *(1,) * 29), (*(0,) * 29, 1), (0, 1.25 * 2**-537), (0, 1e154)],
    ids=["minimum-ss", "maximum-ss", "subnormal-ss", "large-ss"],
)
def test_minimum_anchored_center_accepts_valid_endpoints(
    contract, offsets: tuple[int | float, ...]
):
    n = len(offsets)
    exact = tuple(Fraction(offset) for offset in offsets)
    delta = sum(exact) / n
    m2 = sum((offset - delta) ** 2 for offset in exact)
    raw = _evidence_with_target_count(contract, n + 1)
    raw["cells"][1].update(anchor=0, mean_delta=float(delta), m2=float(m2))
    cell = OverlapEvidence.model_validate(raw).cells[1]
    assert cell.m2 == float(m2) > 0


@pytest.mark.parametrize("quantity", ["mean_delta", "m2"])
def test_binary_moments_must_equal_the_exact_count_projection(contract, quantity):
    n = 10**14
    success = n - 10
    raw = _evidence_with_target_count(contract, n + 1)
    cell = raw["cells"][5]
    cell.update(
        n_success=success,
        mean_delta=float(Fraction(success, n)),
        m2=float(Fraction(success * 10, n)),
    )
    assert OverlapEvidence.model_validate(raw).cells[5].n_success == success

    cell[quantity] = nextafter(1.0 if quantity == "mean_delta" else cell["m2"], float("inf"))
    with pytest.raises(CodedError) as caught:
        OverlapEvidence.model_validate(raw)
    assert caught.value.context == {
        "role": "cells",
        "reason": "binary_moments_mismatch",
        "count": 1,
    }


def test_model_construction_cannot_bypass_cell_integrity(contract):
    raw = copy.deepcopy(contract["evidence"])
    raw.pop("evidence_sha256")
    raw["cells"] = []
    with pytest.raises(CodedError) as caught:
        OverlapEvidence.model_construct(**raw)
    assert caught.value.context == {"role": "cells", "reason": "cell_order", "count": 1}


@pytest.mark.parametrize("entry", ["model", "wire"])
def test_nested_evidence_refusal_keeps_shape_not_submitted_values(contract, entry):
    raw = copy.deepcopy(contract["evidence"])
    sentinel = "synthetic-private-record"
    raw["cells"][1]["n_observed"] = {"unit_id": sentinel}
    if entry == "model":
        raw.pop("evidence_sha256")
    with pytest.raises(CodedError) as caught:
        if entry == "model":
            OverlapEvidence.model_validate(raw)
        else:
            _replay(contract, json.dumps(raw))

    if entry == "model":
        assert caught.value.code == "overlap.evidence.invalid"
        assert caught.value.context == {"role": "cells", "reason": "invalid_value", "count": 1}
    else:
        assert caught.value.code == "overlap.format.invalid"
        assert caught.value.context == {"field": "cells", "reason": "invalid_value"}
    cause = caught.value.__cause__
    assert isinstance(cause, ValidationError)
    detail = cause.errors()[0]
    assert (detail["loc"], detail["type"], detail.get("input")) == (
        ("cells", 1, "n_observed"),
        "int_type",
        None,
    )
    assert sentinel not in cause.json()
    assert caught.value.__context__ in (None, cause)
    assert cause.__context__ is None
    assert cause.__cause__ is None


@pytest.mark.parametrize("entry", ["model_json", "wire"])
def test_truncated_overlap_json_never_exposes_the_document(contract, entry):
    payload = '{"cells":[{"unit_id":"synthetic-private-record"}'
    with pytest.raises(CodedError) as caught:
        if entry == "model_json":
            OverlapEvidence.model_validate_json(payload)
        else:
            _replay(contract, payload)
    assert caught.value.code == "overlap.format.invalid"
    assert caught.value.context == {"field": "payload", "reason": "invalid_json"}
    assert caught.value.__context__ is None
    assert caught.value.__cause__ is None


def test_direct_model_json_rejects_duplicate_keys(contract):
    raw = copy.deepcopy(contract["evidence"])
    raw.pop("evidence_sha256")
    payload = '{"format":2,' + json.dumps(raw)[1:]
    with pytest.raises(CodedError) as caught:
        OverlapEvidence.model_validate_json(payload)
    assert caught.value.context == {"field": "payload", "reason": "duplicate_key"}


def test_nested_nonstring_key_does_not_leak_through_schema_location(contract):
    raw = _evidence_with_target_count(contract, 2)
    private_key = 987_654_321
    raw["cells"][1][private_key] = "synthetic-private-record"
    with pytest.raises(CodedError) as caught:
        OverlapEvidence.model_validate(raw)
    assert caught.value.code == "overlap.evidence.invalid"
    cause = caught.value.__cause__
    assert isinstance(cause, ValidationError)
    detail = cause.errors()[0]
    assert (detail["loc"], detail["type"]) == (("cells", 1, "<unknown field>"), "invalid_key")
    assert str(private_key) not in cause.json()


@pytest.mark.parametrize("entry", ["model", "wire"])
def test_numeric_range_does_not_expose_a_metric_from_unverified_input(contract, entry):
    raw = _evidence_with_target_count(contract, 2)
    sentinel = "synthetic-unverified-metric"
    for cell in raw["cells"][:4]:
        cell["metric"] = sentinel
    raw["plan"]["metrics"][0]["name"] = sentinel
    for claim in raw["plan"]["claims"][:3]:
        claim["metric"] = sentinel
    raw["cells"][1].update(anchor=1e308, mean_delta=1e308, m2=1)

    with pytest.raises(CodedError) as caught:
        if entry == "model":
            OverlapEvidence.model_validate(raw)
        else:
            _replay(contract, json.dumps(raw))
    if entry == "model":
        assert caught.value.code == "overlap.numeric.range"
        assert caught.value.context == {"metric": "unverified", "quantity": "mean"}
    else:
        assert caught.value.code == "overlap.format.invalid"
        assert caught.value.context["reason"] == "invalid_value"
    cause = caught.value.__cause__
    assert isinstance(cause, ValidationError)
    diagnostic = cause.errors()[0]["ctx"]["error"]
    assert diagnostic.code == "overlap.numeric.range"
    assert diagnostic.context["quantity"] == "mean"
    assert sentinel not in cause.json()


def _dyadic(value):
    value = Fraction(value)
    coefficient = value.numerator
    exponent = -(value.denominator.bit_length() - 1)
    if not coefficient:
        return {"coefficient": "0", "exponent": 0}
    while coefficient % 2 == 0:
        coefficient //= 2
        exponent += 1
    return {"coefficient": str(coefficient), "exponent": exponent}


def _v2_evidence(contract, values):
    raw = _evidence_with_target_count(contract, len(values) + 1)
    raw["format"] = 2
    for cell in raw["cells"]:
        delta = cell.pop("mean_delta")
        cell["residual_sum"] = (
            None if delta is None else _dyadic(Fraction(delta) * cell["n_observed"])
        )
    xs = tuple(Fraction(x) for x in values)
    mean = sum(xs) / len(xs)
    raw["cells"][1].update(
        anchor=float(min(xs)),
        residual_sum=_dyadic(sum(x - min(xs) for x in xs)),
        m2=float(sum((x - mean) ** 2 for x in xs)),
    )
    return raw


def _joint_assignment_payload(contract):
    raw = _v2_evidence(contract, [0.0, 2.0])
    study = _study_payload(contract)
    study["metrics"] = [{**study["metrics"][0], "role": "secondary"}]
    return {
        "study": study,
        "capture": raw["capture"],
        "metric_complete_through": (
            (
                study["metrics"][0]["name"],
                next(
                    feed["complete_through"]
                    for feed in raw["capture"]["feeds"]
                    if feed["role"] == "outcomes"
                ),
            ),
        ),
        "eligibility_counts": raw["eligibility_counts"],
        "gate_counts": raw["gate_counts"],
        "delivery_counts": raw["delivery_counts"],
        "cells": raw["cells"][:4],
    }


def test_secondary_only_assignment_evidence_round_trips_without_launch_claims(contract):
    evidence = JointAssignmentEvidence.model_validate(_joint_assignment_payload(contract))
    wire = evidence.to_json()
    replay = JointAssignmentEvidence.from_json(wire, expected_sha256=evidence.evidence_sha256)
    assert replay.to_json() == wire
    assert replay.model_dump(mode="json")["format"] == 2
    for invalid_format in (1, 2.0, True):
        with pytest.raises(CodedError) as unsupported:
            replay.model_copy(update={"format": invalid_format})
        assert unsupported.value.context == {"field": "format", "reason": "unsupported_version"}
    assert not {"registered_at", "claims", "alpha"} & replay.study.model_dump().keys()
    assert tuple(metric.role for metric in replay.study.metrics) == ("secondary",)
    assert replay.study.cell_probabilities == (
        Fraction(3, 16),
        Fraction(9, 16),
        Fraction(1, 16),
        Fraction(3, 16),
    )
    assert replay.study.law_sha256 == contract["evidence"]["capture"]["law_sha256"]
    assert replay.capture.outcomes_cover(replay.study)
    assert replay.target_count == 3
    assert tuple(
        (cell.cell, cell.n_assigned, cell.n_observed, cell.n_missing, cell.n_pending)
        for cell in replay.cells
    ) == (("00", 0, 0, 0, 0), ("10", 2, 2, 0, 0), ("01", 1, 1, 0, 0), ("11", 0, 0, 0, 0))
    assert replay.cells[1].mean_fraction() == 1
    assert replay.cells[1].m2 == 2.0
    changed = replay.study.model_copy(update={"population_id": "different-population"})
    assert changed.study_sha256 != replay.study.study_sha256
    assert replay.model_copy(update={"study": changed}).evidence_sha256 != replay.evidence_sha256
    with pytest.raises(CodedError) as unpinned:
        JointAssignmentEvidence.from_json(wire, expected_sha256="0" * 64)
    assert unpinned.value.context == {"field": "evidence_sha256", "reason": "digest_mismatch"}
    with pytest.raises(CodedError) as launch:
        OverlapEvidence.from_json(wire, expected_sha256=evidence.evidence_sha256)
    assert launch.value.code == "overlap.format.invalid"
    assert launch.value.context == {"field": "plan", "reason": "missing_field"}


@pytest.mark.parametrize(
    ("change", "field", "reason"),
    (
        ("window", "window", "window_out_of_order"),
        ("duplicate_metrics", "metrics", "duplicate_metric"),
        ("empty_metrics", "metrics", "invalid_value"),
    ),
)
def test_claim_free_study_checks_real_window_and_metric_definitions(
    contract, change, field, reason
):
    evidence = JointAssignmentEvidence.model_validate(_joint_assignment_payload(contract))
    study = evidence.study
    if change == "window":
        update = {"entry_open": study.start}
    else:
        update = {"metrics": study.metrics * 2 if change == "duplicate_metrics" else ()}
    with pytest.raises(CodedError) as caught:
        study.model_copy(update=update)
    assert caught.value.code == "overlap.plan.invalid"
    assert caught.value.context == {"field": field, "reason": reason}


def test_claim_free_assignment_evidence_conserves_randomized_counts(contract):
    evidence = JointAssignmentEvidence.model_validate(_joint_assignment_payload(contract))
    with pytest.raises(CodedError) as caught:
        evidence.model_copy(
            update={
                "eligibility_counts": (*evidence.eligibility_counts[:3], 4),
                "gate_counts": (4, *evidence.gate_counts[1:]),
            }
        )
    assert caught.value.code == "overlap.evidence.invalid"
    assert caught.value.context == {"role": "cells", "reason": "target_count_mismatch", "count": 1}


def test_claim_free_assignment_evidence_does_not_upgrade_legacy_cells(contract):
    raw = _joint_assignment_payload(contract)
    for field in ("eligibility_counts", "gate_counts", "delivery_counts"):
        raw[field] = copy.deepcopy(contract["evidence"][field])
    raw["cells"] = copy.deepcopy(contract["evidence"]["cells"][:4])
    with pytest.raises(CodedError) as caught:
        JointAssignmentEvidence.model_validate(raw)
    assert caught.value.code == "overlap.evidence.invalid"
    assert caught.value.context == {"role": "cells", "reason": "missing_field", "count": 1}


def test_v2_wire_refuses_noncanonical_and_unbounded_residuals_without_leaks(contract):
    raw = _v2_evidence(contract, [0.0, 2.0])
    invalid = [
        {"coefficient": "00", "exponent": 0},
        {"coefficient": "+1", "exponent": 0},
        {"coefficient": "-1", "exponent": 0},
        {"coefficient": "2", "exponent": 0},
        {"coefficient": "0", "exponent": 1},
        {"coefficient": "1e2", "exponent": 0},
        {"coefficient": "9" * 649, "exponent": 0},
        {"coefficient": "1", "exponent": -1075},
        {"coefficient": "1", "exponent": 1078},
        {"coefficient": str(2**1078 + 1), "exponent": 0},
        {"coefficient": "1", "exponent": True},
        {"coefficient": "synthetic-private-record", "exponent": 0, "extra": 1},
    ]
    for residual in invalid:
        raw["cells"][1]["residual_sum"] = residual
        with pytest.raises(CodedError) as caught:
            OverlapEvidence.from_json(json.dumps(raw), expected_sha256="0" * 64)
        assert caught.value.code == "overlap.format.invalid"
        assert caught.value.context["reason"] in {"invalid_value", "unexpected_field"}
        for restored in (copy.deepcopy(caught.value), pickle.loads(pickle.dumps(caught.value))):
            assert restored.context == caught.value.context
            with pytest.raises(TypeError):
                restored.context["reason"] = "changed"  # ty: ignore[invalid-assignment]
        assert "synthetic-private-record" not in str(caught.value.__cause__)


def test_v2_wire_checks_shape_and_complete_cell_constraints(contract):
    raw = _v2_evidence(contract, [0.0, 2.0])
    for version, fields, reason in (
        (1, {}, "missing_field"),
        (2, {"mean_delta": 1.0}, "unexpected_field"),
        (2, {"n_observed": 1, "n_missing": 1}, "unusable_moments"),
        (2, {"n_observed": 1, "n_assigned": 1}, "singleton_moments"),
        (2, {"residual_sum": _dyadic(0)}, "inconsistent_moments"),
        (2, {"m2": 0.0}, "inconsistent_moments"),
        (2, {"m2": -1.0}, "inconsistent_moments"),
    ):
        damaged = copy.deepcopy(raw)
        damaged["format"] = version
        damaged["cells"][1].update(fields)
        with pytest.raises(CodedError) as caught:
            OverlapEvidence.from_json(json.dumps(damaged), expected_sha256="0" * 64)
        assert caught.value.context["reason"] == reason
    legacy = copy.deepcopy(contract["evidence"])
    legacy["format"] = 2
    with pytest.raises(CodedError) as caught:
        OverlapEvidence.from_json(json.dumps(legacy), expected_sha256="0" * 64)
    assert caught.value.context["reason"] == "missing_field"


def test_v2_m2_feasibility_uses_exact_rounding_cells(contract):
    defaulted = _v2_evidence(contract, [0.0, 1.0])
    del defaulted["format"]
    assert OverlapEvidence.model_validate(defaulted).format == 2
    for values in ([0.0, 1.0], [0.0, 1.25 * 2**-537], [0.0, 1e154]):
        raw = _v2_evidence(contract, values)
        evidence = OverlapEvidence.model_validate(raw)
        cell = evidence.cells[1]
        assert cell.mean_fraction() == sum(map(Fraction, values)) / len(values)
        assert (
            OverlapEvidence.from_json(evidence.to_json(), expected_sha256=evidence.evidence_sha256)
            == evidence
        )
        assert cell.m2 is not None
        for direction in (0.0, float("inf")):
            raw["cells"][1]["m2"] = nextafter(cell.m2, direction)
            with pytest.raises(CodedError) as caught:
                OverlapEvidence.from_json(json.dumps(raw), expected_sha256="0" * 64)
            assert caught.value.context["reason"] == "inconsistent_moments"
    # The lower feasible endpoint is an exact midpoint; the odd neighbor excludes it.
    raw = _v2_evidence(contract, [0.0, 1.0, 2.0])
    k = 2**26 + 1
    lower = Fraction(3 * k**2, 2)
    stored = float(lower)
    raw["cells"][1].update(residual_sum=_dyadic(3 * k), m2=stored)
    assert OverlapEvidence.model_validate(raw).cells[1].m2 == stored
    raw["cells"][1]["m2"] = nextafter(stored, 0.0)
    with pytest.raises(CodedError) as caught:
        OverlapEvidence.from_json(json.dumps(raw), expected_sha256="0" * 64)
    assert caught.value.context["reason"] == "inconsistent_moments"
    raw = _v2_evidence(contract, [0.0, 1e154, 1e154])
    raw["cells"][1]["m2"] = float_info.max
    assert OverlapEvidence.model_validate(raw).cells[1].m2 == float_info.max


def _power_scenario(plan, values, *, n_target=128):
    outcomes = pd.DataFrame({"orders": values * 10, "complaint": [0] * (len(values) * 10)})
    return prepare_overlap_scenario(
        plan,
        n_target=n_target,
        cell_outcomes=dict.fromkeys(("00", "10", "01", "11"), outcomes),
    )


def _empirical_draw_oracle(plan, *, n_target, seed, support):
    rng = np.random.Generator(np.random.PCG64(seed))
    probabilities = plan.cell_probabilities
    order = sorted(range(4), key=lambda index: (probabilities[index], index))
    counts = [0, 0, 0, 0]
    remaining = n_target
    remaining_probability = Fraction(1)
    for index in order[:-1]:
        counts[index] = int(
            rng.binomial(remaining, float(probabilities[index] / remaining_probability))
        )
        remaining -= counts[index]
        remaining_probability -= probabilities[index]
    counts[order[-1]] = remaining

    cells = []
    saw_multiplicity = False
    for n in counts:
        if not n:
            cells.append(None)
            continue
        frequencies = rng.multinomial(n, np.full(len(support), 1 / len(support)))
        saw_multiplicity |= bool(np.any(frequencies > 1))
        observed = [
            (Fraction(value), int(frequency))
            for value, frequency in zip(support, frequencies, strict=True)
            if frequency
        ]
        anchor = min(value for value, _ in observed)
        residual = sum((value - anchor) * frequency for value, frequency in observed)
        mean = anchor + residual / n
        m2 = float(sum((value - mean) ** 2 * frequency for value, frequency in observed))
        cells.append((n, anchor, mean, residual, m2))
    return tuple(counts), tuple(cells), saw_multiplicity


def test_weighted_power_draw_reduces_signed_adjacent_values_exactly(contract):
    plan = OverlapPlan.model_validate(contract["evidence"]["plan"])
    magnitude = 1e153
    support = tuple(
        sorted(
            (
                -magnitude,
                nextafter(-magnitude, float("inf")),
                magnitude,
                nextafter(magnitude, float("inf")),
            )
        )
    )
    scenario = _power_scenario(plan, list(support))
    seed, n_target = 718, 128
    draw = next(scenario.draws(replications=1, seed=seed))
    expected_counts, expected_cells, saw_multiplicity = _empirical_draw_oracle(
        plan, n_target=n_target, seed=seed, support=support
    )
    assert saw_multiplicity
    assert draw.counts == expected_counts
    for cell, expected in zip(draw.cells[:4], expected_cells, strict=True):
        if expected is None:
            assert cell.anchor is cell.residual_sum is cell.m2 is None
            continue
        n, anchor, mean, residual, m2 = expected
        assert cell.n_observed == n
        assert (Fraction(cell.anchor), cell.mean_fraction()) == (anchor, mean)
        assert cell.residual_sum.as_fraction() == residual
        assert cell.m2 == m2

    reversed_scenario = _power_scenario(plan, list(reversed(support)))
    assert reversed_scenario.scenario_id == scenario.scenario_id
    assert next(reversed_scenario.draws(replications=1, seed=seed)) == draw


def test_power_draw_keeps_portable_maximum_count_and_exact_residual(contract):
    plan = OverlapPlan.model_validate(contract["evidence"]["plan"])
    limit = contract["numeric_domain"]["max_exact_integer"]
    support = (0.0, 2**-500)
    scenario = _power_scenario(plan, list(support), n_target=limit)
    seed = 118
    draw = next(scenario.draws(replications=1, seed=seed))
    expected_counts, expected_cells, saw_multiplicity = _empirical_draw_oracle(
        plan, n_target=limit, seed=seed, support=support
    )
    assert draw.counts == expected_counts
    assert sum(draw.counts) == limit
    assert saw_multiplicity
    for cell, expected in zip(draw.cells[:4], expected_cells, strict=True):
        if expected is None:
            assert cell.anchor is cell.residual_sum is cell.m2 is None
            continue
        n, anchor, mean, residual, m2 = expected
        assert cell.n_observed == n
        assert (Fraction(cell.anchor), cell.mean_fraction()) == (anchor, mean)
        assert cell.residual_sum.as_fraction() == residual
        assert cell.m2 == m2


@pytest.mark.parametrize(
    "values",
    [[0.0, 2**-1074] * 64, [-float_info.max, float_info.max] * 64],
    ids=["underflow", "overflow"],
)
def test_power_draw_refuses_unrepresentable_scatter(contract, values):
    plan = OverlapPlan.model_validate(contract["evidence"]["plan"])
    scenario = _power_scenario(plan, values, n_target=256)
    with pytest.raises(CodedError) as caught:
        next(scenario.draws(replications=1, seed=718))
    assert caught.value.code == "overlap.numeric.range"
    assert caught.value.context == {"metric": "orders", "quantity": "m2"}


def _mixed_metric_assignment_payload(contract):
    raw = copy.deepcopy(_joint_assignment_payload(contract))
    first = raw["study"]["metrics"][0]
    later = {**first, "name": "later_metric", "definition_sha256": "f" * 64}
    raw["study"]["metrics"].append(later)
    raw["metric_complete_through"] = (
        (first["name"], raw["study"]["end"]),
        (later["name"], raw["study"]["start"]),
    )
    for feed in raw["capture"]["feeds"]:
        if feed["role"] == "outcomes":
            feed["complete_through"] = raw["study"]["start"]
    raw["cells"].extend(
        {
            **cell,
            "metric": later["name"],
            "n_observed": 0,
            "n_missing": 0,
            "n_pending": cell["n_assigned"],
            "n_success": 0 if later["kind"] == "binary_mean" else None,
            "anchor": None,
            "residual_sum": None,
            "m2": None,
        }
        for cell in tuple(raw["cells"])
    )
    return raw


def test_complete_metric_remains_observed_when_another_metric_is_pending(contract):
    evidence = JointAssignmentEvidence.model_validate(_mixed_metric_assignment_payload(contract))
    replay = JointAssignmentEvidence.from_json(
        evidence.to_json(), expected_sha256=evidence.evidence_sha256
    )
    assert not replay.capture.outcomes_cover(replay.study)
    assert sum(cell.n_observed for cell in replay.cells[:4]) == 3
    assert sum(cell.n_pending for cell in replay.cells[:4]) == 0
    assert sum(cell.n_observed for cell in replay.cells[4:]) == 0
    assert sum(cell.n_pending for cell in replay.cells[4:]) == 3


def test_outcome_coverage_for_an_unrelated_metric_cannot_certify_the_cells(contract):
    raw = _mixed_metric_assignment_payload(contract)
    raw["metric_complete_through"] = (
        ("unrelated_metric", raw["study"]["end"]),
        raw["metric_complete_through"][1],
    )
    with pytest.raises(CodedError) as caught:
        JointAssignmentEvidence.model_validate(raw)
    assert caught.value.code == "overlap.evidence.invalid"
    assert caught.value.context == {
        "role": "outcomes",
        "reason": "metric_coverage_order",
        "count": 1,
    }
