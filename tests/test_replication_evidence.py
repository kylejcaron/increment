"""A replication retains one terminal native sampling pair and its provenance."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime
from math import log, sqrt
from typing import Any, cast
from zoneinfo import ZoneInfo

import polars as pl
import pytest

from increment import from_frame, run
from increment._replication_evidence import admit_roster
from increment.errors import CapabilityError, IncrementWarning, InvalidRequestError, WireFormatError
from increment.estimation.priors import Normal
from increment.frame import MetricSpec
from increment.result_envelope import AnalysisEnvelope
from increment.semantics.design import Randomized
from increment.synthesis import Member, Replication, ReplicationSet, capture, synthesize


def _member(experiment_id: str, *, group: str | None = None):
    return Member(
        experiment_id=experiment_id,
        metric="rev",
        treatment="treatment",
        control="control",
        setting=experiment_id,
        independence_group=group or experiment_id,
        protocol_id=f"registry/{experiment_id}/v1",
        intervention="new-checkout-v1",
        comparator="old-checkout-v1",
        metric_definition="mean revenue per assigned account v1",
        metric_unit="USD",
        observation_window="28 days after assignment",
        randomization_unit="account",
        fixed_terminal=True,
        independent_units=True,
        untransformed=True,
        finite_variance=True,
        positive_ratio_scale=True,
        planned_n_control=200,
        planned_n_treat=200,
    )


def _roster(*members):
    return ReplicationSet(
        members=members,
        model="common",
        scale="difference",
        target_settings="checkout accounts in enrolled markets",
        inclusion_rule="all pre-registered market replications",
        selection="outcome_independent",
        dependence="independent",
        independence_basis="disjoint assignments in separate markets",
        model_rationale="same intervention and fixed target across markets",
    )


def _unnoted_roster(*members):
    return ReplicationSet(
        members=members,
        model="common",
        scale="difference",
        target_settings="checkout accounts in enrolled markets",
        selection="outcome_independent",
    )


def test_set_without_notes_pools_like_one_with_them():
    members = tuple(_member(f"checkout-{market}") for market in ("north", "south", "west"))
    records = tuple(
        capture(member, _terminal(member.experiment_id, effect=effect), scale="difference")
        for member, effect in zip(members, (1.0, 0.0, -2.0), strict=True)
    )
    bare = synthesize(_unnoted_roster(*members), records)
    noted = synthesize(_roster(*members), records)
    assert bare.mean.point == pytest.approx(-1 / 3)
    assert (bare.mean.point, bare.mean.lower, bare.mean.upper) == (
        noted.mean.point,
        noted.mean.lower,
        noted.mean.upper,
    )


def test_set_without_notes_round_trips():
    roster = _unnoted_roster(_member("checkout-a"), _member("checkout-b"))
    saved = json.loads(roster.to_json())
    assert ReplicationSet.from_json(roster.to_json()) == roster
    assert saved["dependence"] == "independent"
    assert [saved[k] for k in ("inclusion_rule", "independence_basis", "model_rationale")] == [
        None,
        None,
        None,
    ]


def _terminal(
    experiment_id: str,
    *,
    origin: float = 10.5,
    effect: float = 1.0,
    n_treat: int = 4,
    n_control: int = 4,
    check: bool = True,
    prior: Normal | None = None,
    run_id: str | None = None,
    metric: MetricSpec | None = None,
    missing_treatment: int = 0,
) -> AnalysisEnvelope:
    arms = ["control"] * n_control + ["treatment"] * n_treat
    pattern = [-1.5, -0.5, 0.5, 1.5]
    values: list[float | None] = [origin + pattern[i % 4] for i in range(n_control)] + [
        origin + effect + pattern[i % 4] for i in range(n_treat)
    ]
    if missing_treatment:
        values[n_control : n_control + missing_treatment] = [None] * missing_treatment
    frame = pl.DataFrame({"unit": list(range(len(arms))), "arm": arms, "rev": values})
    experiment, reader = from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="arm",
        experiment_id=experiment_id,
        metrics=[metric or MetricSpec(name="rev", type="mean")],
        design=Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme="independent" if check else None,
        ),
    )
    return run(experiment, reader, run_id=run_id or f"run-{experiment_id}", prior=prior).envelope


def test_cell_selects_scale_specific_unshrunk_pair():
    member = _member("checkout-a")
    absolute_only = _terminal(member.experiment_id, origin=-2.5)
    additive = capture(member, absolute_only, scale="difference")
    unavailable = capture(member, absolute_only, scale="log_ratio")
    assert (additive.y, additive.se) == pytest.approx((1.0, sqrt(5 / 6)))
    assert additive.reference_df == pytest.approx(6.0)
    assert unavailable.y is None and unavailable.se is None and unavailable.reason is not None

    envelope = _terminal(member.experiment_id, prior=Normal(mu=2.0, sigma=0.001))
    ratio = capture(member, envelope, scale="log_ratio")
    expected_se = sqrt((5 / 12) * (1 / 10.5**2 + 1 / 11.5**2))
    assert (ratio.y, ratio.se) == pytest.approx((log(11.5 / 10.5), expected_se))
    assert ratio.reference_df != additive.reference_df


def test_terminal_binding_rejects_rerun_or_shared_control():
    a, b = _member("checkout-a"), _member("checkout-b")
    a_run = _terminal(a.experiment_id)
    a_record = capture(a, a_run, scale="difference")
    rerun = capture(a, _terminal(a.experiment_id, run_id="rerun"), scale="difference")
    with pytest.raises(InvalidRequestError) as duplicate:
        synthesize(_roster(a), (a_record, rerun))
    assert duplicate.value.code == "synthesis.identity_conflict"

    # Two registry names cannot turn the same terminal evidence into two studies.
    alias = json.loads(a_record.to_json())
    alias["member"] = json.loads(b.to_json())
    alias["binding"]["identity"]["experiment_id"] = b.experiment_id
    with pytest.raises(InvalidRequestError) as duplicate:
        synthesize(_roster(a, b), (a_record, Replication.from_json(json.dumps(alias))))
    assert duplicate.value.code == "synthesis.identity_conflict"

    shared_control = _member(b.experiment_id, group=a.independence_group)
    other = capture(shared_control, _terminal(b.experiment_id), scale="difference")
    with pytest.raises(CapabilityError) as dependent:
        synthesize(_roster(a, shared_control), (a_record, other))
    assert dependent.value.code == "synthesis.dependent"


@pytest.mark.parametrize("dependence", ["dependent", "unknown"])
def test_set_not_declared_independent_refuses_synthesis(dependence):
    members = (_member("checkout-a"), _member("checkout-b"))
    roster = ReplicationSet(
        members=members,
        model="common",
        scale="difference",
        target_settings="checkout accounts in enrolled markets",
        selection="outcome_independent",
        dependence=dependence,
    )
    records = tuple(
        capture(member, _terminal(member.experiment_id), scale="difference") for member in members
    )
    with pytest.raises(CapabilityError) as exc:
        synthesize(roster, records)
    assert exc.value.code == "synthesis.dependent"


@pytest.mark.parametrize(
    ("roster_update", "member_update", "code"),
    [
        ({"selection": "outcome_selected"}, None, "synthesis.outcome_selected"),
        ({"dependence": "dependent"}, None, "synthesis.dependent"),
        (None, "shared_group", "synthesis.dependent"),
        (None, {"fixed_terminal": False}, "synthesis.unsupported_evidence"),
        (None, {"metric_unit": "EUR"}, "synthesis.target_mismatch"),
    ],
    ids=["selected", "dependent", "shared-group", "repeated-looks", "mixed-units"],
)
def test_admit_roster_refuses_each_set_hazard_without_records(roster_update, member_update, code):
    a = _member("checkout-a")
    b = _member("checkout-b")
    if member_update == "shared_group":
        b = _member("checkout-b", group=a.independence_group)
    elif member_update is not None:
        b = b.model_copy(update=member_update)
    roster = _roster(a, b)
    if roster_update is not None:
        roster = roster.model_copy(update=roster_update)
    with pytest.raises((CapabilityError, InvalidRequestError)) as exc:
        admit_roster(roster)
    assert exc.value.code == code


def test_terminal_selector_refuses_wrong_experiment_ambiguity_and_source_pin():
    a, b = _member("checkout-a"), _member("checkout-b")
    native = _terminal(a.experiment_id)
    ambiguous = replace(native, cells=native.cells * 2)
    pinned = a.model_copy(update={"expected_source_snapshot_id": "old-snapshot"})
    for member, envelope in ((b, native), (a, ambiguous), (pinned, native)):
        with pytest.raises(InvalidRequestError) as exc:
            capture(member, envelope, scale="difference")
        assert exc.value.code == "synthesis.identity_conflict"

    wrong_control = a.model_copy(update={"control": "not-the-assigned-control"})
    with pytest.raises(InvalidRequestError) as exc:
        capture(wrong_control, native, scale="difference")
    assert exc.value.code == "synthesis.target_mismatch"

    repeated_looks = a.model_copy(update={"fixed_terminal": False})
    with pytest.raises(CapabilityError) as exc:
        capture(repeated_looks, native, scale="difference")
    assert exc.value.code == "synthesis.unsupported_evidence"


def test_replay_refuses_retained_row_from_another_snapshot():
    member = _member("checkout-a")
    native = _terminal(member.experiment_id)
    newer = _terminal(member.experiment_id, origin=12.5, n_treat=5)
    payload: dict[str, Any] = native.to_payload(include_capture_metadata=True)
    newer_cell = newer.cells[0].to_payload()
    cell = payload["cells"][0]
    assert cell["source_snapshot_id"] != newer_cell["source_snapshot_id"]
    cell["retained_row"] = newer_cell["retained_row"]
    pinned = member.model_copy(update={"expected_source_snapshot_id": cell["source_snapshot_id"]})
    with pytest.raises(InvalidRequestError) as exc:
        capture(pinned, AnalysisEnvelope.from_payload(payload), scale="difference")
    assert exc.value.code == "synthesis.identity_conflict"


def test_fixed_value_winsorization_conflicts_with_untransformed_protocol():
    member = _member("checkout-a")
    capped = MetricSpec(name="rev", type="mean", winsorization={"upper_value": 12.0})
    native = _terminal(member.experiment_id, metric=capped)
    with pytest.raises(CapabilityError) as exc:
        capture(member, native, scale="difference")
    assert exc.value.code == "synthesis.unsupported_evidence"


@pytest.mark.parametrize(
    ("check", "expected"), [(True, "failed"), (False, "not_checked_missing_declaration")]
)
def test_failed_or_unchecked_assigned_integrity_survives_capture_and_replay(check, expected):
    member = _member("checkout-skewed")
    envelope = _terminal(member.experiment_id, n_control=198, n_treat=4, check=check)
    native = capture(member, envelope, scale="difference")
    assert native.integrity is not None
    assert native.integrity.status == expected
    assert native.integrity.analysis_population == "assigned"
    assert native.integrity.observed == {"control": 198, "treatment": 4}
    assert native.y is not None
    json_envelope = AnalysisEnvelope.from_payload(
        json.loads(json.dumps(envelope.to_payload(include_capture_metadata=True)))
    )
    for decoded in (json_envelope, AnalysisEnvelope.from_arrow(envelope.to_arrow())):
        assert capture(member, decoded, scale="difference") == native
    restored = Replication.from_json(native.to_json())
    assert restored == native
    assert restored.integrity is not None
    with pytest.raises(TypeError):
        cast(dict[str, object], restored.integrity.context)["extra"] = True


def test_capture_cannot_use_the_triggered_integrity_check_as_assigned():
    member = _member("checkout-skewed")
    native = _terminal(member.experiment_id, n_control=198, n_treat=4)
    payload: dict[str, Any] = native.to_payload(include_capture_metadata=True)
    source = next(iter(payload["metadata"]["scope"]["by_source"].values()))
    triggered = {
        **source["integrity"][0],
        "analysis_population": "triggered",
        "status": "not_rejected",
    }
    source["integrity"].insert(0, triggered)
    envelope = AnalysisEnvelope.from_payload(payload)
    record = capture(member, envelope, scale="difference")
    assert record.integrity is not None and record.integrity.status == "failed"

    source["integrity"] = [triggered]
    record = capture(member, AnalysisEnvelope.from_payload(payload), scale="difference")
    assert record.integrity is None and record.y is not None


def test_synthesis_retains_the_slot_but_never_pools_observed_only_outcomes():
    a, b = _member("complete"), _member("incomplete")
    metric = MetricSpec(name="rev", type="mean", missing="skip")
    complete = capture(
        a, _terminal(a.experiment_id, n_control=400, n_treat=400, metric=metric), scale="difference"
    )
    with pytest.warns(IncrementWarning):
        envelope = _terminal(
            b.experiment_id, n_control=400, n_treat=400, metric=metric, missing_treatment=200
        )
    masked = capture(b, envelope, scale="difference")
    # Earlier versions serialized the observed pair as available. Keep it
    # readable, but don't pool it as a complete assigned-population effect.
    legacy = json.loads(masked.to_json())
    legacy.update(
        status="available", reason=None, y=1.0, se=0.1, reference="normal", reference_df=None
    )
    replay = Replication.from_json(json.dumps(legacy))
    roster = _roster(a, b)
    result = synthesize(roster, (complete, replay))
    assert result.mean.point is None
    assert result.mean.interval_reason is not None
    assert result.mean.interval_reason.code == "synthesis.incomplete_assigned_outcomes"
    assert result.mean.interval_reason.context["experiment_ids"] == ("incomplete",)
    assert complete.y == pytest.approx(1.0)
    assert masked.status == "unavailable" and masked.y is None and masked.reason is not None
    assert masked.reason.code == "synthesis.incomplete_assigned_outcomes"
    assert (masked.n_control, masked.n_treat) == (400, 200)
    assert Replication.from_json(masked.to_json()) == masked
    assert synthesize(roster, (complete, masked)).mean.point is None


def test_member_rejects_evidence_from_before_enrollment_across_repeated_hour():
    local = ZoneInfo("America/New_York")
    with pytest.raises(InvalidRequestError) as exc:
        Member.model_validate(
            {
                **_member("repeated-hour").model_dump(),
                "enrollment_start": datetime(2025, 11, 2, 1, 15, tzinfo=local, fold=1),
                "evidence_available_at": datetime(2025, 11, 2, 1, 45, tzinfo=local),
            }
        )
    assert exc.value.code == "synthesis.target_mismatch"


def test_synthesis_reorders_replay_without_dropping_missing_slots():
    a, b = _member("checkout-a"), _member("checkout-b")
    roster = ReplicationSet.from_json(_roster(b, a).to_json())
    native = capture(a, _terminal(a.experiment_id), scale="difference")
    unavailable = Replication.missing(b, scale="difference", reason="legacy.terminal_not_archived")
    restored = Replication.from_json(native.to_json())
    assert synthesize(roster, (unavailable, restored)).records == (native, unavailable)
    assert unavailable.binding is None and unavailable.y is None and unavailable.se is None
    assert (
        unavailable.reason is not None and unavailable.reason.code == "legacy.terminal_not_archived"
    )
    with pytest.raises(InvalidRequestError) as exc:
        synthesize(roster, (restored,))
    assert exc.value.code == "synthesis.identity_conflict"


def test_replay_distinguishes_invalid_wire_from_malformed_sampling_pair():
    member = _member("checkout-a")
    record = capture(member, _terminal(member.experiment_id), scale="difference")
    payload = json.loads(record.to_json())
    with pytest.raises(WireFormatError) as duplicate:
        Replication.from_json('{"schema_version":1,' + record.to_json()[1:])
    assert duplicate.value.code == "synthesis.invalid_wire"
    payload["se"] = 0.0
    with pytest.raises(InvalidRequestError) as invalid:
        Replication.from_json(json.dumps(payload))
    assert invalid.value.code == "synthesis.invalid_sampling_pair"
