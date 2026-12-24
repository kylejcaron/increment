"""A replication retains one terminal native sampling pair and its provenance."""

from __future__ import annotations

import copy
import json
import pickle
import shutil
from dataclasses import replace
from datetime import date, datetime, timedelta
from fractions import Fraction
from math import log, sqrt
from pathlib import Path
from typing import Any, Literal, cast
from zoneinfo import ZoneInfo

import polars as pl
import pytest

from increment import (
    AnalysisPlan,
    CupedCovariate,
    InferenceSpec,
    Method,
    Winsorization,
    from_frame,
    run,
)
from increment._replication_evidence import declared_ordinary_mean
from increment.errors import CapabilityError, IncrementWarning, InvalidRequestError, WireFormatError
from increment.estimation.priors import Normal
from increment.evidence import BreakoutIdentity
from increment.frame import MetricSpec
from increment.result_envelope import AnalysisEnvelope, ResultCell
from increment.semantics.design import Randomized
from increment.semantics.sequential import PredeclaredAdjustment
from increment.store import ParquetResultsStore
from increment.synthesis import Member, Replication, ReplicationSet, capture, synthesize
from tests.capability_consumers_auxiliary import assert_refusal, assert_support
from tests.warning_codes import allow_warning_codes

_CUPED = Method.cuped(covariates=CupedCovariate(name="pre_revenue", kind="continuous"))
_DECLARATION_KEYS = {"experiment_id", "reason", "metric", "declared", "covariate", "run_method"}
_NOT_IN_RUN_ROUTE = (
    "Bind the declared method to the metric (for an unadjusted declaration, or add "
    "Method.unadjusted() as a sensitivity method) and rerun; in an archive, remove_run any "
    "recorded run, then add_run."
)
_NO_CELL_ROUTE = (
    "Capture from a run of this experiment that analyzed this metric for this treatment; in an "
    "archive, remove_run any recorded run, then add_run that run."
)
# One run saved by the build at cc13659d: a scalar CUPED decision on revenue
# (covariate pre_revenue) and an unadjusted sensitivity estimate.
_PRECHANGE_CUPED_STORE = Path(__file__).parent / "fixtures" / "cuped_store_cc13659d_prechange"
_PRECHANGE_SPEC_HASH = "d572ae8a015dd0a3939ccefdaee5603555126a2ba1ab7a1b6cda18074bcda8d8"
_PRECHANGE_RUN_ID = "run-1733cc25c917426d8db5f39d46c8df31"


def _member(
    experiment_id: str,
    *,
    group: str | None = None,
    metric: str = "rev",
    method: Method | None = None,
):
    return Member(
        experiment_id=experiment_id,
        metric=metric,
        method=method,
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
    unavailable = capture(member, absolute_only, scale="percent")
    assert (additive.y, additive.se) == pytest.approx((1.0, sqrt(5 / 6)))
    assert additive.reference_df == pytest.approx(6.0)
    assert unavailable.y is None and unavailable.se is None and unavailable.reason is not None

    envelope = _terminal(member.experiment_id, prior=Normal(mu=2.0, sigma=0.001))
    ratio = capture(member, envelope, scale="percent")
    expected_se = sqrt((5 / 12) * (1 / 10.5**2 + 1 / 11.5**2))
    assert (ratio.y, ratio.se) == pytest.approx((log(11.5 / 10.5), expected_se))
    assert ratio.reference_df != additive.reference_df
    # Each arm's variance of its mean, 5/12, over its mean squared.
    assert ratio.relative_variances == pytest.approx((5 / 12 / 10.5**2, 5 / 12 / 11.5**2))
    assert additive.relative_variances is None
    stripped = json.loads(ratio.to_json())
    del stripped["relative_variances"]
    with pytest.raises(InvalidRequestError) as error:
        Replication.from_json(json.dumps(stripped))
    assert error.value.code == "synthesis.invalid_sampling_pair"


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
        (None, {"independent_units": False}, "synthesis.unsupported_evidence"),
        (None, {"metric_unit": "EUR"}, "synthesis.target_mismatch"),
    ],
    ids=["selected", "dependent", "shared-group", "dependent-units", "mixed-units"],
)
def test_synthesize_refuses_each_set_hazard_before_reading_records(
    roster_update, member_update, code
):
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
        synthesize(roster, ())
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
        if member is b:
            assert exc.value.context["reason"] == "no_cell_for_member"
            assert exc.value.context["run_method"] is None
            assert str(exc.value).endswith(_NO_CELL_ROUTE)
        elif envelope is ambiguous:
            assert exc.value.context["reason"] == "several_cells_match"

    wrong_control = a.model_copy(update={"control": "not-the-assigned-control"})
    with pytest.raises(InvalidRequestError) as exc:
        capture(wrong_control, native, scale="difference")
    assert exc.value.code == "synthesis.target_mismatch"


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


def _revenue_run(
    experiment_id: str = "checkout-a",
    *,
    decision: Method | None = _CUPED,
    sensitivity: tuple[Method, ...] = (Method.unadjusted(),),
    ratio: bool = False,
    constant_covariate: bool = False,
) -> AnalysisEnvelope:
    n = 24
    arms = ["control"] * n + ["treatment"] * n
    pre = [1.0 if constant_covariate else float(i % 7) for i in range(2 * n)]
    frame = pl.DataFrame(
        {
            "unit": list(range(2 * n)),
            "arm": arms,
            "revenue": [
                10.0 + 0.8 * value + i % 3 + (arm == "treatment")
                for i, (value, arm) in enumerate(zip(pre, arms, strict=True))
            ],
            "pre_revenue": pre,
            "pre_sessions": [float(i % 5) for i in range(2 * n)],
            "visits": [1.0 + i % 2 for i in range(2 * n)],
        }
    )
    spec = (
        MetricSpec(
            name="revenue",
            type="ratio",
            numerator="revenue",
            denominator="visits",
            decision_method=decision,
            sensitivity_methods=sensitivity,
        )
        if ratio
        else MetricSpec(
            name="revenue", type="mean", decision_method=decision, sensitivity_methods=sensitivity
        )
    )
    experiment, reader = from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="arm",
        experiment_id=experiment_id,
        metrics=[spec],
        design=Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme="independent",
        ),
    )
    return run(experiment, reader, run_id=f"run-{experiment_id}").envelope


def _revenue_member(experiment_id: str = "checkout-a", method: Method | None = None) -> Member:
    return _member(experiment_id, metric="revenue", method=method)


def _role_cell(envelope: AnalysisEnvelope, role: str) -> ResultCell:
    (cell,) = (cell for cell in envelope.cells if cell.identity.key.method_role == role)
    return cell


def test_declared_cuped_captures_the_cuped_decision_cell():
    envelope = _revenue_run()
    row = _role_cell(envelope, "decision").retained_row()
    member = _revenue_member(method=_CUPED)
    additive = capture(member, envelope, scale="difference")
    ratio = capture(member, envelope, scale="percent")
    assert (additive.y, additive.se) == (row.abs_diff, row.abs_se)
    assert row.lift is not None
    assert (ratio.y, ratio.se) == (row.lift.log_mean, row.lift.log_se)
    assert ratio.relative_variances is None
    assert (additive.n_control, additive.n_treat) == (row.n_control, row.n_treat)
    assert additive.binding is not None
    assert additive.binding.identity.estimator_id == "randomized.cuped"
    assert "decision_estimator_id" not in json.loads(additive.to_json())["binding"]


def test_declared_cuped_refuses_another_policy_or_covariate():
    imputed = CupedCovariate(name="pre_revenue", kind="continuous", missing="impute")
    sessions = CupedCovariate(name="pre_sessions", kind="continuous")
    for covariate in (imputed, sessions):
        envelope = _revenue_run(decision=Method.cuped(covariates=covariate))
        with pytest.raises(InvalidRequestError) as exc:
            capture(_revenue_member(method=_CUPED), envelope, scale="difference")
        assert exc.value.code == "synthesis.target_mismatch"
        assert dict(exc.value.context) == {
            "experiment_id": "checkout-a",
            "reason": "declared_method_not_in_run",
            "metric": "revenue",
            "declared": "randomized.cuped",
            "covariate": "pre_revenue",
            "run_method": "randomized.cuped",
        }
        assert str(exc.value).endswith(_NOT_IN_RUN_ROUTE)


@pytest.mark.integration
def test_cuped_run_saved_before_the_fix_refuses_with_its_reason(tmp_path):
    shutil.copytree(_PRECHANGE_CUPED_STORE, tmp_path / "store")
    store = ParquetResultsStore(tmp_path / "store")
    saved = store.open_run("cuped-history", _PRECHANGE_SPEC_HASH, _PRECHANGE_RUN_ID).run
    envelope = AnalysisEnvelope(saved.cells, saved.metadata)
    covariate = CupedCovariate(name="pre_revenue", kind="continuous")
    declared = Method.cuped(covariates=covariate)
    other = Method.cuped(covariates=CupedCovariate(name="pre_sessions", kind="continuous"))
    for method, reason in (
        (declared, "recorded_before_cuped_hash_format"),
        (other, "declared_method_not_in_run"),
    ):
        with pytest.raises(InvalidRequestError) as exc:
            capture(_revenue_member("cuped-history", method), envelope, scale="difference")
        assert exc.value.code == "synthesis.target_mismatch"
        assert exc.value.context["reason"] == reason

    unadjusted = capture(_revenue_member("cuped-history"), envelope, scale="difference")
    assert unadjusted.binding is not None
    assert unadjusted.binding.identity == _role_cell(envelope, "sensitivity").identity


def test_unavailable_declared_cuped_cell_does_not_fall_back():
    member = _revenue_member(method=_CUPED)
    with pytest.warns(IncrementWarning):
        envelope = _revenue_run(constant_covariate=True)
    record = capture(member, envelope, scale="difference")
    assert record.status == "unavailable" and record.reason is not None
    assert record.reason.code == _role_cell(envelope, "decision").retained_row().failure_code

    other = _revenue_member("checkout-b", method=_CUPED)
    complete = capture(other, _revenue_run("checkout-b"), scale="difference")
    result = synthesize(_roster(member, other), (record, complete))
    assert result.mean.point is None
    assert result.mean.interval_reason is not None
    assert result.mean.interval_reason.code == "synthesis.incomplete_roster"


def test_declared_unadjusted_takes_the_sensitivity_cell_under_a_cuped_decision():
    record = capture(_revenue_member(), _revenue_run(), scale="difference")
    assert record.binding is not None
    assert record.binding.identity.key.method_role == "sensitivity"
    assert record.binding.identity.estimator_id == "randomized.unadjusted"
    assert record.binding.decision_estimator_id == "randomized.cuped"
    assert Replication.from_json(record.to_json()) == record


def test_declared_unadjusted_takes_the_decision_beside_a_cuped_sensitivity():
    envelope = _revenue_run(decision=None, sensitivity=(_CUPED,))
    record = capture(_revenue_member(), envelope, scale="difference")
    assert record.binding is not None
    assert record.binding.identity == _role_cell(envelope, "decision").identity
    assert "decision_estimator_id" not in json.loads(record.to_json())["binding"]


def test_loaded_record_rechecks_the_declaration():
    sensitivity_record = json.loads(
        capture(_revenue_member(), _revenue_run(), scale="difference").to_json()
    )
    del sensitivity_record["binding"]["decision_estimator_id"]

    envelope = _revenue_run(decision=None, sensitivity=(_CUPED,))
    decision_record = json.loads(capture(_revenue_member(), envelope, scale="difference").to_json())
    with_reference = copy.deepcopy(decision_record)
    with_reference["binding"]["decision_estimator_id"] = "randomized.cuped"

    cuped_sensitivity = copy.deepcopy(decision_record)
    cuped_sensitivity["member"] = json.loads(_revenue_member(method=_CUPED).to_json())
    cuped_sensitivity["binding"]["identity"] = _role_cell(
        envelope, "sensitivity"
    ).identity.canonical_payload()

    for payload in (sensitivity_record, with_reference, cuped_sensitivity):
        with pytest.raises(InvalidRequestError) as exc:
            Replication.from_json(json.dumps(payload))
        assert exc.value.code == "synthesis.target_mismatch"


def test_declarations_refuse_a_mismatched_role():
    multicovariate = Method.cuped_multicovariate(covariates=["pre_revenue", "pre_sessions"])
    for member, envelope in (
        (_revenue_member(method=_CUPED), _revenue_run(decision=None, sensitivity=(_CUPED,))),
        (_revenue_member(), _revenue_run(decision=multicovariate)),
    ):
        with pytest.raises(InvalidRequestError) as exc:
            capture(member, envelope, scale="difference")
        assert exc.value.code == "synthesis.target_mismatch"


def test_runs_without_a_supported_cell_get_one_code():
    with pytest.raises(InvalidRequestError) as mismatch:
        capture(_revenue_member(), _revenue_run(sensitivity=()), scale="difference")
    assert mismatch.value.code == "synthesis.target_mismatch"

    multicovariate = Method.cuped_multicovariate(covariates=["pre_revenue", "pre_sessions"])
    second = Method.cuped_multicovariate(covariates=["pre_revenue", "pre_sessions"], name="mc")
    envelope = _revenue_run(decision=multicovariate, sensitivity=(second,))
    with pytest.raises(CapabilityError) as unsupported:
        capture(_revenue_member(), envelope, scale="difference")
    assert unsupported.value.code == "synthesis.unsupported_evidence"


def test_ratio_metric_cuped_row_is_unsupported_under_either_declaration():
    envelope = _revenue_run(sensitivity=(), ratio=True)
    for method in (_CUPED, None):
        with pytest.raises(CapabilityError) as exc:
            capture(_revenue_member(method=method), envelope, scale="difference")
        assert exc.value.code == "synthesis.unsupported_evidence"
        assert exc.value.context["reason"] == "no_supported_comparison"
        # The route must not tell a ratio metric to become a mean.
        assert "Rerun as an ordinary fixed-horizon mean" not in str(exc.value)


def _declared_and_run_ordinary(spec: MetricSpec, *, cluster: bool, sequential: bool):
    """Judge one revenue analysis by its declaration, as register does, and by capturing its run."""
    n = 48
    frame = pl.DataFrame(
        {
            "unit": list(range(2 * n)),
            "arm": ["control"] * n + ["treatment"] * n,
            "revenue": [
                float(i % 3 == 0) if spec.type == "conversion" else 10.0 + i % 7 + (i >= n)
                for i in range(2 * n)
            ],
            "visits": [1.0 + i % 2 for i in range(2 * n)],
            "store": [i // 2 for i in range(2 * n)],
            "exposure": list(range(2 * n)),
        }
    )
    experiment, reader = from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="arm",
        metrics=[spec],
        design=Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme="independent",
        ),
        cluster="store" if cluster else None,
        plan=AnalysisPlan(primary="revenue", inference=InferenceSpec(kind="asymptotic_mean"))
        if sequential
        else None,
        exposure_date="exposure" if sequential else None,
    )
    declared = declared_ordinary_mean(
        cast("dict[str, object]", experiment.metrics["revenue"]),
        clustered=experiment.analysis_context.get("cluster") is not None,
    )
    envelope = run(experiment, reader).envelope
    try:
        capture(_revenue_member(experiment.experiment_id), envelope, scale="difference")
    except CapabilityError as exc:
        assert exc.code == "synthesis.unsupported_evidence"
        assert exc.context["reason"] == "no_supported_comparison"
        return declared, False
    return declared, True


@pytest.mark.parametrize(
    ("spec", "cluster", "sequential", "ordinary"),
    [
        (MetricSpec(name="revenue", type="mean"), False, False, True),
        (
            MetricSpec(name="revenue", type="ratio", numerator="revenue", denominator="visits"),
            False,
            False,
            False,
        ),
        (MetricSpec(name="revenue", type="mean"), False, True, True),
        (MetricSpec(name="revenue", type="conversion"), False, False, True),
        (MetricSpec(name="revenue", type="mean"), True, False, False),
        (
            MetricSpec(name="revenue", winsorization=Winsorization(upper_value=15.0)),
            False,
            False,
            True,
        ),
        (
            MetricSpec(name="revenue", winsorization=Winsorization(upper_percentile=0.9)),
            False,
            False,
            False,
        ),
    ],
    ids=["mean", "ratio", "sequential", "conversion", "clustered", "capped", "percentile-capped"],
)
def test_declared_ordinary_mean_agrees_with_the_run_rows(spec, cluster, sequential, ordinary):
    declared, ran = _declared_and_run_ordinary(spec, cluster=cluster, sequential=sequential)
    assert (declared, ran) == (ordinary, ordinary)


@pytest.mark.integration
def test_unadjusted_declaration_on_an_unnamed_cuped_run_is_told_the_covariate_is_not_named():
    from tests.parity_harness.cases import _close_parity_binding, build_replication_source

    bound = build_replication_source(
        "from_moments", "checkout-a", shift=1.0, method=_CUPED, anonymous_moments=True
    )
    try:
        envelope = run(*bound).envelope
    finally:
        _close_parity_binding(bound)
    with pytest.raises(InvalidRequestError) as exc:
        capture(_revenue_member(), envelope, scale="difference")
    assert exc.value.code == "synthesis.target_mismatch"
    assert exc.value.context["reason"] == "covariate_not_named"
    assert exc.value.context["run_method"] == "randomized.cuped"


def test_two_unadjusted_sensitivity_methods_are_ambiguous():
    envelope = _revenue_run(sensitivity=(Method.unadjusted(), Method.unadjusted(name="plain")))
    with pytest.raises(InvalidRequestError) as exc:
        capture(_revenue_member(), envelope, scale="difference")
    assert exc.value.code == "synthesis.identity_conflict"


def test_reference_decision_cell_ignores_daily_and_segment_rows():
    envelope = _revenue_run()
    decision, sensitivity = _role_cell(envelope, "decision"), _role_cell(envelope, "sensitivity")
    identity = decision.identity
    assert identity.scope is not None
    daily = identity.model_copy(
        update={"key": identity.key.model_copy(update={"ds": date(2026, 1, 1)})}
    )
    segment = identity.model_copy(
        update={
            "scope": identity.scope.model_copy(
                update={"segment": (BreakoutIdentity(property="country", source=None),)}
            )
        }
    )
    for moved in (daily, segment):
        cells = (replace(decision, identity=moved), sensitivity)
        with pytest.raises(InvalidRequestError) as exc:
            capture(_revenue_member(), replace(envelope, cells=cells), scale="difference")
        assert exc.value.code == "synthesis.target_mismatch"


def test_any_whole_window_decision_cell_counts_as_a_reference():
    envelope = _revenue_run()
    decision, sensitivity = _role_cell(envelope, "decision"), _role_cell(envelope, "sensitivity")
    other_kind = replace(decision, row_kind="switchback_block_t")
    cells = (decision, other_kind, sensitivity)
    with pytest.raises(InvalidRequestError) as exc:
        capture(_revenue_member(), replace(envelope, cells=cells), scale="difference")
    assert exc.value.code == "synthesis.identity_conflict"
    assert exc.value.context["reason"] == "several_reference_decision_cells"


def test_member_method_accepts_only_combinable_declarations():
    multicovariate = Method.cuped_multicovariate(covariates=["pre_revenue", "pre_sessions"])
    for method, declared in (
        (Method.cuped(), "randomized.cuped"),
        (Method.unadjusted(conversion_inference="finite_sample"), "randomized.unadjusted"),
        (Method.unadjusted(name="plain"), "randomized.unadjusted"),
        (multicovariate, "randomized.cuped_multicovariate"),
    ):
        with pytest.raises(CapabilityError) as exc:
            _revenue_member(method=method)
        assert exc.value.code == "synthesis.unsupported_evidence"
        assert exc.value.context["reason"] == "method_not_combinable"
        assert exc.value.context["metric"] == "revenue"
        assert exc.value.context["declared"] == declared

    saved = json.loads(_revenue_member(method=_CUPED).to_json())
    unknown_key = copy.deepcopy(saved)
    unknown_key["method"]["covariate"]["extra"] = 1
    unknown_method = copy.deepcopy(saved)
    unknown_method["method"]["variance_reduction"] = "cuped_multicovariate"
    for payload in (unknown_key, unknown_method):
        with pytest.raises(WireFormatError) as wire:
            Member.from_json(json.dumps(payload))
        assert wire.value.code == "synthesis.invalid_wire"

    explicit = _revenue_member(method=Method.unadjusted())
    assert explicit == _revenue_member()
    assert explicit.to_json() == _revenue_member().to_json()


def test_string_shorthand_declaration_matches_the_explicit_covariate():
    member = _revenue_member(method=Method.cuped(covariates="pre_revenue"))
    record = capture(member, _revenue_run(), scale="difference")
    assert record.status == "available"
    assert record.binding is not None
    assert record.binding.identity.estimator_id == "randomized.cuped"


def test_declaration_refusals_survive_pickle_and_deepcopy():
    with pytest.raises(CapabilityError) as declared:
        _revenue_member(method=Method.cuped())
    with pytest.raises(InvalidRequestError) as selected:
        capture(_revenue_member(), _revenue_run(sensitivity=()), scale="difference")
    for error in (declared.value, selected.value):
        assert set(error.context) == _DECLARATION_KEYS
        for restored in (pickle.loads(pickle.dumps(error)), copy.deepcopy(error)):
            assert type(restored) is type(error)
            assert (restored.code, dict(restored.context), str(restored)) == (
                error.code,
                dict(error.context),
                str(error),
            )


_IMBALANCE = "estimation.cuped.covariate_imbalance"


def _units(
    kind: Literal["mean", "conversion"],
    *,
    n: int = 400,
    pre_shift: float = 0.0,
    arms: list[str] | None = None,
):
    """Alternating arms; ``rev`` is a mean or a 0/1 outcome tracking ``pre_revenue``.

    ``pre_shift`` moves the treatment arm's covariate.
    """
    import numpy as np

    rng = np.random.default_rng(3)
    arm = np.array(arms or ["control", "treatment"] * (n // 2))
    treated = arm == "treatment"
    pre = rng.normal(5.0, 1.0, len(arm)) + pre_shift * treated
    if kind == "conversion":
        rev = (rng.random(len(arm)) < 0.04 * pre + 0.05 * treated).astype(int)
    else:
        rev = 3.0 + 0.8 * pre + rng.normal(0.0, 1.0, len(arm)) + 0.3 * treated
    return pl.DataFrame(
        {"unit": range(len(arm)), "arm": arm, "exposure": range(len(arm)), "rev": rev}
        | {"pre_revenue": pre}
    )


def _analyzed(
    frame: pl.DataFrame,
    kind: Literal["mean", "conversion"],
    method: Method | None = None,
    inference: Literal["always_valid", "asymptotic_mean"] | None = None,
    *,
    experiment_id: str = "checkout-a",
    adjustment: PredeclaredAdjustment | None = None,
    metric: MetricSpec | None = None,
) -> AnalysisEnvelope:
    """One run of ``frame`` at a fixed look, or monitored under ``inference``."""
    spec = metric or MetricSpec(name="rev", type=kind, decision_method=method)
    adjustments = {} if adjustment is None else {"rev": adjustment}
    monitored: dict[str, Any] = (
        {}
        if inference is None
        else {
            "plan": AnalysisPlan(
                primary="rev", inference=InferenceSpec(kind=inference, adjustments=adjustments)
            ),
            "exposure_date": "exposure",
        }
    )
    experiment, reader = from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="arm",
        experiment_id=experiment_id,
        metrics=[spec],
        design=Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme="independent",
        ),
        **monitored,
    )
    return run(experiment, reader).envelope


def _arm_values(frame: pl.DataFrame, values: pl.Expr) -> list[pl.Series]:
    return [frame.filter(pl.col("arm") == arm).select(values).to_series() for arm in _ARMS]


_ARMS = ("control", "treatment")


def _welch(control: pl.Series, treatment: pl.Series) -> tuple[float, float, float]:
    """Difference of means, Welch standard error and Welch-Satterthwaite df."""
    arms = (control, treatment)
    parts = [cast(float, series.var()) / series.len() for series in arms]
    se2 = sum(parts)
    df = se2**2 / sum(part**2 / (s.len() - 1) for part, s in zip(parts, arms, strict=True))
    means = [cast(float, series.mean()) for series in arms]
    return means[1] - means[0], sqrt(se2), df


@pytest.mark.parametrize(
    ("kind", "method", "converted", "offset"),
    [
        ("mean", None, None, 0.0),
        ("mean", _CUPED, None, 0.0),
        ("conversion", None, None, 0.0),
        ("conversion", _CUPED, None, 0.0),
        ("conversion", None, ("treatment",), 0.0),
        ("conversion", None, (), 0.0),
        ("mean", None, None, -10.0),
    ],
    ids=[
        "mean-unadjusted",
        "mean-cuped",
        "conversion-unadjusted",
        "conversion-cuped",
        "no-control-conversions",
        "no-conversions",
        "negative-means",
    ],
)
def test_monitored_run_gives_the_fixed_run_estimate(kind, method, converted, offset):
    frame = _units(kind).with_columns(rev=pl.col("rev") + offset)
    if converted is not None:
        # Only the arms in ``converted`` keep their conversions.
        frame = frame.with_columns(rev=pl.col("rev") * pl.col("arm").is_in(converted))
    member = _member("checkout-a", method=method)
    # Conversions without CUPED are monitored by the exact Bernoulli route.
    inference = "always_valid" if kind == "conversion" and method is None else "asymptotic_mean"
    fixed_run = _analyzed(frame, kind, method)
    runs = (fixed_run, _analyzed(frame, kind, method, inference))
    records = {
        scale: [
            Replication.from_json(capture(member, envelope, scale=scale).to_json())
            for envelope in runs
        ]
        for scale in ("difference", "percent")
    }
    for pair in records.values():
        assert [record.monitored for record in pair] == [False, True]
    if converted == ():
        for pair in records.values():
            assert [record.status for record in pair] == ["unavailable", "unavailable"]
            assert pair[0].reason is not None and pair[1].reason is not None
            assert pair[0].reason.code == pair[1].reason.code
        return
    (fixed_row,) = (cell.retained_row() for cell in fixed_run.cells)
    # A 0/1 outcome analyzed as a mean keeps its log ratio and its standard error.
    (log_row,) = (
        cell.retained_row()
        for cell in (fixed_run if kind == "mean" else _analyzed(frame, "mean", method)).cells
    )
    expected = {
        # Unadjusted: Welch on the outcome. CUPED: the fixed run's fitted estimate.
        "difference": _welch(*_arm_values(frame, pl.col("rev")))
        if method is None
        else (fixed_row.abs_diff, fixed_row.abs_se, fixed_row.abs_reference_df),
        "percent": None
        if log_row.lift is None
        else (log_row.lift.log_mean, log_row.lift.log_se, log_row.reference_df),
    }
    for scale, pair in records.items():
        if expected[scale] is None:
            # A non-positive arm mean has no log ratio, at one look or many.
            assert [record.status for record in pair] == ["unavailable", "unavailable"]
            assert pair[0].reason is not None and pair[0].reason == pair[1].reason
            continue
        for record in pair:
            assert record.reference == "t"
            assert (record.y, record.se, record.reference_df) == pytest.approx(
                expected[scale], rel=1e-9
            )
    # Recovered from the fixed row, and read from the monitored run's saved moments.
    for record in records["percent"]:
        if record.status == "available":
            assert record.relative_variances == (
                None
                if method is not None
                else pytest.approx(_relative(*_arm_values(frame, pl.col("rev"))), rel=1e-9)
            )
    fixed, monitored = records["difference"]
    assert_support(
        "monitored_replication_synthesis", "from_unit_summary", monitored, stage="capture"
    )
    if kind == "conversion":
        assert_support(
            "replication_synthesis", "from_unit_summary_conversion", fixed, stage="capture"
        )


def test_monitored_cuped_with_a_coefficient_fixed_in_advance_uses_the_saved_adjusted_outcome():
    frame = _units("mean")
    adjustment = PredeclaredAdjustment(coefficient=Fraction(4, 5), center=Fraction(5))
    envelope = _analyzed(frame, "mean", _CUPED, "asymptotic_mean", adjustment=adjustment)
    member = _member("checkout-a", method=_CUPED)
    record = capture(member, envelope, scale="difference")
    adjusted = pl.col("rev") - 0.8 * (pl.col("pre_revenue") - 5.0)
    assert record.monitored is True
    assert (record.y, record.se, record.reference_df) == pytest.approx(
        _welch(*_arm_values(frame, adjusted)), rel=1e-9
    )
    # On the log scale it equals a fixed run of the adjusted outcome.
    (fixed,) = (
        cell.retained_row() for cell in _analyzed(frame.with_columns(rev=adjusted), "mean").cells
    )
    assert fixed.lift is not None
    record = capture(member, envelope, scale="percent")
    assert (record.y, record.se, record.reference_df) == pytest.approx(
        (fixed.lift.log_mean, fixed.lift.log_se, fixed.reference_df), rel=1e-9
    )
    assert record.relative_variances is None


# Half a covariate SD at 200 units per arm: a Welch t near 5, past the 0.001 check.
@pytest.mark.parametrize("pre_shift", [0.0, 0.5], ids=["balanced", "imbalanced"])
@allow_warning_codes(_IMBALANCE)
def test_monitored_cuped_reports_covariate_imbalance_as_a_fixed_run_does(pre_shift):
    frame = _units("mean", pre_shift=pre_shift)
    member = _member("checkout-a", method=_CUPED)
    monitored_run = _analyzed(frame, "mean", _CUPED, "asymptotic_mean")
    # The monitored run's own look-by-look check does not flag this shift.
    assert monitored_run.metadata is not None
    assert not any(item.advisories for item in monitored_run.metadata.cells)
    records = (
        capture(member, _analyzed(frame, "mean", _CUPED), scale="difference"),
        capture(member, monitored_run, scale="difference"),
    )
    fixed, monitored = (
        [dict(item.context) for item in record.advisories if item.code == _IMBALANCE]
        for record in records
    )
    assert len(fixed) == len(monitored) == (pre_shift > 0)
    for expected, context in zip(fixed, monitored, strict=True):
        assert context.keys() == expected.keys()
        for key, value in expected.items():
            assert context[key] == (
                pytest.approx(value, rel=1e-9) if isinstance(value, float) else value
            )


_CAPS = (5.5, 9.0)


_FIXED_CAPS = Winsorization(lower_value=_CAPS[0], upper_value=_CAPS[1])


def _capped(caps: Winsorization | None, method: Method | None = None) -> MetricSpec:
    return MetricSpec(name="rev", type="mean", decision_method=method, winsorization=caps)


def _relative(control: pl.Series, treatment: pl.Series) -> tuple[float, float]:
    """Each arm's variance of its mean over its mean squared."""
    return cast(
        "tuple[float, float]",
        tuple(
            cast(float, s.var()) / (s.len() * cast(float, s.mean()) ** 2)
            for s in (control, treatment)
        ),
    )


def _log_welch(control: pl.Series, treatment: pl.Series) -> tuple[float, float, float]:
    """Log ratio of means, its delta-method standard error and Welch-Satterthwaite df."""
    arms = (control, treatment)
    means = [cast(float, series.mean()) for series in arms]
    parts = _relative(control, treatment)
    df = sum(parts) ** 2 / sum(part**2 / (s.len() - 1) for part, s in zip(parts, arms, strict=True))
    return log(means[1] / means[0]), sqrt(sum(parts)), df


@pytest.mark.parametrize("inference", [None, "asymptotic_mean"], ids=["fixed", "monitored"])
@pytest.mark.parametrize("method", [None, _CUPED], ids=["unadjusted", "cuped"])
def test_capped_run_gives_the_estimate_of_capped_data(method, inference):
    frame = _units("mean")
    lower, upper = _CAPS
    clipped = frame.with_columns(rev=pl.col("rev").clip(lower, upper))
    # Both caps bind on this outcome.
    assert clipped["rev"].n_unique() < frame["rev"].n_unique() - 20
    envelope = _analyzed(frame, "mean", method, inference, metric=_capped(_FIXED_CAPS, method))
    member = _member("checkout-a", method=method)
    arms = _arm_values(clipped, pl.col("rev"))
    if method is None:
        expected = {"difference": _welch(*arms), "percent": _log_welch(*arms)}
    else:
        # CUPED: a fixed run of the capped outcome on the uncapped covariate.
        (row,) = (cell.retained_row() for cell in _analyzed(clipped, "mean", method).cells)
        assert row.lift is not None
        expected = {
            "difference": (row.abs_diff, row.abs_se, row.abs_reference_df),
            "percent": (row.lift.log_mean, row.lift.log_se, row.reference_df),
        }
    for scale in ("difference", "percent"):
        record = Replication.from_json(capture(member, envelope, scale=scale).to_json())
        assert (record.caps, record.monitored) == (_CAPS, inference is not None)
        assert (record.y, record.se, record.reference_df) == pytest.approx(
            expected[scale], rel=1e-9
        )
    # The capped outcome's spread, which the standard errors hold.
    assert record.relative_variances == (
        None if method is not None else pytest.approx(_relative(*arms), rel=1e-9)
    )
    assert_support("capped_replication_synthesis", "from_unit_summary", record, stage="capture")


@pytest.mark.parametrize(
    ("caps", "code"),
    [
        (_FIXED_CAPS, None),
        (Winsorization(lower_value=5.5, upper_value=9.5), "synthesis.target_mismatch"),
        (None, "synthesis.target_mismatch"),
        (Winsorization(upper_percentile=0.9), "synthesis.unsupported_evidence"),
    ],
    ids=["same-caps", "different-caps", "uncapped", "percentile"],
)
def test_only_experiments_capped_alike_combine(caps, code):
    a, b = _member("checkout-a"), _member("checkout-b")
    first = _analyzed(_units("mean"), "mean", metric=_capped(_FIXED_CAPS))
    second = _analyzed(
        _units("mean", n=40), "mean", metric=_capped(caps), experiment_id=b.experiment_id
    )
    records = [capture(a, first, scale="difference")]
    if code == "synthesis.unsupported_evidence":
        with pytest.raises(CapabilityError) as unsupported:
            capture(b, second, scale="difference")
        assert unsupported.value.context["reason"] == "no_supported_comparison"
        assert_refusal(
            "capped_replication_synthesis",
            "from_unit_summary_percentile",
            unsupported.value,
            stage="capture",
        )
        return
    records.append(capture(b, second, scale="difference"))
    if code is None:
        assert synthesize(_roster(a, b), records).k_estimable == 2
        return
    with pytest.raises(InvalidRequestError) as mismatch:
        synthesize(_roster(a, b), records)
    other = (None, None) if caps is None else (caps.lower_value, caps.upper_value)
    assert mismatch.value.context["caps"] == (("checkout-a", *_CAPS), ("checkout-b", *other))
    assert_refusal(
        "capped_replication_synthesis",
        "from_unit_summary_different_caps",
        mismatch.value,
        stage="admission",
    )


@pytest.mark.parametrize(
    ("caps", "combines"),
    [(_FIXED_CAPS, True), (Winsorization(upper_value=9.5), False)],
    ids=["same-metric", "other-metric"],
)
def test_monitored_run_saved_without_its_caps_takes_those_of_its_metric(caps, combines):
    a, b = _member("checkout-a"), _member("checkout-b")
    monitored = _analyzed(
        _units("mean"), "mean", inference="asymptotic_mean", metric=_capped(_FIXED_CAPS)
    )
    # Saved before a monitored run kept its caps on its row.
    old = capture(a, monitored, scale="difference").model_copy(update={"caps": None})
    new = capture(
        b,
        _analyzed(
            _units("mean", n=40), "mean", metric=_capped(caps), experiment_id=b.experiment_id
        ),
        scale="difference",
    )
    if combines:
        assert synthesize(_roster(a, b), [old, new]).k_estimable == 2
        return
    with pytest.raises(InvalidRequestError) as mismatch:
        synthesize(_roster(a, b), [old, new])
    assert mismatch.value.context["caps"] == (
        ("checkout-a", None, None),
        ("checkout-b", None, 9.5),
    )


def _other_monitored(change: str, tmp_path: Path) -> tuple[Member, AnalysisEnvelope]:
    if change == "ratio":
        frame = _units("mean")
        ratio = MetricSpec(name="rev", type="ratio", numerator="rev", denominator="pre_revenue")
        envelope = _analyzed(frame, "mean", inference="asymptotic_mean", metric=ratio)
        return _member("checkout-a"), envelope
    if change == "uptake":
        from tests.test_sequential_public_sources import _registered_uptake_family

        envelope = run(*_registered_uptake_family(), estimands=("itt", "compliance")).envelope
        return _member(str(envelope.cells[0].identity.experiment_id), metric="uptake"), envelope
    from increment.kernel.contracts import View
    from increment.workflows import capture_sequential
    from tests.test_dashboard_population import _triggered_dashboard

    experiment, reader = _triggered_dashboard(tmp_path, sequential=True)
    try:
        capture_sequential(experiment, reader, finalized=True, as_of=date(2024, 1, 15))
        triggered = View(view="run", grain="total", population="triggered")
        envelope = run(replace(experiment, views=(triggered,)), reader).envelope
    finally:
        reader.close()
    member = _member(str(envelope.cells[0].identity.experiment_id), metric="revenue")
    return member.model_copy(update={"control": "C", "treatment": "T"}), envelope


@pytest.mark.parametrize(
    "change",
    ["ratio", pytest.param("triggered", marks=pytest.mark.integration), "uptake"],
)
def test_other_monitored_runs_still_refuse(change, tmp_path):
    member, envelope = _other_monitored(change, tmp_path)
    with pytest.raises(CapabilityError) as exc:
        capture(member, envelope, scale="difference")
    ingress = "from_definitions" if change == "triggered" else "from_unit_summary"
    outcome = f"{ingress}_{change}"
    assert_refusal("monitored_replication_synthesis", outcome, exc.value, stage="capture")


def test_one_unit_arm_at_the_last_look_is_unavailable_with_a_reason():
    frame = _units("mean", arms=["control"] + ["treatment"] * 39)
    member = _member("checkout-a")
    with pytest.warns(IncrementWarning):
        fixed = capture(member, _analyzed(frame, "mean"), scale="difference")
    monitored = _analyzed(frame, "mean", inference="asymptotic_mean")
    record = capture(member, monitored, scale="difference")
    assert (record.status, record.monitored, record.y) == ("unavailable", True, None)
    assert record.reason is not None and fixed.reason is not None
    assert record.reason.code == fixed.reason.code
    assert record.reason.context["n"] == 1


def test_program_declared_not_one_fixed_look_accepts_monitored_and_fixed_runs():
    members = tuple(
        _member(eid).model_copy(update={"fixed_terminal": False})
        for eid in ("checkout-a", "checkout-b")
    )
    monitored = _analyzed(
        _units("mean"), "mean", inference="asymptotic_mean", experiment_id="checkout-b"
    )
    records = (
        capture(members[0], _terminal("checkout-a"), scale="difference"),
        capture(members[1], monitored, scale="difference"),
    )
    result = synthesize(_roster(*members), records)
    assert result.k_estimable == 2
    assert [record.monitored for record in result.records] == [False, True]


_WINDOW_DAYS = 3
_LAST_DAY = date(2025, 1, 10)


def _exposed_units() -> pl.DataFrame:
    """400 units exposed 40 a day over ten days, arms alternating. A unit converts at most
    once, ``lag`` days after exposure, inside its three-day window."""
    import numpy as np

    rng = np.random.default_rng(5)
    n = 400
    arm = ["control", "treatment"] * (n // 2)
    treated = np.array(arm) == "treatment"
    return pl.DataFrame(
        {
            "unit": range(n),
            "arm": arm,
            "exposed_on": [_LAST_DAY - timedelta(days=9 - i * 10 // n) for i in range(n)],
            "converted": (rng.random(n) < 0.3 + 0.1 * treated).astype(int),
            "lag": rng.integers(0, _WINDOW_DAYS, n),
        }
    )


def _daily_build(units: pl.DataFrame, *, monitored: bool, experiment_id: str = "checkout-b"):
    """One row per unit per day from exposure to the last day, read with a ``rev`` window."""
    rows = [
        {
            "unit": unit["unit"],
            "arm": unit["arm"],
            "ds": day,
            "exposed_on": unit["exposed_on"],
            "rev": int(bool(unit["converted"]) and day == unit["exposed_on"] + lag),
        }
        for unit in units.to_dicts()
        for lag in [timedelta(days=unit["lag"])]
        for day in (
            unit["exposed_on"] + timedelta(days=d)
            for d in range((_LAST_DAY - unit["exposed_on"]).days + 1)
        )
    ]
    plan = AnalysisPlan(
        primary="rev", inference=InferenceSpec(kind="always_valid", baseline_rate=Fraction(3, 10))
    )
    return from_frame(
        pl.DataFrame(rows),
        shape="panel",
        unit="unit",
        group="arm",
        date="ds",
        exposure_date="exposed_on",
        experiment_id=experiment_id,
        metrics=[MetricSpec(name="rev", type="conversion", window_days=_WINDOW_DAYS)],
        design=Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme="independent",
        ),
        observation_end=_LAST_DAY,
        **({"plan": plan} if monitored else {}),
    )


def _daily_run(units: pl.DataFrame, *, monitored: bool) -> AnalysisEnvelope:
    """A run of ``_daily_build``; monitored runs look twice."""
    from increment.workflows import capture_sequential

    experiment, reader = _daily_build(units, monitored=monitored)
    with reader:
        if monitored:
            for as_of in (_LAST_DAY - timedelta(days=4), _LAST_DAY):
                capture_sequential(experiment, reader, finalized=True, as_of=as_of)
        return run(experiment, reader).envelope


@allow_warning_codes("frame.censoring.dropped_units")
def test_a_run_stopped_with_open_windows_combines_the_units_it_measured():
    units = _exposed_units()
    member = _member("checkout-b")
    fixed = capture(member, _daily_run(units, monitored=False), scale="difference")
    assert fixed.reason is not None
    assert fixed.reason.code == "synthesis.incomplete_assigned_outcomes"
    record = capture(member, _daily_run(units, monitored=True), scale="difference")
    closed = units.filter(pl.col("exposed_on") <= _LAST_DAY - timedelta(days=_WINDOW_DAYS - 1))
    assert (record.y, record.se, record.reference_df) == pytest.approx(
        _welch(*_arm_values(closed, pl.col("converted"))), rel=1e-9
    )
    assert_support("monitored_replication_synthesis", "from_unit_panel", record, stage="capture")

    other = _member("checkout-a")
    result = synthesize(
        _roster(other, member),
        (capture(other, _terminal("checkout-a"), scale="difference"), record),
    )
    assert result.mean.point is not None
    (named,) = [c.context for c in result.cautions if c.code == "synthesis.unfinished_units"]
    (unfinished,) = cast("tuple[dict[str, Any], ...]", named["experiments"])
    assert unfinished["experiment_id"] == "checkout-b"
    for counts, frame in ((unfinished["assigned"], units), (unfinished["analyzed"], closed)):
        assert dict(counts) == {arm: frame.filter(pl.col("arm") == arm).height for arm in _ARMS}
