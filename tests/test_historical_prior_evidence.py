"""Original manifests and phase-specific dates govern historical admission."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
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
from increment.errors import CapabilityError, InvalidRequestError
from increment.frame import MetricSpec
from increment.historical_prior_evidence import (
    Cohort,
    History,
    PinnedRun,
    SamplingBasis,
    capture_phase,
)
from increment.semantics.design import Randomized
from increment.store import ParquetResultsStore
from increment.synthesis import Replication, ReplicationSet, capture
from tests.refusal_registry import walk_refusal_registries
from tests.test_replication_evidence import _member, _roster

_WORKING_LIKELIHOOD = "portfolio.historical_prior.sampling_profile_unsupported"


@pytest.fixture
def terminal():
    return _terminal()


_CUPED = Method.cuped(covariates=CupedCovariate(name="pre_rev", kind="continuous"))
_MULTICOVARIATE = Method.cuped_multicovariate(covariates=["pre_rev", "pre_sessions"])


def _terminal(
    counts=(197, 203),
    *,
    scheme="independent",
    decision=None,
    sensitivity=(),
    monitored=False,
    kind="mean",
    winsorization=None,
):
    total = sum(counts)
    sequential = (
        {
            "plan": AnalysisPlan(primary="rev", inference=InferenceSpec(kind="asymptotic_mean")),
            "exposure_date": "exposure",
        }
        if monitored
        else {}
    )
    experiment, reader = from_frame(
        pl.DataFrame(
            {
                "unit": range(total),
                "arm": ["control"] * counts[0] + ["treatment"] * counts[1],
                "rev": [
                    float(i % 3 == 0)
                    if kind == "conversion"
                    else 10 + (i % 17) / 10 + (i >= counts[0]) * 0.1
                    for i in range(total)
                ],
                "pre_rev": [float(i % 7) + (i % 3) / 5 for i in range(total)],
                "pre_sessions": [float(i % 5) + (i % 11) / 7 for i in range(total)],
            }
            | ({"exposure": range(total)} if monitored else {})
        ),
        shape="summary",
        unit="unit",
        group="arm",
        experiment_id="signed-terminal",
        metrics=[
            MetricSpec(
                name="rev",
                type=kind,
                decision_method=decision,
                sensitivity_methods=sensitivity,
                winsorization=winsorization,
            )
        ],
        design=Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme=scheme,
        ),
        **sequential,
    )
    return run(experiment, reader, run_id="original-terminal")


def _history(terminal, *, phase="training", committed_at=None, method=None):
    t = terminal.run.committed_at if committed_at is None else committed_at
    day = timedelta(days=1)
    entered = t - day
    actual = _member(terminal.run.experiment_id, method=method).model_copy(
        update={
            "intervention_class": "checkout",
            "intervention": "new-v2",
            "enrollment_start": entered,
        }
    )
    train = (
        actual
        if phase == "training"
        else _member("earlier").model_copy(
            update={
                "intervention_class": "checkout",
                "enrollment_start": t - day * 4,
            }
        )
    )
    holdout = (
        actual
        if phase == "holdout"
        else _member("later").model_copy(
            update={
                "intervention_class": "checkout",
                "enrollment_start": t + day * 2,
            }
        )
    )
    target = _member("target").model_copy(
        update={
            "intervention_class": "checkout",
            "enrollment_start": t + day * 4,
        }
    )
    freeze = t + day if phase == "training" else t - day * 2
    training = Cohort(_roster(train), t - 5 * day)
    evaluation = Cohort(_roster(holdout), t - 5 * day)
    return (
        History(
            training,
            evaluation,
            target,
            cutoff=freeze,
            frozen_at=freeze,
            sampling_basis=SamplingBasis(t - 5 * day, "Independently reviewed Gaussian design"),
        ),
        actual,
    )


def _pin(terminal, *, replay=None):
    return PinnedRun(terminal.run, terminal.run.manifest_hash, terminal.run.committed_at, replay)


def test_training_preflight_does_not_require_future_run_receipts(terminal):
    history, member = _history(terminal)
    (row,) = capture_phase(history, "training", {member.experiment_id: _pin(terminal)})
    assert row.reason is None
    assert row.record is not None
    # Direct rational arm means and centered sums of squares with 197/203 units.
    assert (row.record.y, row.record.se) == pytest.approx(
        (0.11727388662449051, 0.04906670307915418), rel=1e-12
    )


def test_unsupported_target_protocol_refuses_before_training_open(terminal):
    history, _ = _history(terminal)
    pending_switchback = history.target.model_copy(update={"independent_units": False})
    with pytest.raises(CapabilityError) as error:
        replace(history, target=pending_switchback)
    assert error.value.code == "synthesis.unsupported_evidence"


def test_holdout_readout_arrives_after_training_cutoff_and_before_target(terminal):
    history, member = _history(terminal, phase="holdout")
    pin = _pin(terminal)
    (result,) = capture_phase(
        history, "holdout", {member.experiment_id: pin}, qualification_at=pin.available_at
    )
    assert result.reason is None
    with pytest.raises(InvalidRequestError) as error:
        capture_phase(
            history,
            "holdout",
            {member.experiment_id: pin},
            qualification_at=pin.available_at - timedelta(microseconds=1),
        )
    assert error.value.code == "portfolio.historical_prior.chronology"


def test_training_readout_published_after_cutoff_is_not_backdated(terminal):
    history, member = _history(terminal)
    pin = replace(_pin(terminal), available_at=history.cutoff + timedelta(microseconds=1))
    with pytest.raises(InvalidRequestError) as error:
        capture_phase(history, "training", {member.experiment_id: pin})
    assert error.value.code == "portfolio.historical_prior.chronology"


def test_training_rejects_publication_after_the_first_occurrence_of_the_cutoff(terminal):
    zone = ZoneInfo("America/New_York")
    # 01:15 in the repeated hour is 30 minutes *after* the first 01:45.
    cutoff = datetime(2027, 11, 7, 1, 45, tzinfo=zone)

    committed = (cutoff - timedelta(days=10)).astimezone(UTC)
    history, member = _history(terminal, committed_at=committed)
    available = datetime(2027, 11, 7, 1, 15, tzinfo=zone, fold=1)
    history = replace(
        history,
        cutoff=cutoff,
        frozen_at=cutoff,
        holdout=replace(
            history.holdout,
            roster=_roster(
                history.holdout.roster.members[0].model_copy(
                    update={"enrollment_start": cutoff + timedelta(days=1)}
                )
            ),
        ),
        target=history.target.model_copy(update={"enrollment_start": cutoff + timedelta(days=2)}),
    )
    saved = replace(terminal.run, captured_at=committed, committed_at=committed)
    pin = PinnedRun(saved, saved.manifest_hash, available)
    with pytest.raises(InvalidRequestError) as error:
        capture_phase(history, "training", {member.experiment_id: pin})
    assert error.value.code == "portfolio.historical_prior.chronology"


def test_changing_an_observed_pair_does_not_authenticate_with_original_run(terminal):
    history, member = _history(terminal)
    original = capture(member, terminal.envelope, scale="difference")
    bad = Replication.from_json(original.model_copy(update={"y": 0.9}).to_json())
    with pytest.raises(InvalidRequestError) as error:
        capture_phase(history, "training", {member.experiment_id: _pin(terminal, replay=bad)})
    assert error.value.code == "synthesis.identity_conflict"


@pytest.mark.integration
def test_independently_opened_archived_run_matches_original(terminal, tmp_path):
    archive = ParquetResultsStore(tmp_path)
    archive.put(terminal.run)
    stored = archive.open_run(
        terminal.run.experiment_id, terminal.run.analysis_spec_hash, terminal.run.run_id
    ).run
    history, member = _history(terminal)
    original = _pin(terminal)
    (native,) = capture_phase(history, "training", {member.experiment_id: original})
    (restored,) = capture_phase(
        history, "training", {member.experiment_id: replace(original, run=stored)}
    )
    assert native == restored
    retimed = replace(stored, committed_at=stored.committed_at + timedelta(microseconds=1))
    with pytest.raises(InvalidRequestError) as error:
        capture_phase(history, "training", {member.experiment_id: replace(original, run=retimed)})
    assert error.value.code == "portfolio.corpus.run_mismatch"


def test_receipt_available_before_its_run_was_saved_is_out_of_order(terminal):
    history, member = _history(terminal)
    minus_five = timezone(timedelta(hours=-5))
    before_saved = (terminal.run.committed_at - timedelta(seconds=1)).astimezone(minus_five)
    pin = PinnedRun(terminal.run, terminal.run.manifest_hash, before_saved)
    with pytest.raises(InvalidRequestError) as error:
        capture_phase(history, "training", {member.experiment_id: pin})
    assert error.value.code == "portfolio.event.invalid_chronology"
    assert error.value.context["event"] == "archive availability"
    assert error.value.context["experiment_id"] == member.experiment_id
    assert error.value.context["occurred_at"] == before_saved.astimezone(UTC).isoformat()


def test_declared_overlap_is_refused_before_opening_future_evidence(terminal):
    history, member = _history(terminal)
    later = history.holdout.roster.members[0].model_copy(
        update={
            "independence_group": member.independence_group,
        }
    )
    overlapping = ReplicationSet.model_validate(
        {**history.holdout.roster.model_dump(mode="json"), "members": (later,)}
    )
    with pytest.raises(CapabilityError) as error:
        replace(history, holdout=replace(history.holdout, roster=overlapping))
    assert error.value.code == "synthesis.dependent"


@pytest.mark.parametrize(
    ("counts", "scheme", "expected"),
    [
        ((397, 3), "independent", "failed"),
        ((197, 203), None, "not_checked_missing_declaration"),
    ],
)
def test_available_sampling_pair_does_not_override_integrity(counts, scheme, expected):
    terminal = _terminal(counts, scheme=scheme)
    history, member = _history(terminal)
    native = capture(member, terminal.envelope, scale="difference")
    assert native.y is not None and native.integrity is not None
    assert native.integrity.status == expected
    (row,) = capture_phase(history, "training", {member.experiment_id: _pin(terminal)})
    assert row.record is None and row.reason is not None
    assert row.reason.code == (native.integrity.code or "synthesis.assignment_integrity_failed")
    assert row.reason.context["status"] == expected


def test_triggered_integrity_check_cannot_admit_whole_assigned_data(terminal):
    history, member = _history(terminal)
    native = terminal.run
    assert native.metadata is not None
    scope = native.metadata.scope
    source_id, source = next(iter(scope.by_source.items()))
    triggered = source.integrity[0].model_copy(update={"analysis_population": "triggered"})
    changed = source.model_copy(update={"integrity": (triggered,)})
    scope = scope.model_copy(update={"by_source": {source_id: changed}})
    trial = replace(native, metadata=native.metadata.model_copy(update={"scope": scope}))
    pin = PinnedRun(trial, trial.manifest_hash, trial.committed_at)
    (row,) = capture_phase(history, "training", {member.experiment_id: pin})
    assert row.record is None and row.reason is not None
    assert row.reason.code == "synthesis.assignment_integrity_missing"


def test_missing_terminal_receipt_preserves_registered_slot(terminal):
    history, member = _history(terminal)
    (row,) = capture_phase(history, "training", {})
    assert row.member.experiment_id == member.experiment_id
    assert row.record is None and row.reason is not None
    assert row.reason.code == "synthesis.incomplete_roster"


def test_comparable_but_out_of_profile_count_is_not_ready_for_fitting():
    terminal = _terminal(counts=(198, 201))
    history, member = _history(terminal)
    native = capture(member, terminal.envelope, scale="difference")
    assert native.y is not None and native.integrity is not None
    assert native.integrity.status == "not_rejected"
    (row,) = capture_phase(history, "training", {member.experiment_id: _pin(terminal)})
    assert row.record is None and row.reason is not None
    assert row.reason.code == "portfolio.historical_prior.sampling_profile_unsupported"


def test_profile_is_not_inferred_from_counts_and_passing_integrity(terminal):
    history, member = _history(terminal)
    (row,) = capture_phase(
        replace(history, sampling_basis=None), "training", {member.experiment_id: _pin(terminal)}
    )
    assert row.record is None and row.reason is not None
    assert row.reason.code == "portfolio.historical_prior.sampling_profile_unsupported"
    assert row.reason.context["sampling_basis_declared"] is False


def test_sampling_basis_selected_after_first_enrollment_is_refused(terminal):
    history, _ = _history(terminal)
    with pytest.raises(InvalidRequestError) as error:
        replace(
            history,
            sampling_basis=SamplingBasis(
                terminal.run.committed_at, "Retrospectively reviewed Gaussian design"
            ),
        )
    assert error.value.code == "portfolio.historical_prior.chronology"


def test_prior_returns_a_captured_sensitivity_estimate_as_working_likelihood():
    terminal = _terminal((200, 200), decision=_CUPED, sensitivity=(Method.unadjusted(),))
    history, member = _history(terminal)
    record = capture(member, terminal.envelope, scale="difference")
    assert record.binding is not None
    assert record.binding.identity.key.method_role == "sensitivity"
    (row,) = capture_phase(history, "training", {member.experiment_id: _pin(terminal)})
    assert row.record is None and row.reason is not None
    assert row.reason.code == _WORKING_LIKELIHOOD
    assert row.reason.context["run_method"] == "randomized.unadjusted"
    assert row.reason.context["method_role"] == "sensitivity"


@pytest.mark.parametrize(
    ("decision", "sensitivity", "code"),
    [
        pytest.param(_CUPED, (), "synthesis.target_mismatch", id="cuped-only"),
        pytest.param(
            _CUPED,
            (Method.cuped(covariates="pre_rev", name="second"),),
            "synthesis.target_mismatch",
            id="cuped-with-cuped-sensitivity",
        ),
        pytest.param(
            _MULTICOVARIATE,
            (Method.unadjusted(),),
            "synthesis.target_mismatch",
            id="multicovariate-with-unadjusted-sensitivity",
        ),
        pytest.param(
            _MULTICOVARIATE,
            (Method.cuped_multicovariate(covariates=["pre_rev", "pre_sessions"], name="again"),),
            "synthesis.unsupported_evidence",
            id="multicovariate-with-multicovariate-sensitivity",
        ),
    ],
)
def test_prior_refusal_codes_for_cuped_runs(decision, sensitivity, code):
    terminal = _terminal((200, 200), decision=decision, sensitivity=sensitivity)
    history, member = _history(terminal)
    with pytest.raises((InvalidRequestError, CapabilityError)) as error:
        capture_phase(history, "training", {member.experiment_id: _pin(terminal)})
    assert error.value.code == code


def test_prior_does_not_admit_a_captured_cuped_record():
    terminal = _terminal((200, 200), decision=_CUPED)
    history, member = _history(terminal, method=_CUPED)
    record = capture(member, terminal.envelope, scale="difference")
    assert record.binding is not None and record.y is not None
    assert record.binding.identity.estimator_id == "randomized.cuped"
    (row,) = capture_phase(history, "training", {member.experiment_id: _pin(terminal)})
    assert row.record is None and row.reason is not None
    assert row.reason.code == _WORKING_LIKELIHOOD
    assert row.reason.context["run_method"] == "randomized.cuped"
    assert row.reason.context["method_role"] == "decision"


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"monitored": True}, "monitored_run"),
        ({"kind": "conversion"}, "no_supported_comparison"),
        ({"winsorization": Winsorization(upper_value=11.0)}, "no_supported_comparison"),
    ],
    ids=["monitored", "conversion", "capped"],
)
def test_learned_prior_refuses_monitored_runs_conversions_and_capped_means(change, reason):
    terminal = _terminal((200, 200), **change)
    history, member = _history(terminal)
    with pytest.raises(CapabilityError) as error:
        capture_phase(history, "training", {member.experiment_id: _pin(terminal)})
    assert (error.value.code, error.value.context["reason"]) == (
        "synthesis.unsupported_evidence",
        reason,
    )


def test_non_admission_reason_context_renders_through_its_own_spec():
    terminal = _terminal((200, 200), decision=_CUPED)
    history, member = _history(terminal, method=_CUPED)
    (row,) = capture_phase(history, "training", {member.experiment_id: _pin(terminal)})
    assert row.reason is not None
    ((_owner, spec),) = walk_refusal_registries()[row.reason.code]
    assert isinstance(spec.render(**row.reason.context), str)
