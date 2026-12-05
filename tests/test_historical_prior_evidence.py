"""Original manifests and phase-specific dates govern historical admission."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import polars as pl
import pytest

from increment import CupedCovariate, Method, from_frame, run
from increment.errors import CapabilityError, InvalidRequestError
from increment.frame import MetricSpec
from increment.historical_prior_evidence import (
    _WORKING_LIKELIHOOD,
    Cohort,
    History,
    PinnedRun,
    SamplingBasis,
    capture_phase,
)
from increment.semantics.design import Randomized
from increment.store import ParquetResultsStore
from increment.synthesis import Replication, ReplicationSet, capture
from tests.test_replication_evidence import _member, _roster


@pytest.fixture
def terminal():
    return _terminal()


_CUPED = Method.cuped(covariates=CupedCovariate(name="pre_rev", kind="continuous"))
_MULTICOVARIATE = Method.cuped_multicovariate(covariates=["pre_rev", "pre_sessions"])


def _terminal(counts=(197, 203), *, scheme="independent", decision=None, sensitivity=()):
    total = sum(counts)
    experiment, reader = from_frame(
        pl.DataFrame(
            {
                "unit": range(total),
                "arm": ["control"] * counts[0] + ["treatment"] * counts[1],
                "rev": [10 + (i % 17) / 10 + (i >= counts[0]) * 0.1 for i in range(total)],
                "pre_rev": [float(i % 7) + (i % 3) / 5 for i in range(total)],
                "pre_sessions": [float(i % 5) + (i % 11) / 7 for i in range(total)],
            }
        ),
        shape="summary",
        unit="unit",
        group="arm",
        experiment_id="signed-terminal",
        metrics=[
            MetricSpec(
                name="rev",
                type="mean",
                decision_method=decision,
                sensitivity_methods=sensitivity,
            )
        ],
        design=Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme=scheme,
        ),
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
    assert error.value.code == "synthesis.identity_conflict"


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
    assert row.reason.code == _WORKING_LIKELIHOOD.code


def test_prior_refusal_codes_for_cuped_runs():
    unadjusted = Method.unadjusted()
    second = Method.cuped_multicovariate(covariates=["pre_rev", "pre_sessions"], name="again")
    cases = [
        (_CUPED, (), "synthesis.target_mismatch"),
        (_CUPED, (Method.cuped(covariates="pre_rev", name="second"),), "synthesis.target_mismatch"),
        (_MULTICOVARIATE, (unadjusted,), "synthesis.target_mismatch"),
        (_MULTICOVARIATE, (second,), "synthesis.unsupported_evidence"),
    ]
    for decision, sensitivity, code in cases:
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
    assert row.reason.code == _WORKING_LIKELIHOOD.code


def _forged_admission(monkeypatch, terminal, *, member, record_of):
    """Admit a record whose declaration and cell disagree, as capture itself never returns."""
    history, actual = _history(terminal)
    record = capture(record_of, terminal.envelope, scale="difference")
    forged = record.model_copy(update={"member": member})
    monkeypatch.setattr(
        "increment.historical_prior_evidence.capture", lambda *args, **kwargs: forged
    )
    (row,) = capture_phase(history, "training", {actual.experiment_id: _pin(terminal)})
    return row


def test_prior_refuses_a_cuped_cell_whose_member_is_declared_unadjusted(monkeypatch):
    terminal = _terminal((200, 200), decision=_CUPED)
    cuped_member = _history(terminal, method=_CUPED)[1]
    unadjusted_member = _history(terminal)[1]
    row = _forged_admission(monkeypatch, terminal, member=unadjusted_member, record_of=cuped_member)
    assert row.record is None and row.reason is not None
    assert row.reason.code == _WORKING_LIKELIHOOD.code


def test_prior_refuses_an_unadjusted_cell_whose_member_declares_cuped(monkeypatch):
    terminal = _terminal((200, 200))
    cuped_member = _history(terminal, method=_CUPED)[1]
    unadjusted_member = _history(terminal)[1]
    row = _forged_admission(monkeypatch, terminal, member=cuped_member, record_of=unadjusted_member)
    assert row.record is None and row.reason is not None
    assert row.reason.code == _WORKING_LIKELIHOOD.code
