from math import sqrt

import numpy as np
import pandas as pd
import pytest

from increment import AnalysisPlan, Randomized, from_frame
from increment.errors import CodedError
from increment.kernel.contracts import Registration, contract_hash
from increment.portfolio import JointCapture, JointProtocol, capture_joint
from increment.store import DecisionLog, ParquetResultsStore
from tests.capability_consumers_auxiliary import assert_support


def _capture(*, reverse_pairing=False, reverse_order=False):
    h1 = np.array([1.0, 1.0, -1.0, -1.0]) / 2
    h2 = np.array([1.0, -1.0, 1.0, -1.0]) / 2
    y = sqrt(3) * h1 + sqrt(105) * h2
    if reverse_pairing:
        y = y[[2, 3, 0, 1]]
    frame = pd.DataFrame(
        {
            "unit": [f"u{index}" for index in range(12)],
            "arm": ["C"] * 4 + ["A"] * 4 + ["B"] * 4,
            "quality": [*(sqrt(48) * h1), *([2.0] * 4), *([4.0] * 4)],
            "spend": [*y, *([1.0] * 4), *([-2.0] * 4)],
        }
    )
    if reverse_order:
        frame = frame.iloc[::-1]
    experiment, reader = from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="arm",
        design=Randomized(
            control_group="C",
            allocation={"C": 1, "A": 1, "B": 1},
            allocation_scheme="independent",
        ),
        metrics={"quality": "mean", "spend": "mean"},
        plan=AnalysisPlan(secondaries=["quality", "spend"]),
        experiment_id="paired",
    )
    try:
        return capture_joint(
            experiment, reader, protocol=JointProtocol(metrics=("quality", "spend"))
        )
    finally:
        reader.close()


@pytest.mark.integration
def test_shared_control_and_paired_metrics_survive_replay(tmp_path):
    joint = _capture()
    store = ParquetResultsStore(tmp_path)
    log = DecisionLog()
    joint.save(store, decision_log=log)
    key = (joint.run.experiment_id, joint.run.analysis_spec_hash, joint.run.run_id)
    expected_run = store.open_run(*key)
    assert log.events and joint.run.registration_hash is not None
    log.replay(lambda *_: expected_run, Registration(registration_hash=joint.run.registration_hash))
    replayed = JointCapture.replay(joint.to_payload(), run=expected_run)
    np.testing.assert_allclose(replayed.effects, ((2, 1), (4, -2)), atol=1e-12)
    np.testing.assert_allclose(replayed.covariance, np.tile([[4, 1], [1, 9]], (2, 2)), atol=1e-12)
    assert_support("capture_joint", "from_unit_summary", replayed)

    other = _capture(reverse_pairing=True)
    np.testing.assert_allclose(other.effects, joint.effects, atol=1e-12)
    assert other.covariance[0][1] == pytest.approx(-1.0)
    forged = other.to_payload()
    other.save(store)
    with pytest.raises(CodedError) as wrong_run:
        JointCapture.replay(forged, run=expected_run)
    assert wrong_run.value.code == "portfolio.joint.replay_mismatch"
    original = joint.to_payload()
    legacy_arms = original["arms"]
    assert isinstance(legacy_arms, list)
    legacy_evidence = {
        "version": 1,
        "protocol": {"metrics": ["quality", "spend"], "planned_counts": None},
        "source_snapshot_id": original["source_snapshot_id"],
        "source_content_digest": original["source_content_digest"],
        "cell_hashes": original["cell_hashes"],
        "arms": [
            {key: arm[key] for key in ("name", "count", "reference", "offset", "scatter")}
            for arm in legacy_arms
        ],
    }
    assert {
        key: value
        for key, value in original.items()
        if key not in {"run_manifest_hash", "run_key", "joint_evidence_sha256"}
    } == legacy_evidence
    assert original["joint_evidence_sha256"] == "sha256:" + contract_hash(
        "portfolio_joint_evidence_v1", legacy_evidence
    )
    # Keep the original run locator and native coordinates, but replace the scientifically
    # plausible paired summaries. The saved commitment must reject the changed pairing.
    original["arms"] = forged["arms"]
    original["joint_evidence_sha256"] = "sha256:" + contract_hash(
        "portfolio_joint_evidence_v1",
        {
            name: value
            for name, value in original.items()
            if name not in {"run_manifest_hash", "run_key", "joint_evidence_sha256"}
        },
    )
    with pytest.raises(CodedError) as error:
        JointCapture.replay(original, run=expected_run)
    assert error.value.code == "portfolio.joint.replay_mismatch"


def test_portable_arm_means_do_not_export_a_units_paired_outcomes():
    for reverse_order in (False, True):
        arms = _capture(reverse_order=reverse_order).to_payload()["arms"]
        assert isinstance(arms, list)
        control = arms[0]
        assert control["name"] == "C"
        assert control["reference"] == pytest.approx([0.0, 0.0], abs=1e-12)
        assert control["offset"] == pytest.approx([0.0, 0.0], abs=1e-12)


@pytest.mark.parametrize("metrics", [("quality", "spend"), ("quality", "spend", "retention")])
def test_two_units_per_arm_allow_live_contrasts_but_not_portable_scatter(metrics):
    frame = pd.DataFrame(
        {
            "unit": ["c1", "c2", "a1", "a2"],
            "arm": ["C", "C", "A", "A"],
            "quality": [1.0, 2.0, 3.0, 4.0],
            "spend": [3.0, 1.0, 6.0, 4.0],
            "retention": [2.0, 8.0, 6.0, 12.0],
        }
    )
    experiment, reader = from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="arm",
        design=Randomized(
            control_group="C", allocation={"C": 1, "A": 1}, allocation_scheme="independent"
        ),
        metrics=dict.fromkeys(metrics, "mean"),
    )
    try:
        capture = capture_joint(experiment, reader, protocol=JointProtocol(metrics=metrics))
    finally:
        reader.close()
    np.testing.assert_allclose(capture.effects, [(2.0, 3.0, 4.0)[: len(metrics)]])
    with pytest.raises(CodedError) as error:
        capture.to_payload()
    assert error.value.code == "portfolio.joint.payload_sensitive"


def test_planning_errors_cover_every_joint_metric():
    metrics = ("retention", "quality", "spend")
    with pytest.raises(CodedError) as error:
        JointProtocol(metrics=metrics, planning_standard_errors=(1.0, 2.0))
    assert error.value.code == "portfolio.joint.protocol_invalid"
    protocol = JointProtocol(metrics=metrics, planning_standard_errors=(3.0, 1.0, 2.0))
    assert protocol.planning_standard_errors == (3.0, 1.0, 2.0)


@pytest.mark.integration
def test_native_pairing_keeps_fractional_mean_differences_at_large_offset(tmp_path):
    origin = 2.0**52
    # Each mean rounds to origin + 1 on its own; the contrast is exactly 4/5.
    values = [origin + i for i in (0, 0, 1, 1, 1, 1, 1, 1, 2, 2)]
    frame = pd.DataFrame(
        {
            "unit": [str(i) for i in range(10)],
            "arm": ["C"] * 5 + ["A"] * 5,
            "quality": values,
            "spend": [-value for value in values],
        }
    )
    experiment, reader = from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="arm",
        design=Randomized(
            control_group="C",
            allocation={"C": 1, "A": 1},
            allocation_scheme="independent",
        ),
        metrics={"quality": "mean", "spend": "mean"},
    )
    try:
        paired = capture_joint(
            experiment, reader, protocol=JointProtocol(metrics=("quality", "spend"))
        )
    finally:
        reader.close()
    store = ParquetResultsStore(tmp_path)
    paired.save(store)
    expected = store.open_run(
        paired.run.experiment_id, paired.run.analysis_spec_hash, paired.run.run_id
    )
    result = JointCapture.replay(paired.to_payload(), run=expected)
    rows = {cell.identity.key.metric: cell.retained_row() for cell in expected.run.cells}
    assert rows["quality"].abs_diff == pytest.approx(0.8)
    assert rows["spend"].abs_diff == pytest.approx(-0.8)
    assert rows["spend"].lift is None
    np.testing.assert_allclose(result.effects, [(0.8, -0.8)], atol=1e-12)
