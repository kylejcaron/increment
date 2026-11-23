"""One captured relation retains paired outcome and shared-control uncertainty."""

from contextlib import contextmanager
from datetime import datetime
from math import sqrt
from typing import Any, cast

import ibis
import numpy as np
import pyarrow as pa
import pytest

from increment import Randomized, from_definitions, from_frame
from increment.errors import CapabilityError, CodedError
from increment.estimation.portfolio_joint import joint_contrasts
from increment.kernel.contracts import Registration, contract_hash
from increment.portfolio import JointCapture, JointProtocol, capture_joint
from increment.query.portfolio_joint import read_joint_moments
from increment.store import DecisionLog, WarehouseResultsStore
from tests._unit_boundary import backend_fixture
from tests.analysis_factory import bound_source
from tests.capability_consumers_auxiliary import assert_support

pytestmark = pytest.mark.integration


@backend_fixture()
def backend():
    connection = ibis.duckdb.connect()
    try:
        yield connection
    finally:
        connection.disconnect()


def _relation(*, reverse_pairing=False, duplicate=False, missing=False):
    h1 = np.array([1, 1, -1, -1]) / 2
    h2 = np.array([1, -1, 1, -1]) / 2
    x = sqrt(48) * h1
    y = sqrt(3) * h1 + sqrt(105) * h2
    unit = list(range(12))
    if duplicate:
        unit[4] = unit[0]
    x_values = [*x, *([2.0] * 4), *([-1.0] * 4)]
    yc = y[[2, 3, 0, 1]] if reverse_pairing else y
    y_values = [*yc, *([3.0] * 4), *([1.0] * 4)]
    z_values: list[int | None] = list(range(12))
    if missing:
        z_values[4] = None
    return ibis.memtable(
        {
            "id": unit,
            "arm": ["C"] * 4 + ["A"] * 4 + ["B"] * 4,
            "x": x_values,
            "y": y_values,
            "z": z_values,
        }
    )


def _capture(connection, relation, *, outcomes=("x", "y")):
    return read_joint_moments(
        relation,
        connection.to_pyarrow,
        unit="id",
        arm="arm",
        outcomes=outcomes,
        assigned_counts={"C": 4, "A": 4, "B": 4},
    )


def test_pairing_changes_cross_covariance_without_changing_marginals(backend):
    for reverse, sign in ((False, 1.0), (True, -1.0)):
        moments = _capture(backend, _relation(reverse_pairing=reverse))
        effects, covariance = joint_contrasts(
            cast("Any", moments), control="C", alternatives=("A", "B")
        )
        # Treatment units are constant, so every covariance block is the shared control.
        block = np.array([[4.0, sign], [sign, 9.0]])
        np.testing.assert_allclose(effects, [[2.0, 3.0], [-1.0, 1.0]], atol=1e-12)
        np.testing.assert_allclose(covariance, np.tile(block, (2, 2)), atol=1e-12)


def test_matching_marginal_arm_counts_do_not_establish_paired_rows(backend):
    outcomes = ("x", "y", "z")
    complete = _capture(backend, _relation(), outcomes=outcomes)
    assert {name: arm.count for name, arm in complete.items()} == {"C": 4, "A": 4, "B": 4}
    for problem in ("duplicate", "missing"):
        with pytest.raises(CapabilityError) as refused:
            _capture(backend, _relation(**{problem: True}), outcomes=outcomes)
        assert refused.value.code == "portfolio.joint.incomplete_pairing"


def test_unrepresentable_scatter_cannot_claim_zero_variance_with_nonzero_covariance(backend):
    unit = 2.0**-538
    relation = ibis.memtable(
        {
            "id": list(range(4)),
            "arm": ["C", "C", "A", "A"],
            "x": [unit, -unit, 0.0, 0.0],
            "y": [3 * unit, -3 * unit, 0.0, 0.0],
        }
    )
    with pytest.raises(CapabilityError) as caught:
        read_joint_moments(
            relation,
            backend.to_pyarrow,
            unit="id",
            arm="arm",
            outcomes=("x", "y"),
            assigned_counts={"C": 2, "A": 2},
        )
    assert caught.value.code == "portfolio.joint.incomplete_pairing"


def test_common_outcome_offset_does_not_round_away_the_arm_contrast(backend):
    origin = float(2**52)
    relation = ibis.memtable(
        {
            "id": list(range(8)),
            "arm": ["C"] * 4 + ["A"] * 4,
            "x": [origin + i for i in (0, 0, 0, 1, 1, 1, 1, 2)],
            "y": [origin + i for i in (0, 0, 0, 1, 0, 0, 1, 1)],
        }
    )
    moments = read_joint_moments(
        relation,
        backend.to_pyarrow,
        unit="id",
        arm="arm",
        outcomes=("x", "y"),
        assigned_counts={"A": 4, "C": 4},
    )
    points, covariance = joint_contrasts(cast("Any", moments), control="C", alternatives=("A",))
    np.testing.assert_allclose(points, [[1.0, 0.25]], atol=1e-12)
    np.testing.assert_allclose(covariance, [[1 / 8, 5 / 48], [5 / 48, 7 / 48]], atol=1e-12)


@pytest.mark.parametrize("sign", (1, -1))
def test_fractional_arm_means_keep_their_difference_at_large_offsets(backend, sign):
    origin = float(2**52)
    # Centered arm means 3/5 and 7/5 both round to origin + 1 in original units.
    control = [0] * 2 + [1] * 3
    treatment = [1] * 3 + [2] * 2
    outcome = [sign * (origin + value) for value in (*control, *treatment)]
    moments = read_joint_moments(
        ibis.memtable(
            {"id": list(range(10)), "arm": ["C"] * 5 + ["A"] * 5, "x": outcome, "y": outcome}
        ),
        backend.to_pyarrow,
        unit="id",
        arm="arm",
        outcomes=("x", "y"),
        assigned_counts={"A": 5, "C": 5},
    )
    points, covariance = joint_contrasts(cast("Any", moments), control="C", alternatives=("A",))
    np.testing.assert_allclose(points, [[sign * 0.8, sign * 0.8]], atol=1e-12)
    # Each sample variance is .3; variance of each arm mean is .3 / 5.
    np.testing.assert_allclose(covariance, np.full((2, 2), 0.12), atol=1e-12)


def test_definitions_capture_joint_metrics_from_one_pinned_snapshot(backend, tmp_path, monkeypatch):
    definitions = tmp_path / "paired.yaml"
    definitions.write_text(
        """
fact_sources:
  - name: outcomes
    sql: >-
      SELECT *, 'outcome_x' AS event FROM outcome_events
      UNION ALL
      SELECT *, 'outcome_y' AS event FROM outcome_events
      UNION ALL
      SELECT *, 'outcome_z' AS event FROM outcome_events
    timestamp_column: ts
    entities: [unit_id]
    facts:
      - {name: outcome_x, column: x}
      - {name: outcome_y, column: y}
      - {name: outcome_z, column: z}
exposures:
  - name: enrollment
    sql: SELECT unit_id, ts, group_id FROM assigned
metrics:
  - {name: quality, type: mean, entity: unit_id, fact: outcome_x, aggregation: sum, window_days: 7}
  - {name: spend, type: mean, entity: unit_id, fact: outcome_y, aggregation: sum, window_days: 7}
  - {name: retention, type: mean, entity: unit_id, fact: outcome_z, aggregation: sum, window_days: 7}
experiments:
  - name: paired
    exposure: enrollment
    unit: unit_id
    start: 2025-01-01T00:00:00
    end: 2025-01-09T00:00:00
    control_group: C
    allocation_scheme: independent
    allocation: {C: 1, A: 1, B: 1}
    plan: {secondaries: [quality, spend, retention]}
"""
    )
    backend.create_table(
        "assigned",
        obj=ibis.memtable(
            {
                "unit_id": list(range(12)),
                "ts": [datetime(2025, 1, 1, 9)] * 12,
                "group_id": ["C"] * 4 + ["A"] * 4 + ["B"] * 4,
            }
        ),
    )
    outcomes = {
        "unit_id": [*range(12), 0],
        "ts": [datetime(2025, 1, 2, 9)] * 12 + [datetime(2025, 1, 10, 9)],
        "x": [1.0, 1, 3, 3, 4, 4, 4, 4, 1, 1, 1, 1, 0],
        "y": [2.0, 2, 6, 6, 5, 5, 5, 5, 7, 7, 7, 7, 0],
        "z": [6.0, 4, 2, 0, 5, 3, 5, 3, 1, 1, 1, 1, 0],
    }
    backend.create_table("outcome_events", obj=ibis.memtable(outcomes))
    experiment, reader = from_definitions(definitions, backend, experiment_name="paired")
    source = bound_source(reader)
    snapshot = type(source).readout_snapshot

    @contextmanager
    def change_live_after_capture(owner, **kwargs):
        with snapshot(owner, **kwargs) as pinned:
            if owner is source:
                backend.raw_sql(
                    "UPDATE outcome_events SET y = 8 - y WHERE unit_id < 4 AND ts < '2025-01-09'"
                )
            yield pinned

    protocol = JointProtocol(metrics=("retention", "quality", "spend"))
    try:
        with monkeypatch.context() as schedule:
            schedule.setattr(type(source), "readout_snapshot", change_live_after_capture)
            held = capture_joint(experiment, reader, protocol=protocol)
        live = capture_joint(experiment, reader, protocol=protocol)
    finally:
        reader.close()
    store = WarehouseResultsStore(backend)
    log = DecisionLog()
    held.save(store, decision_log=log)
    key = (held.run.experiment_id, held.run.analysis_spec_hash, held.run.run_id)
    expected = store.open_run(*key)
    assert log.events
    log.replay(lambda *_: expected, Registration(registration_hash=log.events[0].registration_hash))
    payload = held.to_payload()
    assert payload["version"] == 2
    canonical = {
        key: value
        for key, value in payload.items()
        if key not in {"run_key", "run_manifest_hash", "joint_evidence_sha256"}
    }
    assert payload["joint_evidence_sha256"] == "sha256:" + contract_hash(
        "portfolio_joint_evidence_v2", canonical
    )
    restored = JointCapture.replay(payload, run=expected)
    assert_support("capture_joint", "from_definitions", restored)
    assert_support("capture_joint", "multimetric_definitions", restored)
    control = np.array([[5, -2, -4], [-2, 1, 2], [-4, 2, 4]]) / 3
    matrix = np.tile(control, (2, 2))
    matrix[0, 0] += 1 / 3  # Only A's retention varies within its own arm.
    for captured in (restored, live):
        np.testing.assert_allclose(captured.effects, [[1, 2, 1], [-2, -1, 3]], atol=1e-12)
    np.testing.assert_allclose(restored.covariance, matrix, atol=1e-12)
    signs = np.tile([1, 1, -1], 2)
    np.testing.assert_allclose(live.covariance, matrix * np.outer(signs, signs), atol=1e-12)

    for version in (1, 3):
        with pytest.raises(CodedError) as wrong_version:
            JointCapture.replay({**payload, "version": version}, run=expected)
        assert wrong_version.value.code == "portfolio.joint.replay_mismatch"
    forged = {**payload, "arms": live.to_payload()["arms"]}
    forged["joint_evidence_sha256"] = "sha256:" + contract_hash(
        "portfolio_joint_evidence_v2",
        {**canonical, "arms": forged["arms"]},
    )
    with pytest.raises(CodedError) as tampered:
        JointCapture.replay(forged, run=expected)
    assert tampered.value.code == "portfolio.joint.replay_mismatch"

    frame = pa.table(
        {
            "unit_id": outcomes["unit_id"][:12],
            "group_id": ["C"] * 4 + ["A"] * 4 + ["B"] * 4,
            "quality": outcomes["x"][:12],
            "spend": outcomes["y"][:12],
            "retention": outcomes["z"][:12],
        }
    )
    frame_experiment, frame_reader = from_frame(
        frame,
        shape="summary",
        unit="unit_id",
        group="group_id",
        design=Randomized(
            control_group="C",
            allocation={"C": 1, "A": 1, "B": 1},
            allocation_scheme="independent",
        ),
        metrics={"quality": "mean", "spend": "mean", "retention": "mean"},
    )
    with frame_reader:
        local = capture_joint(frame_experiment, frame_reader, protocol=protocol)
    assert_support("capture_joint", "multimetric_summary", local)
    np.testing.assert_allclose(local.effects, restored.effects, atol=1e-12)
    np.testing.assert_allclose(local.covariance, restored.covariance, atol=1e-12)


@pytest.mark.parametrize("width", (2, 3))
def test_reordered_equal_arm_outcomes_keep_zero_effect_on_replay(backend, width):
    metrics = ("x", "y", "z")[:width]
    outcomes = [1.0, 1e16, 1.0, 1e16, 1e16, 1.0, 1e16, 1.0]
    frame = pa.table(
        {
            "unit_id": list(range(8)),
            "group_id": ["C"] * 4 + ["A"] * 4,
            **dict.fromkeys(metrics, outcomes),
        }
    )
    experiment, reader = from_frame(
        frame,
        shape="summary",
        unit="unit_id",
        group="group_id",
        design=Randomized(
            control_group="C",
            allocation={"C": 1, "A": 1},
            allocation_scheme="independent",
        ),
        metrics=dict.fromkeys(metrics, "mean"),
    )
    with reader:
        captured = capture_joint(experiment, reader, protocol=JointProtocol(metrics=metrics))
    saved = captured.save(WarehouseResultsStore(backend))
    restored = JointCapture.replay(captured.to_payload(), run=saved)

    np.testing.assert_allclose(
        [cell.retained_row().abs_diff for cell in saved.run.cells], np.zeros(width), atol=1e-12
    )
    np.testing.assert_allclose(
        [captured.effects, restored.effects], np.zeros((2, 1, width)), atol=1e-12
    )
    # Both arm means have the same variance, and all metric pairs are perfectly correlated.
    np.testing.assert_allclose(
        restored.covariance, np.full((width, width), (1e16 - 1.0) ** 2 / 6), rtol=1e-12
    )


@pytest.mark.parametrize("width", (2, 3))
def test_paired_covariance_retains_canceling_products_in_either_row_order(width):
    base = float(2**54)
    metrics = ("x", "y", "z")[:width]
    covariances = []
    for order in [(0, 1, 2, 3, 4), (0, 1, 3, 4, 2)]:
        x = (base, 1.0, -base, -1.0, 0.0)
        y = (1.0, -1.0, 1.0, -1.0, 0.0)
        outcomes = (x, y, y)[:width]
        frame = pa.table(
            {
                "unit_id": [*order, *range(5, 10)],
                "group_id": ["C"] * 5 + ["A"] * 5,
                **{
                    metric: [column[i] for i in order] + [0.0] * 5
                    for metric, column in zip(metrics, outcomes, strict=True)
                },
            }
        )
        experiment, reader = from_frame(
            frame,
            shape="summary",
            unit="unit_id",
            group="group_id",
            design=Randomized(
                control_group="C",
                allocation={"C": 1, "A": 1},
                allocation_scheme="independent",
            ),
            metrics=dict.fromkeys(metrics, "mean"),
        )
        with reader:
            result = capture_joint(experiment, reader, protocol=JointProtocol(metrics=metrics))
        covariances.append(result.covariance[0][1])
    assert covariances == [0.0, 0.0]
