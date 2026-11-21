"""One captured relation retains paired outcome and shared-control uncertainty."""

from contextlib import contextmanager
from datetime import datetime
from math import sqrt

import ibis
import numpy as np
import pyarrow as pa
import pytest

from increment import Randomized, from_definitions, from_frame
from increment.errors import CapabilityError
from increment.estimation.portfolio_joint import joint_contrasts
from increment.kernel.contracts import Registration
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
    if missing:
        y_values[4] = None
    return ibis.memtable(
        {"id": unit, "arm": ["C"] * 4 + ["A"] * 4 + ["B"] * 4, "x": x_values, "y": y_values}
    )


def _capture(connection, relation):
    return read_joint_moments(
        relation,
        connection.to_pyarrow,
        unit="id",
        arm="arm",
        outcomes=("x", "y"),
        assigned_counts={"C": 4, "A": 4, "B": 4},
    )


def test_pairing_changes_cross_covariance_without_changing_marginals(backend):
    for reverse, sign in ((False, 1.0), (True, -1.0)):
        moments = _capture(backend, _relation(reverse_pairing=reverse))
        effects, covariance = joint_contrasts(moments, control="C", alternatives=("A", "B"))
        # Treatment units are constant, so every covariance block is the shared control.
        block = np.array([[4.0, sign], [sign, 9.0]])
        np.testing.assert_allclose(effects, [[2.0, 3.0], [-1.0, 1.0]], atol=1e-12)
        np.testing.assert_allclose(covariance, np.tile(block, (2, 2)), atol=1e-12)


@pytest.mark.parametrize("problem", ["duplicate", "missing"])
def test_matching_marginal_arm_counts_do_not_establish_paired_rows(backend, problem):
    with pytest.raises(CapabilityError) as refused:
        _capture(backend, _relation(**{problem: True}))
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
    points, covariance = joint_contrasts(moments, control="C", alternatives=("A",))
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
    points, covariance = joint_contrasts(moments, control="C", alternatives=("A",))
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
    timestamp_column: ts
    entities: [unit_id]
    facts:
      - {name: outcome_x, column: x}
      - {name: outcome_y, column: y}
exposures:
  - name: enrollment
    sql: SELECT unit_id, ts, group_id FROM assigned
metrics:
  - {name: quality, type: mean, entity: unit_id, fact: outcome_x, aggregation: sum, window_days: 7}
  - {name: spend, type: mean, entity: unit_id, fact: outcome_y, aggregation: sum, window_days: 7}
experiments:
  - name: paired
    exposure: enrollment
    unit: unit_id
    start: 2025-01-01T00:00:00
    end: 2025-01-09T00:00:00
    control_group: C
    allocation_scheme: independent
    allocation: {C: 0.5, A: 0.5}
    plan: {secondaries: [quality, spend]}
"""
    )
    backend.create_table(
        "assigned",
        obj=ibis.memtable(
            {
                "unit_id": list(range(8)),
                "ts": [datetime(2025, 1, 1, 9)] * 8,
                "group_id": ["C"] * 4 + ["A"] * 4,
            }
        ),
    )
    outcomes = {
        "unit_id": [*range(8), 0],
        "ts": [datetime(2025, 1, 2, 9)] * 8 + [datetime(2025, 1, 10, 9)],
        "x": [1.0, 1.0, 3.0, 3.0, 4.0, 4.0, 4.0, 4.0, 0.0],
        "y": [2.0, 2.0, 6.0, 6.0, 5.0, 5.0, 5.0, 5.0, 0.0],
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

    protocol = JointProtocol(metrics=("quality", "spend"))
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
    restored = JointCapture.replay(held.to_payload(), run=expected)
    assert_support("capture_joint", "from_definitions", restored)
    for captured, cross in ((restored, 2 / 3), (live, -2 / 3)):
        np.testing.assert_allclose(captured.effects, [[2, 1]])
        assert captured.covariance[0][1] == pytest.approx(cross)

    frame = pa.table(
        {
            "unit_id": outcomes["unit_id"][:8],
            "group_id": ["C"] * 4 + ["A"] * 4,
            "quality": outcomes["x"][:8],
            "spend": outcomes["y"][:8],
        }
    )
    frame_experiment, frame_reader = from_frame(
        frame,
        shape="summary",
        unit="unit_id",
        group="group_id",
        design=Randomized(
            control_group="C", allocation={"C": 1, "A": 1}, allocation_scheme="independent"
        ),
        metrics={"quality": "mean", "spend": "mean"},
    )
    try:
        local = capture_joint(frame_experiment, frame_reader, protocol=protocol)
    finally:
        frame_reader.close()
    np.testing.assert_allclose(local.effects, restored.effects, atol=1e-12)
    np.testing.assert_allclose(local.covariance, restored.covariance, atol=1e-12)
