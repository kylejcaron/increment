"""The batched qualification campaign measures the same quantities as native runs."""

from __future__ import annotations

import numpy as np
import pytest

from tests.test_replication_evidence import _member, _terminal


def test_native_mean_synthesis_smoke():
    from calibration.replication_synthesis import candidate_bounds, first_stage
    from increment.estimation.replication import fit_mean
    from increment.estimation.replication_prediction import predict_new_effect
    from increment.synthesis import capture

    offsets = np.array([-1.5, -0.5, 0.5, 1.5])
    treatment_shift = np.array([1.0, 0.0, -2.0])
    supports = 10.5 + offsets
    control = np.broadcast_to(supports, (3, 4))
    treatment = supports + treatment_shift[:, None]
    for scale in ("difference", "log_ratio"):
        y, se = first_stage(control, treatment, scale=scale)
        for index, effect in enumerate(treatment_shift):
            member = _member(f"market-{index}")
            record = capture(
                member, _terminal(member.experiment_id, effect=float(effect)), scale=scale
            )
            assert record.y == pytest.approx(y[index], abs=1e-12)
            assert record.se == pytest.approx(se[index], rel=1e-12)
        batch = candidate_bounds(y[None, :], se[None, :])
        common = fit_mean(y.tolist(), se.tolist(), model="common")
        exchangeable = fit_mean(y.tolist(), se.tolist(), model="exchangeable")
        future = predict_new_effect(y.tolist(), se.tolist())
        for name, expected in (
            ("common", common),
            ("exchangeable", exchangeable),
            ("prediction", future),
        ):
            assert batch[name][0][0] == pytest.approx(expected.lower, rel=1e-11)
            assert batch[name][1][0] == pytest.approx(expected.upper, rel=1e-11)


def test_native_interval_floor_distinguishes_unrecorded_and_insufficient_counts():
    from increment.synthesis import capture, synthesize
    from tests.test_replication_evidence import _roster

    a, b = _member("market-a"), _member("market-b")
    roster = _roster(a, b)
    first = capture(a, _terminal(a.experiment_id, n_control=200, n_treat=200), scale=roster.scale)
    at_floor = capture(
        b, _terminal(b.experiment_id, n_control=200, n_treat=200), scale=roster.scale
    )
    below = capture(b, _terminal(b.experiment_id, n_control=199, n_treat=200), scale=roster.scale)
    absent = at_floor.model_copy(update={"n_control": None})
    for record, expected in (
        (at_floor, None),
        (below, "observed_arm_below_200"),
        (absent, "observed_arm_counts_missing"),
    ):
        result = synthesize(roster, (first, record))
        assert result.mean.point is not None
        reasons = [
            q.context["reason"]
            for q in result.qualifications
            if q.code == "synthesis.interval_not_qualified"
        ]
        assert reasons == ([] if expected is None else [expected])


def test_exchangeable_setting_declaration_controls_interval_reason_on_replay():
    from increment.synthesis import ReplicationSet, capture, synthesize
    from tests.test_replication_evidence import _roster

    a, b = _member("market-a"), _member("market-b")
    roster = _roster(a, b).model_copy(update={"model": "exchangeable"})
    records = tuple(
        capture(
            member, _terminal(member.experiment_id, n_control=200, n_treat=200), scale=roster.scale
        )
        for member in roster.members
    )
    declared = roster.model_copy(
        update={
            "setting_effects": "approximately_normal",
            "setting_effects_rationale": "Comparable independent markets",
        }
    )
    before, after = (
        synthesize(ReplicationSet.from_json(r.to_json()), records) for r in (roster, declared)
    )
    assert before.mean.point == after.mean.point
    assert before.mean.interval_reason is not None
    assert (
        before.mean.interval_reason.context["reason"] == "setting_effect_distribution_unspecified"
    )
    assert after.prediction.interval_reason is not None
    assert (
        after.prediction.interval_reason.context["reason"] == "new_setting_not_an_independent_draw"
    )


def test_near_zero_stress_uses_the_null_log_ratio_sampling_scale():
    from calibration.replication_synthesis import _stress_input

    seed = 27312
    rng = np.random.default_rng(seed)
    rng.standard_normal((32, 10))
    # Each arm has SD 1, mean .1 and n=200: the null log-ratio SE is 1.
    expected_future_effects = rng.standard_normal(32)
    _, _, future_effects = _stress_input(np.random.default_rng(seed), "near_zero_log", 32)
    assert future_effects == pytest.approx(expected_future_effects)
