"""The batched qualification campaign measures the same quantities as native runs."""

from __future__ import annotations

import contextlib
import json
import lzma
from pathlib import Path

import numpy as np
import pytest

from increment.errors import IncrementWarning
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
    # The campaign names the percent scale by its log ratio.
    for scale, recorded in (("difference", "difference"), ("log_ratio", "percent")):
        y, se = first_stage(control, treatment, scale=scale)
        for index, effect in enumerate(treatment_shift):
            member = _member(f"market-{index}")
            record = capture(
                member, _terminal(member.experiment_id, effect=float(effect)), scale=recorded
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
    roster = _roster(a, b).model_copy(
        update={
            "model": "exchangeable",
            "setting_effects": "unspecified",
            "new_setting_independent_draw": False,
        }
    )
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


def _arm_moments(x: np.ndarray, y: np.ndarray):
    from calibration.replication_synthesis import ArmMoments

    x_bar, y_bar = x.mean(), y.mean()
    return ArmMoments(
        n=np.array([float(len(x))]),
        x_bar=np.array([x_bar]),
        y_bar=np.array([y_bar]),
        s_xx=np.array([((x - x_bar) ** 2).sum()]),
        s_xy=np.array([((x - x_bar) * (y - y_bar)).sum()]),
        s_yy=np.array([((y - y_bar) ** 2).sum()]),
    )


def test_batched_cuped_first_stage_matches_native_runs():
    import polars as pl

    from calibration.replication_synthesis import cuped_first_stage, fill_covariate
    from increment import CupedCovariate, Method, from_frame, run
    from increment.frame import MetricSpec
    from increment.semantics.design import Randomized
    from increment.synthesis import capture

    # (seed, control units, treatment units, missing policy, units per arm without X)
    for seed, n_control, n_treat, missing, n_missing in (
        (20261201, 40, 40, "refuse", 0),
        (20261202, 34, 46, "refuse", 0),
        (20261201, 40, 40, "zero", 12),
        (20261202, 40, 40, "impute", 12),
    ):
        rng = np.random.default_rng(seed)
        arms = np.array(["control"] * n_control + ["treatment"] * n_treat)
        x = 10 + rng.standard_normal(len(arms))
        y = 10 + 0.8 * (x - 10) + 0.6 * rng.standard_normal(len(arms)) + 0.5 * (arms == "treatment")
        lacks_x = np.zeros(len(arms), dtype=bool)
        lacks_x[:n_missing] = lacks_x[n_control : n_control + n_missing] = True
        method = Method.cuped(
            covariates=CupedCovariate(name="pre", kind="continuous", missing=missing)
        )
        frame = pl.DataFrame(
            {
                "unit": np.arange(len(arms)),
                "arm": arms,
                "revenue": y,
                "pre": [None if gone else value for value, gone in zip(x, lacks_x, strict=True)],
            },
            schema_overrides={"pre": pl.Float64},
        )
        # A filled covariate warns that its missing values were filled.
        with pytest.warns(IncrementWarning) if n_missing else contextlib.nullcontext():
            experiment, reader = from_frame(
                frame,
                shape="summary",
                unit="unit",
                group="arm",
                experiment_id=f"native-{seed}-{missing}",
                metrics=[MetricSpec(name="revenue", type="mean", decision_method=method)],
                design=Randomized(
                    control_group="control",
                    allocation={"control": 0.5, "treatment": 0.5},
                    allocation_scheme="independent",
                ),
            )
        envelope = run(experiment, reader).envelope
        # Production fills X with 0 under "zero" and with the observed mean of both arms
        # under "impute"; the filled subgroups carry their true X, which the fill replaces.
        fill = np.array([0.0 if missing == "zero" else x[~lacks_x].mean()])
        arm_moments = []
        for name in ("control", "treatment"):
            observed = (arms == name) & ~lacks_x
            moments = _arm_moments(x[observed], y[observed])
            if n_missing:
                filled = (arms == name) & lacks_x
                moments = fill_covariate(moments, _arm_moments(x[filled], y[filled]), fill)
            arm_moments.append(moments)
        member = _member(experiment.experiment_id, metric="revenue", method=method)
        for scale, recorded in (("difference", "difference"), ("log_ratio", "percent")):
            y_batch, se_batch = cuped_first_stage(*arm_moments, scale=scale)
            record = capture(member, envelope, scale=recorded)
            case = f"seed={seed} missing={missing} scale={scale}"
            assert record.y == pytest.approx(y_batch[0], rel=1e-12), case
            assert record.se == pytest.approx(se_batch[0], rel=1e-12), case


def test_batched_imbalance_test_matches_covariate_balance():
    from calibration.replication_synthesis import ArmMoments, covariate_balance_p, imbalance_flags
    from increment.estimation.diagnostics import covariate_balance

    rng = np.random.default_rng(20261203)
    studies = 6
    n_control = np.array([40.0, 34.0, 200.0, 2.0, 1000.0, 57.0])
    n_treat = np.array([40.0, 46.0, 200.0, 3.0, 1000.0, 23.0])
    # The last three treatment arms sit away from the control covariate mean.
    shift = np.array([0.0, 0.0, 0.0, 3.0, 0.3, 2.0])
    var_control = rng.chisquare(5, studies) / 5
    var_treat = rng.chisquare(5, studies) / 5
    zeros = np.zeros(studies)
    x_control = 10 + rng.standard_normal(studies) / 10
    control = ArmMoments(n_control, x_control, zeros, (n_control - 1) * var_control, zeros, zeros)
    treat = ArmMoments(n_treat, x_control + shift, zeros, (n_treat - 1) * var_treat, zeros, zeros)
    expected = [
        covariate_balance(
            n_control=int(n_control[i]),
            mean_control=float(control.x_bar[i]),
            var_control=float(var_control[i]),
            n_treatment=int(n_treat[i]),
            mean_treatment=float(treat.x_bar[i]),
            var_treatment=float(var_treat[i]),
        )
        for i in range(studies)
    ]
    p_values = covariate_balance_p(control, treat)
    flags = imbalance_flags(control, treat)
    outcomes = set()
    for i, balance in enumerate(expected):
        assert balance is not None
        assert p_values[i] == pytest.approx(balance.p_value, rel=1e-12)
        assert bool(flags[i]) is balance.flagged
        outcomes.add(balance.flagged)
    assert outcomes == {True, False}


def test_unit_moments_match_direct_subgroup_moments():
    from calibration.replication_synthesis import _Law, _rho, _unit_moments

    def units(sd, zx, zy):
        return 3 + sd * zx, 5 + zy, 4.0

    total, rho_control, rho_treat = 7, 0.6, -0.4
    # Subgroup order on the leading axis: control observed, control filled, treatment
    # observed, treatment filled; then (replicate, study). Includes empty and one-unit groups.
    sizes = np.array(
        [
            [[3, 1], [0, 4]],
            [[0, 2], [1, 0]],
            [[3, 0], [5, 1]],
            [[1, 4], [1, 2]],
        ]
    )
    sd = np.array([1.0, 2.0])
    law = _Law("log_ratio", total, 0.5, True, 0.3, "scale", 1.0, units)
    moments = _unit_moments(np.random.default_rng(7), sizes, _rho(rho_control, rho_treat), law, sd)

    normals = np.random.default_rng(7).standard_normal((2, 2, total, 2))
    for i, j in np.ndindex(2, 2):
        observed_c, filled_c, observed_t, filled_t = sizes[:, i, j]
        n_control = observed_c + filled_c
        corr = np.where(np.arange(total) < n_control, rho_control, rho_treat)
        zx, other = normals[i, j, :, 0], normals[i, j, :, 1]
        x = 3 + sd[j] * zx
        y = 5 + corr * zx + np.sqrt(1 - corr**2) * other
        # Each arm's first units are the filled ones.
        bounds = {
            0: (filled_c, n_control),
            1: (0, filled_c),
            2: (n_control + filled_t, total),
            3: (n_control, n_control + filled_t),
        }
        for group, (start, stop) in bounds.items():
            gx, gy = x[start:stop], y[start:stop]
            case = f"replicate={i} study={j} subgroup={group}"
            assert moments.n[group, i, j] == stop - start, case
            if stop > start:
                assert moments.x_bar[group, i, j] == pytest.approx(gx.mean(), rel=1e-12), case
                assert moments.y_bar[group, i, j] == pytest.approx(gy.mean(), rel=1e-12), case
            dx, dy = (gx - gx.mean(), gy - gy.mean()) if stop > start else (gx, gy)
            for got, want in (
                (moments.s_xx, dx @ dx),
                (moments.s_xy, dx @ dy),
                (moments.s_yy, dy @ dy),
            ):
                assert got[group, i, j] == pytest.approx(want, rel=1e-12, abs=1e-12), case


def test_tally_merged_moments_match_one_pass_over_valid_replicates():
    from calibration.replication_synthesis import _Tally

    rng = np.random.default_rng(7)
    k, offsets = 4, np.array([1e8, 0.5])
    sizes = [5, 8, 3, 6, 7]
    empty = 2
    blocks = []
    for index, size in enumerate(sizes):
        y = offsets[:, None, None] + rng.normal(size=(2, size, k))
        se = rng.uniform(0.5, 1.5, size=(2, size, k))
        if index == empty:
            se[:] = 0.0
        else:
            se[0, 0, 1] = np.nan
            y[1, -1, 2] = np.inf
        blocks.append((y, se))
    tally = _Tally(reps=sum(sizes), k=k, cells=2)
    for index in rng.permutation(len(blocks)):
        y, se = blocks[index]
        size = y.shape[1]
        tally.add(y, se, np.zeros((2, size), bool), np.zeros((2, size)))
    for cell in range(2):
        points = []
        for y, se in blocks:
            ok = (np.isfinite(y[cell]) & np.isfinite(se[cell]) & (se[cell] > 0)).all(axis=-1)
            points.append(y[cell][ok].mean(axis=-1))
        values = np.concatenate(points)
        report = tally.report(cell, tau=0.0, tail=None)
        assert report["mean_bias"] == pytest.approx(values.mean(), rel=1e-13)
        assert report["empirical_mean_sd"] == pytest.approx(values.std(), rel=1e-9)


_COMPACT_REPORT = (
    Path(__file__).parents[2] / "calibration" / "reports" / "replication_synthesis_v2.json.xz"
)


def _compact_cells() -> dict:
    return json.loads(lzma.decompress(_COMPACT_REPORT.read_bytes()))["cells"]


@pytest.mark.integration
def test_compact_report_qualifies_exactly_the_shipped_classes_and_policies():
    from calibration.replication_synthesis import (
        ADJUSTED_CHECKS,
        FILLS,
        primary_lower_bounds,
        qualified,
    )
    from increment.synthesis import synthesize
    from tests.test_replication_evidence import _CUPED
    from tests.test_synthesis import _class_set, _filled, _interval, _revenue_record

    bounds = primary_lower_bounds(_compact_cells())
    assert len(bounds) == ADJUSTED_CHECKS
    classes, policies = qualified(bounds)

    # The shipped tables, read from which intervals synthesis gives a CUPED set.
    shipped_classes = set()
    # The report names the percent scale by its log ratio.
    for scale, family in (("difference", "difference"), ("percent", "log_ratio")):
        records = (
            _revenue_record("checkout-a", scale=scale),
            _revenue_record("checkout-b", effect=0.0, scale=scale),
        )
        for component in ("common", "exchangeable", "prediction"):
            result = synthesize(_class_set(records, scale, component), records)
            if _interval(result, component).lower is not None:
                shipped_classes.add((family, component))
    shipped_policies = set()
    for policy in FILLS:
        method = _CUPED if policy == "refuse" else _filled(policy)
        records = (
            _revenue_record("checkout-a", method=method),
            _revenue_record("checkout-b", effect=0.0),
        )
        result = synthesize(_class_set(records, "difference", "exchangeable"), records)
        if all(
            item.context["reason"] != "covariate_missing_not_qualified"
            for item in result.qualifications
        ):
            shipped_policies.add(policy)
    assert classes == shipped_classes
    assert policies == shipped_policies


def test_no_qualified_class_leaves_only_refuse_as_a_qualified_policy():
    from calibration.replication_synthesis import PrimaryCheck, qualified

    check = PrimaryCheck("difference", 200, 0.5, 0.5, "balanced", "zero", 0, 5, 0.0, "exchangeable")
    classes, policies = qualified({check: 0.5})
    assert classes == frozenset() and policies == frozenset({"refuse"})


def test_qualified_class_whose_zero_fill_check_fails_keeps_impute_only():
    from calibration.replication_synthesis import PrimaryCheck, qualified

    def check(fill):
        return PrimaryCheck(
            "difference", 200, 0.5, 0.5, "balanced", fill, 0, 5, 0.0, "exchangeable"
        )

    bounds = {check("refuse"): 0.95, check("zero"): 0.93, check("impute"): 0.95}
    classes, policies = qualified(bounds)
    assert classes == frozenset({("difference", "exchangeable")})
    assert policies == frozenset({"refuse", "impute"})
