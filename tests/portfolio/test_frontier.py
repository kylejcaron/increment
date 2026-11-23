"""Observed trade-offs use the named arms and raw additive outcomes of one run."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from math import erf, sqrt
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import pyarrow as pa
import pytest

from increment import MetricSpec, Randomized, from_frame, run
from increment.errors import InvalidRequestError
from increment.portfolio import (
    FrontierGuardrail,
    FrontierObjective,
    JointCapture,
    JointProtocol,
    capture_joint,
    frontier,
    observed_frontier,
)
from increment.store import ParquetResultsStore
from tests.capability_consumers_auxiliary import assert_refusal, assert_support
from tests.parity_harness.cases import PARITY_CASES, _close_parity_binding

if TYPE_CHECKING:
    from increment import RunResult

_OBJECTIVES = (
    FrontierObjective(metric="orders", direction="increase", unit="orders"),
    FrontierObjective(metric="latency", direction="decrease", unit="ms"),
)


def _run(
    *alternatives: tuple[float, float | None],
    latency_type: Literal["mean", "conversion"] = "mean",
    clustered: bool = False,
    missing_latency: tuple[str, int] | None = None,
    skip_latency: bool = False,
) -> RunResult:
    arms = ("current", "express", "economy", "extra")[: len(alternatives) + 1]
    shifts = ((0.0, 0.0), *alternatives)
    size = 48 if clustered else 4
    latency = (
        [bool(i % 2) for _ in arms for i in range(size)]
        if latency_type == "conversion"
        else [
            None if shift is None or (arm, i) == missing_latency else 20 + shift + i
            for arm, (_, shift) in zip(arms, shifts, strict=True)
            for i in range(size)
        ]
    )
    frame = pa.table(
        {
            "unit": [f"{arm}-{i}" for arm in arms for i in range(size)],
            "cluster": [f"{arm}-{i // 2}" for arm in arms for i in range(size)],
            "arm": [arm for arm in arms for _ in range(size)],
            "orders": [10 + shift + i for shift, _ in shifts for i in range(size)],
            "latency": latency,
        }
    )
    experiment, reader = from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="arm",
        cluster="cluster" if clustered else None,
        design=Randomized(
            control_group="current",
            allocation=dict.fromkeys(arms, 1.0 / len(arms)),
            allocation_scheme="independent",
        ),
        metrics=[
            MetricSpec(name="orders", preferred_direction="increase"),
            MetricSpec(
                name="latency",
                type=latency_type,
                missing="skip" if skip_latency or None in latency else "error",
                preferred_direction="decrease",
            ),
        ],
    )
    return run(experiment, reader)


def test_verified_pairing_without_planned_enrollment_keeps_measured_frontier():
    frame = pa.table(
        {
            "unit": [str(i) for i in range(16)],
            "arm": ["current"] * 8 + ["express"] * 8,
            "orders": [*range(10, 18), *range(12, 20)],
            "latency": [*range(60, 68), *range(57, 65)],
        }
    )
    experiment, reader = from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="arm",
        design=Randomized(
            control_group="current",
            allocation={"current": 1, "express": 1},
            allocation_scheme="independent",
        ),
        metrics={"orders": "mean", "latency": "mean"},
    )
    try:
        paired = capture_joint(
            experiment, reader, protocol=JointProtocol(metrics=("orders", "latency"))
        )
    finally:
        reader.close()
    report = frontier(paired, objectives=_OBJECTIVES)
    assert report.probability_reason_code == "planned_enrollment_missing"
    express = next(option for option in report.options if option.arm == "express")
    assert [point.effect for point in express.points] == pytest.approx([2.0, -3.0])
    assert express.nondominated is True
    assert express.probability_feasible_and_nondominated is None


def _forecast_capture(*, planned: int = 200, approximately_normal: bool = True) -> JointCapture:
    x = np.tile([-1.0, -1.0, 1.0, 1.0], 50)
    y = 0.5 * x + sqrt(0.75) * np.tile([-1.0, 1.0, -1.0, 1.0], 50)
    frame = pa.table(
        {
            "unit": [str(i) for i in range(400)],
            "arm": ["current"] * 200 + ["express"] * 200,
            "orders": np.tile(x, 2),
            "latency": np.tile(y, 2),
        }
    )
    experiment, reader = from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="arm",
        design=Randomized(
            control_group="current",
            allocation={"current": 1, "express": 1},
            allocation_scheme="independent",
        ),
        metrics={"orders": "mean", "latency": "mean"},
    )
    try:
        return capture_joint(
            experiment,
            reader,
            protocol=JointProtocol(
                metrics=("orders", "latency"),
                planned_counts=(("current", planned), ("express", planned)),
                approximately_normal=approximately_normal,
                planning_standard_errors=(0.1, 0.1),
            ),
        )
    finally:
        reader.close()


@pytest.mark.integration
def test_verified_forecast_orients_covariance_and_replays_with_same_calibration(tmp_path):
    paired = _forecast_capture()
    store = ParquetResultsStore(tmp_path)
    paired.save(store)
    expected = store.open_run(
        paired.run.experiment_id, paired.run.analysis_spec_hash, paired.run.run_id
    )
    replayed = JointCapture.replay(paired.to_payload(), run=expected)
    report = frontier(paired, objectives=_OBJECTIVES)
    assert frontier(replayed, objectives=_OBJECTIVES) == report
    assert report.probability_reason_code is None
    assert report.calibration_receipt_sha256 is not None
    assert report.probability_draws == 100_000
    assert report.max_mc_standard_error == pytest.approx(0.5 / sqrt(100_000))
    incumbent = next(option for option in report.options if option.arm == report.control)
    assert incumbent.probability_feasible == 1
    # Raw rho=+.5; the latency direction flips it to -.5. Orthant domination is 1/6.
    assert incumbent.probability_feasible_and_nondominated == pytest.approx(5 / 6, abs=0.006)

    withheld = frontier(
        replayed,
        objectives=_OBJECTIVES,
        guardrails=(FrontierGuardrail(metric="orders", bound=0.1),),
    )
    assert withheld.probability_reason_code == "calibration_profile_not_qualified"
    assert withheld.calibration_receipt_sha256 == report.calibration_receipt_sha256
    assert all(option.probability_feasible is None for option in withheld.options)


@pytest.mark.parametrize(
    ("planned", "approximately_normal", "reason"),
    [
        (100, True, "too_few_paired_units"),
        (200, False, "normal_approximation_not_declared"),
    ],
    ids=["planned-below-floor", "normal-assumption-not-declared"],
)
def test_unqualified_design_keeps_measured_effects_without_probabilities(
    planned, approximately_normal, reason
):
    capture = _forecast_capture(planned=planned, approximately_normal=approximately_normal)
    report = frontier(capture, objectives=_OBJECTIVES)
    assert report.probability_reason_code == reason
    assert all(option.probability_feasible is None for option in report.options)
    assert all(option.probability_feasible_and_nondominated is None for option in report.options)
    alternative = next(option for option in report.options if option.arm == "express")
    assert tuple(point.effect for point in alternative.points) == pytest.approx((0.0, 0.0))


def test_lower_is_better_and_one_strict_improvement_dominates_at_inclusive_bound() -> None:
    effects = _run((2.0, -1.0), (1.0, -1.0))
    report = observed_frontier(
        effects,
        objectives=_OBJECTIVES,
        guardrails=(FrontierGuardrail(metric="latency", bound=-1.0),),
    )
    options = {option.arm: option for option in report.options}
    assert report.control == "current"
    assert report.run_id == effects.run.run_id
    assert report.experiment_id == effects.run.experiment_id
    assert report.execution_identity_hash == effects.run.execution_identity_hash
    assert report.probability_reason_code == "joint_evidence_missing"
    assert {arm: (o.feasible, o.nondominated) for arm, o in options.items()} == {
        "current": (False, False),
        "express": (True, True),
        "economy": (True, False),
    }
    assert options["economy"].dominated_by == ("express",)
    assert [point.effect for point in options["current"].points] == [0.0, 0.0]
    express = options["express"]
    assert express.probability_feasible is None
    assert express.probability_feasible_and_nondominated is None
    assert [point.effect for point in express.points] == pytest.approx([2.0, -1.0])
    assert tuple(point.objective for point in express.points) == _OBJECTIVES
    assert [point.identity for point in express.points] == [
        next(
            cell.identity
            for cell in effects.cells
            if cell.identity.key.metric == objective.metric
            and cell.identity.key.group_id == "express"
        )
        for objective in _OBJECTIVES
    ]


@pytest.mark.parametrize(
    "allocation,scheme,status",
    [
        ({"current": 0.5, "express": 0.5}, "independent", "failed"),
        ({"current": 0.5, "express": 0.5}, None, "not_checked_missing_declaration"),
        ({"current": 96 / 104, "express": 8 / 104}, "independent", "not_rejected"),
    ],
)
def test_observed_frontier_discloses_balance_without_changing_tradeoffs(
    allocation: dict[str, float], scheme: Literal["independent"] | None, status: str
) -> None:
    arms = ("current", "express")
    counts = (96, 8)
    experiment, reader = from_frame(
        pa.table(
            {
                "unit": range(sum(counts)),
                "arm": [arm for arm, n in zip(arms, counts, strict=True) for _ in range(n)],
                "orders": [
                    10 + shift + i % 2
                    for shift, n in zip((0, 4), counts, strict=True)
                    for i in range(n)
                ],
                "latency": [
                    20 + shift + i % 2
                    for shift, n in zip((0, -2), counts, strict=True)
                    for i in range(n)
                ],
            }
        ),
        shape="summary",
        unit="unit",
        group="arm",
        design=Randomized(control_group="current", allocation=allocation, allocation_scheme=scheme),
        metrics=[
            MetricSpec(name=axis.metric, preferred_direction=axis.direction) for axis in _OBJECTIVES
        ],
    )
    with reader:
        effects = run(experiment, reader)
    report = observed_frontier(
        effects, objectives=_OBJECTIVES, guardrails=(FrontierGuardrail(metric="latency", bound=-1),)
    )
    express = next(option for option in report.options if option.arm == "express")
    assert (express.feasible, express.nondominated) == (True, True)
    assert [point.effect for point in express.points] == pytest.approx([4, -2])
    assert effects.metadata is not None
    snapshot = effects.cells[0].identity.source_snapshot_id
    assert snapshot is not None
    (native,) = effects.metadata.scope.by_source[snapshot].integrity
    assert native.status == status
    assert native.observed == dict(zip(arms, counts, strict=True))
    assert report.assignment_integrity == native


def test_tied_points_and_a_tradeoff_do_not_dominate_each_other() -> None:
    report = observed_frontier(_run((0.0, 0.0), (3.0, 2.0)), objectives=_OBJECTIVES)
    options = {option.arm: option for option in report.options}
    assert options["current"].nondominated is True
    assert options["express"].nondominated is True
    assert options["economy"].nondominated is True


@pytest.mark.parametrize("peer_orders,expected", [(2.0, None), (1.0, True), (-1.0, True)])
def test_incomplete_peer_blocks_membership_only_if_it_could_dominate(
    peer_orders: float, expected: bool | None
) -> None:
    effects = _run((2.0, -1.0), (peer_orders, None))
    report = observed_frontier(
        effects,
        objectives=_OBJECTIVES,
        guardrails=(FrontierGuardrail(metric="orders", bound=0.0),),
    )
    options = {option.arm: option for option in report.options}
    assert options["current"].nondominated is False
    assert options["express"].nondominated is expected
    incomplete = options["economy"]
    assert incomplete.feasible is (peer_orders >= 0)
    assert incomplete.nondominated is (None if peer_orders >= 0 else False)
    assert incomplete.points[0].effect == pytest.approx(peer_orders)
    missing = incomplete.points[1]
    assert missing.effect is None
    native = next(cell for cell in effects.cells if cell.identity == missing.identity)
    assert missing.reason is not None
    assert missing.reason.code == "readout.cell.missing_metric_observations"
    assert missing.reason.context == native.components["sampling"][0].context


def test_incomplete_guardrail_is_not_a_failed_guardrail() -> None:
    report = observed_frontier(
        _run((2.0, -1.0), (2.0, None)),
        objectives=_OBJECTIVES,
        guardrails=(FrontierGuardrail(metric="latency", bound=0.0),),
    )
    options = {option.arm: option for option in report.options}
    assert options["economy"].feasible is None
    assert options["express"].feasible is True
    assert options["express"].nondominated is None


def test_partly_observed_outcome_is_shown_but_cannot_set_assigned_feasibility() -> None:
    effects = _run((2.0, -1.0), missing_latency=("express", 0))
    report = observed_frontier(
        effects,
        objectives=_OBJECTIVES,
        guardrails=(FrontierGuardrail(metric="latency", bound=0.0),),
    )
    express = next(option for option in report.options if option.arm == "express")
    latency = express.points[1]
    assert latency.effect == pytest.approx(-0.5)
    assert express.feasible is None
    assert express.nondominated is None
    native = next(cell for cell in effects.cells if cell.identity == latency.identity)
    assert latency.population == native.retained_row().population


def test_complete_skip_metric_has_same_tradeoffs_as_complete_required_metric() -> None:
    statuses = []
    for skip in (False, True):
        report = observed_frontier(
            _run((2.0, -1.0), skip_latency=skip),
            objectives=_OBJECTIVES,
            guardrails=(FrontierGuardrail(metric="latency", bound=-1.0),),
        )
        express = next(option for option in report.options if option.arm == "express")
        assert [point.effect for point in express.points] == pytest.approx([2.0, -1.0])
        statuses.append((express.feasible, express.nondominated))
    assert statuses == [(True, True), (True, True)]


def test_cells_from_another_run_do_not_replace_native_effects() -> None:
    effects = _run((2.0, -1.0))
    other = _run((1.0, -1.0))
    with pytest.raises(InvalidRequestError) as caught:
        observed_frontier(replace(effects, cells=other.cells), objectives=_OBJECTIVES)
    assert caught.value.code == "portfolio.frontier.run_mismatch"


@pytest.mark.parametrize("unsupported", ["metric", "cluster", "arm_count"])
def test_frontier_refuses_effects_outside_the_supported_run(unsupported: str) -> None:
    if unsupported == "arm_count":
        effects = _run((1.0, -1.0), (2.0, -2.0), (3.0, -3.0))
    else:
        effects = _run(
            (1.0, -1.0),
            latency_type="conversion" if unsupported == "metric" else "mean",
            clustered=unsupported == "cluster",
        )
    with pytest.raises(InvalidRequestError) as caught:
        observed_frontier(effects, objectives=_OBJECTIVES)
    assert caught.value.code == (
        "portfolio.frontier.roster_unsupported"
        if unsupported == "arm_count"
        else "portfolio.frontier.run_unsupported"
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    "ingress",
    [
        "from_definitions",
        "from_unit_day_artifact",
        "from_unit_summary",
        "from_unit_panel",
        "from_moments",
    ],
)
def test_matched_readouts_produce_the_same_observed_frontier(ingress: str) -> None:
    case = next(
        case for case in PARITY_CASES if case.id == "multiplicity_primary_secondaries_guardrail"
    )
    binding = case.build[ingress]()
    try:
        effects = run(*binding)
    finally:
        _close_parity_binding(binding)
    report = observed_frontier(
        effects,
        objectives=(
            FrontierObjective(metric="revenue", direction="increase"),
            FrontierObjective(metric="latency", direction="decrease"),
        ),
        guardrails=(FrontierGuardrail(metric="latency", bound=-2.0),),
    )
    assert {
        option.arm: (option.feasible, option.nondominated, option.dominated_by)
        for option in report.options
    } == {
        "control": (False, False, ()),
        "treatment_a": (True, True, ()),
        "treatment_b": (True, False, ("treatment_a",)),
    }
    oracle = {"control": (0.0, 0.0), "treatment_a": (3.9, -5.0), "treatment_b": (1.2875, -2.0)}
    source = {
        (cell.identity.key.metric, cell.identity.key.group_id): cell.identity
        for cell in effects.cells
    }
    for option in report.options:
        assert [point.effect for point in option.points] == pytest.approx(oracle[option.arm])
        for point in option.points:
            assert point.reason is None
            assert point.population is None
            assert point.identity == source.get((point.objective.metric, option.arm))
    assert report.probability_reason_code == "joint_evidence_missing"
    assert_support("observed_frontier", ingress, report)


def test_switchback_contrasts_do_not_supply_parallel_arm_frontier_points() -> None:
    case = next(case for case in PARITY_CASES if case.id == "audit-switchback-neighboring-integers")
    effects = run(*case.build["from_switchback_panel"]())
    with pytest.raises(InvalidRequestError) as caught:
        observed_frontier(effects, objectives=_OBJECTIVES)
    assert_refusal("observed_frontier", "from_switchback_panel", caught.value, stage="read")


_ND_OBJECTIVES = (
    *_OBJECTIVES,
    FrontierObjective(metric="refunds", direction="decrease"),
    FrontierObjective(metric="quality", direction="increase"),
)


def _native_frontier_binding(
    objectives: tuple[FrontierObjective, ...],
    shifts: tuple[tuple[float, ...], ...],
    *,
    size: int = 200,
    correlation: float = 0.0,
    missing: str | None = None,
    missing_rows: tuple[int, ...] = (),
):
    arms = ("current", "express", "economy")[: len(shifts)]
    width = len(objectives)
    # A complete sign grid has centered, mutually orthogonal columns.
    signs = np.array([[1.0 if i & 1 << j else -1.0 for j in range(width)] for i in range(size)])
    root = np.linalg.cholesky(np.eye(width) * (1 - correlation) + correlation)
    columns = np.concatenate([signs @ root.T + shift for shift in shifts])
    outcomes = {
        axis.metric: pa.array(columns[:, j], mask=np.isin(np.arange(len(columns)), missing_rows))
        if axis.metric == missing
        else columns[:, j]
        for j, axis in enumerate(objectives)
    }
    return from_frame(
        pa.table(
            {
                "unit": [str(i) for i in range(size * len(arms))],
                "arm": [arm for arm in arms for _ in range(size)],
                **outcomes,
            }
        ),
        shape="summary",
        unit="unit",
        group="arm",
        design=Randomized(
            control_group="current",
            allocation=dict.fromkeys(arms, 1.0 / len(arms)),
            allocation_scheme="independent",
        ),
        metrics=[
            MetricSpec(
                name=axis.metric,
                preferred_direction=axis.direction,
                missing="skip" if axis.metric == missing else "error",
            )
            for axis in objectives
        ],
    )


def test_fourth_objective_changes_measured_dominance_without_inheriting_a_receipt() -> None:
    axes = _ND_OBJECTIVES
    capture_order = tuple(axis.metric for axis in reversed(axes))
    experiment, reader = _native_frontier_binding(
        axes, ((0.0, 0.0, 0.0, 0.0), (3.0, -3.0, -3.0, -1.0), (1.0, -1.0, -1.0, 1.0))
    )
    try:
        effects = run(experiment, reader, metrics=capture_order)
        projected = observed_frontier(effects, objectives=axes[:3])
        measured = observed_frontier(effects, objectives=axes)
        joint = capture_joint(
            experiment,
            reader,
            protocol=JointProtocol(
                metrics=capture_order,
                planned_counts=(("current", 200), ("express", 200), ("economy", 200)),
                approximately_normal=True,
            ),
        )
    finally:
        reader.close()

    assert {option.arm: option.dominated_by for option in projected.options} == {
        "current": ("economy", "express"),
        "economy": ("express",),
        "express": (),
    }
    assert {option.arm: option.dominated_by for option in measured.options} == {
        "current": ("economy",),
        "economy": (),
        "express": (),
    }
    report = frontier(joint, objectives=axes)
    assert report.options == measured.options
    assert report.probability_reason_code == "calibration_profile_unmatched"
    report = frontier(joint, objectives=axes[:2])
    assert report.probability_reason_code == "calibration_profile_unmatched"
    assert report.calibration_receipt_sha256 is None
    assert all(option.probability_feasible is None for option in report.options)


def test_third_metric_bound_uses_the_named_coordinate_after_reordering() -> None:
    axes = _ND_OBJECTIVES[:3]
    experiment, reader = _native_frontier_binding(
        axes, ((0.0, 0.0, 0.0), (2.0, -1.0, -2.0), (1.0, -2.0, -1.0))
    )
    try:
        effects = run(experiment, reader)
        report = observed_frontier(
            effects,
            objectives=(axes[1], axes[2], axes[0]),
            guardrails=(FrontierGuardrail(metric="refunds", bound=-2.0),),
        )
    finally:
        reader.close()

    assert {option.arm: (option.feasible, option.nondominated) for option in report.options} == {
        "current": (False, False),
        "economy": (False, False),
        "express": (True, True),
    }
    express = next(option for option in report.options if option.arm == "express")
    assert [point.effect for point in express.points] == pytest.approx((-1.0, -2.0, 2.0))


def test_incomplete_third_metric_cannot_resolve_assigned_dominance() -> None:
    axes = _ND_OBJECTIVES[:3]
    experiment, reader = _native_frontier_binding(
        axes,
        ((0.0, 0.0, 0.0), (2.0, -1.0, -2.0), (1.0, -1.0, -1.0)),
        size=8,
        missing="refunds",
        missing_rows=(8, *range(16, 24)),
    )
    try:
        effects = run(experiment, reader)
        report = observed_frontier(effects, objectives=axes)
    finally:
        reader.close()

    assert all(option.nondominated is None for option in report.options)
    express = next(option for option in report.options if option.arm == "express")
    assert express.points[2].effect is not None
    assert express.points[2].population is not None
    economy = next(option for option in report.options if option.arm == "economy")
    assert economy.points[2].effect is None
    assert economy.points[2].reason is not None


def _three_objective_forecast():
    axes = _ND_OBJECTIVES[:3]
    # Each arm has unit population variance on its centered sign grid.
    shift = sqrt(2 / 999) / 2
    experiment, reader = _native_frontier_binding(
        axes, ((0.0, 0.0, 0.0), (shift, 0.0, 0.0)), size=1000
    )
    with reader:
        joint = capture_joint(
            experiment,
            reader,
            protocol=JointProtocol(
                metrics=tuple(axis.metric for axis in reversed(axes)),
                planned_counts=(("current", 1000), ("express", 1000)),
                approximately_normal=True,
            ),
        )
    return frontier(joint, objectives=axes)


def test_eligible_three_objective_forecast_reports_failed_calibration() -> None:
    report = _three_objective_forecast()
    assert report.probability_reason_code == "calibration_profile_not_qualified"
    assert report.calibration_receipt_sha256 is not None
    assert {option.arm: option.nondominated for option in report.options} == {
        "current": False,
        "express": True,
    }
    assert all(option.probability_feasible is None for option in report.options)
    assert all(option.probability_feasible_and_nondominated is None for option in report.options)


@pytest.mark.integration
@pytest.mark.parametrize("variant", ("missing", "stale", "eligible_test_receipt"))
def test_three_objective_forecast_uses_only_current_qualified_receipts(tmp_path, variant):
    root = Path(__file__).resolve().parents[2]
    package = tmp_path / "increment"
    shutil.copytree(root / "increment", package, ignore=shutil.ignore_patterns("__pycache__"))
    receipt = package / "portfolio" / "_frontier_calibration_nd.json"
    if variant == "missing":
        receipt.unlink(missing_ok=True)
    else:
        contents = json.loads(receipt.read_text(encoding="utf-8"))
        if variant == "stale":
            contents["runtime"]["draws"] += 1
        else:
            # Exercise the accepted branch in isolation without promoting the shipped receipt.
            contents["qualified"] = True
        del contents["receipt_sha256"]
        canonical = json.dumps(contents, sort_keys=True, separators=(",", ":")).encode()
        contents["receipt_sha256"] = hashlib.sha256(canonical).hexdigest()
        receipt.write_text(json.dumps(contents), encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """\
import json
from tests.portfolio.test_frontier import _three_objective_forecast

report = _three_objective_forecast()
print(json.dumps({
    "reason": report.probability_reason_code,
    "receipt": report.calibration_receipt_sha256,
    "draws": report.probability_draws,
    "feasible": {option.arm: option.probability_feasible for option in report.options},
    "nondominated": {option.arm: option.nondominated for option in report.options},
    "forecast": {option.arm: option.probability_feasible_and_nondominated for option in report.options},
}))
""",
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(root)},
        check=True,
        capture_output=True,
        text=True,
    )
    report = json.loads(result.stdout)
    assert report["nondominated"] == {"current": False, "express": True}
    if variant != "eligible_test_receipt":
        assert report["reason"] == "calibration_receipt_unavailable"
        assert report["receipt"] is None
        assert report["feasible"] == report["forecast"] == {"current": None, "express": None}
        return
    assert report["reason"] is None
    assert report["receipt"] == "sha256:" + contents["receipt_sha256"]
    assert report["draws"] == 100_000
    assert report["feasible"] == {"current": 1.0, "express": 1.0}
    # The two centered metrics each have either sign with probability 1/2.
    positive = (1 + erf(0.5 / sqrt(2))) / 2
    assert report["forecast"] == pytest.approx(
        {"current": 1 - positive / 4, "express": 1 - (1 - positive) / 4}, abs=0.005
    )


def test_outside_three_axis_covariance_profile_keeps_matched_effects() -> None:
    axes = _ND_OBJECTIVES[:3]
    capture_order = tuple(axis.metric for axis in reversed(axes))
    experiment, reader = _native_frontier_binding(
        axes, ((0.0, 0.0, 0.0), (1.0, -2.0, -3.0)), size=1000, correlation=0.4
    )
    try:
        effects = run(experiment, reader, metrics=capture_order)
        measured = observed_frontier(effects, objectives=axes)
        joint = capture_joint(
            experiment,
            reader,
            protocol=JointProtocol(
                metrics=capture_order,
                planned_counts=(("current", 1000), ("express", 1000)),
                approximately_normal=True,
            ),
        )
    finally:
        reader.close()

    report = frontier(joint, objectives=axes)
    assert report.options == measured.options
    assert report.probability_reason_code == "calibration_profile_unmatched"
    assert report.calibration_receipt_sha256 is None
    express = next(option for option in report.options if option.arm == "express")
    assert express.nondominated is True
    assert express.probability_feasible_and_nondominated is None
    assert [point.effect for point in express.points] == pytest.approx((1.0, -2.0, -3.0))


@pytest.mark.integration
@pytest.mark.parametrize(
    "ingress",
    [
        "from_definitions",
        "from_unit_day_artifact",
        "from_unit_summary",
        "from_unit_panel",
        "from_moments",
    ],
)
def test_matched_ingresses_keep_the_third_observed_objective(ingress: str) -> None:
    from tests.portfolio.frontier_cases import multimetric_frontier_case

    binding = multimetric_frontier_case().build[ingress]()
    try:
        effects = run(*binding)
    finally:
        _close_parity_binding(binding)
    report = observed_frontier(
        effects,
        objectives=(
            FrontierObjective(metric="revenue", direction="increase"),
            FrontierObjective(metric="latency", direction="decrease"),
            FrontierObjective(metric="sessions", direction="increase"),
        ),
        guardrails=(FrontierGuardrail(metric="latency", bound=-2.0),),
    )
    assert {
        option.arm: (option.feasible, option.nondominated, option.dominated_by)
        for option in report.options
    } == {
        "control": (False, False, ()),
        "treatment_a": (True, True, ()),
        "treatment_b": (True, True, ()),
    }
    source = {
        (cell.identity.key.metric, cell.identity.key.group_id): cell.identity
        for cell in effects.cells
    }
    oracle = {
        "control": (0.0, 0.0, 0.0),
        "treatment_a": (3.9, -5.0, 0.0),
        "treatment_b": (1.2875, -2.0, 1.0),
    }
    for option in report.options:
        assert [point.effect for point in option.points] == pytest.approx(oracle[option.arm])
        for point in option.points:
            assert point.identity == source.get((point.objective.metric, option.arm))
            assert point.reason is point.population is None
    assert_support("observed_frontier", f"{ingress}_multimetric", report)


@pytest.mark.integration
def test_retained_two_objective_campaign_verifies_the_bundled_qualification() -> None:
    from calibration.portfolio_frontier_receipt import pack

    root = Path(__file__).resolve().parents[2]
    campaign = root / "calibration/protocols"
    compact = pack(
        campaign / "portfolio_frontier_frozen.json",
        campaign / "portfolio_frontier_validation.json",
    )
    bundled = root / "increment/portfolio/_frontier_calibration.json"
    assert json.loads(json.dumps(compact)) == json.loads(bundled.read_text(encoding="utf-8"))


@pytest.mark.integration
def test_retained_two_objective_campaign_refuses_an_unrecognized_source(tmp_path: Path) -> None:
    from calibration.portfolio_frontier_receipt import pack

    campaign = Path(__file__).resolve().parents[2] / "calibration/protocols"
    frozen_path, validation_path = (tmp_path / name for name in ("frozen", "validation"))
    frozen = json.loads((campaign / "portfolio_frontier_frozen.json").read_text(encoding="utf-8"))
    validated = json.loads(
        (campaign / "portfolio_frontier_validation.json").read_text(encoding="utf-8")
    )
    source = "increment/estimation/portfolio_joint.py"
    frozen["implementation"]["sources"][source] = "0" * 64
    for record, path in ((frozen, frozen_path), (validated, validation_path)):
        if path == validation_path:
            record["freeze_sha256"] = frozen["sha256"]
            record["implementation"] = frozen["implementation"]
        del record["sha256"]
        content = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
        record["sha256"] = hashlib.sha256(content).hexdigest()
        path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError):
        pack(frozen_path, validation_path)
