"""Observed trade-offs use the named arms and raw additive outcomes of one run."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Literal

import pyarrow as pa
import pytest

from increment import MetricSpec, Randomized, from_frame, run
from increment.errors import InvalidRequestError
from increment.portfolio import FrontierGuardrail, FrontierObjective, observed_frontier
from tests.capability_consumers_auxiliary import assert_support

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
) -> RunResult:
    arms = ("current", "express", "economy", "extra")[: len(alternatives) + 1]
    shifts = ((0.0, 0.0), *alternatives)
    size = 48 if clustered else 4
    latency = (
        [bool(i % 2) for _ in arms for i in range(size)]
        if latency_type == "conversion"
        else [None if shift is None else 20 + shift + i for _, shift in shifts for i in range(size)]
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
                missing="skip" if any(shift is None for _, shift in shifts) else "error",
                preferred_direction="decrease",
            ),
        ],
    )
    return run(experiment, reader)


def test_lower_is_better_and_one_strict_improvement_dominates_at_inclusive_bound() -> None:
    effects = _run((2.0, -1.0), (1.0, -1.0))
    report = observed_frontier(
        effects,
        objectives=_OBJECTIVES,
        guardrails=(FrontierGuardrail(metric="latency", bound=-1.0),),
    )
    assert_support("observed_frontier", "from_unit_summary", report)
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
    assert options["express"].nondominated is None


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
