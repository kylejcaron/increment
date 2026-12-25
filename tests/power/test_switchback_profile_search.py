"""The size search answers in stores or cycles at stage-2 precision, within its stage-1 bracket."""

from __future__ import annotations

import math
import re

import numpy as np
import polars as pl
import pytest

from increment.errors import InvalidRequestError
from increment.power import (
    SwitchbackBaseline,
    SwitchbackConversionBaseline,
    SwitchbackTrajectoryBaseline,
    SwitchbackWindowBaseline,
    switchback_minimum_detectable_effect,
    switchback_profile_plan,
    switchback_required_blocks_or_units,
)
from increment.semantics.assignment import (
    BernoulliWindowOrder,
    IndependentBernoulliOrder,
    SwitchbackAssignment,
    SwitchbackWindow,
)
from increment.semantics.models import AnalysisPlan

PLAN = AnalysisPlan(primary=("y",))
WINDOW_CAP = "increment.power.switchback_profiles._MAX_WINDOWS"


def _assignment(treated, k, grain="unit_cycle"):
    return SwitchbackAssignment.model_validate(
        {
            "periods_per_cycle": k,
            "sequence": {
                "scheme": "fixed_count",
                "treated_periods": treated,
                "independence_unit": grain,
            },
            "window": {"washout_steps": 1, "observation_steps": 1},
        }
    )


def _pilot(units=8, cycles=28, *, treated=1, k=4, grain="unit_cycle", seed=0):
    """Untreated window totals drawn uniformly from 0..19, independent across windows."""
    shape = (cycles, units, k) if grain == "shared_block" else (units, cycles, k)
    totals = np.random.default_rng(seed).integers(0, 20, shape)
    return SwitchbackTrajectoryBaseline(
        assignment=_assignment(treated, k, grain),
        metric="y",
        control_group="C",
        treatment_group="T",
        roster=tuple(f"s{i}" for i in range(units)),
        cycles_per_unit=cycles,
        profiles=tuple(tuple(tuple(int(v) for v in row) for row in rep) for rep in totals),
    )


# The printed answer is plain words: none of the result's coded values appear in it.
CODED_VALUES = re.compile(
    r"\b(attained|not_attained|undecided|unavailable|ceiling_reached|unattained|"
    r"non_favorable_effect|effect_outside_domain|pilot_cycles|resampled_cycles|"
    r"independent_windows|search_bound|window_budget|effect_domain)\b"
)


def _printed(result):
    text = repr(result)
    assert not CODED_VALUES.search(text), text
    assert "profiles" not in text and len(text) < 1000
    return text


def _percent(value):
    return f"{100 * value:.0f}%"


def _answer_points(result):
    return [p for p in result.points if p.n == result.n]


def test_search_answer_is_attained_at_stage_two():
    # At this effect two of the three stage-2 sizes attain; the answer is the smaller.
    result = switchback_required_blocks_or_units(1.2, _pilot(), PLAN)
    assert (result.status, result.size_axis) == ("attained", "units")
    answer = _answer_points(result)
    assert answer and all(p.status == "attained" and p.attempts == 4096 for p in answer)
    assert result.power_lower is not None and result.power_lower >= 0.8
    simulated = [p for p in result.points if p.power is not None]
    assert result.n == min(p.n for p in simulated if p.status == "attained")


def test_search_bounds_cover_fresh_power():
    pilot = _pilot()
    result = switchback_required_blocks_or_units(1.0, pilot, PLAN)
    assert result.n is not None
    (fresh,) = switchback_profile_plan(
        pilot, PLAN, sizes=[result.n], effects=[1.0], repetitions=16384, seed=2026
    ).grid_points()
    power = fresh.power
    assert power is not None
    assert result.power_lower is not None and result.power_upper is not None
    assert result.power_lower <= power <= result.power_upper


def test_bracket_is_within_ten_percent_and_the_answer_at_or_above_it():
    result = switchback_required_blocks_or_units(1.0, _pilot(), PLAN)
    assert result.bracket is not None and result.n is not None
    low, high = result.bracket
    assert low is not None and low < high <= max(low + 1, math.ceil(1.1 * low))
    assert high <= result.n


def test_answer_is_within_twenty_percent_of_the_reference_crossing():
    # A dense 16,384-repetition grid on this pilot (sizes 120-198, step 2, seed 99) first reaches
    # power 0.8 at 154 stores; a doubling bracket alone would answer 192.
    result = switchback_required_blocks_or_units(0.55, _pilot(units=8, cycles=8), PLAN)
    assert result.status == "attained" and result.n is not None
    assert result.n <= 1.2 * 154


def test_small_crossing_steps_by_one_store():
    result = switchback_required_blocks_or_units(2.0, _pilot(), PLAN)
    assert result.bracket is not None and result.n is not None
    low, high = result.bracket
    assert low is not None and high == low + 1
    sizes = sorted({p.n for p in result.points if p.attempts})
    assert sizes == list(range(high, high + len(sizes))) and len(sizes) == 3


def test_no_attained_point_returns_empty_answer():
    # A negligible effect: power sits at the test's level, so stage 2 cannot resolve a target
    # equal to it at any size, though stage-1 noise can still bracket one.
    result = switchback_required_blocks_or_units(
        1e-9, _pilot(units=4, cycles=4, seed=1), PLAN, target_power=0.05, units=4
    )
    simulated = [p for p in result.points if p.power is not None]
    assert simulated, "stage 1 should bracket a size by noise alone"
    assert result.n is None
    assert all(p.status != "attained" for p in result.points)
    best = max(simulated, key=lambda p: p.power)
    assert result.status == best.status
    text = _printed(result)
    assert f"{best.cycles} cycles" in text and _percent(best.power) in text


def test_planner_sizes_an_untested_mix_from_the_smallest_size():
    # Three control periods and one per treatment arm: a mix no calibration simulated. The
    # ladder starts at two stores, the fewest the analysis can use.
    pilot = _pilot(treated={"T1": 1, "T2": 1}, k=5)
    # Far above the noise, so two stores already attain despite one degree of freedom.
    result = switchback_required_blocks_or_units(200.0, pilot, PLAN)
    assert (result.status, result.n, result.bracket) == ("attained", 2, (None, 2))


def test_ceiling_reached_reports_route_and_limit(monkeypatch):
    # 28 cycles of four windows: a cap of 2,240 windows holds at most 20 stores.
    monkeypatch.setattr(WINDOW_CAP, 2240)
    result = switchback_required_blocks_or_units(0.05, _pilot(), PLAN)
    assert (result.status, result.n) == ("ceiling_reached", None)
    assert (result.limit, result.limit_kind) == (20, "window_budget")
    assert result.route.startswith("Run a longer pilot or plan with more stores.")
    text = _printed(result)
    assert "20 units" in text and result.route in text
    # On a shared schedule more stores add no blocks, and past the window budget no simulation
    # here can hold more blocks, so the advice is a longer pilot alone. A block of four windows
    # under a cap of 400 holds at most 100 blocks, below the search's 224.
    monkeypatch.setattr(WINDOW_CAP, 400)
    shared = switchback_required_blocks_or_units(0.05, _pilot(grain="shared_block"), PLAN)
    assert (shared.status, shared.limit_kind) == ("ceiling_reached", "window_budget")
    assert shared.route.startswith("Run a longer pilot. A larger design exceeds the windows")


def test_cycles_fixed_answers_in_stores_matching_profile_grid():
    pilot = _pilot(units=8, cycles=28)
    result = switchback_required_blocks_or_units(1.0, pilot, PLAN, cycles=28)
    assert result.size_axis == "units" and result.n is not None
    (point,) = switchback_profile_plan(
        pilot, PLAN, sizes=[result.n], effects=[1.0], repetitions=16384, seed=7
    ).grid_points()
    assert result.power_lower is not None and result.power_upper is not None
    assert point.power is not None
    assert result.power_lower <= point.power <= result.power_upper


def test_fixed_stores_answer_in_cycles_per_store():
    pilot = _pilot(units=8, cycles=14)
    result = switchback_required_blocks_or_units(1.0, pilot, PLAN, units=12)
    assert (result.status, result.size_axis) == ("attained", "cycles")
    assert result.assumption == "resampled_cycles"
    assert result.n is not None and result.df == 11
    assert all(p.units == 12 and p.cycles == p.n for p in result.points)


@pytest.mark.parametrize("conversion", [False, True], ids=["trajectory", "conversion"])
def test_minimum_detectable_effect_is_the_smallest_attained_effect(conversion):
    pilot = (
        SwitchbackConversionBaseline(
            assignment=_assignment(1, 4),
            metric="y",
            control_group="C",
            treatment_group="T",
            roster=("a", "b", "c", "d"),
            cycles_per_unit=8,
            untreated_risk=0.2,
        )
        if conversion
        else _pilot()
    )
    result = switchback_minimum_detectable_effect(8 if conversion else 16, pilot, PLAN)
    assert result.status == "attained" and result.mde_abs is not None and result.mde_abs > 0
    assert result.bracket is not None
    low, high = result.bracket
    assert low is not None and 0 < low < high <= 1.1 * low and high <= result.mde_abs
    attained = [p.delta for p in result.points if p.status == "attained"]
    assert result.mde_abs == min(attained)
    assert f"smallest effect: {result.mde_abs:.3g} in y," in _printed(result)


def _window_baseline():
    return SwitchbackWindowBaseline(
        assignment=SwitchbackAssignment(
            sequence=BernoulliWindowOrder(probability_treated=0.5, independence_unit="unit_cycle"),
            window=SwitchbackWindow(washout_steps=0, observation_steps=1),
        ),
        metric="y",
        control_group="C",
        treatment_group="T",
        windows_per_unit=16,
        sd_control=1.0,
    )


def _moment_baseline():
    return SwitchbackBaseline(
        assignment=SwitchbackAssignment(
            sequence=IndependentBernoulliOrder(probability_ct=0.5),
            window=SwitchbackWindow(washout_steps=0, observation_steps=1),
        ),
        metric="y",
        control_group="C",
        treatment_group="T",
        aggregation="sum",
        estimand="retained_window_total_difference",
        cycles_per_unit=1,
        delta_ref=0.0,
        sd_a=1.0,
        sd_g=0.5,
        rho=0.0,
    )


@pytest.mark.parametrize(
    ("call", "field"),
    [
        (
            lambda: switchback_required_blocks_or_units(1.0, _pilot(), PLAN, units=8, cycles=28),
            "units/cycles",
        ),
        (
            lambda: switchback_required_blocks_or_units(
                1.0, _pilot(grain="shared_block"), PLAN, units=8
            ),
            "units",
        ),
        (
            lambda: switchback_minimum_detectable_effect(
                8, _pilot(grain="shared_block"), PLAN, cycles=8
            ),
            "cycles",
        ),
        (
            lambda: switchback_required_blocks_or_units(1.0, _window_baseline(), PLAN, cycles=8),
            "cycles",
        ),
        (
            lambda: switchback_required_blocks_or_units(1.0, _moment_baseline(), PLAN, units=8),
            "units",
        ),
        (
            lambda: switchback_minimum_detectable_effect(8, _moment_baseline(), PLAN, cycles=8),
            "cycles",
        ),
        (
            lambda: switchback_profile_plan(
                _pilot(grain="shared_block"), PLAN, sizes=[4], effects=[1.0], cycles=8
            ),
            "cycles",
        ),
    ],
    ids=[
        "both",
        "shared-units",
        "shared-mde-cycles",
        "window",
        "moment",
        "moment-mde",
        "shared-grid",
    ],
)
def test_size_axis_refusals(call, field):
    with pytest.raises(InvalidRequestError) as caught:
        call()
    assert caught.value.code == "power.switchback.size"
    assert caught.value.context["reason"] == "size_axis_unsupported"
    assert caught.value.context["field"] == field


def test_profile_plan_cycles_matches_search_point():
    pilot = _pilot(units=8, cycles=14)
    result = switchback_required_blocks_or_units(1.0, pilot, PLAN, units=12)
    assert result.n is not None
    (point,) = switchback_profile_plan(
        pilot, PLAN, sizes=[12], effects=[1.0], cycles=result.n, repetitions=16384, seed=11
    ).grid_points()
    assert (point.units, point.cycles) == (12, result.n)
    assert result.power_lower is not None and result.power_upper is not None
    assert point.power is not None
    assert result.power_lower <= point.power <= result.power_upper


def test_profile_plan_to_frame_rows():
    plan = switchback_profile_plan(
        _pilot(treated={"T1": 1, "T2": 1}),
        PLAN,
        sizes=[2, 4, 8],
        effects=[0.5, 1.0],
        repetitions=16,
    )
    frame = plan.to_frame(backend="polars")
    assert isinstance(frame, pl.DataFrame)
    assert frame.height == 2 * 3 * 2
    assert set(frame.columns) == {
        "arm",
        "units",
        "cycles",
        "effect",
        "power",
        "power_lower",
        "power_upper",
        "status",
    }
    assert set(frame["cycles"]) == {28}
    assert set(frame["units"]) == {2, 4, 8}


def test_effects_given_per_arm_are_not_reported_as_unrequested():
    pilot = _pilot(treated={"T1": 1, "T2": 1})
    result = switchback_required_blocks_or_units({"T1": 20.0, "T2": 25.0}, pilot, PLAN)
    assert (result.delta, result.delta_unavailable_reason) == (None, "given_per_arm")
    assert result.points is not None
    assert {(point.arm, point.delta) for point in result.points} == {("T1", 20.0), ("T2", 25.0)}


def test_search_result_repr_names_the_answer_and_power_not_the_pilot():
    result = switchback_required_blocks_or_units(20.0, _pilot(treated={"T1": 1, "T2": 1}), PLAN)
    text = _printed(result)
    assert result.n is not None and result.bracket is not None
    assert f"{result.n} units" in text
    for value in (result.power, result.power_lower, result.power_upper):
        assert value is not None and _percent(value) in text
    assert all(f"{end}" in text for end in result.bracket if end is not None)
