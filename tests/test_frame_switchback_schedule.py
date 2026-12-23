"""Drawn switchback schedules: reproducibility, refusals, and the builder hand-off."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any, cast
from zoneinfo import ZoneInfo

import narwhals as nw
import numpy as np
import polars as pl
import pytest

from increment import (
    MetricSpec,
    Randomized,
    SwitchbackObservationSchedule,
    draw_switchback_schedule,
    from_switchback_frame,
)
from increment._frame_validation import SwitchbackSchedule
from increment._switchback_draw import draw_treated
from increment.errors import InvalidRequestError
from increment.power import switchback_schedule_refusal_probability
from increment.power.switchback_profiles import _admission, _assignments
from increment.semantics.assignment import (
    FixedCountOrder,
    IndependentBernoulliOrder,
    SharedScheduleOrder,
    SwitchbackAssignment,
    SwitchbackCalendar,
    SwitchbackWindow,
)
from increment.switchback import (
    _stand_in_omitted_roles,
    admit_switchback_assignment,
)

DESIGN = Randomized(control_group="control", allocation={"control": 0.5, "treatment": 0.5})


def _paired(sequence, calendar=None):
    return SwitchbackAssignment(
        sequence=sequence,
        window=SwitchbackWindow(washout_steps=0, observation_steps=1),
        calendar=calendar,
    )


def _arms(schedule):
    log = nw.from_native(schedule.assignments, eager_only=True)
    return {
        (u, c, p): g for u, c, p, g in log.select("unit", "cycle", "period", "group").iter_rows()
    }


def _empty_frame():
    schema = {
        "store": pl.String,
        "cycle": pl.Int64,
        "period": pl.Int64,
        "step": pl.Int64,
        "orders": pl.Int64,
    }
    return pl.DataFrame(schema=schema)


def test_redraw_count_is_reported_when_the_first_attempt_fails_the_check():
    # Attempt 0 draws CT in all 3 blocks (shared schedules need both orders); attempt 1 draws CT, TC, CT.
    schedule = draw_switchback_schedule(
        _paired(SharedScheduleOrder(probability_ct=0.8)),
        DESIGN,
        units=["north", "south"],
        cycles=3,
        seed=29,
        backend="polars",
    )
    assert schedule.draw_attempts == 2
    arms = _arms(schedule)
    assert [arms["south", c, 0] for c in range(3)] == ["control", "treatment", "control"]


def test_roster_order_does_not_change_the_log():
    a = draw_switchback_schedule(
        _paired(IndependentBernoulliOrder()), DESIGN, units=["north", "south"], cycles=3, seed=29
    )
    b = draw_switchback_schedule(
        _paired(IndependentBernoulliOrder()), DESIGN, units=["south", "north"], cycles=3, seed=29
    )
    assert _arms(a) == _arms(b)


def test_adding_a_unit_keeps_other_units_draws():
    two = _arms(
        draw_switchback_schedule(
            _paired(IndependentBernoulliOrder()),
            DESIGN,
            units=["north", "south"],
            cycles=3,
            seed=29,
        )
    )
    three = _arms(
        draw_switchback_schedule(
            _paired(IndependentBernoulliOrder()),
            DESIGN,
            units=["north", "south", "west"],
            cycles=3,
            seed=29,
        )
    )
    assert {k: v for k, v in three.items() if k[0] != "west"} == two
    # north: TC, CT, TC, as pinned by the hand-computed draw vectors
    assert [two["north", c, 0] for c in range(3)] == ["treatment", "control", "treatment"]


def test_a_design_no_draw_can_support_refuses_after_the_attempt_limit():
    # Three shared blocks leave at most three control positions of five: every attempt fails support.
    assignment = SwitchbackAssignment(
        periods_per_cycle=5,
        sequence=FixedCountOrder(treated_periods=4, independence_unit="shared_block"),
        window=SwitchbackWindow(washout_steps=0, observation_steps=1),
    )
    design = Randomized(control_group="control", allocation={"control": 0.2, "treatment": 0.8})
    with pytest.raises(InvalidRequestError) as raised:
        draw_switchback_schedule(assignment, design, units=["north"], cycles=3, seed=29)
    assert (raised.value.code, raised.value.context["reason"]) == (
        "source.frame.switchback.schedule",
        "no_supported_draw",
    )
    assert raised.value.context["attempts"] == 100
    assert raised.value.context["route"] == (
        "add cycles or units; switchback_schedule_refusal_probability estimates the redraw rate"
    )


def test_per_arm_fixed_count_schedule_refuses_to_draw():
    assignment = SwitchbackAssignment(
        periods_per_cycle=6,
        sequence=FixedCountOrder(treated_periods={"B": 2, "C": 2}, independence_unit="unit_cycle"),
        window=SwitchbackWindow(washout_steps=0, observation_steps=1),
    )
    design = Randomized(control_group="A")
    with pytest.raises(InvalidRequestError) as raised:
        draw_switchback_schedule(assignment, design, units=["north", "south"], cycles=2, seed=29)
    assert (raised.value.code, raised.value.context["reason"]) == (
        "source.frame.switchback.assignment",
        "no_schedule_draw",
    )


def test_drawn_log_period_bounds_are_elapsed_time():
    la = ZoneInfo("America/Los_Angeles")
    calendar = SwitchbackCalendar(start=datetime(2026, 3, 7, tzinfo=la), step=timedelta(days=1))
    schedule = draw_switchback_schedule(
        _paired(IndependentBernoulliOrder(), calendar),
        DESIGN,
        units=["north", "south"],
        cycles=2,
        seed=29,
        backend="polars",
    )
    log = nw.from_native(schedule.assignments, eager_only=True).filter(
        (nw.col("unit") == "north") & (nw.col("cycle") == 1) & (nw.col("period") == 0)
    )
    assert log["period_start"].to_list() == [datetime(2026, 3, 9, 8, tzinfo=UTC)]  # 01:00 PDT
    assert log["period_end"].to_list() == [datetime(2026, 3, 10, 8, tzinfo=UTC)]


def test_drawn_schedule_passes_the_builder_before_any_outcome():
    schedule = draw_switchback_schedule(
        _paired(IndependentBernoulliOrder()),
        DESIGN,
        units=["north", "south"],
        cycles=12,
        seed=29,
        unit="store",
        group="arm",
        backend="polars",
    )
    _, reader = from_switchback_frame(
        _empty_frame(),
        unit="store",
        cycle="cycle",
        period="period",
        step="step",
        group="arm",
        metrics=[MetricSpec(name="orders")],
        identification=DESIGN,
        assignment=_paired(IndependentBernoulliOrder()),
        schedule=schedule,
    )
    reader.close()


def test_drawn_schedule_alone_is_enough_to_call_the_builder():
    paired = _paired(IndependentBernoulliOrder())
    schedule = draw_switchback_schedule(
        paired,
        DESIGN,
        units=["north", "south"],
        cycles=12,
        seed=29,
        unit="store",
        group="arm",
        backend="polars",
    )
    roles: dict[str, Any] = {
        "unit": "store",
        "cycle": "cycle",
        "period": "period",
        "step": "step",
        "group": "arm",
        "metrics": [MetricSpec(name="orders")],
    }
    drawn, reader = from_switchback_frame(_empty_frame(), **roles, schedule=schedule)
    reader.close()
    hand = SwitchbackObservationSchedule(
        assignments=schedule.assignments, units=("north", "south"), cycles=12
    )
    by_hand, reader = from_switchback_frame(
        _empty_frame(), **roles, identification=DESIGN, assignment=paired, schedule=hand
    )
    reader.close()
    assert drawn.to_json() == by_hand.to_json()  # draw-time fields never enter the hash


@pytest.mark.parametrize(
    ("changes", "drawn", "field"),
    [
        (
            {"assignment": _paired(IndependentBernoulliOrder(probability_ct=0.8))},
            True,
            "assignment",
        ),
        (
            {
                "identification": Randomized(
                    control_group="ctl", allocation={"ctl": 0.5, "trt": 0.5}
                )
            },
            True,
            "identification",
        ),
        (
            {"identification": DESIGN},
            False,
            "assignment",
        ),  # a log built by hand still needs the assignment
    ],
)
def test_declaration_other_than_the_drawn_one_refuses(changes, drawn, field):
    schedule = draw_switchback_schedule(
        _paired(IndependentBernoulliOrder()),
        DESIGN,
        units=["north", "south"],
        cycles=12,
        seed=29,
        unit="store",
        group="arm",
        backend="polars",
    )
    if not drawn:
        schedule = SwitchbackObservationSchedule(
            assignments=schedule.assignments, units=("north", "south"), cycles=12
        )
    with pytest.raises(InvalidRequestError) as raised:
        from_switchback_frame(
            _empty_frame(),
            unit="store",
            cycle="cycle",
            period="period",
            step="step",
            group="arm",
            metrics=[MetricSpec(name="orders")],
            schedule=schedule,
            **changes,
        )
    assert (raised.value.code, raised.value.context["field"]) == (
        "source.frame.switchback.observation_design",
        field,
    )


@pytest.mark.slow
@pytest.mark.parameter_recovery
def test_draw_and_planner_realize_the_same_law():
    # n = 4,000 draws per realization: seeds 0..3999, one unit, attempt 0. Two independent estimates of
    # one probability p differ by more than 5·sqrt(2p(1-p)/n) with probability below 6e-7 per comparison.
    n, rng = 4000, np.random.default_rng(29)

    def tol(p):
        return 5 * math.sqrt(2 * p * (1 - p) / n)

    def planner(assignment, *, grain="unit", draws=n, batch=1):
        baseline = SimpleNamespace(assignment=assignment, cycles_per_unit=1, planning_grain=grain)
        # batch x draws x 1 x K
        return baseline, _assignments(cast(Any, baseline), rng, batch, draws)

    def admitted(treated, assignment):
        try:
            admit_switchback_assignment(
                SwitchbackSchedule(("u",), {"treatment": treated}),
                assignment,
                range(treated.shape[1]),
                "control",
                "treatment",
            )
        except InvalidRequestError as error:
            assert error.code == "source.frame.switchback.schedule"
            return False
        return True

    paired = _paired(IndependentBernoulliOrder(probability_ct=0.3))  # control-first share 0.3
    drawn = np.mean(
        [not draw_treated(paired, ("u",), 1, seed=s, attempt=0)[0, 0, 0] for s in range(n)]
    )
    _, z = planner(paired)
    assert abs(drawn - z[..., 1].mean()) <= tol(0.3)

    fixed = SwitchbackAssignment(
        periods_per_cycle=5,
        sequence=FixedCountOrder(treated_periods=2, independence_unit="unit_cycle"),
        window=SwitchbackWindow(washout_steps=0, observation_steps=1),
    )  # each position 2/5
    drawn = np.mean(
        [draw_treated(fixed, ("u",), 1, seed=s, attempt=0)[0, 0] for s in range(n)], axis=0
    )
    _, z = planner(fixed)
    assert np.all(np.abs(drawn - z.reshape(-1, 5).mean(axis=0)) <= tol(0.4))

    shared = _paired(SharedScheduleOrder(probability_ct=0.5))  # three blocks; redraw rate
    p = switchback_schedule_refusal_probability(shared, 3)
    drawn = np.mean(
        [not admitted(draw_treated(shared, ("u",), 3, seed=s, attempt=0), shared) for s in range(n)]
    )
    baseline, z = planner(shared, grain="shared_block", draws=3, batch=n)
    assert abs(drawn - np.mean(~_admission(baseline, z))) <= tol(p)


@pytest.mark.parametrize(
    ("kwargs", "field"),
    [
        ({"seed": True}, "seed"),
        ({"seed": -1}, "seed"),
        ({"seed": 2**63}, "seed"),
        ({"group": "period_start", "calendar": True}, "columns"),
        ({"group": "draw_seed"}, "columns"),
        ({"unit": None}, "columns"),
        ({"cycle": 1}, "columns"),
        ({"period": ""}, "columns"),
        ({"group": None}, "columns"),
    ],
)
def test_invalid_draw_inputs_refuse_before_drawing(kwargs, field, monkeypatch):
    kwargs = dict(kwargs)
    drawn: list[tuple] = []

    def record(*args, **options):
        drawn.append(args)
        return draw_treated(*args, **options)

    monkeypatch.setattr("increment._frame_switchback_schedule.draw_treated", record)
    calendar = None
    if kwargs.pop("calendar", False):
        calendar = SwitchbackCalendar(
            start=datetime(2026, 3, 7, tzinfo=UTC), step=timedelta(days=1)
        )
    arguments: dict[str, Any] = {"seed": 29, **kwargs}
    with pytest.raises(InvalidRequestError) as raised:
        draw_switchback_schedule(
            _paired(IndependentBernoulliOrder(), calendar),
            DESIGN,
            units=["north", "south"],
            cycles=2,
            **arguments,
        )
    assert (raised.value.code, raised.value.context["field"]) == (
        "source.frame.switchback.observation_design",
        field,
    )
    assert drawn == []


def test_numpy_integer_seed_is_stored_as_int():
    numpy_seed: Any = np.int64(29)
    arguments: dict[str, Any] = {"units": ["north", "south"], "cycles": 3}
    numpy_drawn = draw_switchback_schedule(
        _paired(IndependentBernoulliOrder()), DESIGN, seed=numpy_seed, **arguments
    )
    int_drawn = draw_switchback_schedule(
        _paired(IndependentBernoulliOrder()), DESIGN, seed=29, **arguments
    )
    numpy_log = nw.from_native(numpy_drawn.assignments, eager_only=True)
    int_log = nw.from_native(int_drawn.assignments, eager_only=True)
    assert type(numpy_drawn.seed) is int
    assert numpy_drawn.seed == 29
    assert set(numpy_log["draw_seed"].to_list()) == {29}
    assert numpy_log["group"].to_list() == int_log["group"].to_list()


def test_allocation_must_match_the_law():
    assignment = SwitchbackAssignment(
        periods_per_cycle=5,
        sequence=FixedCountOrder(treated_periods=4, independence_unit="shared_block"),
        window=SwitchbackWindow(washout_steps=0, observation_steps=1),
    )
    with pytest.raises(InvalidRequestError) as raised:
        draw_switchback_schedule(assignment, DESIGN, units=["north"], cycles=48, seed=29)
    assert raised.value.code == "source.frame.switchback.identification"


def test_stand_in_replace_keeps_draw_fields():
    schedule = draw_switchback_schedule(
        _paired(SharedScheduleOrder(probability_ct=0.8)),
        DESIGN,
        units=["north", "south"],
        cycles=3,
        seed=29,
        backend="polars",
    )
    _, stand_in, _, _, _ = _stand_in_omitted_roles(
        _empty_frame(), schedule=schedule, forecasts=None, period=None, step="step", declared=[]
    )
    assert stand_in is not None
    assert stand_in.draw_attempts == schedule.draw_attempts
    assert stand_in.seed == schedule.seed
    assert stand_in.procedure == schedule.procedure
    assert stand_in.assignment is schedule.assignment
    assert stand_in.identification is schedule.identification


def test_drawn_period_spans_washout_observation_and_burnout():
    # (1 washout + 1 observation + 1 burn-out) x 30 minutes = 90 minutes per period.
    calendar = SwitchbackCalendar(
        start=datetime(2026, 3, 2, 8, tzinfo=UTC), step=timedelta(minutes=30)
    )
    assignment = SwitchbackAssignment(
        sequence=IndependentBernoulliOrder(),
        calendar=calendar,
        window=SwitchbackWindow(washout_steps=1, observation_steps=1, burnout_steps=1),
    )
    log = nw.from_native(
        draw_switchback_schedule(
            assignment, DESIGN, units=["north", "south"], cycles=2, seed=29, backend="polars"
        ).assignments,
        eager_only=True,
    )
    assert set((log["period_end"] - log["period_start"]).to_list()) == {timedelta(minutes=90)}
    # Cycle 1, period 0 starts (1 * 2 + 0) * 3 steps = 3 hours after the start.
    row = log.filter((nw.col("unit") == "north") & (nw.col("cycle") == 1) & (nw.col("period") == 0))
    assert row["period_start"].to_list() == [datetime(2026, 3, 2, 11, tzinfo=UTC)]
