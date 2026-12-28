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
from increment._switchback_draw import (
    MULTI_ARM_PROCEDURE,
    PROCEDURE,
    draw_treated,
    draw_treated_by_arm,
)
from increment.errors import InvalidRequestError
from increment.power import switchback_schedule_refusal_probability
from increment.power.switchback_profiles import _admission, _assignments
from increment.semantics.assignment import (
    BernoulliWindowOrder,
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


def test_per_arm_fixed_count_schedule_draws_every_arm():
    assignment = SwitchbackAssignment(
        periods_per_cycle=6,
        sequence=FixedCountOrder(treated_periods={"B": 2, "C": 2}, independence_unit="unit_cycle"),
        window=SwitchbackWindow(washout_steps=0, observation_steps=1),
    )
    design = Randomized(control_group="A", allocation={"A": 1 / 3, "B": 1 / 3, "C": 1 / 3})
    schedule = draw_switchback_schedule(
        assignment, design, units=["north", "south"], cycles=2, seed=29, backend="polars"
    )
    log = nw.from_native(schedule.assignments, eager_only=True)
    assert set(log["group"].to_list()) == {"A", "B", "C"}
    for unit in ("north", "south"):
        for cycle in (0, 1):
            cell = log.filter((nw.col("unit") == unit) & (nw.col("cycle") == cycle))
            assert sorted(cell["group"].to_list()) == ["A", "A", "B", "B", "C", "C"]


def test_frame_schedule_multi_arm_draw():
    window = SwitchbackWindow(washout_steps=0, observation_steps=1)
    three_arm = SwitchbackAssignment(
        periods_per_cycle=6,
        sequence=FixedCountOrder(treated_periods={"B": 2, "C": 2}, independence_unit="unit_cycle"),
        window=window,
    )
    three_design = Randomized(control_group="A", allocation={"A": 1 / 3, "B": 1 / 3, "C": 1 / 3})
    drawn = draw_switchback_schedule(
        three_arm, three_design, units=["south", "north"], cycles=3, seed=29
    )
    assert drawn.draw_attempts is not None
    # The draw module indexes units in sorted order; its accepted attempt is the last one.
    masks = draw_treated_by_arm(
        three_arm,
        ["north", "south"],
        3,
        29,
        drawn.draw_attempts - 1,
        control="A",
        treatments=("B", "C"),
    )
    expected = {
        (unit, cycle, period): next(
            (arm for arm, mask in masks.items() if mask[row, cycle, period]), "A"
        )
        for row, unit in enumerate(("north", "south"))
        for cycle in range(3)
        for period in range(6)
    }
    assert _arms(drawn) == expected

    two_arm = SwitchbackAssignment(
        periods_per_cycle=6,
        sequence=FixedCountOrder(treated_periods=3, independence_unit="unit_cycle"),
        window=window,
    )
    two = draw_switchback_schedule(two_arm, DESIGN, units=["south", "north"], cycles=4, seed=29)
    arms = _arms(two)
    treated = np.array(
        [
            [[arms[unit, cycle, p] == "treatment" for p in range(6)] for cycle in range(4)]
            for unit in ("north", "south")
        ]
    )
    # Literal Task 2.1 pin (test_two_arm_draw_bytes_pinned), reached through the frame route.
    assert np.packbits(treated).tobytes().hex() == "38e54e54b56a"


def _pair_gaps(draws, control, arms):
    """The (arm, period) comparisons with no support, judged from the labels alone.

    ``draws`` holds one label tuple per unit-cycle. A period the pair occupies in some draw
    needs both the arm and the control in some draw there.
    """
    gaps = []
    for arm in arms:
        for period in range(len(draws[0])):
            column = {draw[period] for draw in draws}
            if column & {control, arm} and not {control, arm} <= column:
                gaps.append((arm, period))
    return gaps


def _draws_from_log(schedule) -> list[tuple[str, ...]]:
    arms = _arms(schedule)
    return [
        tuple(arms[(unit, cycle, period)] for period in range(6))
        for unit in ("north", "south")
        for cycle in (0, 1)
    ]


def _draws_from_masks(masks, control) -> list[tuple[str, ...]]:
    shape = next(iter(masks.values())).shape
    labels = np.full(shape, control, dtype=object)
    for arm, mask in masks.items():
        labels[mask] = arm
    return [tuple(row) for row in labels.reshape(-1, shape[-1]).tolist()]


def test_multi_arm_draw_redraws_until_every_pair_has_support():
    assignment = SwitchbackAssignment(
        periods_per_cycle=6,
        sequence=FixedCountOrder(treated_periods={"B": 2, "C": 2}, independence_unit="unit_cycle"),
        window=SwitchbackWindow(washout_steps=0, observation_steps=1),
    )
    design = Randomized(control_group="A", allocation={"A": 1 / 3, "B": 1 / 3, "C": 1 / 3})
    units = ["north", "south"]
    first = draw_treated_by_arm(assignment, units, 2, 29, 0, control="A", treatments=("B", "C"))
    # Attempt 0 leaves pairs without support, so the schedule must come from a later attempt.
    assert _pair_gaps(_draws_from_masks(first, "A"), "A", ("B", "C"))
    schedule = draw_switchback_schedule(assignment, design, units=units, cycles=2, seed=29)
    assert schedule.draw_attempts is not None and schedule.draw_attempts > 1
    assert _pair_gaps(_draws_from_log(schedule), "A", ("B", "C")) == []


def test_one_unit_one_cycle_multi_arm_draw_refuses_like_two_arm():
    # One draw gives each position a single arm, so no pair has support on any attempt.
    window = SwitchbackWindow(washout_steps=0, observation_steps=1)
    two_arm = SwitchbackAssignment(
        periods_per_cycle=4,
        sequence=FixedCountOrder(treated_periods=2, independence_unit="unit_cycle"),
        window=window,
    )
    three_arm = SwitchbackAssignment(
        periods_per_cycle=6,
        sequence=FixedCountOrder(treated_periods={"B": 2, "C": 2}, independence_unit="unit_cycle"),
        window=window,
    )
    two_design = Randomized(control_group="control", allocation={"control": 0.5, "treatment": 0.5})
    three_design = Randomized(control_group="A", allocation={"A": 1 / 3, "B": 1 / 3, "C": 1 / 3})
    refusals = []
    for assignment, design in ((two_arm, two_design), (three_arm, three_design)):
        with pytest.raises(InvalidRequestError) as raised:
            draw_switchback_schedule(assignment, design, units=["north"], cycles=1, seed=29)
        refusals.append(
            (raised.value.code, raised.value.context["reason"], raised.value.context["attempts"])
        )
    assert (
        refusals[0] == refusals[1] == ("source.frame.switchback.schedule", "no_supported_draw", 100)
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
    metrics = [MetricSpec(name="orders")]
    # The drawn log names its unit, cycle, period and group columns; the call names only step.
    drawn, reader = from_switchback_frame(
        _empty_frame(), step="step", metrics=metrics, schedule=schedule
    )
    reader.close()
    hand = SwitchbackObservationSchedule(
        assignments=schedule.assignments, units=("north", "south"), cycles=12
    )
    by_hand, reader = from_switchback_frame(
        _empty_frame(),
        unit="store",
        cycle="cycle",
        period="period",
        step="step",
        group="arm",
        metrics=metrics,
        identification=DESIGN,
        assignment=paired,
        schedule=hand,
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
        (
            {
                "identification": DESIGN,
                "assignment": _paired(IndependentBernoulliOrder()),
                "unit": None,
            },
            False,
            "unit",
        ),  # ... and its column names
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
    roles: dict[str, Any] = {
        "unit": "store",
        "cycle": "cycle",
        "period": "period",
        "step": "step",
        "group": "arm",
    }
    with pytest.raises(InvalidRequestError) as raised:
        from_switchback_frame(
            _empty_frame(),
            metrics=[MetricSpec(name="orders")],
            schedule=schedule,
            **(roles | changes),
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
        return baseline, _assignments(cast(Any, baseline), rng, batch, draws, 1)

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
        return draw_treated_by_arm(*args, **options)

    monkeypatch.setattr("increment._frame_switchback_schedule.draw_treated_by_arm", record)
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


def _draw_procedures(schedule) -> list[str]:
    log = nw.from_native(schedule.assignments, eager_only=True)
    return log.get_column("draw_procedure").unique().to_list()


def test_draw_switchback_schedule_writes_draw_procedure():
    window = SwitchbackWindow(washout_steps=0, observation_steps=1)
    two_arm = SwitchbackAssignment(
        periods_per_cycle=6,
        sequence=FixedCountOrder(treated_periods=3, independence_unit="unit_cycle"),
        window=window,
    )
    two = draw_switchback_schedule(two_arm, DESIGN, units=["north", "south"], cycles=2, seed=29)
    assert _draw_procedures(two) == [PROCEDURE]

    three_arm = SwitchbackAssignment(
        periods_per_cycle=6,
        sequence=FixedCountOrder(treated_periods={"B": 2, "C": 2}, independence_unit="unit_cycle"),
        window=window,
    )
    design = Randomized(control_group="A", allocation={"A": 1 / 3, "B": 1 / 3, "C": 1 / 3})
    three = draw_switchback_schedule(three_arm, design, units=["north", "south"], cycles=2, seed=29)
    assert _draw_procedures(three) == [MULTI_ARM_PROCEDURE]


def test_one_treatment_mapping_mask_matches_scalar_draw():
    window = SwitchbackWindow(washout_steps=0, observation_steps=1)
    mapped = SwitchbackAssignment(
        periods_per_cycle=6,
        sequence=FixedCountOrder(treated_periods={"B": 2}, independence_unit="unit_cycle"),
        window=window,
    )
    scalar = SwitchbackAssignment(
        periods_per_cycle=6,
        sequence=FixedCountOrder(treated_periods=2, independence_unit="unit_cycle"),
        window=window,
    )
    units = ["north", "south"]
    mapped_treated = draw_treated_by_arm(mapped, units, 4, 1, 0, control="A", treatments=["B"])["B"]
    scalar_treated = draw_treated(scalar, units, 4, 1, 0)

    assert mapped_treated.sum() == scalar_treated.sum()
    assert np.array_equal(mapped_treated, scalar_treated)


def test_window_mapping_draw_returns_the_multi_arm_window_procedure():
    assignment = SwitchbackAssignment(
        periods_per_cycle=1,
        sequence=BernoulliWindowOrder(
            probability_treated={"B": 0.3, "C": 0.3}, independence_unit="unit_cycle"
        ),
        window=SwitchbackWindow(washout_steps=0, observation_steps=1),
    )
    design = Randomized(control_group="A", allocation={"A": 0.4, "B": 0.3, "C": 0.3})
    schedule = draw_switchback_schedule(
        assignment, design, units=["north", "south"], cycles=4, seed=29, backend="polars"
    )
    assert _draw_procedures(schedule) == ["increment.switchback.multi_arm_window.v1"]


def test_one_key_window_mapping_refuses_on_the_draw_route():
    assignment = SwitchbackAssignment(
        periods_per_cycle=1,
        sequence=BernoulliWindowOrder(
            probability_treated={"B": 0.3}, independence_unit="unit_cycle"
        ),
        window=SwitchbackWindow(washout_steps=0, observation_steps=1),
    )
    design = Randomized(control_group="A", allocation={"A": 0.7, "B": 0.3})
    with pytest.raises(InvalidRequestError) as caught:
        draw_switchback_schedule(
            assignment, design, units=["north", "south"], cycles=4, seed=29, backend="polars"
        )
    assert caught.value.code == "source.frame.switchback.identification"


def _window_grid_from_masks(masks, control):
    """Window labels per unit, read from each arm's boolean mask."""
    shape = next(iter(masks.values())).shape
    labels = np.full(shape, control, dtype=object)
    for arm, mask in masks.items():
        labels[mask] = arm
    return {
        unit: [labels[index, cycle, 0] for cycle in range(shape[1])]
        for index, unit in enumerate(("north", "south"))
    }


def _window_grid_from_log(schedule):
    arms = _arms(schedule)
    return {unit: [arms[(unit, cycle, 0)] for cycle in range(5)] for unit in ("north", "south")}


def _arms_without_a_kept_unit(grid, control, arms):
    """The arms that no unit holds at two windows on both sides of the control."""
    return [
        arm
        for arm in arms
        if not any(row.count(arm) >= 2 and row.count(control) >= 2 for row in grid.values())
    ]


def test_window_draw_redraws_until_every_arm_keeps_a_series():
    assignment = SwitchbackAssignment(
        periods_per_cycle=1,
        sequence=BernoulliWindowOrder(
            probability_treated={"B": 0.3, "C": 0.3}, independence_unit="unit_cycle"
        ),
        window=SwitchbackWindow(washout_steps=0, observation_steps=1),
    )
    design = Randomized(control_group="A", allocation={"A": 0.4, "B": 0.3, "C": 0.3})
    units = ["north", "south"]
    first = draw_treated_by_arm(assignment, units, 5, 29, 0, control="A", treatments=("B", "C"))
    # Attempt 0 leaves B with no unit at two windows on both sides, so a later attempt is drawn.
    assert _arms_without_a_kept_unit(_window_grid_from_masks(first, "A"), "A", ("B", "C"))
    schedule = draw_switchback_schedule(assignment, design, units=units, cycles=5, seed=29)
    assert schedule.draw_attempts is not None and schedule.draw_attempts > 1
    assert _arms_without_a_kept_unit(_window_grid_from_log(schedule), "A", ("B", "C")) == []


def test_window_admission_keeps_an_arm_thin_for_every_unit():
    assignment = SwitchbackAssignment(
        periods_per_cycle=1,
        sequence=BernoulliWindowOrder(
            probability_treated={"B": 0.3, "C": 0.3}, independence_unit="unit_cycle"
        ),
        window=SwitchbackWindow(washout_steps=0, observation_steps=1),
    )
    treated = {"B": np.zeros((2, 5, 1), dtype=bool), "C": np.zeros((2, 5, 1), dtype=bool)}
    treated["B"][:, 0, 0] = True
    treated["C"][:, 1:3, 0] = True
    schedule = SimpleNamespace(units=("north", "south"), treated_by_arm=treated)
    diagnostic = admit_switchback_assignment(schedule, assignment, range(5), "A", None)
    assert diagnostic.n_units == 2
    assert diagnostic.per_arm_treatment_probability == {"B": 0.3, "C": 0.3}
