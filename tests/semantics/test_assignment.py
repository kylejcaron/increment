import json
from datetime import UTC, datetime, timedelta
from typing import Literal
from zoneinfo import ZoneInfo

import pytest
from pydantic import TypeAdapter, ValidationError

from increment._switchback_refusals import refuse_switchback_calendar
from increment.errors import InvalidRequestError
from increment.estimators import ParallelStudyEnvelope, SwitchbackStudyEnvelope
from increment.semantics.assignment import (
    Assignment,
    FixedCountOrder,
    IndependentBernoulliOrder,
    ParallelAssignment,
    SharedScheduleOrder,
    SwitchbackAssignment,
    SwitchbackCalendar,
    SwitchbackWindow,
    switchback_calendar_bounds,
)
from increment.semantics.design import Randomized


def test_assignment_union_dispatches_orthogonal_models():
    parallel = TypeAdapter(Assignment).validate_python({"kind": "parallel"})
    switchback = TypeAdapter(Assignment).validate_python(
        {
            "kind": "switchback",
            "sequence": {"scheme": "independent_bernoulli_order"},
            "window": {"washout_steps": 1, "observation_steps": 2},
        }
    )
    assert isinstance(parallel, ParallelAssignment)
    assert isinstance(switchback, SwitchbackAssignment)
    assert isinstance(switchback.sequence, IndependentBernoulliOrder)
    assert switchback.sequence.probability_ct == 0.5


def test_switchback_sequence_dispatches_shared_schedule_order():
    """The sequence union's ``scheme`` discriminator resolves a declared
    shared schedule to ``SharedScheduleOrder``, not the independent scheme."""
    switchback = TypeAdapter(Assignment).validate_python(
        {
            "kind": "switchback",
            "sequence": {"scheme": "shared_schedule", "probability_ct": 0.6},
            "window": {"washout_steps": 1, "observation_steps": 2},
        }
    )
    assert isinstance(switchback, SwitchbackAssignment)
    assert isinstance(switchback.sequence, SharedScheduleOrder)
    assert switchback.sequence.probability_ct == 0.6
    assert switchback.sequence.independence_unit == "shared_block"


def test_switchback_assignment_rejects_sequence_and_window_violations():
    for build in (
        lambda: IndependentBernoulliOrder(probability_ct=0.0),
        lambda: IndependentBernoulliOrder(probability_ct=1.0),
        lambda: SharedScheduleOrder(probability_ct=0.0),
        lambda: SharedScheduleOrder(probability_ct=1.0),
        lambda: SwitchbackWindow(washout_steps=-1, observation_steps=1),
        lambda: SwitchbackWindow(washout_steps=0, observation_steps=0),
        lambda: SwitchbackAssignment(
            periods_per_cycle=3,
            sequence=IndependentBernoulliOrder(),
            window=SwitchbackWindow(washout_steps=0, observation_steps=1),
        ),
    ):
        with pytest.raises(InvalidRequestError) as raised:
            build()
        assert raised.value.code.startswith("model.field.")


def test_parallel_envelope_keeps_identification_separate_from_assignment():
    envelope = ParallelStudyEnvelope(identification=Randomized(control_group="control"))
    assert envelope.assignment == ParallelAssignment()
    assert envelope.identification.control_group == "control"
    with pytest.raises(ValidationError):
        envelope.assignment = ParallelAssignment()  # ty: ignore[invalid-assignment]
    with pytest.raises(InvalidRequestError) as raised:
        ParallelStudyEnvelope(
            identification=Randomized(control_group="control"),
            typo=True,  # ty: ignore[unknown-argument]
        )
    assert raised.value.code == "model.field.unknown"


def test_switchback_envelope_requires_one_treatment_arm_and_randomized_identification():
    envelope = SwitchbackStudyEnvelope(
        identification=Randomized(
            control_group="control", allocation={"control": 0.5, "treatment": 0.5}
        ),
        assignment=SwitchbackAssignment(
            sequence=IndependentBernoulliOrder(),
            window=SwitchbackWindow(washout_steps=1, observation_steps=2),
        ),
    )
    with pytest.raises(InvalidRequestError) as exc_info:
        SwitchbackStudyEnvelope(
            identification=Randomized(control_group="control"),
            assignment=envelope.assignment,
        )
    assert exc_info.value.code == "facade.study.switchback_study.identification_allocation_exactly"
    with pytest.raises(InvalidRequestError) as raised:
        SwitchbackStudyEnvelope.model_validate(
            {
                "kind": "switchback",
                "identification": {
                    "mechanism": "observational",
                    "control_group": "control",
                    "adjustment": {"covariates": ["x"]},
                },
                "assignment": envelope.assignment.model_dump(),
            }
        )
    assert raised.value.code == "model.field.literal"
    assert raised.value.context["loc"] == ("identification", "mechanism")
    with pytest.raises(InvalidRequestError) as exc_info:
        SwitchbackStudyEnvelope(
            identification=Randomized(
                control_group="control", allocation={"control": 0.5, "a": 0.25, "b": 0.25}
            ),
            assignment=envelope.assignment,
        )
    assert exc_info.value.code == "facade.study.switchback_study.identification_exactly_one"


@pytest.mark.parametrize(
    "allocation",
    [
        {"control": 0.9, "treatment": 0.1},
        {"control": 0.4, "treatment": 0.4},
        {"control": 0.5, "treatment": 0.5000001},
    ],
)
def test_switchback_allocation_refuses_identically_at_envelope_and_panel(allocation):
    """One hazard, one code and one context, whichever ingress meets it first."""
    from increment.switchback import from_switchback_panel

    assignment = SwitchbackAssignment(
        sequence=IndependentBernoulliOrder(),
        window=SwitchbackWindow(washout_steps=1, observation_steps=2),
    )
    identification = Randomized(control_group="control", allocation=allocation)
    with pytest.raises(InvalidRequestError) as envelope:
        SwitchbackStudyEnvelope(identification=identification, assignment=assignment)
    with pytest.raises(InvalidRequestError) as panel:
        from_switchback_panel(
            object(),  # ty: ignore[invalid-argument-type]
            unit="unit",
            cycle="cycle",
            period="period",
            step="step",
            group="group",
            metrics={"outcome": "mean"},
            identification=identification,
            assignment=assignment,
        )
    assert envelope.value.code == panel.value.code == "source.frame.switchback.identification"
    assert envelope.value.context == panel.value.context
    assert envelope.value.context["allocation"] == allocation


def test_switchback_window_rejects_bool_steps():
    """bool is an int subclass in Python; washout/observation steps must
    never silently become 1/0 from True/False."""
    with pytest.raises(InvalidRequestError) as exc_info:
        SwitchbackWindow(washout_steps=True, observation_steps=1)
    assert exc_info.value.code == "definition.assignment.reject_bool"
    with pytest.raises(InvalidRequestError) as exc_info:
        SwitchbackWindow(washout_steps=0, observation_steps=True)
    assert exc_info.value.code == "definition.assignment.reject_bool"


@pytest.mark.parametrize("order", [0, 1, 2])
@pytest.mark.parametrize(
    "sequence",
    [IndependentBernoulliOrder(probability_ct=0.5), SharedScheduleOrder(probability_ct=0.5)],
)
def test_switchback_window_accepts_carryover_orders_zero_one_two_under_both_laws(order, sequence):
    """Orders 0/1/2 construct under both the independent and shared laws
    whenever enough observation steps remain past the declared order."""
    window = SwitchbackWindow(washout_steps=1, observation_steps=order + 1, carryover_order=order)
    assignment = SwitchbackAssignment(sequence=sequence, window=window)
    assert assignment.window.carryover_order == order
    # Retained length is observation_steps - carryover_order, and must stay
    # nonempty for every order this construction accepts.
    assert assignment.window.observation_steps - assignment.window.carryover_order >= 1


def test_switchback_window_rejects_bool_carryover_order():
    with pytest.raises(InvalidRequestError) as exc_info:
        SwitchbackWindow(washout_steps=0, observation_steps=2, carryover_order=True)
    assert exc_info.value.code == "definition.assignment.reject_bool"


def test_switchback_window_rejects_nonintegral_carryover_order():
    with pytest.raises(InvalidRequestError) as exc_info:
        SwitchbackWindow(washout_steps=0, observation_steps=2, carryover_order=1.5)
    assert exc_info.value.code == "definition.assignment.carryover_order_type"


def test_switchback_window_rejects_negative_carryover_order():
    with pytest.raises(InvalidRequestError) as exc_info:
        SwitchbackWindow(washout_steps=0, observation_steps=2, carryover_order=-1)
    assert exc_info.value.code == "definition.assignment.carryover_order_range"


def test_switchback_window_rejects_carryover_order_at_or_past_observation_steps():
    """An order at or past observation_steps would empty the retained
    window entirely; both boundaries are refused with the same coded range
    error naming the offending order and observation_steps."""
    with pytest.raises(InvalidRequestError) as exc_info:
        SwitchbackWindow(washout_steps=0, observation_steps=2, carryover_order=2)
    assert exc_info.value.code == "definition.assignment.carryover_order_range"
    assert exc_info.value.context["carryover_order"] == 2
    assert exc_info.value.context["observation_steps"] == 2
    with pytest.raises(InvalidRequestError) as raised:
        SwitchbackWindow(washout_steps=0, observation_steps=2, carryover_order=3)
    assert raised.value.code == "definition.assignment.carryover_order_range"


def test_switchback_window_default_carryover_order_is_zero():
    window = SwitchbackWindow(washout_steps=1, observation_steps=2)
    assert window.carryover_order == 0


def _paired(calendar: SwitchbackCalendar | None = None) -> SwitchbackAssignment:
    return SwitchbackAssignment(
        sequence=IndependentBernoulliOrder(),
        window=SwitchbackWindow(washout_steps=1, observation_steps=2),
        calendar=calendar,
    )


def test_assignment_without_calendar_keeps_its_canonical_json():
    # Literal captured at 63bbb165; the hash of every existing switchback depends on it.
    assert _paired().model_dump_json() == (
        '{"kind":"switchback","periods_per_cycle":2,"sequence":{"scheme":"independent_bernoulli_order",'
        '"probability_ct":0.5,"independence_unit":"unit_cycle"},"window":{"washout_steps":1,'
        '"observation_steps":2,"carryover_order":0}}'
    )


def test_two_spellings_of_one_start_instant_are_one_calendar():
    local = SwitchbackCalendar(
        start=datetime(2026, 3, 2, tzinfo=ZoneInfo("America/Los_Angeles")), step=timedelta(hours=1)
    )
    utc = SwitchbackCalendar(
        start=datetime(2026, 3, 2, 8, tzinfo=UTC), step=timedelta(seconds=3600)
    )
    assert local == utc
    assert local.model_dump(mode="json") == {"start": "2026-03-02T08:00:00Z", "step": "PT3600S"}


def test_calendar_reads_yaml_spellings_and_round_trips():
    calendar = SwitchbackCalendar.model_validate(
        {"start": "2026-03-02T00:00:00-08:00", "step": "P1D"}
    )
    assert (calendar.start, calendar.step) == (
        datetime(2026, 3, 2, 8, tzinfo=UTC),
        timedelta(days=1),
    )
    assert SwitchbackCalendar.model_validate(calendar.model_dump(mode="json")) == calendar
    half = SwitchbackCalendar(
        start=datetime(2026, 3, 2, tzinfo=UTC), step=timedelta(milliseconds=500)
    )
    assert half.model_dump(mode="json")["step"] == "PT0.5S"


@pytest.mark.parametrize(
    ("start", "step", "reason"),
    [
        (datetime(2026, 3, 2), timedelta(hours=1), "naive_start"),
        ("2026-03-02", timedelta(hours=1), "naive_start"),
        (datetime(2026, 3, 2, tzinfo=UTC), timedelta(0), "nonpositive_step"),
        (datetime(2026, 3, 2, tzinfo=UTC), -timedelta(hours=1), "nonpositive_step"),
        (0, timedelta(hours=1), "numeric_start"),
        ("1700000000.5", timedelta(hours=1), "numeric_start"),
        (datetime(2026, 3, 2, tzinfo=UTC), 30, "numeric_step"),
    ],
)
def test_invalid_calendar_refuses_with_one_code(start, step, reason):
    with pytest.raises(InvalidRequestError) as raised:
        SwitchbackCalendar(start=start, step=step)
    assert (raised.value.code, raised.value.context["reason"]) == (
        "definition.assignment.calendar",
        reason,
    )


def test_calendar_bounds_span_cycles_periods_and_steps():
    # 2 cycles x 2 periods x (1 washout + 2 observation) steps x 1 hour = 12 hours.
    calendar = SwitchbackCalendar(
        start=datetime(2026, 3, 2, 8, tzinfo=UTC), step=timedelta(hours=1)
    )
    assert switchback_calendar_bounds(_paired(calendar), 2) == (
        datetime(2026, 3, 2, 8, tzinfo=UTC),
        datetime(2026, 3, 2, 20, tzinfo=UTC),
    )


def test_horizon_past_the_last_representable_instant_refuses():
    calendar = SwitchbackCalendar(start=datetime(9999, 12, 1, tzinfo=UTC), step=timedelta(days=1))
    with pytest.raises(InvalidRequestError) as raised:
        switchback_calendar_bounds(_paired(calendar), 100)
    assert (raised.value.code, raised.value.context["field"]) == (
        "source.frame.switchback.observation_design",
        "cycles",
    )


def test_calendar_refusal_writes_horizon_bounds_as_utc_instants():
    with pytest.raises(InvalidRequestError) as raised:
        refuse_switchback_calendar(
            "no_events_in_horizon",
            horizon_start=datetime(2026, 3, 2, 8, tzinfo=ZoneInfo("America/Los_Angeles")),
            horizon_end=datetime(2026, 3, 2, 20, tzinfo=UTC),
            events_before_start=0,
            events_after_end=3,
        )
    assert raised.value.context["horizon_start"] == "2026-03-02T16:00:00Z"
    assert raised.value.context["horizon_end"] == "2026-03-02T20:00:00Z"


def test_assignment_with_calendar_round_trips_through_json():
    calendar = SwitchbackCalendar(
        start=datetime(2026, 3, 2, 8, tzinfo=UTC), step=timedelta(minutes=30)
    )
    assignment = _paired(calendar)
    text = assignment.model_dump_json()
    assert json.loads(text)["calendar"] == {"start": "2026-03-02T08:00:00Z", "step": "PT1800S"}
    assert SwitchbackAssignment.model_validate_json(text) == assignment


def test_burnout_is_omitted_at_zero_and_recorded_otherwise():
    assert (
        "burnout_steps" not in SwitchbackWindow(washout_steps=1, observation_steps=2).model_dump()
    )
    burned = SwitchbackWindow(washout_steps=1, observation_steps=2, burnout_steps=1)
    assert burned.model_dump()["burnout_steps"] == 1
    assert burned.steps_per_period == 4


def test_boolean_burnout_refuses():
    with pytest.raises(InvalidRequestError) as exc_info:
        SwitchbackWindow(washout_steps=1, observation_steps=2, burnout_steps=True)
    assert exc_info.value.code == "definition.assignment.reject_bool"


_BASE_TWO_ARM_DUMP = {
    "kind": "switchback",
    "periods_per_cycle": 4,
    "sequence": {"independence_unit": "unit_cycle", "scheme": "fixed_count", "treated_periods": 2},
    "window": {"carryover_order": 1, "observation_steps": 3, "washout_steps": 1},
}


def _fixed_count(
    k: int,
    treated: int | dict[str, int],
    grain: Literal["unit_cycle", "shared_block"] = "unit_cycle",
) -> SwitchbackAssignment:
    return SwitchbackAssignment(
        periods_per_cycle=k,
        sequence=FixedCountOrder(treated_periods=treated, independence_unit=grain),
        window=SwitchbackWindow(washout_steps=1, observation_steps=3, carryover_order=1),
    )


def test_two_arm_fixed_count_json_is_unchanged():
    assert _fixed_count(4, 2).model_dump(mode="json") == _BASE_TWO_ARM_DUMP


def test_per_arm_counts_set_exposure_by_arm():
    assignment = _fixed_count(6, {"B": 2, "C": 2})
    assert assignment.exposure_by_arm("A") == {"A": 2 / 6, "B": 2 / 6, "C": 2 / 6}
    assert assignment.derived_allocation("A", None) == {"A": 2 / 6, "B": 2 / 6, "C": 2 / 6}
    assert assignment.derived_allocation("A", {"A": 0.5, "B": 0.5}) is None
    assert _fixed_count(4, 2).derived_allocation("A", None) is None


def test_two_arm_exposure_refuses_on_per_arm_counts():
    with pytest.raises(InvalidRequestError) as exc_info:
        _ = _fixed_count(6, {"B": 2, "C": 2}).exposure
    assert exc_info.value.code == "source.frame.switchback.assignment"
    assert exc_info.value.context["reason"] == "per_arm_counts"
    assert "treated_periods" in exc_info.value.context


def test_exposure_by_arm_refuses_without_per_arm_counts():
    with pytest.raises(InvalidRequestError) as exc_info:
        _fixed_count(6, 2).exposure_by_arm("A")
    assert exc_info.value.code == "source.frame.switchback.assignment"
    assert exc_info.value.context["reason"] == "no_per_arm_counts"


def test_per_arm_counts_without_control_position_refuse():
    with pytest.raises(InvalidRequestError) as exc_info:
        _fixed_count(4, {"B": 2, "C": 2})
    assert exc_info.value.code == "definition.assignment.fixed_count"


def test_envelope_admits_per_arm_mapping():
    envelope = SwitchbackStudyEnvelope(
        identification=Randomized(
            control_group="A", allocation={"A": 1 / 3, "B": 1 / 3, "C": 1 / 3}
        ),
        assignment=_fixed_count(6, {"B": 2, "C": 2}),
    )
    assert envelope.identification.allocation == {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3}


def test_omitted_allocation_is_derived_from_per_arm_counts():
    envelope = SwitchbackStudyEnvelope(
        identification=Randomized(control_group="A"),
        assignment=_fixed_count(3, {"B": 1, "C": 1}),
    )
    assert envelope.identification.allocation == {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3}


def test_control_cannot_also_carry_a_per_arm_count():
    with pytest.raises(InvalidRequestError) as caught:
        _fixed_count(6, {"A": 1, "B": 2}).exposure_by_arm("A")
    assert caught.value.code == "source.frame.switchback.identification"
    assert caught.value.context["reason"] == "invalid_allocation"


def test_envelope_from_dict_derives_the_allocation_it_omits():
    assignment = _fixed_count(3, {"B": 1, "C": 1})
    identification = Randomized(control_group="A").model_dump()
    identification.pop("allocation", None)
    from_dict = SwitchbackStudyEnvelope.model_validate(
        {
            "kind": "switchback",
            "identification": identification,
            "assignment": assignment.model_dump(),
        }
    )
    assert from_dict.identification.allocation == {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3}


def test_single_treated_count_refuses_on_per_arm_counts():
    sequence = _fixed_count(6, {"B": 2, "C": 2}).sequence
    assert isinstance(sequence, FixedCountOrder)
    with pytest.raises(InvalidRequestError) as caught:
        _ = sequence.single_count
    assert caught.value.context["reason"] == "per_arm_counts"
