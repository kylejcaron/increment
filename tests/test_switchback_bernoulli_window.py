"""Per-window coin-flip switchback schedules: declaration and allocation contract."""

from __future__ import annotations

import hashlib
import json
from typing import Literal

import numpy as np
import polars as pl
import pytest
from pydantic import ValidationError

from increment import from_switchback_frame
from increment._study import (
    allocation_defect,
    derive_window_allocation,
    refuse_allocation_defect,
)
from increment.errors import CodedError
from increment.kernel.experiment import Experiment
from increment.semantics.assignment import (
    BernoulliWindowOrder,
    FixedCountOrder,
    IndependentBernoulliOrder,
    SharedScheduleOrder,
    SwitchbackAssignment,
    SwitchbackWindow,
)
from increment.semantics.design import Randomized
from increment.semantics.models import SwitchbackDeclaration
from increment.switchback import _window_kept
from tests.test_switchback_window_frame import (
    A6,
    B6,
    S6,
    _frame_experiment,
    _name_roles,
    _run_window_frame,
    _window_rows,
)

# Frame fixtures are small, so the thin-arm and left-out-unit warnings fire here.
# Their codes and context are asserted in test_readouts_switchback.py.
pytestmark = [
    pytest.mark.filterwarnings(
        r"ignore:switchback.+ arm has \d+ windows:increment.errors.IncrementWarning"
    ),
    pytest.mark.filterwarnings(
        "ignore:switchback.+estimate covers:increment.errors.IncrementWarning"
    ),
]

_REQUIRED_FIELDS: dict[str, object] = {
    "cycles": 2,
    "roster": "analytics.roster",
    "schedule": "analytics.assignments",
    "observations": "analytics.absent_outcomes",
}

# Canonical JSON of the existing laws, captured before the window law was added.
_BASE_DUMPS: dict[str, dict[str, object]] = {
    "independent_bernoulli_order": {
        "kind": "switchback",
        "periods_per_cycle": 2,
        "sequence": {
            "scheme": "independent_bernoulli_order",
            "probability_ct": 0.5,
            "independence_unit": "unit_cycle",
        },
        "window": {"washout_steps": 0, "observation_steps": 1, "carryover_order": 0},
    },
    "shared_schedule": {
        "kind": "switchback",
        "periods_per_cycle": 2,
        "sequence": {
            "scheme": "shared_schedule",
            "probability_ct": 0.5,
            "independence_unit": "shared_block",
        },
        "window": {"washout_steps": 0, "observation_steps": 1, "carryover_order": 0},
    },
    "fixed_count": {
        "kind": "switchback",
        "periods_per_cycle": 4,
        "sequence": {
            "scheme": "fixed_count",
            "treated_periods": 2,
            "independence_unit": "unit_cycle",
        },
        "window": {"washout_steps": 0, "observation_steps": 1, "carryover_order": 0},
    },
}


def test_window_law_defaults_to_one_period_per_cycle():
    a = SwitchbackAssignment(
        sequence=BernoulliWindowOrder(probability_treated=0.5, independence_unit="unit_cycle"),
        window=SwitchbackWindow(washout_steps=1, observation_steps=3),
    )
    assert a.periods_per_cycle == 1
    assert a.exposure == (0.5, 0.5)


@pytest.mark.parametrize("periods", [2, 3])
def test_window_law_refuses_more_than_one_period(periods):
    with pytest.raises(CodedError) as caught:
        SwitchbackAssignment(
            periods_per_cycle=periods,
            sequence={
                "scheme": "bernoulli_window",
                "probability_treated": 0.5,
                "independence_unit": "shared_block",
            },
            window={"washout_steps": 0, "observation_steps": 1},
        )
    assert caught.value.code == "definition.assignment.bernoulli_window_periods"
    assert caught.value.context["periods_per_cycle"] == periods


def _window_assignment(
    p: float, independence_unit: Literal["unit_cycle", "shared_block"] = "unit_cycle"
) -> SwitchbackAssignment:
    """Window-law assignment with probability ``p`` and one-step windows."""
    return SwitchbackAssignment(
        sequence=BernoulliWindowOrder(probability_treated=p, independence_unit=independence_unit),
        window=SwitchbackWindow(washout_steps=0, observation_steps=1),
    )


@pytest.mark.parametrize(
    ("p", "allocation", "accepted"),
    [
        (0.8, {"control": 0.2, "treatment": 0.8}, True),
        (0.8, {"control": 0.19999999999999996, "treatment": 0.8}, True),
        (0.8, {"control": 0.2 + 1e-13, "treatment": 0.8}, False),
        (0.8, {"control": 0.5, "treatment": 0.5}, False),
    ],
)
def test_allocation_must_equal_probability_treated(p, allocation, accepted):
    defect = allocation_defect(allocation, "control", _window_assignment(p))
    assert (defect is None) == accepted


def _window_declaration(
    *,
    probability_treated: float | dict[str, float] = 0.8,
    window: dict[str, int] | None = None,
    columns: dict[str, object] | None = None,
    **overrides: object,
) -> dict[str, object]:
    """Definitions-shaped window-law declaration.

    ``window`` defaults to one-step windows. ``columns`` omits its key when None.
    """
    decl: dict[str, object] = {
        "assignment": {
            "sequence": {
                "scheme": "bernoulli_window",
                "probability_treated": probability_treated,
                "independence_unit": "unit_cycle",
            },
            "window": window or {"washout_steps": 0, "observation_steps": 1},
        },
        **_REQUIRED_FIELDS,
        **overrides,
    }
    if columns is not None:
        decl["columns"] = columns
    return decl


def test_declaration_accepts_window_law_without_allocation():
    d = SwitchbackDeclaration.model_validate(_window_declaration(probability_treated=0.8))
    assert d.assignment.sequence.scheme == "bernoulli_window"
    assert d.assignment.periods_per_cycle == 1


def test_derived_allocation_passes_the_window_allocation_check():
    derived = derive_window_allocation(
        0.8, control_group="control", realized_labels={"control", "treatment"}
    )
    assert derived == {"control": 1 - 0.8, "treatment": 0.8}
    assert allocation_defect(derived, "control", _window_assignment(0.8)) is None


@pytest.mark.parametrize(
    ("labels", "expected"),
    [
        ({"control"}, None),
        ({"control", "treatment", "other"}, None),
        ({"control", "treatment"}, {"control": 1 - 0.8, "treatment": 0.8}),
    ],
)
def test_derivation_refuses_unless_exactly_one_non_control_label(labels, expected):
    assert (
        derive_window_allocation(0.8, control_group="control", realized_labels=labels) == expected
    )


def test_allocation_refusal_names_the_law_weights():
    with pytest.raises(CodedError) as caught:
        refuse_allocation_defect(
            "unequal_allocation",
            allocation={"control": 0.5, "treatment": 0.5},
            control_group="control",
            assignment=_window_assignment(0.8),
        )
    assert caught.value.context["reason"] == "unequal_allocation"
    assert caught.value.context["expected_treatment_weight"] == 0.8
    assert caught.value.context["expected_control_weight"] == 1 - 0.8


def test_existing_law_json_is_unchanged():
    laws = (
        IndependentBernoulliOrder(),
        SharedScheduleOrder(probability_ct=0.5),
        FixedCountOrder(treated_periods=2, independence_unit="unit_cycle"),
    )
    for law in laws:
        k = 4 if isinstance(law, FixedCountOrder) else 2
        dumped = SwitchbackAssignment(
            periods_per_cycle=k,
            sequence=law,
            window=SwitchbackWindow(washout_steps=0, observation_steps=1),
        ).model_dump(mode="json")
        assert dumped == _BASE_DUMPS[law.scheme]


def _exposure_result(*, law, grain, probability_ct, **exposure):
    from increment.estimation.contrast_results import ContrastResult
    from increment.estimation.results import Estimate

    return ContrastResult(
        metric="revenue",
        control_group="control",
        treatment_group="treatment",
        estimand="retained_window_total_difference",
        aggregation="sum",
        probability_ct=probability_ct,
        randomization_law=law,
        independence_grain=grain,
        carryover_order=0,
        observation_steps=1,
        retained_steps=1,
        estimate=Estimate(value=1.0, lb=0.5, ub=1.5, level=0.95),
        standard_error=0.25,
        alternative="two-sided",
        null_abs=0.0,
        alpha=0.05,
        n_units=2,
        n_cycles=2,
        ct_cycles=1,
        tc_cycles=1,
        dof=1.0,
        **exposure,
    )


def test_window_counts_are_refused_outside_the_window_law():
    with pytest.raises(CodedError) as caught:
        _exposure_result(
            law="fixed_count",
            grain="unit_cycle",
            probability_ct=None,
            periods_per_cycle=3,
            treated_periods=1,
            treatment_probability=1 / 3,
            treated_windows=2,
        )
    assert caught.value.code == "estimation.contrast.exposure"
    with pytest.raises(CodedError) as caught:
        _exposure_result(
            law="independent_bernoulli_order",
            grain="unit_cycle",
            probability_ct=0.5,
            assigned_control_windows=2,
        )
    assert caught.value.code == "estimation.contrast.exposure"


ONE_STEP = SwitchbackWindow(washout_steps=0, observation_steps=1)
_INDEPENDENCE = ("unit_cycle", "shared_block")
_HAND_VALUES = {"unit_cycle": (5 / 2, 867 / 211), "shared_block": (9 / 4, 35643 / 34993)}
# SHA-256 of the fixed-count frame JSON at 181cdf82, before the omission change.
_BASE_FIXED_COUNT_EXPERIMENT_SHA256 = (
    "249e9f6de14da034ae6b64d2c52bf1f9294db5261bd7472d9c951f95bc959b09"
)


def _units(metric, independence):
    if metric == "orders_adj":
        return {"a": B6, "b": (B6[0], (6, 8, 9, 5, 4, 6))}
    return {"a": A6, "b": B6} if independence == "unit_cycle" else {"a": A6, "b": S6}


def _frame_without_roles(sequence, *, window=ONE_STEP, period="period", step="step", group="group"):
    if isinstance(sequence, BernoulliWindowOrder):
        periods_per_cycle, identification = 1, Randomized(control_group="control")
    else:
        periods_per_cycle = 4 if isinstance(sequence, FixedCountOrder) else 2
        allocation = {"control": 0.5, "treatment": 0.5}
        identification = Randomized(control_group="control", allocation=allocation)
    # Rows keep the window's period and step values; a None role drops its column.
    rows = _name_roles(_window_rows({"a": A6, "b": B6}, window=window), period=period, step=step)
    return from_switchback_frame(
        pl.DataFrame(rows),
        unit="unit",
        cycle="cycle",
        period=period,
        step=step,
        group=group,
        metrics={"orders": "mean"},
        identification=identification,
        assignment=SwitchbackAssignment(
            periods_per_cycle=periods_per_cycle,
            sequence=sequence,
            window=window,
        ),
    )


def _fixed_count_frame_build(*, period: str):
    """A fixed-count experiment whose period column is named ``period``."""
    draws = ((0, 1), (0, 2), (1, 3), (2, 3))
    rows = [
        {
            "unit": unit,
            "cycle": cycle,
            period: position,
            "step": 0,
            "arm": "treatment" if position in draws[(cycle + i) % 4] else "control",
            "orders": float(2 + 3 * position + cycle + i),
        }
        for i, unit in enumerate(("a", "b", "c"))
        for cycle in range(4)
        for position in range(4)
    ]
    assignment = SwitchbackAssignment(
        periods_per_cycle=4,
        sequence=FixedCountOrder(treated_periods=2, independence_unit="unit_cycle"),
        window=ONE_STEP,
    )
    return from_switchback_frame(
        pl.DataFrame(rows),
        unit="unit",
        cycle="cycle",
        period=period,
        step="step",
        group="arm",
        metrics={"orders": "mean"},
        identification=Randomized(
            control_group="control", allocation={"control": 0.5, "treatment": 0.5}
        ),
        assignment=assignment,
    )


@pytest.mark.parametrize("with_schedule", [False, True])
@pytest.mark.parametrize("independence", _INDEPENDENCE)
@pytest.mark.parametrize("metric", ["orders", "orders_per_session", "orders_adj"])
def test_frame_route_without_period_equals_constant_zero_period(
    metric, independence, with_schedule
):
    units = _units(metric, independence)
    options = {
        "independence_unit": independence,
        "metrics": (metric,),
        "with_schedule": with_schedule,
    }
    omitted = _run_window_frame(units, period=None, **options)[metric]
    explicit = _run_window_frame(units, period="period", **options)[metric]
    assert omitted.estimate.value == pytest.approx(explicit.estimate.value, rel=1e-12)
    assert omitted.standard_error == pytest.approx(explicit.standard_error, rel=1e-12)
    assert omitted.dof == pytest.approx(explicit.dof, rel=1e-12)


@pytest.mark.parametrize("independence", _INDEPENDENCE)
def test_frame_route_without_period_reproduces_hand_derived_values(independence):
    row = _run_window_frame(
        _units("orders", independence), independence_unit=independence, period=None
    )["orders"]
    value, dof = _HAND_VALUES[independence]
    assert row.estimate.value == pytest.approx(value, rel=1e-12)
    assert row.dof == pytest.approx(dof, rel=1e-12)


@pytest.mark.parametrize("with_schedule", [False, True])
@pytest.mark.parametrize("independence", _INDEPENDENCE)
@pytest.mark.parametrize("metric", ["orders", "orders_per_session", "orders_adj"])
def test_frame_route_without_period_or_step_equals_constant_zero_columns(
    metric, independence, with_schedule
):
    options = {
        "independence_unit": independence,
        "window": ONE_STEP,
        "metrics": (metric,),
        "with_schedule": with_schedule,
    }
    units = _units(metric, independence)
    omitted = _run_window_frame(units, period=None, step=None, **options)[metric]
    explicit = _run_window_frame(units, **options)[metric]
    assert omitted.estimate.value == pytest.approx(explicit.estimate.value, rel=1e-12)
    assert omitted.standard_error == pytest.approx(explicit.standard_error, rel=1e-12)
    assert omitted.dof == pytest.approx(explicit.dof, rel=1e-12)


def test_declared_group_column_missing_refuses_instead_of_standing_in():
    sequence = BernoulliWindowOrder(probability_treated=0.5, independence_unit="unit_cycle")
    with pytest.raises(CodedError) as caught:
        _frame_without_roles(sequence, window=ONE_STEP, period=None, group="period")
    assert caught.value.code == "source.frame.switchback.columns"
    assert caught.value.context["reason"] == "missing_column"


@pytest.mark.parametrize(
    ("sequence", "window"),
    [
        (
            BernoulliWindowOrder(probability_treated=0.5, independence_unit="unit_cycle"),
            SwitchbackWindow(washout_steps=0, observation_steps=2),
        ),
        (
            BernoulliWindowOrder(probability_treated=0.5, independence_unit="unit_cycle"),
            SwitchbackWindow(washout_steps=1, observation_steps=1),
        ),
        (FixedCountOrder(treated_periods=2, independence_unit="unit_cycle"), ONE_STEP),
    ],
)
def test_omitted_step_refuses_unless_each_window_has_one_step(sequence, window):
    with pytest.raises(CodedError) as caught:
        _frame_without_roles(sequence, window=window, step=None)
    assert caught.value.code == "source.frame.switchback.columns"
    assert caught.value.context["reason"] == "step_required"


def test_omitted_period_and_step_serialize_nothing_from_the_frame():
    plain, _ = _frame_experiment(_units("orders", "unit_cycle"), period=None, step=None)
    shadowed, _ = _frame_experiment(
        _units("orders", "unit_cycle"),
        period=None,
        step=None,
        extra_columns={"period": 7, "step": 3},
    )
    assert shadowed.to_json() == plain.to_json()


def test_omitted_and_explicit_zero_columns_serialize_the_same():
    omitted, _ = _frame_experiment(_units("orders", "unit_cycle"), period=None, step=None)
    explicit, _ = _frame_experiment(_units("orders", "unit_cycle"))
    assert omitted.to_json() == explicit.to_json()


@pytest.mark.parametrize(
    "sequence",
    [
        IndependentBernoulliOrder(),
        FixedCountOrder(treated_periods=2, independence_unit="unit_cycle"),
    ],
)
def test_other_laws_refuse_an_omitted_period_before_reading(sequence):
    with pytest.raises(CodedError) as caught:
        _frame_without_roles(sequence, period=None, step=None)
    assert caught.value.code == "source.frame.switchback.columns"
    assert caught.value.context["reason"] == "period_required"


def test_existing_frame_experiment_json_is_unchanged():
    experiment, _ = _fixed_count_frame_build(period="position")
    digest = hashlib.sha256(experiment.to_json().encode()).hexdigest()
    assert digest == _BASE_FIXED_COUNT_EXPERIMENT_SHA256


_PER_ARM = {"B": 0.2, "C": 0.3}


def _per_arm_window_assignment(probabilities: dict[str, float] = _PER_ARM) -> SwitchbackAssignment:
    return SwitchbackAssignment(
        sequence=BernoulliWindowOrder(
            probability_treated=probabilities, independence_unit="unit_cycle"
        ),
        window=ONE_STEP,
    )


@pytest.mark.parametrize("probabilities", [{"B": 0.0, "C": 0.3}, {"B": 0.2, "C": 1.0}, {"B": -0.1}])
def test_per_arm_probability_must_lie_strictly_inside_the_unit_interval(probabilities):
    with pytest.raises(ValidationError):
        BernoulliWindowOrder(probability_treated=probabilities, independence_unit="unit_cycle")


def test_per_arm_probabilities_must_name_at_least_one_arm():
    with pytest.raises(ValidationError):
        BernoulliWindowOrder(probability_treated={}, independence_unit="unit_cycle")


@pytest.mark.parametrize("probabilities", [{"B": 0.5, "C": 0.5}, {"B": 0.6, "C": 0.6}])
def test_per_arm_probabilities_must_leave_the_control_arm_a_share(probabilities):
    with pytest.raises(CodedError) as caught:
        BernoulliWindowOrder(probability_treated=probabilities, independence_unit="unit_cycle")
    assert caught.value.code == "source.frame.switchback.assignment"
    assert caught.value.context["reason"] == "treated_probability_total"


def test_two_arm_window_declaration_json_is_unchanged():
    dumped = SwitchbackDeclaration.model_validate(
        _window_declaration(probability_treated=0.8)
    ).model_dump_json()
    digest = hashlib.sha256(dumped.encode()).hexdigest()
    assert digest == "9008fa38e55415e654604b500f3d2e70ebc80a3d11309f6a2a208dd232331e5e"


def test_two_arm_window_frame_experiment_json_is_unchanged():
    experiment, _ = _frame_without_roles(
        BernoulliWindowOrder(probability_treated=0.8, independence_unit="unit_cycle"),
        period=None,
        step=None,
    )
    digest = hashlib.sha256(experiment.to_json().encode()).hexdigest()
    assert digest == "2e22c61dc60a9c18055a500d170e53926e6b7bafe3887f6c67f164b4b035f88f"


def test_two_arm_probability_refuses_per_arm_probabilities():
    with pytest.raises(CodedError) as caught:
        BernoulliWindowOrder(
            probability_treated=_PER_ARM, independence_unit="unit_cycle"
        ).two_arm_probability()
    assert caught.value.code == "source.frame.switchback.assignment"
    assert caught.value.context["reason"] == "per_arm_probabilities"


def test_two_arm_exposure_refuses_per_arm_probabilities():
    with pytest.raises(CodedError) as caught:
        _ = _per_arm_window_assignment().exposure
    assert caught.value.code == "source.frame.switchback.assignment"
    assert caught.value.context["reason"] == "per_arm_probabilities"


def test_per_arm_window_allocation_gives_the_control_arm_the_remainder():
    assignment = _per_arm_window_assignment()
    expected = {"control": 0.5, "B": 0.2, "C": 0.3}
    assert assignment.exposure_by_arm("control") == pytest.approx(expected)
    assert assignment.derived_allocation("control", None) == pytest.approx(expected)


def test_control_arm_cannot_also_carry_a_per_arm_probability():
    with pytest.raises(CodedError) as caught:
        _per_arm_window_assignment({"control": 0.2, "C": 0.3}).exposure_by_arm("control")
    assert caught.value.code == "source.frame.switchback.identification"
    assert caught.value.context["reason"] == "invalid_allocation"


@pytest.mark.parametrize(
    ("probabilities", "allocation", "accepted"),
    [
        (_PER_ARM, {"control": 0.5, "B": 0.2, "C": 0.3}, True),
        ({"B": 0.3, "C": 0.54}, {"control": 0.16, "B": 0.3, "C": 0.54}, True),
        (_PER_ARM, {"control": 0.6, "B": 0.2, "C": 0.2}, False),
        (_PER_ARM, {"control": 0.5, "B": 0.3, "C": 0.2}, False),
        (_PER_ARM, {"control": 0.6, "B": 0.2, "C": 0.3}, False),
    ],
)
def test_per_arm_allocation_must_match_each_treatment_arm(probabilities, allocation, accepted):
    defect = allocation_defect(allocation, "control", _per_arm_window_assignment(probabilities))
    assert (defect is None) == accepted


def test_mapping_hash_insertion_order_invariant():
    experiment, _ = _frame_without_roles(
        BernoulliWindowOrder(probability_treated=0.8, independence_unit="unit_cycle"),
        period=None,
        step=None,
    )
    document = json.loads(experiment.to_json())

    def rebuilt(probabilities: dict[str, float]) -> Experiment:
        document["design"]["assignment"]["sequence"]["probability_treated"] = probabilities
        return Experiment.from_json(json.dumps(document))

    forward = rebuilt({"B": 0.3, "C": 0.54})
    backward = rebuilt({"C": 0.54, "B": 0.3})
    assert forward.hash() == backward.hash()
    assert forward.to_json() == backward.to_json()


def test_frame_route_refuses_per_arm_window_probabilities_before_reading():
    with pytest.raises(CodedError) as caught:
        _frame_without_roles(
            BernoulliWindowOrder(probability_treated={"B": 0.2}, independence_unit="unit_cycle")
        )
    assert caught.value.code == "source.frame.switchback.assignment"
    assert caught.value.context["reason"] == "per_arm_probabilities"


def test_window_kept_uses_realized_pair_counts():
    # Eight windows per unit with control A. Pair B counts only B and A windows, so
    # a third arm's windows never stand in for control.
    labels = ["BCCCAAAA", "BBCCAAAA", "BBBAAAAA", "BBCAAAAA", "BBCCCCAA", "BBCCCCCA"]
    chars = np.array([list(row) for row in labels])
    control = chars == "A"
    kept_b = _window_kept(chars == "B", control)
    kept_c = _window_kept(chars == "C", control)
    assert kept_b.tolist() == [False, True, True, True, True, False]
    assert kept_c.tolist() == [True, True, False, False, True, False]
