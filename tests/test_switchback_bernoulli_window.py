"""Per-window coin-flip switchback schedules: declaration and allocation contract."""

from __future__ import annotations

from typing import Literal

import pytest

from increment._study import (
    allocation_defect,
    derive_window_allocation,
    refuse_allocation_defect,
)
from increment.errors import CodedError
from increment.semantics.assignment import (
    BernoulliWindowOrder,
    FixedCountOrder,
    IndependentBernoulliOrder,
    SharedScheduleOrder,
    SwitchbackAssignment,
    SwitchbackWindow,
)
from increment.semantics.models import SwitchbackDeclaration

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
    defect = allocation_defect(
        allocation["control"], allocation["treatment"], _window_assignment(p)
    )
    assert (defect is None) == accepted


def _window_declaration(
    *,
    probability_treated: float = 0.8,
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
    assert (
        allocation_defect(derived["control"], derived["treatment"], _window_assignment(0.8)) is None
    )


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
            treatment_group="treatment",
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
