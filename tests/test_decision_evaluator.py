from __future__ import annotations

from fractions import Fraction
from types import SimpleNamespace
from typing import Any

import pytest

from increment.decide import decide, family_alpha_budget
from increment.decide.evaluator import _selection_level
from increment.errors import CodedError


def test_decision_evaluator_is_a_public_package_api():
    assert callable(decide)


def _member(
    metric: str = "outcome",
    group_id: str = "treatment",
    estimand: str = "ate",
    dimension: str | None = None,
    dimension_value: str | None = None,
) -> Any:
    return SimpleNamespace(
        metric=metric,
        group_id=group_id,
        estimand=estimand,
        dimension=dimension,
        dimension_value=dimension_value,
    )


def _cell(
    alpha: float,
    metric: str = "outcome",
    segment: tuple = (),
    group_id: str = "treatment",
) -> Any:
    return SimpleNamespace(
        metric=metric,
        group_id=group_id,
        estimand="ate",
        segment=segment,
        alpha=alpha,
        family=True,
    )


def _procedure(alpha: float, role: str = "primary") -> Any:
    return SimpleNamespace(alpha=alpha, role=role)


def _family(
    procedure: str,
    view: str = "asof",
    q: float | None = None,
    regime: str = "finite_sample",
    members: tuple[Any, ...] | None = None,
    correction: str | None = None,
) -> Any:
    multiplicity = SimpleNamespace(q=q, validity_regime=regime, correction=correction)
    return SimpleNamespace(
        family_id="family",
        view=view,
        analysis_population="all",
        procedure=procedure,
        family=multiplicity,
        members=members if members is not None else (_member(),),
    )


def _plan(alpha: float, procedure: object, registration: object = None) -> Any:
    inference = SimpleNamespace(registration=registration, triggered_registration=None)
    return SimpleNamespace(alpha=alpha, inference=inference, procedures={"outcome": procedure})


def test_breakout_bonferroni_budget_is_the_plan_alpha_before_the_cell_split():
    plan = _plan(0.20, _procedure(0.05))
    family = _family("bonferroni", view="breakout", q=None)
    assert family_alpha_budget(plan, family, "bonferroni") == pytest.approx(0.20)


def test_as_of_primary_budget_is_the_procedure_alpha():
    plan = _plan(0.20, _procedure(0.10, role="primary"))
    family = _family("bonferroni", view="asof", q=None)
    assert family_alpha_budget(plan, family, "bonferroni") == pytest.approx(0.10)


def test_as_of_secondary_budget_is_the_plan_alpha():
    plan = _plan(0.20, _procedure(0.05, role="secondary"))
    family = _family("bonferroni", view="asof", q=None)
    assert family_alpha_budget(plan, family, "bonferroni") == pytest.approx(0.20)


def test_benjamini_hochberg_budget_is_the_family_q():
    plan = _plan(0.05, _procedure(0.05))
    family = _family("bh", q=0.13)
    assert family_alpha_budget(plan, family, "bh") == pytest.approx(0.13)


def test_finite_sample_registered_budget_sums_only_the_members_cell_allocations():
    roster = (
        _cell(0.01),
        _cell(0.02, group_id="control"),
        _cell(0.50, metric="other"),
    )
    registration = SimpleNamespace(roster=roster, q=0.99)
    plan = _plan(0.20, _procedure(0.05), registration)
    family = _family("bonferroni", q=0.99, regime="finite_sample")
    assert family_alpha_budget(plan, family, "bonferroni") == pytest.approx(0.01)


def test_registered_uptake_budget_is_the_roster_allocation_without_a_procedure():
    roster = (_cell(0.03, metric="uptake"),)
    registration = SimpleNamespace(roster=roster, q=0.03)
    plan = _plan(0.20, _procedure(0.05), registration)
    family = _family(
        "bonferroni",
        q=0.03,
        regime="finite_sample",
        members=(_member(metric="uptake"),),
    )
    assert family_alpha_budget(plan, family, "bonferroni") == pytest.approx(0.03)


def test_registered_breakout_budget_excludes_a_whole_window_cell_it_does_not_test():
    north = _member(dimension="region", dimension_value="north")
    south = _member(dimension="region", dimension_value="south")
    roster = (
        _cell(0.05),
        _cell(0.025, segment=(("region", "north"),)),
        _cell(0.025, segment=(("region", "south"),)),
    )
    registration = SimpleNamespace(roster=roster, q=0.99)
    plan = _plan(0.20, _procedure(0.05), registration)
    family = _family("bonferroni", view="breakout", q=0.99, members=(north, south))
    assert family_alpha_budget(plan, family, "bonferroni") == pytest.approx(0.05)


def test_asymptotic_registered_budget_is_the_registered_q():
    registration = SimpleNamespace(roster=(), q=0.07)
    plan = _plan(0.20, _procedure(0.05), registration)
    family = _family("bonferroni", q=0.07, regime="asymptotic_sequential")
    assert family_alpha_budget(plan, family, "bonferroni") == pytest.approx(0.07)


def test_undeclared_budget_is_refused_rather_than_defaulted():
    plan = _plan(0.20, _procedure(0.05))
    family = _family("bh", q=None)
    with pytest.raises(CodedError) as refusal:
        family_alpha_budget(plan, family, "bh")
    assert refusal.value.code == "store.decision.reference_invalid"


def test_registered_budget_is_refused_when_no_member_occupies_a_roster_cell():
    roster = (_cell(0.05, group_id="control"),)
    registration = SimpleNamespace(roster=roster, q=0.99)
    plan = _plan(0.20, _procedure(0.05), registration)
    family = _family("bonferroni", q=0.99, regime="finite_sample", members=(_member(),))
    with pytest.raises(CodedError) as refusal:
        family_alpha_budget(plan, family, "bonferroni")
    assert refusal.value.code == "store.decision.reference_invalid"


def _registered_plan(q: Fraction) -> Any:
    return _plan(0.20, _procedure(0.05), SimpleNamespace(roster=(), q=q))


@pytest.mark.parametrize("view", ["run", "breakout"])
def test_registered_e_bh_family_selects_at_its_exact_registration_level(view):
    family = _family("e_bh", view=view, q=0.33, correction="e_bh")
    assert _selection_level(_registered_plan(Fraction(1, 3)), family) == Fraction(1, 3)


def test_as_of_e_bh_family_keeps_its_declared_level():
    family = _family("e_bh", view="asof", q=0.33, correction="e_bh")
    assert _selection_level(_registered_plan(Fraction(1, 3)), family) == 0.33


def test_e_bh_family_without_a_registration_keeps_its_declared_level():
    family = _family("e_bh", view="run", q=0.33, correction="e_bh")
    assert _selection_level(_plan(0.20, _procedure(0.05)), family) == 0.33


def test_registered_e_bh_family_on_an_uptake_member_uses_the_plan_registration():
    family = _family(
        "e_bh", view="run", q=0.33, correction="e_bh", members=(_member(metric="uptake"),)
    )
    assert _selection_level(_registered_plan(Fraction(1, 3)), family) == Fraction(1, 3)
