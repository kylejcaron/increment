from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from increment.decide import decide, family_alpha_budget
from increment.errors import CodedError


def test_decision_evaluator_is_a_public_package_api():
    assert callable(decide)


def _procedure(alpha: float, role: str = "primary", registration: object = None) -> Any:
    inference = SimpleNamespace(registration=registration, triggered_registration=None)
    return SimpleNamespace(alpha=alpha, role=role, inference=inference)


def _family(
    procedure: str,
    view: str = "asof",
    q: float | None = None,
    regime: str = "finite_sample",
) -> Any:
    multiplicity = SimpleNamespace(q=q, validity_regime=regime)
    return SimpleNamespace(
        family_id="family",
        view=view,
        analysis_population="all",
        procedure=procedure,
        family=multiplicity,
        members=[SimpleNamespace(metric="outcome")],
    )


def _plan(alpha: float, procedure: object) -> Any:
    return SimpleNamespace(alpha=alpha, procedures={"outcome": procedure})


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


def test_finite_sample_registered_budget_sums_the_metrics_cell_allocations():
    registration = SimpleNamespace(
        roster=(
            SimpleNamespace(metric="outcome", alpha=0.01),
            SimpleNamespace(metric="outcome", alpha=0.02),
            SimpleNamespace(metric="other", alpha=0.50),
        ),
        q=0.99,
    )
    plan = _plan(0.20, _procedure(0.05, registration=registration))
    family = _family("bonferroni", q=0.99, regime="finite_sample")
    assert family_alpha_budget(plan, family, "bonferroni") == pytest.approx(0.03)


def test_asymptotic_registered_budget_is_the_registered_q():
    registration = SimpleNamespace(roster=(), q=0.07)
    plan = _plan(0.20, _procedure(0.05, registration=registration))
    family = _family("bonferroni", q=0.07, regime="asymptotic_sequential")
    assert family_alpha_budget(plan, family, "bonferroni") == pytest.approx(0.07)


def test_undeclared_budget_is_refused_rather_than_defaulted():
    plan = _plan(0.20, _procedure(0.05))
    family = _family("bh", q=None)
    with pytest.raises(CodedError) as refusal:
        family_alpha_budget(plan, family, "bh")
    assert refusal.value.code == "store.decision.reference_invalid"
