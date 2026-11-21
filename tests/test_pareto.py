from math import asin, pi

import numpy as np
import pytest

from increment.estimation.pareto import pareto_probabilities


@pytest.mark.parametrize("correlation", [0.0, 0.5, -0.5])
def test_incumbent_dominance_matches_bivariate_normal_orthant(correlation):
    forecast = pareto_probabilities(
        np.zeros((1, 2)),
        np.array([[1.0, correlation], [correlation, 1.0]]),
        guardrail=None,
    )
    probability_dominated = 1 - forecast.feasible_and_nondominated[0]
    assert probability_dominated == pytest.approx(0.25 + asin(correlation) / (2 * pi), abs=0.006)
    assert forecast.max_mc_standard_error < 0.0016


def test_identical_random_alternatives_tie_without_added_noise():
    # Both alternatives share every draw. Frontiers and inclusive feasibility must agree.
    forecast = pareto_probabilities(
        np.zeros((2, 2)), np.tile(np.eye(2), (2, 2)), guardrail=(1, 0.0)
    )
    assert forecast.feasible[0] == 1
    assert forecast.feasible[1] == forecast.feasible[2]
    assert forecast.feasible_and_nondominated[1] == forecast.feasible_and_nondominated[2]
    assert forecast.feasible_and_nondominated[0] == pytest.approx(0.75, abs=0.006)


def test_deterministic_infeasible_improvement_cannot_dominate():
    forecast = pareto_probabilities(
        np.array([[2.0, -1.0], [-1.0, 0.0]]), np.zeros((4, 4)), guardrail=(1, 0.0)
    )
    assert forecast.feasible == (1, 0, 1)
    assert forecast.feasible_and_nondominated == (1, 0, 0)
    assert forecast.max_mc_standard_error == 0
