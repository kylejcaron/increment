"""Vectorized percent-lift calibration estimators pinned to the shipped contrast estimator."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from calibration.switchback_percent_lift import (
    Cell,
    LiftMoments,
    draw_cell,
    percent_lift_batch,
    percent_lift_moments,
    zero_in_set,
)
from increment.decision import ContrastDecisionProcedure
from increment.estimation.contrast import ContrastStats, estimate_contrast
from increment.semantics.unit_cycle import UnitCycleTApproximation

_RNG_SEED = 20261202
_ALPHA = 0.05
_SHARED_LAWS = {"shared", "fixed_count_shared"}


def _cell(
    law: str,
    *,
    outcome: str = "continuous",
    base: float = 0.0,
    n: int = 6,
    cv: float = 0.6,
    effect: str = "mult",
    reps: int = 3,
) -> Cell:
    return Cell(
        id=f"{law}-{outcome}-test",
        law=law,
        outcome=outcome,
        n=n,
        cv=cv,
        effect=effect,
        base=base,
        theta=0.0,
        reps=reps,
        seed=_RNG_SEED,
    )


def _stats_from(moments: LiftMoments, r: int, units: int, law: str) -> ContrastStats:
    """Stats for replicate ``r`` read from the batch's own moments: units or blocks."""
    shared = law in _SHARED_LAWS
    fixed = law.startswith("fixed_count")
    fields: dict[str, Any] = {
        "metric": "orders",
        "aggregation": "sum",
        "randomization_law": (
            "fixed_count"
            if fixed
            else ("shared_schedule" if shared else "independent_bernoulli_order")
        ),
        "independence_grain": "shared_block" if shared else "unit_cycle",
        "probability_ct": None if fixed else 0.5,
        "carryover_order": 0,
        "observation_steps": 3,
        "retained_steps": 3,
        "control_group": "control",
        "treatment_group": "treatment",
        "n_units": 1 if shared else units,
        "n_cycles": units if shared else 2 * units,
        "reference_delta": float(moments.mean_delta[r]),
        "mean_residual": 0.0,
        "m2_delta": float(moments.m2_delta[r]),
        "reference_control": float(moments.mean_control[r]),
        "mean_control_residual": 0.0,
        "m2_control": float(moments.m2_control[r]),
        "c2_delta_control": float(moments.c2_delta_control[r]),
    }
    if shared:
        fields["n_blocks"] = units
    if fixed:
        fields.update(
            periods_per_cycle=4,
            treated_periods=2 if shared else 1,
            treatment_probability=0.5 if shared else 0.25,
            mean_slope=1.0,
        )
    return ContrastStats(**fields)


def _procedure(law: str) -> ContrastDecisionProcedure:
    return ContrastDecisionProcedure(
        metric="orders",
        reference=None if law in _SHARED_LAWS else UnitCycleTApproximation(),
        role="primary",
        alternative="two-sided",
        null_abs=0.0,
        alpha=_ALPHA,
    )


def _assert_rows_match(deltas: np.ndarray, controls: np.ndarray, law: str) -> np.ndarray:
    """Assert the batch reproduces the shipped estimator on every row; return its reasons."""
    moments = percent_lift_moments(deltas, controls)
    batch = percent_lift_batch(deltas, controls)
    zero_in = zero_in_set(batch)
    units = deltas.shape[1]
    for r in range(deltas.shape[0]):
        stats = _stats_from(moments, r, units, law)
        row = estimate_contrast(stats, _procedure(law)).results[0]
        assert batch.reason[r] == (row.relative_unavailable_reason or "")
        if row.lift is None or row.lift.value is None:
            assert np.isnan(batch.point[r])
            continue
        assert batch.point[r] == pytest.approx(row.lift.value, rel=1e-9)
        if row.lift.lb is not None and row.lift.ub is not None:
            assert batch.lower[r] == pytest.approx(row.lift.lb, rel=1e-9)
            assert batch.upper[r] == pytest.approx(row.lift.ub, rel=1e-9)
            assert batch.bounded[r]
        else:
            assert not (batch.bounded[r] and batch.reason[r] == "")
        if batch.reason[r] == "":
            relative_set = row.relative_confidence_set
            assert relative_set is not None
            rejects_zero = relative_set.p_value(0.0) < _ALPHA
            assert rejects_zero == (not zero_in[r])
    return batch.reason


_CASES = [
    ("independent", "continuous", 0.0),
    ("fixed_count_shared", "continuous", 0.0),
    ("fixed_count_unit", "conversion", 0.3),
]


@pytest.mark.parametrize(("law", "outcome", "base"), _CASES)
def test_percent_lift_batch_matches_estimate_contrast(law, outcome, base):
    """The vectorized batch reproduces the shipped estimator on every drawn replicate."""
    draws = draw_cell(_cell(law, outcome=outcome, base=base), np.random.default_rng(_RNG_SEED))
    _assert_rows_match(draws.deltas, draws.controls, law)


def _degenerate_rows() -> tuple[np.ndarray, np.ndarray]:
    """Hand-built replicates on the degeneracy boundaries, one per reason family."""
    xc = np.array([1.0, 2.0, 3.0, 4.0])  # control mean 2.5
    deltas = np.array(
        [
            2 * xc,  # a = 2·c̄ with proportional centred vectors
            2 * xc + 1.0,  # proportional, but a ≠ 2·c̄
            np.array([1.0, 2.0, 3.0, 5.0]),  # constant control
            np.array([1.0, 2.0, 3.0, 4.0]),  # zero control mean
            np.array([0.0, 0.0, 0.0, 2.0]),  # sparse, proportional, a = 2·c̄
        ]
    )
    controls = np.array(
        [
            xc,
            xc,
            np.full(4, 2.0),
            np.array([-1.0, -2.0, 1.0, 2.0]),
            np.array([0.0, 0.0, 0.0, 1.0]),
        ]
    )
    return deltas, controls


def test_degenerate_rows_match_estimate_contrast():
    """Exact degeneracy decisions agree with the shipped estimator on hand-built rows."""
    deltas, controls = _degenerate_rows()
    reasons = _assert_rows_match(deltas, controls, "independent")
    assert {"zero_relative_variance", "zero_variance", "zero_denominator", ""} <= set(reasons)
