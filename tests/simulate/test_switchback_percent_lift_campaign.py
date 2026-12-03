"""Vectorized percent-lift calibration estimators pinned to the shipped contrast estimator."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from calibration.switchback_percent_lift import Cell, draw_cell, percent_lift_batch
from increment.decision import ContrastDecisionProcedure
from increment.estimation.contrast import ContrastStats, estimate_contrast
from increment.semantics.unit_cycle import UnitCycleTApproximation

_RNG_SEED = 20261202


def _cell(law: str, *, n: int = 6, cv: float = 0.6, effect: str = "mult", reps: int = 3) -> Cell:
    return Cell(
        id=f"{law}-test",
        law=law,
        outcome="continuous",
        n=n,
        cv=cv,
        effect=effect,
        base=0.0,
        theta=0.0,
        reps=reps,
        seed=_RNG_SEED,
    )


_SHARED_LAWS = {"shared", "fixed_count_shared"}


def _stats_from(deltas: np.ndarray, controls: np.ndarray, law: str) -> ContrastStats:
    """Stats for one replicate: n units (unit laws) or n blocks (shared laws)."""
    n = deltas.size
    shared = law in _SHARED_LAWS
    fixed = law.startswith("fixed_count")
    deltas = deltas.astype(float)
    controls = controls.astype(float)
    mean_d, mean_c = float(deltas.mean()), float(controls.mean())
    dd, cc = deltas - mean_d, controls - mean_c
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
        "n_units": 1 if shared else n,
        "n_cycles": n if shared else 2 * n,
        "reference_delta": mean_d,
        "mean_residual": 0.0,
        "m2_delta": float(dd @ dd),
        "reference_control": mean_c,
        "mean_control_residual": 0.0,
        "m2_control": float(cc @ cc),
        "c2_delta_control": float(dd @ cc),
    }
    if shared:
        fields["n_blocks"] = n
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
        alpha=0.05,
    )


@pytest.mark.parametrize("law", ["independent", "fixed_count_shared"])
def test_percent_lift_batch_matches_estimate_contrast(law):
    """The vectorized batch reproduces the shipped estimator on every replicate."""
    draws = draw_cell(_cell(law), np.random.default_rng(_RNG_SEED))
    batch = percent_lift_batch(draws.deltas, draws.controls)
    for r in range(draws.deltas.shape[0]):
        row = estimate_contrast(
            _stats_from(draws.deltas[r], draws.controls[r], law), _procedure(law)
        ).results[0]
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
