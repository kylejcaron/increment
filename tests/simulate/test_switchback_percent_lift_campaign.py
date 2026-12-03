"""Vectorized percent-lift calibration estimators pinned to the shipped contrast estimator."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from calibration.switchback_percent_lift import (
    CONVERSION_EFFECT,
    LAWS,
    REASONS,
    Cell,
    LiftMoments,
    cell_table,
    draw_cell,
    percent_lift_batch,
    percent_lift_moments,
    run_cell,
    zero_in_set,
)
from increment.decision import ContrastDecisionProcedure
from increment.estimation.contrast import ContrastStats, estimate_contrast
from increment.estimation.decision_types import PValueEvidence
from increment.power import SwitchbackBaseline, switchback_achieved_power
from increment.semantics.assignment import (
    IndependentBernoulliOrder,
    SwitchbackAssignment,
    SwitchbackWindow,
)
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


def _stats_from(
    moments: LiftMoments, r: int, units: int, law: str, *, cycles: int, ct_cycles: int | None
) -> ContrastStats:
    """Stats for replicate ``r`` read from the batch's own moments: units or blocks.

    ``ct_cycles`` is the realized CT count for paired laws and None for fixed-count laws.
    """
    shared = law in _SHARED_LAWS
    fixed = law.startswith("fixed_count")
    n_cycles = units * cycles
    fields: dict[str, Any] = {
        "metric": "orders",
        "aggregation": "sum",
        "randomization_law": (
            "fixed_count"
            if fixed
            else ("shared_schedule" if shared else "independent_bernoulli_order")
        ),
        "independence_grain": "shared_block" if shared else "unit_cycle",
        "probability_ct": LAWS[law].p,
        "carryover_order": 0,
        "observation_steps": 3,
        "retained_steps": 3,
        "control_group": "control",
        "treatment_group": "treatment",
        "n_units": 1 if shared else units,
        "n_cycles": n_cycles,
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
    if ct_cycles is not None:
        fields.update(ct_cycles=ct_cycles, tc_cycles=n_cycles - ct_cycles)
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


def _assert_rows_match(
    deltas: np.ndarray,
    controls: np.ndarray,
    law: str,
    *,
    cycles: int | None = None,
    ct_cycles: np.ndarray | None = None,
) -> np.ndarray:
    """Assert the batch reproduces the shipped estimator on every row; return its reasons."""
    cycles = LAWS[law].cycles if cycles is None else cycles
    moments = percent_lift_moments(deltas, controls)
    batch = percent_lift_batch(deltas, controls)
    zero_in = zero_in_set(batch)
    units = deltas.shape[1]
    for r in range(deltas.shape[0]):
        ct = None if ct_cycles is None else int(ct_cycles[r])
        stats = _stats_from(moments, r, units, law, cycles=cycles, ct_cycles=ct)
        result = estimate_contrast(stats, _procedure(law))
        row = result.results[0]
        assert batch.reason[r] == (row.relative_unavailable_reason or "")
        if np.isfinite(batch.additive_lower[r]):
            assert row.estimate is not None and row.estimate.lb is not None
            assert batch.additive_lower[r] == pytest.approx(row.estimate.lb, rel=1e-9)
            assert batch.additive_upper[r] == pytest.approx(row.estimate.ub, rel=1e-9)
            (evidence,) = result.evidence.values()
            assert isinstance(evidence, PValueEvidence)
            assert batch.p_additive[r] == pytest.approx(evidence.p_value, rel=1e-9, abs=1e-15)
        else:
            assert row.estimate is None or row.estimate.lb is None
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
    ("independent_p8", "continuous", 0.0),
    ("shared", "continuous", 0.0),
    ("fixed_count_shared", "continuous", 0.0),
    ("fixed_count_unit", "conversion", 0.3),
]


@pytest.mark.parametrize(("law", "outcome", "base"), _CASES)
def test_percent_lift_batch_matches_estimate_contrast(law, outcome, base):
    """The vectorized batch reproduces the shipped estimator on every drawn replicate."""
    draws = draw_cell(_cell(law, outcome=outcome, base=base), np.random.default_rng(_RNG_SEED))
    _assert_rows_match(
        draws.deltas,
        draws.controls,
        law,
        cycles=draws.cycles,
        ct_cycles=draws.ct_cycles,
    )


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


def test_zero_control_spread_has_no_calibration_bounds():
    """Zero control spread withholds bounds, as the planner's zero-spread rule does."""
    deltas = np.array([[1.0, 2.0, 3.0, 4.0]])
    controls = np.full((1, 4), 5.0)
    batch = percent_lift_batch(deltas, controls)
    assert batch.reason[0] == "zero_variance"
    assert not batch.bounded[0]


def test_run_cell_drops_no_event_populations_and_lists_every_reason():
    """No-event populations are dropped and counted; every reason appears in the shares."""
    cell = _cell(
        "independent",
        outcome="conversion",
        base=0.05,
        n=4,
        cv=1.2,
        effect=CONVERSION_EFFECT,
        reps=200,
    )
    record = run_cell(cell)
    assert 0 < record["dropped_no_events"] < record["admitted"]
    assert set(record["reason_shares"]) == {*REASONS, "kept"}
    draws = draw_cell(cell, np.random.default_rng(cell.seed))
    analysed = draws.admitted & draws.has_control_event
    assert record["bounded_count"] == round(record["bounded_share"] * int(analysed.sum()))


def test_run_cell_without_analysed_replicates_lists_every_reason():
    """With no analysed replicate, shares are null and every reason is listed at zero."""
    cell = _cell(
        "independent",
        outcome="conversion",
        base=0.0,
        n=4,
        cv=1.2,
        effect=CONVERSION_EFFECT,
        reps=50,
    )
    record = run_cell(cell)
    assert record["dropped_no_events"] == record["admitted"]
    assert record["bounded_share"] is None
    assert record["bounded_count"] == 0
    assert record["reason_shares"] == {**dict.fromkeys(REASONS, 0.0), "kept": 0.0}


def test_cell_table_sorts_records_and_marks_unanalysed_as_na(tmp_path):
    """One row per record, sorted by cell id; shares without analysed replicates render n/a."""
    analysed_cell = _cell(
        "independent",
        outcome="conversion",
        base=0.05,
        n=4,
        cv=1.2,
        effect=CONVERSION_EFFECT,
        reps=200,
    )
    unanalysed_cell = _cell(
        "independent",
        outcome="conversion",
        base=0.0,
        n=4,
        cv=1.2,
        effect=CONVERSION_EFFECT,
        reps=50,
    )
    records = [
        run_cell(replace(analysed_cell, id="b-analysed")),
        run_cell(replace(unanalysed_cell, id="a-unanalysed")),
    ]
    for record in records:
        (tmp_path / f"{record['cell']['id']}.json").write_text(json.dumps(record))
    rows = cell_table(tmp_path).splitlines()[2:]
    ids = [row.split("|")[1].strip() for row in rows]
    assert ids == ["a-unanalysed", "b-analysed"]
    unanalysed_row, analysed_row = rows
    assert unanalysed_row.split("|")[4].strip() == "n/a"
    assert analysed_row.split("|")[4].strip() != "n/a"


@pytest.mark.slow
@pytest.mark.parameter_recovery
def test_planner_bounds_probability_matches_the_calibration_bounded_share():
    # Normal control levels, n = 6, mu_C = 1, sigma_C = 20, alpha .05 two-sided, independent
    # orders (admission 1). Bounded iff sqrt(6)*mu_C_hat/sigma_C_hat > t.isf(.025, 5) = 2.5706,
    # probability nct.sf(2.5706, 5, sqrt(6)/20 = 0.12247) = 0.031562.
    # Four Monte Carlo SEs at 20,000 draws: 4*sqrt(.031562*.968438/20000) = 0.0049.
    baseline = SwitchbackBaseline(
        assignment=SwitchbackAssignment(
            sequence=IndependentBernoulliOrder(probability_ct=0.75),
            window=SwitchbackWindow(washout_steps=0, observation_steps=1),
        ),
        metric="orders",
        control_group="control",
        treatment_group="treatment",
        aggregation="sum",
        estimand="retained_window_total_difference",
        cycles_per_unit=1,
        delta_ref=0.0,
        sd_a=1.0,
        sd_g=0.0,
        rho=0.0,
        mean_control=1.0,
        sd_control=20.0,
    )
    procedure = ContrastDecisionProcedure(
        metric="orders", role="primary", alternative="two-sided", null_abs=0, alpha=0.05
    )
    planned = switchback_achieved_power(6, 1.0, baseline, procedure).relative_bounds_probability
    rng = np.random.default_rng(20261201)
    controls = rng.normal(1.0, 20.0, size=(20_000, 6))
    deltas = rng.normal(0.0, 1.0, size=(20_000, 6))
    share = percent_lift_batch(deltas, controls).bounded.mean()
    assert planned == pytest.approx(0.031562, rel=1e-4)
    assert abs(share - planned) <= 0.0049
