"""Parity and contract tests for the three-arm fixed-count switchback simulation core.

The vectorised float64 contrast in ``calibration.switchback_multiple_arms`` must
reproduce the shipped fixed-count route: point, standard error, degrees of
freedom and p-value, to a relative tolerance of 1e-9.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import polars as pl
import pytest

from calibration.switchback_multiple_arms import (
    arm_contrast,
    draw_schedule,
    familywise_error,
    simulate_outcomes,
)
from increment import from_switchback_frame
from increment._unit_cycle import _centered_t_tail, _fixed_count_moments
from increment.estimation.results import contrast_p_value
from increment.semantics.assignment import FixedCountOrder, SwitchbackAssignment, SwitchbackWindow
from increment.semantics.design import Randomized
from increment.semantics.models import AnalysisPlan
from tests.analysis_factory import contrast_rows, view_readout

EFFECTS = {"A": 0.0, "B": 2.0, "C": -1.0}
REL = 1e-9


def _one_seed(*, counts, units, cycles, shared, seed, duplicate_roster=False):
    rng = np.random.default_rng(seed)
    labels = draw_schedule(rng, reps=1, units=units, cycles=cycles, counts=counts, shared=shared)
    totals = simulate_outcomes(rng, labels, effects=EFFECTS, rho=0.5, carryover=0.5)
    if duplicate_roster:
        labels = np.concatenate([labels, labels], axis=1)
        totals = np.concatenate([totals, totals], axis=1)
    return labels, totals


def _from_switchback_frame_on_positions(labels, totals, arm, control, alternative, *, shared):
    """Route one replicate's arm and control positions through the shipped frame route.

    Positions are relabelled in order within each cycle, so each kept position is one
    period with one step and no washout or carryover.
    """
    lab = labels[0]
    tot = totals[0]
    units, cycles, positions = lab.shape
    rows = []
    for u in range(units):
        for c in range(cycles):
            period = 0
            for k in range(positions):
                if lab[u, c, k] in (arm, control):
                    rows.append(
                        {
                            "unit": f"u{u}",
                            "cycle": c,
                            "period": period,
                            "step": 0,
                            "group": str(lab[u, c, k]),
                            "response": float(tot[u, c, k]),
                        }
                    )
                    period += 1
    frame = pl.DataFrame(rows)
    k_sub = int(np.isin(lab[0, 0], [arm, control]).sum())
    m = int((lab[0, 0] == arm).sum())
    assignment = SwitchbackAssignment(
        periods_per_cycle=k_sub,
        sequence=FixedCountOrder(
            treated_periods=m,
            independence_unit="shared_block" if shared else "unit_cycle",
        ),
        window=SwitchbackWindow(washout_steps=0, observation_steps=1, carryover_order=0),
    )
    design = Randomized(
        control_group=control,
        allocation={control: (k_sub - m) / k_sub, arm: m / k_sub},
    )
    experiment, reader = from_switchback_frame(
        frame,
        unit="unit",
        cycle="cycle",
        period="period",
        step="step",
        group="group",
        metrics={"response": "mean"},
        identification=design,
        assignment=assignment,
        plan=AnalysisPlan(alternative=alternative, primary="response"),
    )
    (row,) = contrast_rows(view_readout(experiment, reader))
    return row


def _shipped_fixed_count_moments(labels, totals, arm, control, *, k, m, shared, alternative):
    """Exact shipped moments for one replicate with ``k`` subset periods and ``m`` arm periods."""
    lab = labels[0]
    tot = totals[0]
    units, cycles, _ = lab.shape
    treated = {}
    controls = {}
    for u in range(units):
        for c in range(cycles):
            sub = [j for j in range(lab.shape[2]) if lab[u, c, j] in (arm, control)]
            assert len(sub) == k
            treated[u, c] = sum(Fraction(float(tot[u, c, j])) for j in sub if lab[u, c, j] == arm)
            controls[u, c] = sum(
                Fraction(float(tot[u, c, j])) for j in sub if lab[u, c, j] == control
            )
    if shared:
        groups = [[(u, c) for u in range(units)] for c in range(cycles)]
        per_replicate = units
    else:
        groups = [[(u, c) for c in range(cycles)] for u in range(units)]
        per_replicate = cycles
    numerators = []
    for group in groups:
        t = sum(treated[g] for g in group)
        cc = sum(controls[g] for g in group)
        numerators.append((k - m) * t - m * cc)
    n = len(numerators)
    total, m2 = _fixed_count_moments(numerators, n, per_replicate * m * (k - m))
    center = total / n
    se = math.sqrt(m2) / math.sqrt(n - 1) / math.sqrt(n)
    p, _ = _centered_t_tail(center, se, float(n - 1), null_abs=0.0, alternative=alternative)
    return float(center), se, float(n - 1), p


SCHEDULES = {
    "K6_A2_B2_C2": {"A": 2, "B": 2, "C": 2},
    "K4_A2_B1_C1": {"A": 2, "B": 1, "C": 1},
    "K3_A1_B1_C1": {"A": 1, "B": 1, "C": 1},
}


@pytest.mark.integration
@pytest.mark.parametrize("alternative", ["two-sided", "greater", "less"])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("schedule", list(SCHEDULES))
def test_fixed_count_contrast_matches_shipped_route(schedule, shared, alternative):
    counts = SCHEDULES[schedule]
    for arm, control in [("B", "A"), ("C", "A")]:
        labels, totals = _one_seed(counts=counts, units=4, cycles=14, shared=shared, seed=3)
        m = counts[arm]
        subset_k = counts[arm] + counts[control]
        ours = arm_contrast(labels, totals, arm, control, shared=shared, alternative=alternative)
        point, se, dof, p = _shipped_fixed_count_moments(
            labels, totals, arm, control, k=subset_k, m=m, shared=shared, alternative=alternative
        )
        assert ours.point[0] == pytest.approx(point, rel=REL)
        assert ours.se[0] == pytest.approx(se, rel=REL)
        assert ours.dof[0] == pytest.approx(dof, rel=REL)
        assert ours.p[0] == pytest.approx(p, rel=REL)


@pytest.mark.integration
@pytest.mark.parametrize("alternative", ["two-sided", "greater", "less"])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize(
    ("schedule", "arm"),
    [("K6_A2_B2_C2", "B"), ("K6_A2_B2_C2", "C"), ("K4_A2_B1_C1", "B"), ("K4_A2_B1_C1", "C")],
)
def test_fixed_count_contrast_matches_shipped_frame_route(schedule, arm, shared, alternative):
    labels, totals = _one_seed(
        counts=SCHEDULES[schedule], units=4, cycles=14, shared=shared, seed=11
    )
    ours = arm_contrast(labels, totals, arm, "A", shared=shared, alternative=alternative)
    row = _from_switchback_frame_on_positions(labels, totals, arm, "A", alternative, shared=shared)
    assert float(row.estimate.value) == pytest.approx(ours.point[0], rel=REL)
    assert float(row.standard_error) == pytest.approx(ours.se[0], rel=REL)
    assert float(row.dof) == pytest.approx(ours.dof[0], rel=REL)
    assert contrast_p_value(row) == pytest.approx(ours.p[0], rel=REL)


def test_copying_the_roster_leaves_the_shared_contrast_unchanged():
    counts = SCHEDULES["K6_A2_B2_C2"]
    labels, totals = _one_seed(counts=counts, units=2, cycles=10, shared=True, seed=5)
    base = arm_contrast(labels, totals, "B", "A", shared=True, alternative="two-sided")
    labels, totals = _one_seed(
        counts=counts, units=2, cycles=10, shared=True, seed=5, duplicate_roster=True
    )
    doubled = arm_contrast(labels, totals, "B", "A", shared=True, alternative="two-sided")
    assert doubled.point[0] == pytest.approx(base.point[0], rel=REL)
    assert doubled.se[0] == pytest.approx(base.se[0], rel=REL)
    assert doubled.p[0] == pytest.approx(base.p[0], rel=REL)


def test_familywise_error_counts_any_null_arm_rejection():
    rejected = np.array([[True, False], [False, True], [False, False]])
    point = np.array([[1.0, -1.0], [2.0, 3.0], [0.5, -0.5]])
    null_arms = np.array([True, False])
    assert familywise_error(rejected, point, null_arms).tolist() == [True, False, False]
    assert familywise_error(rejected, point, np.array([False, True])).tolist() == [
        False,
        True,
        False,
    ]


def test_two_sided_rejection_with_negative_point_is_familywise_error():
    rejected = np.array([[True, False]])
    point = np.array([[-1.5, 0.2]])
    null_arms = np.array([True, True])
    assert familywise_error(rejected, point, null_arms).tolist() == [True]


def _mean_point(*, carryover, reps, seed):
    rng = np.random.default_rng(seed)
    labels = draw_schedule(
        rng,
        reps=reps,
        units=4,
        cycles=14,
        counts=SCHEDULES["K6_A2_B2_C2"],
        shared=False,
    )
    totals = simulate_outcomes(rng, labels, effects=EFFECTS, rho=0.0, carryover=carryover)
    return arm_contrast(
        labels, totals, "B", "A", shared=False, alternative="two-sided"
    ).point.mean()


def test_carryover_shrinks_the_arm_contrast_when_the_arm_has_an_effect():
    without = _mean_point(carryover=0.0, reps=400, seed=9)
    with_spill = _mean_point(carryover=0.5, reps=400, seed=9)
    assert with_spill < without
