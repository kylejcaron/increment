"""Parity and contract tests for the three-arm fixed-count switchback simulation core.

The vectorised float64 contrast in ``calibration.switchback_multiple_arms`` must
reproduce the shipped fixed-count route: point, standard error, degrees of
freedom and p-value, to a relative tolerance of 1e-9.
"""

from __future__ import annotations

import json
import math
from fractions import Fraction

import numpy as np
import polars as pl
import pytest
from scipy.stats import beta

from calibration.switchback_multiple_arms import (
    ALTERNATIVE_REPS,
    ANCHORS,
    CHUNK_ELEMENTS,
    GRID,
    NULL_REPS,
    arm_contrast,
    arm_contrasts,
    arm_effects,
    clopper_pearson,
    counted_rejections,
    detectable_inflation,
    draw_schedule,
    familywise_error,
    level_for,
    main,
    make_cell,
    passes,
    reps_for,
    run_cell,
    select_cells,
    selected_cells,
    simulate_outcomes,
)
from increment import from_switchback_frame
from increment._unit_cycle import _centered_t_tail, _fixed_count_moments
from increment.compatibility import _conservative_divide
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
    """Route one Monte Carlo draw's arm and control positions through the shipped frame route.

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
    """Exact shipped moments of one Monte Carlo draw: ``k`` subset periods, ``m`` arm periods."""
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
@pytest.mark.grid(
    "Each schedule, grain and alternative changes the draw layout or the tail, so each runs the shipped route on its own."
)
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
@pytest.mark.grid(
    "Each schedule, arm, grain and alternative runs the frame route on its own draws."
)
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
    assert familywise_error(rejected, np.array([True, False])).tolist() == [True, False, False]
    assert familywise_error(rejected, np.array([False, True])).tolist() == [False, True, False]


def test_arm_effects_assigns_each_label_its_declared_effect():
    labels = np.array([[[["A", "B"], ["B", "A"]]]])
    effects = arm_effects(labels, {"A": 0.0, "B": 2.0})
    assert effects.shape == labels.shape
    assert np.array_equal(effects, np.array([[[[0.0, 2.0], [2.0, 0.0]]]]))


def test_arm_effects_refuses_an_undeclared_label():
    labels = np.array([[[["A", "C"]]]])
    with pytest.raises(KeyError):
        arm_effects(labels, {"A": 0.0, "B": 2.0})


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("alternative", ["two-sided", "greater", "less"])
def test_arm_contrasts_match_the_per_arm_contrast_exactly(shared, alternative):
    counts = SCHEDULES["K6_A2_B2_C2"]
    rng = np.random.default_rng(23)
    labels = draw_schedule(rng, reps=3, units=4, cycles=5, counts=counts, shared=shared)
    totals = rng.standard_normal(labels.shape)
    both = arm_contrasts(labels, totals, ("B", "C"), "A", shared=shared, alternative=alternative)
    assert set(both) == {"B", "C"}
    for arm in ("B", "C"):
        single = arm_contrast(labels, totals, arm, "A", shared=shared, alternative=alternative)
        for field in ("point", "se", "dof", "p", "available"):
            assert np.array_equal(getattr(both[arm], field), getattr(single, field)), (arm, field)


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


_SMALL = make_cell("null", "K3_A1_B1_C1", 4, 14, "unit_cycle", "two-sided", 0.5, 0.0)
_SMALL_ALT = make_cell("alternative", "K3_A1_B1_C1", 4, 14, "unit_cycle", "two-sided", 0.5, 0.5)
_NULL_K6_U10_C28_UNIT_TWO_SIDED = make_cell(
    "null", "K6_A2_B2_C2", 10, 28, "unit_cycle", "two-sided", 0.0, 0.0
)


def _block(lo):
    return {"k": 0, "n": 20000, "rate": lo, "ci99": [lo, lo]}


def _records(
    *,
    alpha,
    type_one_lo=None,
    partial_null_by_comparison_lo=0.0,
    familywise_lo=0.0,
    power=0.0,
    unavailable=None,
):
    """A complete record set for one design cell at one level key."""
    type_one_lo = {"B": 0.0, "C": 0.0} if type_one_lo is None else type_one_lo
    unavailable = {"B": 0, "C": 0} if unavailable is None else unavailable
    design = {
        "schedule": "K3_A1_B1_C1",
        "units": 4,
        "cycles": 14,
        "grain": "unit_cycle",
        "alternative": "two-sided",
    }
    level = level_for(alpha)
    records = []
    for rho in (0.0, 0.5):
        null_entry = {
            "level": level,
            "familywise": _block(familywise_lo),
            "type_one_by_comparison": {arm: _block(lo) for arm, lo in type_one_lo.items()},
        }
        null_record = {"kind": "null", "rho": rho, "carryover": 0.0, "unavailable": unavailable}
        records.append({**null_record, **design, alpha: null_entry})
    for rho in (0.0, 0.5):
        for carryover in (0.0, 0.5):
            alt_entry = {
                "level": level,
                "familywise": _block(familywise_lo),
                "partial_null_by_comparison": {"C": _block(partial_null_by_comparison_lo)},
                "power_by_comparison": {"B": _block(power)},
            }
            alt_record = {
                "kind": "alternative",
                "rho": rho,
                "carryover": carryover,
                "unavailable": unavailable,
            }
            records.append({**alt_record, **design, alpha: alt_entry})
    return records


def test_same_seed_reproduces_identical_record():
    a, b = run_cell(_SMALL, reps=500), run_cell(_SMALL, reps=500)
    assert {k: v for k, v in a.items() if k != "wall_seconds"} == {
        k: v for k, v in b.items() if k != "wall_seconds"
    }


def test_record_carries_every_level():
    record = run_cell(_SMALL_ALT, reps=500)
    assert {
        "0.01",
        "0.01/2",
        "0.01/4",
        "0.01/6",
        "0.05",
        "0.05/2",
        "0.05/4",
        "0.05/6",
        "0.10",
        "0.10/2",
        "0.10/4",
        "0.10/6",
    } <= record.keys()
    assert {"partial_null_by_comparison", "power_by_comparison", "familywise"} <= record[
        "0.05/2"
    ].keys()
    # two primaries on a three-arm design (2 x 2 non-control arms)
    assert record["0.05/4"]["level"] == _conservative_divide(0.05, 4)


def test_carryover_records_use_the_large_effect():
    alternatives = [c for c in GRID + ANCHORS if c.kind == "alternative"]
    assert {(c.carryover, abs(c.effects["B"]), c.effects["C"]) for c in alternatives} == {
        (0.0, 2.0, 0.0),
        (0.5, 10.0, 0.0),
    }
    assert all((c.effects["B"] < 0) == (c.alternative == "less") for c in alternatives)


def test_grid_and_anchor_sizes_match_the_protocol():
    assert len(GRID) == 972
    assert sum(c.kind == "null" for c in GRID) == 324
    assert len(ANCHORS) == 108
    assert sum(c.kind == "null" for c in ANCHORS) == 36


def test_anchor_cells_run_at_grid_reps():
    assert {(c.units, c.cycles) for c in ANCHORS} == {(60, 112)}
    assert {reps_for(c) for c in ANCHORS if c.kind == "null"} == {20000}
    assert {reps_for(c) for c in ANCHORS if c.kind == "alternative"} == {5000}


def test_timing_selector_picks_one_null_cell():
    cells = select_cells("null K6 U40 C56 unit two-sided rho=0.0")
    assert [c.cell_id for c in cells] == [
        "null/K6_A2_B2_C2/U40/C56/unit_cycle/two-sided/rho0.0/carry0.0"
    ]


def test_clopper_pearson_bounds_match_beta_quantiles():
    assert clopper_pearson(50, 1000, 0.99) == pytest.approx(
        (beta.ppf(0.005, 50, 951), beta.ppf(0.995, 51, 950))
    )


@pytest.mark.parametrize(
    ("key", "null_expected", "partial_expected"),
    [
        ("0.01", 0.0119, 0.0139),
        ("0.01/2", 0.0064, 0.0079),
        ("0.01/4", 0.0035, 0.0045),
        ("0.01/6", 0.0025, 0.0035),
        ("0.05", 0.0540, 0.0583),
        ("0.05/2", 0.0279, 0.0309),
        ("0.05/4", 0.0146, 0.0169),
        ("0.05/6", 0.0101, 0.0119),
        ("0.10", 0.1055, 0.1111),
        ("0.10/2", 0.0540, 0.0583),
        ("0.10/4", 0.0279, 0.0309),
        ("0.10/6", 0.0191, 0.0217),
    ],
)
def test_detection_resolution_matches_the_protocol_table(key, null_expected, partial_expected):
    assert detectable_inflation(level_for(key), reps=NULL_REPS) == pytest.approx(
        null_expected, abs=5e-5
    )
    assert detectable_inflation(level_for(key), reps=ALTERNATIVE_REPS) == pytest.approx(
        partial_expected, abs=5e-5
    )


def test_zero_standard_error_rep_is_recorded_as_non_rejection():
    rng = np.random.default_rng(3)
    labels = np.full((2, 4, 3, 2), "A")
    labels[..., 1] = "B"
    totals = rng.normal(size=(2, 4, 3, 2))
    totals[0] = 5.0  # constant outcomes: zero standard error in Monte Carlo draw 0
    contrast = arm_contrast(labels, totals, "B", "A", shared=False, alternative="two-sided")
    assert contrast.available.tolist() == [False, True]
    assert contrast.p[0] == 1.0


def test_pass_rule_fails_a_cell_on_partial_null_by_comparison_alone():
    assert not passes(
        _records(
            alpha="0.05", type_one_lo={"B": 0.03, "C": 0.03}, partial_null_by_comparison_lo=0.07
        ),
        alpha="0.05",
    )


def test_pass_rule_ignores_power():
    assert passes(
        _records(
            alpha="0.05",
            familywise_lo=0.03,
            type_one_lo={"B": 0.03, "C": 0.03},
            partial_null_by_comparison_lo=0.03,
            power=0.10,
        ),
        alpha="0.05",
    )


def test_pass_rule_fails_on_one_comparison_type_one_alone():
    records = _records(
        alpha="0.05",
        familywise_lo=0.03,
        type_one_lo={"B": 0.03, "C": 0.06},
        partial_null_by_comparison_lo=0.03,
    )
    assert not passes(records, alpha="0.05")


def test_split_level_is_judged_against_its_own_level():
    records = _records(
        alpha="0.05/2", type_one_lo={"B": 0.03, "C": 0.01}, partial_null_by_comparison_lo=0.02
    )
    # 0.03 > 0.025 = 0.05/2
    assert not passes(records, alpha="0.05/2")


@pytest.mark.slow
@pytest.mark.parameter_recovery
def test_null_small_cell_shows_no_familywise_excess():
    record = run_cell(_NULL_K6_U10_C28_UNIT_TWO_SIDED, reps=20000)
    assert all(
        record[f"{a}/2"]["familywise"]["ci99"][0] <= float(a) for a in ("0.01", "0.05", "0.10")
    )


def test_overlapping_selectors_run_each_cell_once():
    selector = "null K6 U40 C56 unit two-sided rho=0.0"
    assert len(selected_cells(f"{selector},{selector}")) == 1


def test_campaign_refuses_to_overwrite_existing_records(tmp_path):
    (tmp_path / "records.jsonl").write_text("kept\n")
    with pytest.raises(FileExistsError):
        main(["--out", str(tmp_path), "--cells", "null K3 U4 C14 unit two-sided rho=0.5"])
    assert (tmp_path / "records.jsonl").read_text() == "kept\n"


def _records_without_wall_seconds(out):
    records = [json.loads(line) for line in (out / "records.jsonl").read_text().splitlines()]
    for record in records:
        del record["wall_seconds"]
    return records


@pytest.mark.integration
def test_worker_records_match_serial_run_in_cell_order(tmp_path):
    # the first cell takes 20,000 Monte Carlo draws and the second 5,000, so with two workers
    # the second finishes first; the output must still lead with the first
    selector = ",".join(
        [
            "null K3 U4 C14 unit two-sided rho=0.0",
            "alternative K3 U4 C14 unit two-sided rho=0.5 carry=0.5",
            "null K3 U4 C14 shared two-sided rho=0.5",
        ]
    )
    assert main(["--out", str(tmp_path / "serial"), "--cells", selector, "--workers", "1"]) == 0
    assert main(["--out", str(tmp_path / "parallel"), "--cells", selector, "--workers", "2"]) == 0
    serial = _records_without_wall_seconds(tmp_path / "serial")
    assert [record["cell"] for record in serial] == [
        "null/K3_A1_B1_C1/U4/C14/unit_cycle/two-sided/rho0.0/carry0.0",
        "alternative/K3_A1_B1_C1/U4/C14/unit_cycle/two-sided/rho0.5/carry0.5",
        "null/K3_A1_B1_C1/U4/C14/shared_block/two-sided/rho0.5/carry0.0",
    ]
    assert _records_without_wall_seconds(tmp_path / "parallel") == serial


def test_wrong_sign_rejection_of_a_non_null_arm_is_not_power():
    p = np.array([[0.001, 0.001], [0.001, 0.001]])
    point = np.array([[-3.0, 3.0], [3.0, -3.0]])
    counted = counted_rejections(p, point, 0.01, np.array([2.0, 0.0]))
    # B (effect +2) counts only with a positive point; C is null, so any sign counts
    assert counted.tolist() == [[False, True], [True, True]]


def test_pass_rule_rejects_records_from_different_cells():
    records = _records(alpha="0.05")
    records[0] = {**records[0], "units": 10}
    with pytest.raises(ValueError):
        passes(records, alpha="0.05")


def test_pass_rule_refuses_draws_without_a_standard_error():
    with pytest.raises(ValueError):
        passes(_records(alpha="0.05", unavailable={"B": 1, "C": 0}), alpha="0.05")


def test_chunk_is_recorded_with_the_record():
    assert run_cell(_SMALL, reps=500)["chunk"] == CHUNK_ELEMENTS // (4 * 14 * 3)


def test_partial_null_verdicts_resolve_at_alternative_reps():
    # partial-null verdicts use ALTERNATIVE_REPS Monte Carlo draws, so they resolve more coarsely
    coarse = detectable_inflation(level_for("0.05"), reps=ALTERNATIVE_REPS)
    assert coarse > detectable_inflation(level_for("0.05"))
