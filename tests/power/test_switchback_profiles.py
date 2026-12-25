"""Design-matched power counts a refusal as an attempted, unsuccessful decision."""

import hashlib
import json
import math
import sys
from collections import Counter
from fractions import Fraction
from itertools import product

import numpy as np
import polars as pl
import pytest
from scipy.stats import binomtest, t

from increment import from_switchback_frame, run
from increment._switchback_draw import draw_arm_labels
from increment.errors import InvalidRequestError
from increment.estimation.contrast import estimate_contrast
from increment.estimation.decision_types import ContrastDecisionProcedure
from increment.estimation.results import contrast_stat_sig
from increment.power._planning_rule import planning_procedure
from increment.power.switchback import SwitchbackBaseline
from increment.power.switchback_profiles import (
    _MAX_WINDOWS,
    SwitchbackConversionBaseline,
    SwitchbackProfilePlan,
    SwitchbackTrajectoryBaseline,
    _exact_integers,
    _multi_arm_admission,
    _multi_arm_assignments,
    _multi_arm_designs,
    _multi_arm_trajectory_draws,
    _pair_contrasts,
    _profile_plan,
    _simulate_power,
    _trajectory_table,
    switchback_profile_plan,
)
from increment.semantics.assignment import SwitchbackAssignment
from increment.semantics.design import Randomized
from increment.semantics.models import AnalysisPlan
from increment.semantics.unit_cycle import UnitCycleTApproximation
from increment.switchback import _unsupported_pair_positions
from increment.workflows import planning_baseline
from tests.analysis_factory import bound_source, contrast_rows, view_readout


def assignment(k=5, m=4, shared=True, p=None):
    grain = "shared_block" if shared else "unit_cycle"
    sequence = (
        {"scheme": "fixed_count", "treated_periods": m, "independence_unit": grain}
        if p is None
        else {
            "scheme": "shared_schedule" if shared else "independent_bernoulli_order",
            "probability_ct": p,
        }
    )
    return SwitchbackAssignment.model_validate(
        {
            "periods_per_cycle": k,
            "sequence": sequence,
            "window": {"washout_steps": 1, "observation_steps": 4, "carryover_order": 1},
        }
    )


def model_args(a, roster=("a",), cycles=1):
    return {
        "assignment": a,
        "metric": "outcome",
        "control_group": "C",
        "treatment_group": "T",
        "roster": roster,
        "cycles_per_unit": cycles,
    }


# One primary, outcome: for two arms it compiles to procedure(a), for several arms to
# procedure(a) at its level split across the treatment arms.
PLAN = AnalysisPlan(primary=("outcome",))


def procedure(a, **changes):
    return ContrastDecisionProcedure.model_validate(
        dict(
            {
                "metric": "outcome",
                "role": "primary",
                "alpha": 0.05,
                "null_abs": 0.0,
                "alternative": "two-sided",
                "reference": (
                    UnitCycleTApproximation()
                    if a.sequence.independence_unit == "unit_cycle"
                    else None
                ),
            },
            **changes,
        )
    )


def decisions(xs, critical, null=0, side="two-sided"):
    n = len(xs)
    mu = sum(xs) / n
    se = math.sqrt(sum((x - mu) ** 2 for x in xs) / (n * (n - 1)))
    if not se:
        return "zero_se"
    z = (mu - null) / se
    statistic = abs(z) if side == "two-sided" else -z if side == "less" else z
    return "rejected" if statistic > critical else "kept"


def assert_law(row, expected):
    total = sum(expected.values())
    for key in ("zero_se", "admission_failures", "decision_failures", "rejected"):
        p = expected[key] / total
        assert getattr(row, key) / row.attempts == pytest.approx(
            p, abs=6 * math.sqrt(p * (1 - p) / row.attempts)
        )
    assert row.power_lower <= expected["rejected"] / total <= row.power_upper
    assert row.power == row.rejected / row.attempts


def test_decision_oracle_requires_strict_null_exclusion():
    assert decisions([0, 2], 1, null=0) == "kept"
    assert decisions([0, 2], math.nextafter(1, 0), null=0) == "rejected"


@pytest.mark.parametrize(("shift", "rejected"), [(0.5, False), (0.75, True)])
def test_fixed_count_joint_admission_not_product_of_marginals(shift, rejected):
    critical = t.isf(0.025, 4)
    counts = Counter()
    for control_positions in product(range(5), repeat=5):
        values = [shift + (-1 if j == 0 else 0.25) for j in control_positions]
        key = (
            decisions(values, critical)
            if len(set(control_positions)) == 5
            else "admission_failures"
        )
        counts[key] += 1
    assert counts == {"admission_failures": 3005, ("rejected" if rejected else "kept"): 120}
    a = assignment()
    roster = ("site-a", "site-b", "site-c")
    block = ((1, 0, 0, 0, 0),) * len(roster)
    b = SwitchbackTrajectoryBaseline(**model_args(a, roster), profiles=(block,))
    plan = switchback_profile_plan(b, PLAN, sizes=[5], effects=[shift], seed=41, mc_error=0.001)
    assert_law(plan.points[0], counts)
    assert plan.baseline.planning_grain == "shared_block"
    assert plan.reference == "block_t"
    assert plan.grid_size(shift).status == plan.grid_mde(5).status == "not_attained"
    assert SwitchbackProfilePlan.model_validate_json(plan.model_dump_json()) == plan

    def bind(frame):
        return from_switchback_frame(
            frame,
            unit="u",
            cycle="c",
            period="p",
            step="s",
            group="arm",
            metrics={"outcome": "mean"},
            assignment=a,
            identification=Randomized(control_group="C", allocation={"C": 0.2, "T": 0.8}),
        )

    for positions in ((0, 1, 2, 3, 4), (0, 0, 1, 2, 3)):
        rows = [
            {
                "u": u,
                "c": c,
                "p": p,
                "s": s,
                "arm": "T" if z else "C",
                "outcome": ((p == 0) + shift * z) if s == 2 else 0.0,
            }
            for u in roster
            for c, control in enumerate(positions)
            for p in range(5)
            for z in (p != control,)
            for s in range(5)
        ]
        if len(set(positions)) != 5:
            with pytest.raises(InvalidRequestError) as caught:
                bind(pl.DataFrame(rows))
            assert caught.value.context["reason"] == "missing_position_support"
            continue
        experiment, reader = bind(pl.DataFrame(rows))
        (actual,) = contrast_rows(view_readout(experiment, reader))
        fitted = planning_baseline(experiment, reader, "outcome")
        assert isinstance(fitted, SwitchbackTrajectoryBaseline)
        assert fitted.roster == roster and fitted.delta_ref == shift
        assert fitted.profiles == (block,) * 5
        assert actual.estimate is not None
        assert actual.estimate.value == shift
        assert actual.standard_error == 0.25
        assert actual.dof == 4
        assert contrast_stat_sig(actual) == rejected


@pytest.mark.parametrize("shared", [False, True])
def test_retained_window_equal_risk_discrete_law(shared):
    # Six independent window indicators and three independent orders. A common
    # shock copied into both periods would instead make *every* contrast zero.
    counts = Counter()
    common_shock = Counter()
    critical = t.isf(0.1, 2)
    for windows in product((0, 1), repeat=6):
        for orders in product((-1, 1), repeat=3):
            x = [Fraction(s * (windows[2 * i + 1] - windows[2 * i])) for i, s in enumerate(orders)]
            key = (
                "admission_failures" if shared and len(set(orders)) == 1 else decisions(x, critical)
            )
            counts[key] += 1
            if windows[::2] == windows[1::2]:
                common_shock[key] += 1
    assert counts["rejected"] == (72 if shared else 96)
    assert sum(counts.values()) == 512
    assert common_shock["zero_se"] == (48 if shared else 64)
    assert common_shock["rejected"] == 0
    a = assignment(k=2, shared=shared, p=0.5)
    b = SwitchbackConversionBaseline(**model_args(a), untreated_risk=0.5)
    plan = _profile_plan(
        b, procedure(a, alpha=0.2), sizes=[3], effects=[0], seed=27, mc_error=0.001
    )
    assert_law(plan.points[0], counts)
    assert plan.reference == ("block_t" if shared else "unit_t_approximation")
    assert b.dependence == "independent_windows_and_roster_units_given_arm"


def test_fixed_count_conversion_joint_law_and_simultaneous_zero_hit_limit():
    a = assignment(k=3, m=1)
    b = SwitchbackConversionBaseline(**model_args(a, ("a", "b")), untreated_risk=0.0)
    proc = procedure(a, alpha=0.2, alternative="greater")
    plan = _profile_plan(b, proc, sizes=[3], effects=[0.0, 0.5], repetitions=4096, mc_error=0.001)
    zero, positive = plan.grid_points()
    # Two-sided Clopper-Pearson for no hits, spending half the error
    # on each tail at each of the two prespecified grid points.
    assert zero.power == zero.power_lower == 0
    assert zero.power_upper == pytest.approx(-math.expm1(math.log(0.001 / 4) / zero.attempts))
    counts = Counter()
    critical = t.isf(0.2, 2)
    for treated in product(range(3), repeat=3):
        for hits in product(range(2), repeat=6):
            x = [Fraction(a + b, 2) for a, b in zip(hits[::2], hits[1::2], strict=True)]
            key = (
                decisions(x, critical, side="greater")
                if len(set(treated)) == 3
                else "admission_failures"
            )
            counts[key] += 1
    assert_law(positive, counts)
    assert type(b).model_validate_json(b.model_dump_json()) == b


@pytest.mark.parametrize("shared", [True, False])
def test_conversion_pilot_checks_draw_count_at_the_paired_admission_boundary(shared):
    roster = ("east", "west")

    def fit(p, orders):
        ct, tc = (0, 1), (1, 0)
        mid = len(orders) // 2
        treated = (orders, orders) if shared else (orders[:mid], orders[mid:])
        return SwitchbackConversionBaseline.from_pilot(
            assignment=assignment(k=2, shared=shared, p=p),
            metric="outcome",
            control_group="C",
            treatment_group="T",
            roster=roster,
            observed=[[(1, 1)] * len(unit) for unit in treated],
            treated=[[ct if o else tc for o in unit] for unit in treated],
            delta_ref=0,
        )

    # At 40 draws and p=.8, k=17 is below the 1e-6 exact-test threshold
    # while k=18 is above. Copying the shared roster must not double the count.
    cases = [(0.8, 40, 17, False), (0.8, 40, 18, True), (0.8, 40, 40, not shared)]
    if not shared:
        cases.extend([(0.001, 2, 2, True), (math.nextafter(0.001, 0.0), 2, 2, False)])
    for p, n, k, admitted in cases:
        orders = [True] * k + [False] * (n - k)
        if admitted:
            assert fit(p, orders).untreated_risk == 1
        else:
            with pytest.raises(InvalidRequestError) as exc:
                fit(p, orders)
            assert exc.value.code == "power.switchback.baseline"


def test_weighted_pilot_risk_and_whole_repeated_window_grain():
    a = assignment(k=2, p=0.75, shared=False)
    # CT control successes have weight 1/.75; TC control failures, 1/.25.
    z = np.array([[[0, 1], [1, 0]], [[1, 0], [0, 1]]])
    y = np.array([[[1, 1], [1, 0]], [[1, 0], [1, 1]]])
    b = SwitchbackConversionBaseline.from_pilot(
        assignment=a,
        metric="outcome",
        control_group="C",
        treatment_group="T",
        roster=("b", "a"),
        observed=y,
        treated=z,
        delta_ref=0.0,
    )
    assert b.untreated_risk == 0.25
    assert (b.roster, b.cycles_per_unit, b.risk_source) == (("a", "b"), 2, "pilot_estimated")
    plan = _profile_plan(b, procedure(a, alternative="less"), sizes=[8, 60], effects=[-0.25])
    row = plan.grid_points()[0]
    assert row.attempts > row.rejected > 0
    assert plan.grid_mde(60).value == -0.25
    assert plan.grid_size(-0.25).value == 60
    with pytest.raises(InvalidRequestError) as exc:
        switchback_profile_plan(b, PLAN, sizes=[4], effects=[math.nextafter(0.75, 1.0)])
    assert exc.value.code == "power.switchback.delta"


def test_decimal_risk_at_one_accepts_endpoint_but_not_next_float():
    a = assignment(k=2, p=0.5)
    b = SwitchbackConversionBaseline(**model_args(a), untreated_risk=0.2)
    p = procedure(a, alpha=0.2)
    (row,) = _profile_plan(b, p, sizes=[3], effects=[0.8], mc_error=0.001).grid_points()
    # Exactly two of three treated-minus-control indicators must be one;
    # independent of outcomes, both shared orders occur with probability 6/8.
    probability = Fraction(6, 8) * 3 * Fraction(4, 5) ** 2 * Fraction(1, 5)
    assert row.power_lower is not None and row.power_upper is not None
    assert row.power_lower <= probability <= row.power_upper
    with pytest.raises(InvalidRequestError) as exc:
        _profile_plan(b, p, sizes=[3], effects=[math.nextafter(0.8, 1)])
    assert exc.value.code == "power.switchback.delta"


def test_trajectory_pilot_reconstruction_preserves_offsets_and_roundtrips():
    k = 10
    a = assignment(k, 1, shared=False)
    z = np.eye(k, dtype=bool)[None, :, :].repeat(2, axis=0)
    y = np.broadcast_to((2**55 + np.arange(k))[None, None, :], z.shape).copy()
    y[0] += 7

    def pilot(outcomes):
        return SwitchbackTrajectoryBaseline.from_pilot(
            assignment=a,
            metric="outcome",
            control_group="C",
            treatment_group="T",
            roster=("b", "a"),
            observed=outcomes,
            treated=z,
            delta_ref=0.25,
        )

    b = pilot(y)
    assert b.roster == ("a", "b")
    assert b.profiles[0][1][1] == 2**55 + Fraction(3, 4)
    assert b.profiles[1][0][0] == 2**55 + Fraction(27, 4)
    restored = SwitchbackTrajectoryBaseline.model_validate_json(b.model_dump_json())

    def plan(model):
        return switchback_profile_plan(
            model, PLAN, sizes=[14], effects=[1], repetitions=128, seed=5
        )

    high = plan(b)
    assert plan(restored) == high
    assert plan(pilot(y - 2**55)).points == high.points
    assert b.profile_source == "pilot_estimated"
    assert b.assignment.window.observation_steps == 4


@pytest.mark.parametrize("shared", [True, False], ids=["blocks", "units"])
def test_shifted_pilot_and_runtime_agree_at_a_large_null(shared):
    # Removing the pilot shift D leaves position effects (-2, 0, 2).
    # With one treated position the corresponding contrasts are (-3, 0, 3).
    # Every admitted three-replicate schedule is a permutation of those three.
    d = 2**55
    a = assignment(3, 1, shared=shared)
    roster = ("a",) if shared else ("a", "b", "c")
    pilot_z = np.eye(3, dtype=bool).reshape(len(roster), -1, 3)
    position = np.array([-2, 0, 2])
    baseline = SwitchbackTrajectoryBaseline.from_pilot(
        assignment=a,
        metric="outcome",
        control_group="C",
        treatment_group="T",
        roster=roster,
        observed=position + d * pilot_z,
        treated=pilot_z,
        delta_ref=d,
    )
    shift = d + 8
    proc = procedure(a, null_abs=d)
    (planned,) = _profile_plan(
        baseline, proc, sizes=[3], effects=[shift], repetitions=128, seed=41
    ).grid_points()
    assert 0 < planned.rejected == planned.attempts - planned.admission_failures

    # Rotate the assignments and apply the new shift to the pilot's untreated totals.
    schedule = np.roll(pilot_z, 1, axis=2)
    rows = [
        {
            "u": roster[u],
            "c": c,
            "p": p,
            "s": s,
            "arm": "T" if schedule[u, c, p] else "C",
            "outcome": int(position[p] + shift * schedule[u, c, p]) if s == 2 else 0,
        }
        for u, c, p in np.ndindex(schedule.shape)
        for s in range(5)
    ]
    _, reader = from_switchback_frame(
        pl.DataFrame(rows),
        unit="u",
        cycle="c",
        period="p",
        step="s",
        group="arm",
        metrics={"outcome": "mean"},
        assignment=a,
        identification=Randomized(control_group="C", allocation={"C": 2 / 3, "T": 1 / 3}),
    )
    source = bound_source(reader)
    (row,) = estimate_contrast(source.contrast_stats(source.metrics[0]), proc).results
    assert row.standard_error == pytest.approx(math.sqrt(3))
    assert row.estimate is not None and row.estimate.lb == d
    assert contrast_stat_sig(row) is True  # 8/sqrt(3) exceeds t(.975, 2).


def test_whole_unit_bootstrap_preserves_cycles_and_shared_roster_dependence():
    a = assignment(3, 1, shared=False)
    flat = (0, 0, 0)
    spike = (1, 0, 0)
    b = SwitchbackTrajectoryBaseline(
        **model_args(a, ("a", "b"), 2), profiles=((flat, flat), (spike, spike))
    )
    counts = Counter()
    critical = t.isf(0.2, 1)
    for profiles in product(range(2), repeat=2):
        for treated in product(range(3), repeat=4):
            xs = [
                Fraction(1, 2)
                + profile
                * sum(1 if j == 0 else Fraction(-1, 2) for j in treated[2 * i : 2 * i + 2])
                / 2
                for i, profile in enumerate(profiles)
            ]
            key = (
                decisions(xs, critical, side="greater")
                if len(set(treated)) == 3
                else "admission_failures"
            )
            counts[key] += 1
    plan = _profile_plan(
        b, procedure(a, alternative="greater", alpha=0.2), sizes=[2], effects=[0.5], mc_error=0.001
    )
    assert_law(plan.points[0], counts)
    # A block samples the *same* two profiles, whose position effects cancel.
    shared = assignment(3, 1)
    blocks = SwitchbackTrajectoryBaseline(
        **model_args(shared, ("a", "b")), profiles=((spike, (-1, 0, 0)),)
    )
    row = switchback_profile_plan(blocks, PLAN, sizes=[8], effects=[0.5]).grid_points()[0]
    assert row.admission_failures + row.zero_se == row.attempts and row.zero_se > 0


def test_grid_first_crossing_requires_ruling_out_smaller_candidates():
    a = assignment(k=2, p=0.5, shared=False)
    b = SwitchbackConversionBaseline(**model_args(a), untreated_risk=0.5)
    p = procedure(a, alternative="greater")
    plan = _profile_plan(b, p, sizes=[4, 40], effects=[0, 0.5], target_power=0.75, repetitions=2048)
    assert (plan.grid_mde(40).status, plan.grid_mde(40).value) == ("attained", 0.5)
    assert (plan.grid_size(0.5).status, plan.grid_size(0.5).value) == ("attained", 40)
    # Re-use the same fixed draws, put target inside the *first* row's band.
    first = next(row for row in plan.grid_points() if row.n == 4 and row.delta == 0.5)
    assert first.power_lower is not None and first.power_upper is not None
    target = (first.power_lower + first.power_upper) / 2
    ambiguous = _profile_plan(
        b, p, sizes=[4, 40], effects=[0, 0.5], target_power=target, repetitions=2048
    )
    assert ambiguous.grid_size(0.5).status == "undecided"
    assert ambiguous.grid_size(0.5).value is None
    last = ambiguous.grid_points()[-1].power_lower
    assert last is not None and last > target


def test_pilot_keeps_measured_periods_when_caller_edits_sorted_pandas_panel():
    import pandas as pd

    panel = pd.DataFrame(
        {
            "unit": "a",
            "cycle": c,
            "period": p,
            "step": 0,
            "arm": "T" if c == p else "C",
            "outcome": p + 10 * (c == p),
        }
        for c in range(3)
        for p in range(3)
    )
    experiment, reader = from_switchback_frame(
        panel,
        unit="unit",
        cycle="cycle",
        period="period",
        step="step",
        group="arm",
        metrics={"outcome": "mean"},
        assignment=SwitchbackAssignment.model_validate(
            {
                "periods_per_cycle": 3,
                "sequence": {
                    "scheme": "fixed_count",
                    "treated_periods": 1,
                    "independence_unit": "shared_block",
                },
                "window": {"washout_steps": 0, "observation_steps": 1},
            }
        ),
        identification=Randomized(control_group="C", allocation={"C": 2 / 3, "T": 1 / 3}),
    )
    panel.loc[0, "outcome"] = 1010
    with reader:
        fitted = planning_baseline(experiment, reader, "outcome")
    assert isinstance(fitted, SwitchbackTrajectoryBaseline)
    assert fitted.delta_ref == 10
    assert fitted.profiles == (((0, 1, 2),),) * 3


def test_unrepresentable_period_totals_cancel_before_runtime_and_planning_contrast():
    a = assignment(3, 1)
    rows = [
        {
            "unit": "a",
            "cycle": c,
            "period": j,
            "step": s,
            "group": "T" if c == j else "C",
            "outcome": (0.0, 0.0, 1e308, 1e308, float((j == 0) + 10 * (c == j)))[s],
        }
        for c in range(3)
        for j in range(3)
        for s in range(5)
    ]
    experiment, reader = from_switchback_frame(
        pl.DataFrame(rows),
        unit="unit",
        cycle="cycle",
        period="period",
        step="step",
        group="group",
        metrics={"outcome": "mean"},
        assignment=a,
        identification=Randomized(control_group="C", allocation={"C": 2 / 3, "T": 1 / 3}),
    )
    (actual,) = contrast_rows(view_readout(experiment, reader))
    assert actual.estimate is not None
    assert actual.estimate.value == 10
    assert actual.standard_error == pytest.approx(0.5)
    assert contrast_stat_sig(actual)
    fitted = planning_baseline(experiment, reader, "outcome")
    assert isinstance(fitted, SwitchbackTrajectoryBaseline)
    offset = 2 * Fraction(1e308)
    assert fitted.profiles == (((offset + 1, offset, offset),),) * 3
    (row,) = switchback_profile_plan(fitted, PLAN, sizes=[3], effects=[10], mc_error=0.001).points
    # The six permutations each give contrasts 11, 9.5, 9.5 in some order.
    assert_law(row, Counter(admission_failures=21, rejected=6))


def test_out_of_range_report_is_not_a_rejection_and_remains_in_denominator():
    a = assignment(3, 1)
    bound = sys.float_info.max
    # Every admitted experiment treats the first position at least once;
    # its contrast 2 * bound cannot be represented even after subtraction.
    b = SwitchbackTrajectoryBaseline(**model_args(a), profiles=(((bound, -bound, -bound),),))
    p = switchback_profile_plan(b, PLAN, sizes=[6], effects=[0], repetitions=256)
    row = p.grid_points()[0]
    assert row.admission_failures + row.decision_failures == row.attempts
    assert row.decision_failures > 0 and row.rejected == 0


def test_planner_refuses_mismatched_reference_and_invalid_models():
    a = assignment(3, 1)
    b = SwitchbackTrajectoryBaseline(**model_args(a), profiles=(((1, 0, 0),),))
    for proc in (
        procedure(a, reference=UnitCycleTApproximation()),
        procedure(a, metric="other"),
        procedure(a, forecast_column="pre"),
    ):
        with pytest.raises(InvalidRequestError) as exc:
            _profile_plan(b, proc, sizes=[2], effects=[0])
        assert exc.value.code == "power.switchback.plan"
    with pytest.raises(InvalidRequestError) as exc:
        SwitchbackTrajectoryBaseline(**model_args(a), profiles=(((1, 0),),))
    assert exc.value.code == "power.switchback.baseline"
    with pytest.raises(InvalidRequestError) as exc:
        switchback_profile_plan(b, PLAN, sizes=[2**50], effects=[0])
    assert exc.value.code == "power.switchback.n"
    with pytest.raises(InvalidRequestError) as exc:
        SwitchbackBaseline(
            assignment=a,
            metric="outcome",
            control_group="C",
            treatment_group="T",
            aggregation="sum",
            estimand="retained_window_total_difference",
            shared_roster=("a",),
            delta_ref=0,
            sd_a=1,
            sd_g=0,
            rho=0,
        )
    assert exc.value.code == "power.switchback.baseline"


def test_shared_trajectory_plan_is_not_capped_by_roster_size():
    # A shared block simulates its roster average, one row of five positions.
    a = assignment()
    roster = tuple(f"site-{i:03d}" for i in range(600))
    b = SwitchbackTrajectoryBaseline(
        **model_args(a, roster), profiles=(((1, 0, 0, 0, 0),) * len(roster),)
    )
    (row,) = switchback_profile_plan(
        b, PLAN, sizes=[96], effects=[2], repetitions=256
    ).grid_points()
    # Block contrasts are 2 - 1 or 2 + 1/4, and an admitted schedule has both:
    # the mean is at least 2 - 91/96 and the standard error at most
    # sqrt(1.25**2 / 4 / 95), so t > 16 and every admitted schedule rejects.
    assert row.n == 96
    assert 0 < row.rejected == row.attempts - row.admission_failures


def test_shared_conversion_plan_still_counts_every_roster_member():
    # Each roster member draws its own windows: 96 * 600 * 5 exceeds 262,144.
    a = assignment()
    roster = tuple(f"site-{i:03d}" for i in range(600))
    b = SwitchbackConversionBaseline(**model_args(a, roster), untreated_risk=0.5)
    with pytest.raises(InvalidRequestError) as exc:
        switchback_profile_plan(b, PLAN, sizes=[96], effects=[0], repetitions=1)
    assert exc.value.code == "power.switchback.n"
    assert exc.value.context["field"] == "n"
    assert exc.value.context["value"] == 96


MULTI_ARM_UNTREATED = (
    (10, 20, 30, 40),
    (50, 60, 70, 80),
    (90, 100, 110, 120),
    (130, 140, 150, 160),
)
MULTI_ARM_UNTREATED_PROFILES = tuple(
    tuple(tuple(Fraction(v) for v in row) for _ in ("a", "b")) for row in MULTI_ARM_UNTREATED
)
# Cycle c holds T1 at position c and T2 at position c+1 (mod 4), so every arm meets control.
# T1 adds +3 and T2 subtracts 5 to their positions; control positions are untreated.
PILOT_OBSERVED = [
    [[13, 15, 30, 40], [50, 63, 65, 80], [90, 100, 113, 115], [125, 140, 150, 163]]
] * 2
PILOT_T1 = [[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]] * 2
PILOT_T2 = [[[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0]]] * 2
BINARY_OBSERVED = [[[1, 1, 1, 0], [0, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 1]]] * 2


MULTI_ARM_DELTA = {"T1": 3.0, "T2": -5.0}


def _multi_arm_pilot(observed=PILOT_OBSERVED, delta_ref=MULTI_ARM_DELTA):
    return SwitchbackTrajectoryBaseline.from_pilot(
        assignment=multi_arm_assignment({"T1": 1, "T2": 1}, k=4, grain="shared_block"),
        metric="outcome",
        control_group="C",
        treatment_group="T",
        roster=("a", "b"),
        observed=observed,
        treated={"T1": PILOT_T1, "T2": PILOT_T2},
        delta_ref=delta_ref,
    )


def test_multi_arm_pilot_removes_each_arm_shift_from_its_own_positions():
    assert _multi_arm_pilot().profiles == MULTI_ARM_UNTREATED_PROFILES


def test_multi_arm_pilot_plan_equals_the_plan_on_its_untreated_profiles():
    a = multi_arm_assignment({"T1": 1, "T2": 1}, k=4, grain="shared_block")
    untreated = SwitchbackTrajectoryBaseline(
        **model_args(a, ("a", "b"), cycles=4), profiles=MULTI_ARM_UNTREATED_PROFILES
    )
    plan = switchback_profile_plan(_multi_arm_pilot(), PLAN, sizes=[2], effects=[0], repetitions=16)
    reference = switchback_profile_plan(untreated, PLAN, sizes=[2], effects=[0], repetitions=16)
    assert [point.model_dump() for point in plan.points] == [
        point.model_dump() for point in reference.points
    ]


def test_multi_arm_conversion_pilot_estimates_risk_from_control_positions():
    b = SwitchbackConversionBaseline.from_pilot(
        assignment=multi_arm_assignment({"T1": 1, "T2": 1}, k=4, grain="shared_block"),
        metric="outcome",
        control_group="C",
        treatment_group="T",
        roster=("a", "b"),
        observed=BINARY_OBSERVED,
        treated={"T1": PILOT_T1, "T2": PILOT_T2},
        delta_ref={"T1": 0.1, "T2": -0.2},
    )
    # Control cells hold 8 hits in 16 cells; the treated cells are all 1 and do not count.
    assert b.untreated_risk == 0.5


def test_several_arm_pilot_needs_one_fitted_shift_per_arm():
    with pytest.raises(InvalidRequestError) as caught:
        _multi_arm_pilot(delta_ref=0.0)
    assert caught.value.code == "power.switchback.delta"
    assert caught.value.context["field"] == "delta_ref"


def test_several_arm_pilot_needs_one_indicator_array_per_arm():
    with pytest.raises(InvalidRequestError) as caught:
        SwitchbackTrajectoryBaseline.from_pilot(
            assignment=assignment(6, {"B": 2, "C": 2}, shared=False),
            metric="orders",
            control_group="A",
            treatment_group="B",
            roster=("a",),
            observed=[0.0],
            treated=[0],
            delta_ref=0.0,
        )
    assert caught.value.code == "power.switchback.baseline"
    assert caught.value.context["field"] == "treated"


def test_multi_arm_profile_plan_counts_each_arm_per_grid_point():
    a = multi_arm_assignment({"T1": 2, "T2": 2}, grain="shared_block")
    b = SwitchbackConversionBaseline(**model_args(a, ("a", "b")), untreated_risk=0.5)
    (row,) = switchback_profile_plan(b, PLAN, sizes=[2], effects=[0], repetitions=32).points
    dumped = row.model_dump()
    assert (dumped["n"], dumped["delta"], dumped["attempts"]) == (2, 0, 32)
    assert tuple(dumped["arms"]) == ("T1", "T2")
    for arm in dumped["arms"].values():
        counted = dumped["admission_failures"] + arm["zero_se"] + arm["decision_failures"]
        assert counted + arm["rejected"] <= 32


def repeated_design(count):
    # Every cycle repeats one order, so position 0 never meets control in its pair.
    labels = np.tile(np.array(["T1", "T1", "T2", "T2", "C"]), (5, 1))
    return {arm: np.broadcast_to(labels == arm, (count, 1, 5, 5)) for arm in ("T1", "T2")}


def rotated_design(count):
    # Cycle i puts control at position i, T1 at i+1 and i+2, T2 at i+3 and i+4, so every
    # position meets control and each arm across cycles.
    offset = (np.arange(5)[None, :] - np.arange(5)[:, None]) % 5
    labels = np.where(offset == 0, "C", np.where(offset <= 2, "T1", "T2"))
    return {arm: np.broadcast_to(labels == arm, (count, 1, 5, 5)) for arm in ("T1", "T2")}


def test_redraw_takes_the_first_supported_design_per_replicate():
    calls = []

    def draw(count):
        calls.append(count)
        return repeated_design(count) if len(calls) == 1 else rotated_design(count)

    chosen, found = _multi_arm_designs(draw, batch=3)
    assert calls == [3, 3]
    assert found.all()
    expected = rotated_design(3)
    for arm in ("T1", "T2"):
        np.testing.assert_array_equal(chosen[arm], expected[arm])


def test_redraw_stops_at_the_runtime_attempt_cap():
    calls = []

    def draw(count):
        calls.append(count)
        return repeated_design(count)

    _, found = _multi_arm_designs(draw, batch=2)
    assert len(calls) == 100
    assert not found.any()


def test_pair_contrast_uses_only_the_pair_positions():
    # Pair T1 with control and drop T2: mean(1, 3) - 11 = -9. Pair T2: mean(5, 7) - 11 = -5.
    masks = multi_arm_masks([[["T1", "T1", "T2", "T2", "C"]]])
    values = np.array([[[[1, 3, 5, 7, 11]]]])
    contrasts = _pair_contrasts(masks, values, {"T1": 2, "T2": 2})
    observed = [float(contrasts[arm][0][0, 0] / contrasts[arm][1]) for arm in ("T1", "T2")]
    assert observed == pytest.approx([-9, -5])


def multi_arm_assignment(treated_periods, k=5, grain="shared_block"):
    return SwitchbackAssignment.model_validate(
        {
            "periods_per_cycle": k,
            "sequence": {
                "scheme": "fixed_count",
                "treated_periods": treated_periods,
                "independence_unit": grain,
            },
            "window": {"washout_steps": 1, "observation_steps": 4, "carryover_order": 1},
        }
    )


def multi_arm_masks(draws):
    """Masks for ``draws`` shaped attempts × draws × positions, one cycle per draw."""
    labels = np.array(draws)
    return {arm: (labels == arm)[:, :, None, :] for arm in ("T1", "T2")}


@pytest.mark.parametrize(
    ("grain", "cycles", "k", "per_arm"),
    [
        ("shared_block", 1, 5, {"T1": 2, "T2": 1}),
        ("unit_cycle", 2, 5, {"T1": 2, "T2": 1}),
        # 12!/(4!4!4!) arrangements exceed the table limit, so each cycle draws directly.
        ("unit_cycle", 2, 12, {"T1": 4, "T2": 4}),
    ],
)
def test_multi_arm_redraw_matches_draw_arm_labels_per_cycle(grain, cycles, k, per_arm):
    a = multi_arm_assignment(per_arm, k=k, grain=grain)
    b = SwitchbackConversionBaseline(**model_args(a, ("a", "b"), cycles), untreated_risk=0.5)
    batch, n = 3, 2
    masks = _multi_arm_assignments(
        b,
        np.random.Generator(np.random.PCG64(41)),
        batch=batch,
        n=n,
        g=1 if grain == "shared_block" else cycles,
    )
    words = iter(
        np.random.Generator(np.random.PCG64(41)).bit_generator.random_raw(4096 * 4).tolist()
    )
    counts = {**per_arm, "C": k - sum(per_arm.values())}
    expected = np.array(
        [draw_arm_labels(words, counts, "C", positions=k) for _ in range(batch * n * cycles)]
    ).reshape(batch, n, cycles, k)
    assert masks.keys() == set(per_arm)
    for arm in per_arm:
        np.testing.assert_array_equal(masks[arm], expected == arm)


def test_trajectory_power_rejects_every_admitted_design_for_each_arm():
    # One unit, one cycle of four positions, with a planted effect of 2 on each treated period.
    a = multi_arm_assignment({"T1": 1, "T2": 1}, k=4, grain="unit_cycle")
    b = SwitchbackTrajectoryBaseline(**model_args(a), profiles=(((1, 0, 0, 0),),))
    (row,) = switchback_profile_plan(b, PLAN, sizes=[40], effects=[2], repetitions=32).points
    dumped = row.model_dump()
    assert dumped["admission_failures"] < dumped["attempts"]
    for arm in dumped["arms"].values():
        assert arm["rejected"] == dumped["attempts"] - dumped["admission_failures"]


def test_conversion_power_detects_the_risk_gap_on_every_arm():
    # Untreated risk 0.2 and treated risk 0.8: a one-sided test sees the gap on each arm.
    a = multi_arm_assignment({"T1": 2, "T2": 2}, grain="shared_block")
    b = SwitchbackConversionBaseline(**model_args(a, ("a", "b")), untreated_risk=0.2)
    (row,) = _profile_plan(
        b, procedure(a, alternative="greater"), sizes=[60], effects=[0.6], repetitions=64
    ).points
    for arm in row.model_dump()["arms"].values():
        assert arm["power_lower"] > 0.8


def test_no_position_mixing_every_pair_admits_no_design():
    # Three labels over two blocks cannot put control and both treatment arms into every position.
    a = multi_arm_assignment({"T1": 1, "T2": 1}, k=3, grain="shared_block")
    b = SwitchbackConversionBaseline(**model_args(a, ("a", "b")), untreated_risk=0.5)
    (row,) = switchback_profile_plan(b, PLAN, sizes=[2], effects=[0], repetitions=4).points
    dumped = row.model_dump()
    assert dumped["admission_failures"] == 4
    assert all(arm["power"] == 0 for arm in dumped["arms"].values())


def test_power_interval_splits_the_tail_across_treatment_arms():
    a = multi_arm_assignment({"T1": 2, "T2": 2}, grain="shared_block")
    b = SwitchbackConversionBaseline(**model_args(a, ("a", "b")), untreated_risk=0.5)
    (row,) = switchback_profile_plan(
        b, PLAN, sizes=[2], effects=[0], repetitions=32, mc_error=0.05
    ).points
    dumped = row.model_dump()
    # Two arms share the Monte Carlo budget: 0.05 / (2 tails x 1 cell x 2 arms) per side.
    for arm in dumped["arms"].values():
        interval = binomtest(arm["rejected"], dumped["attempts"]).proportion_ci(
            confidence_level=0.975, method="exact"
        )
        assert arm["power_lower"] == pytest.approx(interval.low, rel=1e-9, abs=1e-12)
        assert arm["power_upper"] == pytest.approx(interval.high, rel=1e-9, abs=1e-12)


def test_one_treatment_arm_mapping_still_refuses_as_per_arm_counts():
    a = multi_arm_assignment({"T1": 2}, grain="shared_block")
    b = SwitchbackConversionBaseline(**model_args(a, ("a", "b")), untreated_risk=0.5)
    with pytest.raises(InvalidRequestError) as caught:
        switchback_profile_plan(b, PLAN, sizes=[2], effects=[0], repetitions=4)
    assert caught.value.context["reason"] == "per_arm_counts"
    route = str(caught.value.context["route"])
    assert "switchback_profile_plan" not in route and "from_pilot" not in route


def test_control_listed_as_a_treatment_arm_refuses_before_drawing():
    a = multi_arm_assignment({"T1": 2, "C": 2}, grain="shared_block")
    b = SwitchbackConversionBaseline(**model_args(a, ("a", "b")), untreated_risk=0.5)
    with pytest.raises(InvalidRequestError) as caught:
        switchback_profile_plan(b, PLAN, sizes=[2], effects=[0], repetitions=4)
    assert caught.value.context["reason"] == "control_as_treatment"


def test_arm_order_in_the_schedule_does_not_change_the_plan():
    a = multi_arm_assignment({"T1": 2, "T2": 1}, grain="unit_cycle")
    reordered = multi_arm_assignment({"T2": 1, "T1": 2}, grain="unit_cycle")
    plan = switchback_profile_plan(
        SwitchbackConversionBaseline(**model_args(a, ("a", "b"), 2), untreated_risk=0.5),
        PLAN,
        sizes=[10],
        effects=[0.2],
        repetitions=64,
    )
    reordered_plan = switchback_profile_plan(
        SwitchbackConversionBaseline(**model_args(reordered, ("a", "b"), 2), untreated_risk=0.5),
        PLAN,
        sizes=[10],
        effects=[0.2],
        repetitions=64,
    )
    assert [p.model_dump_json() for p in reordered_plan.points] == [
        p.model_dump_json() for p in plan.points
    ]


def test_multi_arm_cycle_arrangements_are_uniform_over_distinct_arrangements():
    a = multi_arm_assignment({"T1": 2, "T2": 1})
    b = SwitchbackConversionBaseline(**model_args(a), untreated_risk=0.5)
    batch = 12000
    masks = _multi_arm_assignments(
        b, np.random.Generator(np.random.PCG64(5)), batch=batch, n=1, g=1
    )
    assert (masks["T1"].sum(axis=-1) == 2).all()
    assert (masks["T2"].sum(axis=-1) == 1).all()
    labels = np.where(masks["T1"], "T1", np.where(masks["T2"], "T2", "C"))[:, 0, 0, :]
    counts = Counter(map(tuple, labels.tolist()))
    arrangements = math.factorial(5) // (math.factorial(2) * math.factorial(1) * math.factorial(2))
    assert len(counts) == arrangements == 30
    p = 1 / arrangements
    tolerance = 6 * math.sqrt(batch * p * (1 - p))
    for count in counts.values():
        assert abs(count - batch * p) <= tolerance


@pytest.mark.parametrize(
    ("draws", "admitted"),
    [
        ([("T1", "T2", "C"), ("T2", "C", "T1"), ("C", "T1", "T2")], True),
        # T1 fills every draw at position 0, so the control is absent there.
        ([("T1", "T2", "C"), ("T1", "C", "T2"), ("T1", "T2", "C")], False),
        # The control fills every draw at position 0, so both arms are absent there.
        ([("C", "T1", "T2"), ("C", "T2", "T1"), ("C", "T1", "T2")], False),
        # T2 never occupies position 0 although the control does.
        ([("T1", "T2", "C"), ("C", "T1", "T2"), ("T1", "C", "T2")], False),
    ],
)
def test_multi_arm_admission_requires_every_pair_mixed_at_every_position(draws, admitted):
    assert _multi_arm_admission(multi_arm_masks([draws]))[0] == admitted


@pytest.mark.parametrize("shared", [True, False])
def test_multi_arm_admission_agrees_with_runtime_pair_support(shared):
    rng = np.random.default_rng(11)
    g = 1 if shared else 2
    labels = rng.choice(np.array(["T1", "T2", "C"]), size=(300, 3, g, 4))
    admitted = _multi_arm_admission({arm: labels == arm for arm in ("T1", "T2")})
    assert 0 < admitted.sum() < len(admitted)
    for attempt, ok in zip(labels, admitted, strict=True):
        runtime = all(
            not len(_unsupported_pair_positions(attempt.reshape(1, -1, 4), "C", arm, shared=shared))
            for arm in ("T1", "T2")
        )
        assert ok == runtime


# Fingerprints of the plan JSON with numbers at ten significant digits: the last bits of a power
# bound differ between platforms.
TWO_ARM_PLAN_DIGESTS = {
    "trajectory_shared": "dba14c5c7c2424dd246e501e71707c501c35f3b9dea8c5ade5682020fbcd4be5",
    "trajectory_unit": "920649045bb78517d11e7dc50c8edb02cce2e77281e4b52de7a358c2f8a827e1",
    "conversion_shared": "09dcf536e4ed6e54b36cdf4dbf40927efd6bc3f6ca6f1f9b899fac612510945c",
    "conversion_unit": "7c7811d2ac8c164d5cf101715ce3648da9b7bcc826fb63f783177e358f866a60",
}


def two_arm_plans():
    flat, spike = (0, 0, 0), (1, 0, 0)
    a = assignment()
    trajectory_shared = SwitchbackTrajectoryBaseline(
        **model_args(a, ("a", "b", "c")), profiles=(((1, 0, 0, 0, 0),) * 3,)
    )
    a_unit = assignment(3, 1, shared=False)
    trajectory_unit = SwitchbackTrajectoryBaseline(
        **model_args(a_unit, ("a", "b"), 2), profiles=((flat, flat), (spike, spike))
    )
    a_bern = assignment(k=2, p=0.5)
    conversion_shared = SwitchbackConversionBaseline(**model_args(a_bern), untreated_risk=0.2)
    a_bern_unit = assignment(k=2, p=0.5, shared=False)
    conversion_unit = SwitchbackConversionBaseline(
        **model_args(a_bern_unit, ("a", "b"), 2), untreated_risk=0.3
    )
    return {
        "trajectory_shared": switchback_profile_plan(
            trajectory_shared, PLAN, sizes=[5], effects=[0.5], seed=41, mc_error=0.001
        ),
        "trajectory_unit": _profile_plan(
            trajectory_unit,
            procedure(a_unit, alternative="greater", alpha=0.2),
            sizes=[2, 4],
            effects=[0.5],
            seed=7,
            mc_error=0.001,
        ),
        "conversion_shared": _profile_plan(
            conversion_shared,
            procedure(a_bern, alpha=0.2),
            sizes=[3],
            effects=[0.8],
            seed=0,
            mc_error=0.001,
        ),
        "conversion_unit": _profile_plan(
            conversion_unit,
            procedure(a_bern_unit, alpha=0.1),
            sizes=[3, 6],
            effects=[0, 0.2],
            seed=3,
            mc_error=0.001,
        ),
    }


def _rounded(value):
    if isinstance(value, float):
        return float(f"{value:.10g}")
    if isinstance(value, dict):
        return {key: _rounded(item) for key, item in value.items()}
    return [_rounded(item) for item in value] if isinstance(value, list) else value


def test_two_arm_profile_plan_json_unchanged():
    digests = {
        name: hashlib.sha256(
            json.dumps(_rounded(json.loads(plan.model_dump_json()))).encode()
        ).hexdigest()
        for name, plan in two_arm_plans().items()
    }
    assert digests == TWO_ARM_PLAN_DIGESTS


PILOT_CYCLE_PROFILES = (
    ((0, 3, 1, 5), (2, 2, 7, 0)),
    ((4, 0, 6, 1), (1, 8, 3, 3)),
    ((5, 5, 0, 2), (0, 6, 2, 7)),
)
# What the grid planner drew before cycles could be resampled (commit 2b0365b58), each case at
# 64 repetitions: (baseline, units, effect, seed, schedules without support,
# {arm: (zero standard errors, decision failures, rejections)}).
PILOT_CYCLE_DRAWS = {
    "several_arm_trajectory": (
        lambda: SwitchbackTrajectoryBaseline(
            **model_args(
                multi_arm_assignment({"T1": 1, "T2": 1}, k=4, grain="unit_cycle"),
                ("a", "b", "c"),
                2,
            ),
            profiles=PILOT_CYCLE_PROFILES,
        ),
        6,
        2.0,
        11,
        0,
        {"T1": (0, 0, 10), "T2": (0, 0, 12)},
    ),
    "several_arm_conversion": (
        lambda: SwitchbackConversionBaseline(
            **model_args(
                multi_arm_assignment({"T1": 1, "T2": 1}, k=4, grain="unit_cycle"), ("a", "b"), 3
            ),
            untreated_risk=0.3,
        ),
        5,
        0.3,
        5,
        0,
        {"T1": (0, 0, 9), "T2": (0, 0, 15)},
    ),
    "two_arm_trajectory": (
        lambda: SwitchbackTrajectoryBaseline(
            **model_args(assignment(4, 1, shared=False), ("a", "b", "c"), 2),
            profiles=PILOT_CYCLE_PROFILES,
        ),
        5,
        2.0,
        4,
        15,
        {"T": (0, 0, 13)},
    ),
}


@pytest.mark.parametrize("case", sorted(PILOT_CYCLE_DRAWS))
def test_pilot_cycles_reproduce_current_draws(case):
    build, units, delta, seed, failures, arms = PILOT_CYCLE_DRAWS[case]
    baseline = build()
    simulated = _simulate_power(
        baseline,
        planning_procedure(baseline, PLAN, metrics=None),
        units=units,
        cycles=baseline.cycles_per_unit,
        delta=delta,
        repetitions=64,
        rng=np.random.Generator(np.random.PCG64(seed)),
    )
    # Conversion windows are drawn independently at any length; trajectories keep pilot cycles.
    expected = "independent_windows" if "conversion" in case else "pilot_cycles"
    assert simulated.assumption == expected
    assert simulated.admission_failures == failures
    assert {
        arm: (counts.zero_se, counts.decision_failures, counts.rejected)
        for arm, counts in simulated.arms.items()
    } == arms


def test_cycles_beyond_pilot_report_resampled_cycles():
    build, units, delta, seed, *_ = PILOT_CYCLE_DRAWS["several_arm_trajectory"]
    baseline = build()
    simulated = _simulate_power(
        baseline,
        planning_procedure(baseline, PLAN, metrics=None),
        units=units,
        cycles=4 * baseline.cycles_per_unit,
        delta=delta,
        repetitions=8,
        rng=np.random.Generator(np.random.PCG64(seed)),
    )
    assert simulated.assumption == "resampled_cycles"
    assert simulated.attempts == 8


def test_conversion_baseline_reports_independent_window_assumption():
    baseline = PILOT_CYCLE_DRAWS["several_arm_conversion"][0]()
    simulated = _simulate_power(
        baseline,
        planning_procedure(baseline, PLAN, metrics=None),
        units=5,
        cycles=2 * baseline.cycles_per_unit,
        delta=0.3,
        repetitions=8,
        rng=np.random.Generator(np.random.PCG64(5)),
    )
    assert simulated.assumption == "independent_windows"


def test_trajectory_table_sums_profiles_exactly_across_digits():
    # Totals far outside binary64 precision, of both signs, with fine fractions: each unit's
    # summed digits must give its centered total exactly, and every digit must fit int64 sums.
    rows = (
        (Fraction(1, 3), 2**70 + Fraction(1, 3), -(2**90) + 5, Fraction(7, 2**60)),
        (Fraction(10**300), Fraction(-1, 7), 2**41 - 1, -(2**41) + 3),
    )
    profiles = (rows, rows[::-1], tuple(tuple(-v for v in row) for row in rows))
    baseline = SwitchbackTrajectoryBaseline(
        **model_args(assignment(4, 1, shared=False), ("a", "b", "c"), 2), profiles=profiles
    )
    table = _trajectory_table(baseline)
    centered = [sum(v - row[0] for row in unit for v in row) for unit in profiles]
    summed = _exact_integers(list(table.digits.sum(axis=(2, 3))), table.bits)
    assert [Fraction(int(total), table.scale) for total in summed] == centered
    assert np.abs(table.digits).max() <= 2**table.bits
    assert 2 * 4 * _MAX_WINDOWS * 2**table.bits < 2**63


def test_longer_run_draws_whole_cycles_within_each_resampled_unit():
    # A cycle adds 3 Y[treated] - sum(Y) to its unit's contrast; unit "a" is flat. Two units of
    # four cycles have zero standard error exactly when every position is treated somewhere and
    # both unit sums agree. Enumerate the law: each unit picks a pilot unit, four of that unit's
    # cycles with replacement, and a treated position per cycle.
    rows = {"a": ((0, 0, 0), (0, 0, 0)), "b": ((0, 1, 0), (0, 1, 1))}
    sums, covered = [], []
    for unit, picks, treated in product(
        "ab", product((0, 1), repeat=4), product(range(3), repeat=4)
    ):
        cycles = [rows[unit][c] for c in picks]
        sums.append(sum(3 * row[t] - sum(row) for row, t in zip(cycles, treated, strict=True)))
        covered.append(sum(1 << t for t in set(treated)))
    sums, covered = np.array(sums), np.array(covered)
    supported = (covered[:, None] | covered[None, :]) == 0b111
    expected = float(np.mean((sums[:, None] == sums[None, :]) & supported))

    a = assignment(3, 1, shared=False)
    baseline = SwitchbackTrajectoryBaseline(
        **model_args(a, ("a", "b"), 2), profiles=tuple(rows.values())
    )
    reps = 4096
    simulated = _simulate_power(
        baseline,
        procedure(a),
        units=2,
        cycles=4,
        delta=0.0,
        repetitions=reps,
        rng=np.random.Generator(np.random.PCG64(17)),
    )
    observed = simulated.arms["T"].zero_se / reps
    # Pooling cycles across units gives 0.12 and repeating the pilot's cycles 0.47.
    assert observed == pytest.approx(expected, abs=6 * math.sqrt(expected * (1 - expected) / reps))


def test_per_arm_effects_move_only_their_own_arm():
    # Untreated risk 0.2: T1 converts at 0.8 and T2 at the untreated risk, over 60 blocks.
    a = multi_arm_assignment({"T1": 2, "T2": 2}, grain="shared_block")
    b = SwitchbackConversionBaseline(**model_args(a, ("a", "b")), untreated_risk=0.2)
    simulated = _simulate_power(
        b,
        procedure(a, alternative="greater"),
        units=2,
        cycles=60,
        delta={"T1": 0.6, "T2": 0.0},
        repetitions=64,
        rng=np.random.Generator(np.random.PCG64(2)),
    )
    # T2 is a null arm at level 0.05: 13 or more rejections of 64 has probability below 1e-4.
    assert simulated.arms["T1"].rejected > 0.8 * 64
    assert simulated.arms["T2"].rejected < 13


def k3_baseline():
    a = multi_arm_assignment({"T1": 1, "T2": 1}, k=3, grain="shared_block")
    return a, SwitchbackConversionBaseline(
        **model_args(a, ("a", "b", "c", "d"), cycles=14), untreated_risk=0.5
    )


def test_plan_lists_its_treatment_arms():
    a, b = k3_baseline()
    plan = switchback_profile_plan(b, PLAN, sizes=[14], effects=[0.0], repetitions=8)
    assert plan.arms == ("T1", "T2")
    two = assignment()
    two_b = SwitchbackConversionBaseline(**model_args(two, ("a", "b")), untreated_risk=0.5)
    two_plan = switchback_profile_plan(two_b, PLAN, sizes=[4], effects=[0.0], repetitions=8)
    assert two_plan.arms == ("T",)


def test_per_arm_effect_grids_select_only_that_arms_deltas():
    a, b = k3_baseline()
    plan = switchback_profile_plan(
        b, PLAN, sizes=[14, 28], effects={"T1": [0.25, 0.5], "T2": [0.5]}, repetitions=64
    )
    assert {p.delta for p in plan.grid_points("T1")} == {0.25, 0.5}
    assert {p.delta for p in plan.grid_points("T2")} == {0.5}
    with pytest.raises(InvalidRequestError):
        plan.grid_size(0.25, arm="T2")
    with pytest.raises(InvalidRequestError):
        plan.grid_size(0.25)


def test_sequence_effects_broadcast_to_every_arm():
    a, b = k3_baseline()
    plan = switchback_profile_plan(b, PLAN, sizes=[14, 28], effects=[0.25, 0.5], repetitions=32)
    for arm in ("T1", "T2"):
        assert [(p.n, p.delta) for p in plan.grid_points(arm)] == [
            (14, 0.25),
            (14, 0.5),
            (28, 0.25),
            (28, 0.5),
        ]


def test_grid_mde_is_the_largest_per_arm_mde():
    a, b = k3_baseline()
    plan = switchback_profile_plan(
        b, PLAN, sizes=[14, 28], effects={"T1": [0.25, 0.5], "T2": [0.5]}, repetitions=256
    )
    per_arm = [plan.grid_mde(28, arm=arm) for arm in ("T1", "T2")]
    assert all(s.status == "attained" for s in per_arm)
    combined = plan.grid_mde(28)
    assert combined.status == "attained"
    values = [s.value for s in per_arm if s.value is not None]
    assert len(values) == 2
    assert len({abs(value) for value in values}) == 2
    assert combined.value == max(values)


@pytest.mark.parametrize(
    ("changes", "effects", "expected"),
    [
        pytest.param(
            {"alternative": "greater", "null_abs": -0.5},
            {"T1": [-0.3], "T2": [-0.1]},
            -0.1,
            id="greater-null-below-zero",
        ),
        pytest.param(
            {"alternative": "less", "null_abs": 0.5},
            {"T1": [0.3], "T2": [0.1]},
            0.1,
            id="less",
        ),
        pytest.param(
            {"alternative": "two-sided", "null_abs": 0.5, "preferred_direction": "decrease"},
            {"T1": [0.3], "T2": [0.1]},
            0.1,
            id="two-sided-decrease",
        ),
    ],
)
def test_grid_mde_none_is_the_per_arm_mde_farthest_from_the_null(changes, effects, expected):
    a, b = k3_baseline()
    plan = _profile_plan(b, procedure(a, **changes), sizes=[56], effects=effects, repetitions=256)
    per_arm = [plan.grid_mde(56, arm=arm) for arm in ("T1", "T2")]
    assert [s.value for s in per_arm] == [effects["T1"][0], effects["T2"][0]]
    assert all(s.status == "attained" for s in per_arm)
    combined = plan.grid_mde(56)
    assert (combined.status, combined.value) == ("attained", expected)


def test_a_primary_judges_each_arm_at_its_alpha_split_once_over_the_arms():
    a, b = k3_baseline()
    plan = switchback_profile_plan(b, PLAN, sizes=[14], effects=[0.2], repetitions=64)
    # One primary over two treatment arms: each arm is judged at alpha / 2.
    assert plan.procedure.alpha == pytest.approx(0.05 / 2, rel=1e-15)
    # The plan records the per-arm rule, so replanning from it does not split again.
    replanned = _profile_plan(b, plan.procedure, sizes=[14], effects=[0.2], repetitions=64)
    assert replanned == plan


def test_grid_size_none_is_first_size_every_arm_attains():
    a, b = k3_baseline()
    plan = switchback_profile_plan(
        b, PLAN, sizes=[14, 28], effects=[0.5], repetitions=256, target_power=0.5
    )
    combined = plan.grid_size(0.5)
    assert (combined.status, combined.value) == ("attained", 14)
    assert plan.grid_size(0.5, arm="T1") == combined


def test_each_arm_is_judged_on_its_own_contrast():
    a, b = k3_baseline()
    plan = switchback_profile_plan(b, PLAN, sizes=[14], effects=[0.1], repetitions=256)
    t1, t2 = (plan.grid_points(arm)[0] for arm in ("T1", "T2"))
    assert t1.rejected != t2.rejected


def test_refused_replicates_stay_in_the_denominator():
    a = multi_arm_assignment({"T1": 1, "T2": 1}, k=4, grain="shared_block")
    b = SwitchbackConversionBaseline(
        **model_args(a, ("a", "b", "c", "d"), cycles=14), untreated_risk=0.5
    )
    plan = switchback_profile_plan(b, PLAN, sizes=[4], effects=[0.5], repetitions=256)
    for arm in plan.arms:
        (row,) = plan.grid_points(arm)
        assert 0 < row.admission_failures < row.attempts
        assert row.attempts == 256 and row.power is not None
        assert row.power <= 1 - row.admission_failures / row.attempts


# The effect grid the {1,3} plan is pinned on: seeded draws depend on the whole grid, so a single
# effect lands on different statuses than the pinned three.
GRID_1_3 = [0.2, 0.3, 0.4]


def _mixed_plan(*, treated, sizes, effects, repetitions=2048):
    """A two-treatment-arm unit-cycle plan with two control periods per cycle.

    Each arm's grid is judged on its own contrast.
    """
    periods = sum(treated) + 2
    a = multi_arm_assignment({"T1": treated[0], "T2": treated[1]}, k=periods, grain="unit_cycle")
    b = SwitchbackConversionBaseline(**model_args(a, ("a",), cycles=4), untreated_risk=0.3)
    return _profile_plan(
        b,
        planning_procedure(b, PLAN, metrics=None),
        sizes=sizes,
        effects=effects,
        repetitions=repetitions,
        target_power=0.8,
    )


def test_slowest_arm_sets_the_combined_size():
    plan = _mixed_plan(treated=(1, 3), sizes=[6, 12], effects=GRID_1_3)
    t1, t2 = plan.grid_size(0.4, arm="T1"), plan.grid_size(0.4, arm="T2")
    assert (t1.status, t1.value) == ("attained", 12)
    assert (t2.status, t2.value) == ("attained", 6)
    combined = plan.grid_size(0.4)
    assert (combined.status, combined.value) == ("attained", 12)


def test_unequal_arm_counts_are_judged_on_their_own_rejections():
    plan = _mixed_plan(treated=(1, 2), sizes=[4, 8, 16], effects=[0.3])
    t1, t2 = (next(p for p in plan.grid_points(arm) if p.n == 8) for arm in ("T1", "T2"))
    assert t2.rejected > t1.rejected


def test_grid_size_per_arm_differs_by_arm():
    plan = _mixed_plan(treated=(1, 3), sizes=[6, 12], effects=GRID_1_3)
    t1, t2 = plan.grid_size(0.3, arm="T1"), plan.grid_size(0.3, arm="T2")
    assert (t1.status, t1.value) == ("undecided", None)
    assert (t2.status, t2.value) == ("attained", 12)


def test_size_an_arm_fails_is_skipped_so_the_scan_reaches_the_next_size():
    """At size 6, T1 is not_attained, so the size is skipped and the combined scan attains at 12."""
    plan = _mixed_plan(treated=(1, 3), sizes=[6, 12], effects=GRID_1_3)
    at_six = {
        arm: next(p.status for p in plan.grid_points(arm) if p.n == 6 and p.delta == 0.4)
        for arm in ("T1", "T2")
    }
    assert at_six == {"T1": "not_attained", "T2": "attained"}
    combined = plan.grid_size(0.4)
    assert (combined.status, combined.value) == ("attained", 12)


def test_grid_size_none_undecided_if_any_arm_undecided():
    plan = _mixed_plan(treated=(1, 3), sizes=[6, 12], effects=GRID_1_3)
    combined = plan.grid_size(0.3)
    assert (combined.status, combined.value) == ("undecided", None)


def test_a_delta_only_one_arm_maps_is_checked_against_the_untreated_risk():
    a, b = k3_baseline()
    with pytest.raises(InvalidRequestError) as caught:
        switchback_profile_plan(
            b, PLAN, sizes=[14], effects={"T1": [0.1], "T2": [0.1, 0.6]}, repetitions=8
        )
    assert caught.value.code == "power.switchback.delta"
    assert caught.value.context["field"] == "untreated_risk/delta"
    assert caught.value.context["value"] == (0.5, 0.6)


def test_unknown_arm_is_refused_by_name_on_both_grids():
    a, b = k3_baseline()
    plan = switchback_profile_plan(b, PLAN, sizes=[14], effects=[0.5], repetitions=8)
    for refuse in (lambda: plan.grid_size(0.5, arm="T9"), lambda: plan.grid_mde(14, arm="T9")):
        with pytest.raises(InvalidRequestError) as caught:
            refuse()
        assert caught.value.code == "power.switchback.arm"
        assert caught.value.context["reason"] == "unknown_arm"
        assert caught.value.context["field"] == "arm"
        assert caught.value.context["value"] == "T9"


def test_grid_points_without_an_arm_is_refused_on_several_arms():
    a, b = k3_baseline()
    plan = switchback_profile_plan(b, PLAN, sizes=[14], effects=[0.5], repetitions=8)
    with pytest.raises(InvalidRequestError) as caught:
        plan.grid_points()
    assert caught.value.code == "power.switchback.arm"
    assert caught.value.context["reason"] == "several_arms_need_arm"
    assert caught.value.context["field"] == "arm"


def test_mapping_effects_are_refused_on_a_single_arm_plan():
    two = assignment()
    two_b = SwitchbackConversionBaseline(**model_args(two, ("a", "b")), untreated_risk=0.5)
    with pytest.raises(InvalidRequestError) as caught:
        switchback_profile_plan(two_b, PLAN, sizes=[4], effects={"T": [0.5]}, repetitions=8)
    assert (caught.value.code, caught.value.context["field"]) == (
        "power.switchback.delta",
        "effects",
    )


@pytest.mark.parametrize(
    ("options", "code", "field"),
    [
        pytest.param({"effects": 0.5}, "power.switchback.delta", "effects", id="scalar-effects"),
        pytest.param(
            {"effects": (x for x in [0.5])}, "power.switchback.delta", "effects", id="unsized"
        ),
        pytest.param(
            {"effects": {"T1": 0.5, "T2": [0.5]}},
            "power.switchback.delta",
            "effects",
            id="scalar-arm-grid",
        ),
        pytest.param(
            {"effects": {"T1": [0.5]}}, "power.switchback.delta", "effects", id="arm-keys-missing"
        ),
        pytest.param(
            {"effects": {"T1": [], "T2": [0.5]}},
            "power.switchback.delta",
            "effects",
            id="empty-arm-grid",
        ),
        pytest.param({"sizes": range(2**64)}, "power.switchback.n", "n", id="sizes-range"),
    ],
)
def test_planner_refuses_malformed_grids_with_a_code_and_field(options, code, field):
    a, b = k3_baseline()
    request = {"sizes": [14], "effects": [0.5], "repetitions": 8} | options
    with pytest.raises(InvalidRequestError) as caught:
        switchback_profile_plan(b, PLAN, **request)
    assert (caught.value.code, caught.value.context["field"]) == (code, field)


def test_multi_arm_pilot_refuses_an_arm_missing_from_one_position():
    # T2 moves from position 0 to position 2 in the last cycle. T1 still meets control at
    # every position, so only the per-arm check refuses.
    t2 = [[[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 1, 0]]] * 2
    with pytest.raises(InvalidRequestError) as caught:
        SwitchbackTrajectoryBaseline.from_pilot(
            assignment=multi_arm_assignment({"T1": 1, "T2": 1}, k=4, grain="shared_block"),
            metric="outcome",
            control_group="C",
            treatment_group="T",
            roster=("a", "b"),
            observed=PILOT_OBSERVED,
            treated={"T1": PILOT_T1, "T2": t2},
            delta_ref=MULTI_ARM_DELTA,
        )
    assert caught.value.code == "power.switchback.baseline"


@pytest.mark.parametrize(
    "delta_ref",
    [
        {"T1": float("nan"), "zzz": float("inf")},
        {"T1": 3.0, "zzz": -5.0},
        float("nan"),
        float("inf"),
    ],
)
def test_profile_baseline_refuses_non_finite_or_mis_keyed_shifts(delta_ref):
    with pytest.raises(InvalidRequestError):
        SwitchbackTrajectoryBaseline(
            assignment=multi_arm_assignment({"T1": 1, "T2": 1}, k=4, grain="shared_block"),
            metric="outcome",
            control_group="C",
            treatment_group="T",
            roster=("a", "b"),
            cycles_per_unit=4,
            profiles=MULTI_ARM_UNTREATED_PROFILES,
            delta_ref=delta_ref,
        )


def test_moment_baseline_refusal_routes_to_the_profile_plan():
    with pytest.raises(InvalidRequestError) as caught:
        SwitchbackBaseline(
            assignment=assignment(),
            metric="outcome",
            control_group="C",
            treatment_group="T",
            aggregation="sum",
            estimand="retained_window_total_difference",
            shared_roster=("a",),
            delta_ref=0,
            sd_a=1,
            sd_g=0,
            rho=0,
        )
    assert caught.value.code == "power.switchback.baseline"
    assert caught.value.context["field"] == "assignment.sequence.scheme"
    assert caught.value.context["value"] == "fixed_count"
    assert "switchback_profile_plan" in str(caught.value.context["route"])


CELL_CAP = "increment.power.switchback_profiles._MAX_CELLS"
WINDOW_CAP = "increment.power.switchback_profiles._MAX_WINDOWS"


def test_cell_cap_scales_with_arms(monkeypatch):
    # Four size-by-effect cells fit a two-arm plan at a cap of four; three treatment arms
    # multiply them to twelve, which refuses.
    monkeypatch.setattr(CELL_CAP, 4)
    two = assignment()
    two_b = SwitchbackConversionBaseline(**model_args(two, ("a", "b")), untreated_risk=0.5)
    plan = switchback_profile_plan(two_b, PLAN, sizes=[2, 3], effects=[0, 0.5], repetitions=8)
    assert len(plan.points) == 4

    four = multi_arm_assignment({"T1": 1, "T2": 1, "T3": 1}, grain="shared_block")
    four_b = SwitchbackConversionBaseline(**model_args(four, ("a", "b")), untreated_risk=0.5)
    with pytest.raises(InvalidRequestError) as caught:
        switchback_profile_plan(four_b, PLAN, sizes=[2, 3], effects=[0, 0.5], repetitions=8)
    assert caught.value.code == "power.switchback.n"


def test_refusal_context_carries_cap_and_requested(monkeypatch):
    monkeypatch.setattr(CELL_CAP, 4)
    four = multi_arm_assignment({"T1": 1, "T2": 1, "T3": 1}, grain="shared_block")
    four_b = SwitchbackConversionBaseline(**model_args(four, ("a", "b")), untreated_risk=0.5)
    with pytest.raises(InvalidRequestError) as caught:
        switchback_profile_plan(four_b, PLAN, sizes=[2, 3], effects=[0, 0.5], repetitions=8)
    assert (caught.value.context["cap"], caught.value.context["requested"]) == (4, 12)

    monkeypatch.setattr(WINDOW_CAP, 16)
    # One roster unit with five periods per cycle is five windows per arm for each unit of size.
    # Two size-two experiments on three arms hold 2 x 5 x 3 = 30 windows.
    one_unit = multi_arm_assignment({"T1": 1, "T2": 1, "T3": 1}, grain="shared_block")
    three_b = SwitchbackConversionBaseline(**model_args(one_unit, ("a",)), untreated_risk=0.5)
    with pytest.raises(InvalidRequestError) as caught:
        switchback_profile_plan(three_b, PLAN, sizes=[2], effects=[0], repetitions=8)
    assert (caught.value.context["cap"], caught.value.context["requested"]) == (16, 30)


def test_two_arm_window_cap_is_unchanged_by_the_arm_count(monkeypatch):
    monkeypatch.setattr(WINDOW_CAP, 16)
    two = assignment()
    two_b = SwitchbackConversionBaseline(**model_args(two, ("a",)), untreated_risk=0.5)
    # Three size-three units of five windows each is 15, within the cap of 16.
    plan = switchback_profile_plan(two_b, PLAN, sizes=[3], effects=[0], repetitions=8)
    assert len(plan.points) == 1


MULTI_ARM_FIXED_PATTERN = ("C", "T1", "T2", "T3")


def _rotating_fixed_schedule(grain, units, cycles, periods, seed):
    """Arm labels and untreated outcomes over unit × cycle × position."""
    u, c, p = np.meshgrid(np.arange(units), np.arange(cycles), np.arange(periods), indexing="ij")
    shift = c + u if grain == "unit_cycle" else c
    labels = np.array(MULTI_ARM_FIXED_PATTERN, dtype=object)[(p + shift) % periods]
    outcomes = 10 + np.random.default_rng(seed).integers(-3, 4, size=(units, cycles, periods))
    return labels, outcomes


@pytest.mark.parametrize(("grain", "seed"), [("unit_cycle", 0), ("shared_block", 3)])
def test_planner_per_arm_decision_equals_readout_on_fixed_schedule(grain, seed):
    # On these seeds T2 rejects while T1 and T3 retain: both p-values lie in
    # (alpha / 3, alpha), so an unsplit planner level would reject them.
    units, cycles, periods, delta = 4, 14, 4, 1.0
    arms = ("T1", "T2", "T3")
    labels, untreated = _rotating_fixed_schedule(grain, units, cycles, periods, seed)
    a = multi_arm_assignment(dict.fromkeys(arms, 1), k=periods, grain=grain)
    roster = tuple(f"u{i}" for i in range(units))
    if grain == "unit_cycle":
        outer = untreated
        masks = {arm: (labels == arm)[None] for arm in arms}
        indices = np.arange(units)[None]
    else:
        outer = untreated.transpose(1, 0, 2)
        masks = {arm: (labels[0] == arm)[None, :, None, :] for arm in arms}
        indices = np.arange(cycles)[None]
    profiles = tuple(tuple(tuple(int(v) for v in row) for row in block) for block in outer)
    baseline = SwitchbackTrajectoryBaseline(**model_args(a, roster, cycles), profiles=profiles)

    found = _multi_arm_admission(masks)
    table = _trajectory_table(baseline)
    planner_draws = _multi_arm_trajectory_draws(
        baseline,
        planning_procedure(baseline, PLAN, metrics=None),
        dict.fromkeys(arms, delta),
        table.digits[:, indices],
        table,
        masks,
        found,
    )
    planner = {arm: bool(planner_draws[arm].rejected[0]) for arm in arms}

    rows = [
        {
            "u": f"u{u}",
            "c": c,
            "p": p,
            "s": s,
            "arm": labels[u, c, p],
            "outcome": float(untreated[u, c, p] + (delta if labels[u, c, p] != "C" else 0.0)),
        }
        for u, c, p, s in product(range(units), range(cycles), range(periods), range(5))
    ]
    allocation = dict.fromkeys(("C", *arms), 1 / periods)
    experiment, reader = from_switchback_frame(
        pl.DataFrame(rows),
        unit="u",
        cycle="c",
        period="p",
        step="s",
        group="arm",
        metrics={"outcome": "mean"},
        identification=Randomized(control_group="C", allocation=allocation),
        assignment=a,
        plan=AnalysisPlan(alpha=0.05, alternative="two-sided", primary=("outcome",)),
    )
    try:
        readout = {r.treatment_group: r for r in contrast_rows(run(experiment, reader).readout())}
    finally:
        reader.close()

    assert found.all()
    assert set(readout) == set(arms)
    assert all(readout[arm].alpha == pytest.approx(0.05 / len(arms)) for arm in arms)
    runtime = {arm: bool(contrast_stat_sig(readout[arm])) for arm in arms}
    assert planner == runtime
    assert {arm for arm, rejected in planner.items() if rejected} == {"T2"}
