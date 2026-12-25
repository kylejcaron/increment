"""Schedule admission probabilities agree with exact counts and the public loader."""

from fractions import Fraction
from itertools import combinations, permutations, product
from math import comb, sqrt

import numpy as np
import polars as pl
import pytest
from scipy.stats import binom, binomtest

from increment import Randomized, SwitchbackObservationSchedule, from_switchback_frame, power
from increment._switchback_draw import draw_treated_by_arm
from increment.errors import InvalidRequestError
from increment.power import switchback_schedule
from increment.semantics.assignment import (
    BernoulliWindowOrder,
    FixedCountOrder,
    IndependentBernoulliOrder,
    SharedScheduleOrder,
    SwitchbackAssignment,
    SwitchbackWindow,
)
from increment.switchback import _unsupported_pair_positions


def _fixed(k, m, *, shared=True):
    return SwitchbackAssignment(
        periods_per_cycle=k,
        sequence=FixedCountOrder(
            treated_periods=m,
            independence_unit="shared_block" if shared else "unit_cycle",
        ),
        window=SwitchbackWindow(washout_steps=0, observation_steps=1),
    )


@pytest.mark.parametrize(
    ("k", "m", "n", "expected"),
    [
        (5, 4, 12, Fraction(78612625, 244140625)),
        (
            5,
            4,
            48,
            5 * Fraction(4, 5) ** 48
            - 10 * Fraction(3, 5) ** 48
            + 10 * Fraction(2, 5) ** 48
            - 5 * Fraction(1, 5) ** 48,
        ),
        (3, 1, 3, Fraction(7, 9)),
        (4, 2, 2, Fraction(5, 6)),
        (20, 10, 2, Fraction(184755, 184756)),
        (5, 2, 2, Fraction(1)),
        (511, 255, 2, Fraction(1)),
        (512, 256, 2, Fraction(1) - Fraction(1, comb(512, 256))),
        (512, 1, 2, Fraction(1)),
    ],
)
def test_fixed_count_refusal_chance_matches_exact_counts(k, m, n, expected):
    probability = power.switchback_schedule_refusal_probability
    assert probability(_fixed(k, m), n) == pytest.approx(float(expected), rel=1e-12)


def test_refusal_chance_survives_heavy_cancellation():
    probability = power.switchback_schedule_refusal_probability
    assert probability(_fixed(200, 100), 2) == 1.0
    with pytest.raises(InvalidRequestError) as caught:
        probability(_fixed(513, 256), 2)
    assert caught.value.code == "power.switchback.baseline"


def test_shared_paired_refusal_chance_counts_single_order_schedules():
    probability = power.switchback_schedule_refusal_probability
    assignment = SwitchbackAssignment(
        sequence=SharedScheduleOrder(probability_ct=0.8),
        window=SwitchbackWindow(washout_steps=0, observation_steps=1),
    )
    assert probability(assignment, 6) == pytest.approx(0.262208, rel=1e-12)


@pytest.mark.integration
@pytest.mark.parametrize(("m", "shared", "n", "cycles"), [(2, True, 3, 3), (1, False, 2, 2)])
def test_refusal_chance_agrees_with_the_loader_on_every_schedule(m, shared, n, cycles):
    probability = power.switchback_schedule_refusal_probability
    assignment = _fixed(3, m, shared=shared)
    units = ("north",) if shared else ("north", "south")
    draws = cycles if shared else len(units) * cycles
    choices = tuple(combinations(range(3), m))
    empty = pl.DataFrame(
        schema={
            "unit": pl.String,
            "cycle": pl.Int64,
            "period": pl.Int64,
            "step": pl.Int64,
            "outcome": pl.Float64,
        }
    )
    refused = total = 0
    for schedule_draws in product(choices, repeat=draws):
        log = pl.DataFrame(
            [
                {
                    "unit": unit,
                    "cycle": cycle,
                    "period": position,
                    "arm": "T"
                    if position in schedule_draws[cycle if shared else i * cycles + cycle]
                    else "C",
                }
                for i, unit in enumerate(units)
                for cycle in range(cycles)
                for position in range(3)
            ]
        )
        try:
            from_switchback_frame(
                empty,
                unit="unit",
                cycle="cycle",
                period="period",
                step="step",
                group="arm",
                metrics=["outcome"],
                identification=Randomized(
                    control_group="C", allocation={"C": (3 - m) / 3, "T": m / 3}
                ),
                assignment=assignment,
                schedule=SwitchbackObservationSchedule(assignments=log, units=units, cycles=cycles),
            )
        except InvalidRequestError as exc:
            if exc.context.get("reason") not in {
                "missing_position_support",
                "implausible_realized_split",
                "shared_schedule_missing_cycle_order",
            }:
                raise
            assert exc.code == "source.frame.switchback.schedule"
            refused += 1
        total += 1
    assert total == (27 if shared else 81)
    assert refused / total == pytest.approx(
        probability(assignment, n, cycles_per_unit=1 if shared else cycles), abs=1e-12
    )


def test_unit_grain_multiplies_draws_and_shared_grain_does_not():
    probability = power.switchback_schedule_refusal_probability
    expected = float(Fraction(78612625, 244140625))
    assert probability(_fixed(5, 4, shared=False), 3, cycles_per_unit=4) == pytest.approx(
        expected, rel=1e-12
    )
    with pytest.raises(InvalidRequestError) as caught:
        probability(_fixed(5, 4), 3, cycles_per_unit=4)
    assert caught.value.code == "power.switchback.n"


def test_refusal_chance_stays_finite_for_very_many_draws():
    probability = power.switchback_schedule_refusal_probability
    value = probability(_fixed(5, 4), 2**40)
    assert 0 <= value < 1e-300


def test_independent_bernoulli_refusal_chance_is_the_admission_tail():
    probability = power.switchback_schedule_refusal_probability
    p = 0.8
    assignment = SwitchbackAssignment(
        sequence=IndependentBernoulliOrder(probability_ct=p),
        window=SwitchbackWindow(washout_steps=0, observation_steps=1),
    )
    n, cycles = 32, 3
    draws = n * cycles
    expected = sum(
        binom.pmf(k, draws, p) for k in range(draws + 1) if binomtest(k, draws, p).pvalue < 1e-6
    )
    assert probability(assignment, n, cycles_per_unit=cycles) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    ("n", "cycles"),
    [(True, 1), (2.0, 1), (1, 1), (2, True), (2, 1.0), (2, 0), (2**100, 1)],
)
def test_refusal_chance_rejects_unrepresentable_or_noninteger_counts(n, cycles):
    probability = power.switchback_schedule_refusal_probability
    with pytest.raises(InvalidRequestError) as caught:
        probability(_fixed(5, 4, shared=False), n, cycles_per_unit=cycles)
    assert caught.value.code == "power.switchback.n"


ARM_NAMES = ("B", "C", "D", "E")


def _exact_refusal(counts, draws, *, shared):
    """Exhaustive refusal chances per arm and for the design, through the runtime admission rule.

    ``counts`` lists the control's positions first, then each arm's; label 0 is the control.
    """
    words = sorted(set(permutations([i for i, n in enumerate(counts) for _ in range(n)])))
    pair = [0] * len(counts)
    design = 0
    for sequence in product(words, repeat=draws):
        labels = np.array(list("ABCDE"))[np.array(sequence)][None]
        refused = False
        for arm in range(1, len(counts)):
            if _unsupported_pair_positions(labels, "A", "ABCDE"[arm], shared=shared).size:
                pair[arm] += 1
                refused = True
        design += refused
    total = len(words) ** draws
    return [Fraction(value, total) for value in pair], Fraction(design, total)


def _treated(counts):
    return {ARM_NAMES[i - 1]: counts[i] for i in range(1, len(counts))}


# The brief's five count maps (label 0, the control, first) with D = 2 draws.
EXACT_MAPS = [
    ((1, 1, 1), 2),
    ((2, 1, 1), 2),
    ((1, 1, 1, 1), 2),
    ((2, 1, 1, 1), 2),
    pytest.param((1, 1, 1, 1, 1), 2, marks=pytest.mark.slow),
]


@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize(("counts", "draws"), EXACT_MAPS)
def test_pair_refusal_matches_brute_force(counts, draws, shared):
    pair, _ = _exact_refusal(counts, draws, shared=shared)
    probability = power.switchback_schedule_refusal_probability
    assignment = _fixed(sum(counts), _treated(counts), shared=shared)
    for i in range(1, len(counts)):
        arm = ARM_NAMES[i - 1]
        assert probability(assignment, draws, arm=arm) == pytest.approx(
            float(pair[i]), rel=1e-12, abs=1e-15
        )


@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize(("counts", "draws"), EXACT_MAPS)
def test_design_refusal_matches_brute_force(counts, draws, shared):
    _, design = _exact_refusal(counts, draws, shared=shared)
    assignment = _fixed(sum(counts), _treated(counts), shared=shared)
    assert power.switchback_schedule_refusal_probability(assignment, draws) == pytest.approx(
        float(design), rel=1e-12, abs=1e-15
    )


@pytest.mark.parametrize(("k", "m", "n"), [(3, 1, 3), (4, 2, 2), (5, 4, 12)])
def test_single_arm_pair_matches_the_two_arm_formula(k, m, n):
    probability = power.switchback_schedule_refusal_probability
    expected = switchback_schedule._fixed_count_probability(k, m, n)
    assert switchback_schedule._pair_refusal(k, m, k - m, n) == pytest.approx(expected, rel=1e-12)
    assert probability(_fixed(k, {"B": m}), n, arm="B") == pytest.approx(expected, rel=1e-12)
    assert probability(_fixed(k, {"B": m}), n) == pytest.approx(expected, rel=1e-12)


# Exact planned-design values, (counts, draws, pair refusal, design refusal). Arms with equal
# counts are symmetric, so one pair value serves every arm of a shape.
PINNED_DESIGNS = [
    ((1, 1, 1), 2, 0.8333333333333334, 1.0),
    ((1, 1, 1), 2000, 0.0, 0.0),
    ((2, 1, 1), 2, 1.0, 1.0),
    ((2, 1, 1), 2000, 5.3037955516384305e-250, 1.0607591103276861e-249),
    ((2, 2, 2), 2, 0.9888888888888889, 1.0),
    ((2, 2, 2), 2000, 0.0, 0.0),
    ((1, 1, 1, 1), 2, 0.9166666666666666, 1.0),
    ((1, 1, 1, 1), 2000, 1.0607591103276861e-249, 2.1215182206553722e-249),
    ((2, 1, 1, 1), 2, 1.0, 1.0),
    ((2, 1, 1, 1), 2000, 7.567352911521185e-194, 2.2702058734563554e-193),
    pytest.param((1, 1, 1, 1, 1), 2, 0.95, 1.0, marks=pytest.mark.slow),
    pytest.param(
        (1, 1, 1, 1, 1),
        2000,
        1.513470582304237e-193,
        3.7836764557605925e-193,
        marks=pytest.mark.slow,
    ),
    pytest.param((2, 2, 2, 2), 2, 0.9976190476190476, 1.0, marks=pytest.mark.slow),
    pytest.param(
        (2, 2, 2, 2),
        2000,
        2.1215182206553722e-249,
        4.2430364413107444e-249,
        marks=pytest.mark.slow,
    ),
]


@pytest.mark.parametrize(("counts", "draws", "pair", "design"), PINNED_DESIGNS)
def test_planned_designs_match_pinned_values(counts, draws, pair, design):
    arms = dict(zip(("B", "C", "D", "E")[: len(counts) - 1], counts[1:], strict=True))
    assignment = _fixed(sum(counts), arms, shared=False)
    probability = power.switchback_schedule_refusal_probability
    for arm in arms:
        assert probability(assignment, draws, arm=arm) == pytest.approx(pair, rel=1e-12, abs=0.0)
    assert probability(assignment, draws) == pytest.approx(design, rel=1e-12, abs=0.0)


def test_arm_must_name_a_treated_arm_of_a_per_arm_schedule():
    probability = power.switchback_schedule_refusal_probability
    with pytest.raises(InvalidRequestError) as caught:
        probability(_fixed(5, {"B": 2, "C": 2}), 3, arm="Z")
    assert caught.value.code == "power.switchback.baseline"
    with pytest.raises(InvalidRequestError) as caught:
        probability(_fixed(5, 2), 3, arm="B")
    assert caught.value.code == "power.switchback.baseline"


Z_99 = 2.5758  # two-sided 99% normal quantile


@pytest.mark.slow
def test_pair_refusal_inside_monte_carlo_interval_k8():
    trials, draws, k = 200_000, 2, 8
    arms = ("B", "C", "D")
    assignment = _fixed(k, dict.fromkeys(arms, 2), shared=False)
    units = [f"u{index:07d}" for index in range(trials * draws)]
    treated = draw_treated_by_arm(assignment, units, 1, 20261205, 0, control="A", treatments=arms)
    labels = np.full((trials, draws, k), "A")
    for arm in arms:
        labels[treated[arm].reshape(trials, draws, k)] = arm
    probability = power.switchback_schedule_refusal_probability
    design = np.zeros(trials, dtype=bool)
    for arm in arms:
        j_all = (labels == arm).all(axis=1)
        j_none = ~(labels == arm).any(axis=1)
        c_all = (labels == "A").all(axis=1)
        c_none = ~(labels == "A").any(axis=1)
        occupied = ((labels == arm) | (labels == "A")).any(axis=1)
        refused = (occupied & (j_all | j_none | c_all | c_none)).any(axis=1)
        for t in range(200):
            runtime = _unsupported_pair_positions(labels[t : t + 1], "A", arm, shared=False)
            assert bool(runtime.size) == bool(refused[t])
        p = probability(assignment, draws, arm=arm)
        assert abs(refused.mean() - p) <= Z_99 * sqrt(p * (1 - p) / trials)
        design |= refused
    p = probability(assignment, draws)
    assert abs(design.mean() - p) <= Z_99 * sqrt(p * (1 - p) / trials)


def test_design_refusal_beyond_work_limit_refuses_with_a_bracket():
    probability = power.switchback_schedule_refusal_probability
    counts = (12, 12, 12, 12)
    with pytest.raises(InvalidRequestError) as caught:
        probability(_fixed(48, _treated(counts)), 20)
    assert caught.value.code == "power.switchback.n"
    context = caught.value.context
    assert context["reason"] == "design_refusal_too_costly"
    assert context["positions"] == 48
    assert context["draws"] == 20
    lower, upper = context["lower"], context["upper"]
    assert isinstance(lower, float) and isinstance(upper, float)
    assert 0 <= lower <= upper <= 1
    union_bound = 48 * sum((1 - n / 48) ** 20 for n in counts)
    assert union_bound < 1
    assert upper == pytest.approx(union_bound, rel=1e-12)


def test_pair_refusal_beyond_work_limit_refuses():
    probability = power.switchback_schedule_refusal_probability
    with pytest.raises(InvalidRequestError) as caught:
        probability(_fixed(160, {"B": 40, "C": 1}), 2, arm="B")
    assert caught.value.code == "power.switchback.n"
    assert caught.value.context["reason"] == "pair_refusal_too_costly"
    assert caught.value.context["positions"] == 160


def test_pair_refusal_with_one_control_period_refuses_before_computing():
    with pytest.raises(InvalidRequestError) as caught:
        power.switchback_schedule_refusal_probability(_fixed(213, {"B": 1, "C": 211}), 3, arm="B")
    assert caught.value.context["reason"] == "pair_refusal_too_costly"


@pytest.mark.parametrize(
    "sequence",
    [
        FixedCountOrder(treated_periods=1, independence_unit="unit_cycle"),
        BernoulliWindowOrder(probability_treated=0.5, independence_unit="unit_cycle"),
        IndependentBernoulliOrder(probability_ct=0.5),
    ],
    ids=lambda sequence: type(sequence).__name__,
)
def test_an_arm_name_refuses_on_a_schedule_without_named_arms(sequence):
    periods = {"FixedCountOrder": 4, "BernoulliWindowOrder": 1}.get(type(sequence).__name__, 2)
    assignment = SwitchbackAssignment(
        periods_per_cycle=periods,
        sequence=sequence,
        window=SwitchbackWindow(washout_steps=0, observation_steps=1),
    )
    assert power.switchback_schedule_refusal_probability(assignment, 8, cycles_per_unit=8) < 1
    with pytest.raises(InvalidRequestError) as caught:
        power.switchback_schedule_refusal_probability(assignment, 8, cycles_per_unit=8, arm="B")
    assert (caught.value.code, caught.value.context["field"]) == (
        "power.switchback.baseline",
        "arm",
    )


def test_design_work_is_independent_of_label_order():
    counts = (2, 1, 3)
    assert switchback_schedule._design_work(counts) == switchback_schedule._design_work(
        tuple(reversed(counts))
    )


@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize(("counts", "draws"), EXACT_MAPS)
def test_design_bracket_contains_the_exact_design_refusal(counts, draws, shared, monkeypatch):
    pair, design = _exact_refusal(counts, draws, shared=shared)
    monkeypatch.setattr(switchback_schedule, "_DESIGN_WORK_LIMIT", 0)
    assignment = _fixed(sum(counts), _treated(counts), shared=shared)
    with pytest.raises(InvalidRequestError) as caught:
        power.switchback_schedule_refusal_probability(assignment, draws)
    context = caught.value.context
    assert context["reason"] == "design_refusal_too_costly"
    lower, upper = context["lower"], context["upper"]
    assert isinstance(lower, float) and isinstance(upper, float)
    assert lower == pytest.approx(float(max(pair)), rel=1e-12, abs=1e-15)
    assert lower <= float(design) + 1e-15 <= upper + 1e-15


@pytest.mark.parametrize(
    "counts",
    [
        pytest.param((2, 2, 2, 2), marks=pytest.mark.slow),
        pytest.param((1, 1, 1, 1, 1), marks=pytest.mark.slow),
        (2, 1, 1, 1),
        (2, 2, 2),
    ],
)
def test_admitted_designs_compute_at_many_draws(counts):
    assignment = _fixed(sum(counts), _treated(counts))
    value = power.switchback_schedule_refusal_probability(assignment, 2000)
    assert 0 <= value <= 1


def test_one_arm_mapping_equals_the_two_arm_count_at_large_k():
    probability = power.switchback_schedule_refusal_probability
    expected = probability(_fixed(200, 40), 50)
    assert 0 < expected < 1
    assert probability(_fixed(200, {"B": 40}), 50, arm="B") == expected
    assert probability(_fixed(200, {"B": 40}), 50) == expected


def test_design_with_too_many_labels_refuses_before_building_coefficients(monkeypatch):
    def unexpected_coefficients(_caps):
        raise AssertionError("large-label design built coefficient vectors before refusing")

    monkeypatch.setattr(switchback_schedule, "_coefficients", unexpected_coefficients)
    treated = {f"T{index:02}": 1 for index in range(19)}
    with pytest.raises(InvalidRequestError) as caught:
        power.switchback_schedule_refusal_probability(_fixed(20, treated), 2)

    assert caught.value.code == "power.switchback.n"
    context = caught.value.context
    assert context["reason"] == "design_refusal_too_costly"
    assert context["positions"] == 20
    assert isinstance(context["lower"], float)
    assert isinstance(context["upper"], float)
    assert 0 <= context["lower"] <= context["upper"] <= 1
