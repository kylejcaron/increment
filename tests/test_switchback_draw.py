"""Unit tests for the versioned switchback schedule draw (no warehouse, no DuckDB).

Expected values come from the spec's draw procedure, version 1, and were computed
independently with hashlib; none is read back from the implementation.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Mapping
from fractions import Fraction
from itertools import combinations, count, permutations
from math import factorial, floor, prod

import numpy as np
import pytest
from scipy import stats

from increment._switchback_draw import (
    _DRAWS,
    MULTI_ARM_PROCEDURE,
    PROCEDURE,
    _arrangement,
    _uniform_index,
    _unrank_combination,
    _window_thresholds,
    bernoulli_control_first,
    draw_arm_labels,
    draw_frame,
    draw_treated,
    draw_treated_by_arm,
    draw_word,
)
from increment.errors import CodedError
from increment.semantics.assignment import (
    BernoulliWindowOrder,
    FixedCountOrder,
    IndependentBernoulliOrder,
    SharedScheduleOrder,
    SwitchbackAssignment,
    SwitchbackWindow,
)

WINDOW = SwitchbackWindow(washout_steps=0, observation_steps=1)


def test_draw_frame_layout_is_fixed():
    assert (
        draw_frame(29, "independent_bernoulli_order", "north", 0, 0, 0).hex()
        == (
            "696e6372656d656e742e7377697463686261636b2e7363686564756c652e7631"  # increment.switchback.schedule.v1
            "00"
            "00000002"
            "3239"
            "0000001b"
            + b"independent_bernoulli_order".hex()
            + "00000005"
            + b"north".hex()
            + "0000000000000000"
            "00000000"
            "00000000"
        )
    )


def test_draw_word_is_the_first_eight_digest_bytes():
    assert draw_word(29, "independent_bernoulli_order", "north", 0, 0, 0) == 0xB1658C7A01F9EBEE
    assert draw_word(29, "independent_bernoulli_order", "south", 0, 0, 0) == 0x5330F0E325B4C0FA


def test_unit_cycle_orders_follow_the_published_vectors():
    a = SwitchbackAssignment(sequence=IndependentBernoulliOrder(probability_ct=0.5), window=WINDOW)
    treated = draw_treated(a, ("south", "north"), 3, seed=29, attempt=0)
    # Sorted units: north, south. Period 0 is treated exactly when the order is TC.
    # north: TC, CT, TC (digests b1658c7a01f9ebee, 241e9f954e2b2124, cbc817fc2c650f13)
    # south: CT, TC, TC (5330f0e325b4c0fa, cfbac3738b77da8b, d62bc89470a8802e)
    assert treated[:, :, 0].tolist() == [[True, False, True], [False, True, True]]


def test_shared_orders_follow_the_published_vectors():
    a = SwitchbackAssignment(sequence=SharedScheduleOrder(probability_ct=0.8), window=WINDOW)
    first = draw_treated(a, ("north", "south"), 3, seed=29, attempt=0)
    second = draw_treated(a, ("north", "south"), 3, seed=29, attempt=1)
    assert first[0, :, 0].tolist() == [False, False, False]  # CT, CT, CT
    assert second[0, :, 0].tolist() == [False, True, False]  # CT, TC, CT
    assert (first[0] == first[1]).all()  # one draw per block, shared by the roster


def test_fixed_count_positions_follow_the_published_vectors():
    shared = SwitchbackAssignment(
        periods_per_cycle=5,
        sequence=FixedCountOrder(treated_periods=4, independence_unit="shared_block"),
        window=WINDOW,
    )
    # r = 3, 2, 1 -> combinations(range(5), 4)[r] = (0,2,3,4), (0,1,3,4), (0,1,2,4): control at 1, 2, 3.
    control = ~draw_treated(shared, ("north",), 3, seed=29, attempt=0)[0]
    assert control.nonzero()[1].tolist() == [1, 2, 3]

    unit = SwitchbackAssignment(
        periods_per_cycle=5,
        sequence=FixedCountOrder(treated_periods=2, independence_unit="unit_cycle"),
        window=WINDOW,
    )
    # north, cycles 0 and 1: r = 6 -> (1, 4) in both cycles.
    treated = draw_treated(unit, ("north",), 2, seed=29, attempt=0)[0]
    assert treated.nonzero()[1].tolist() == [1, 4, 1, 4]


def test_two_arm_draw_bytes_pinned():
    # Captured on the base; cross-checked against an independent hashlib draw (spec framing).
    # C(6, 3) = 20 orders. Each cycle takes the first word below the limit over counters 0, 1, ...
    # Units are sorted (north, south); each row is four cycles of six periods, packed big-endian.
    two_arm = SwitchbackAssignment(
        periods_per_cycle=6,
        sequence=FixedCountOrder(treated_periods=3, independence_unit="unit_cycle"),
        window=WINDOW,
    )
    treated = draw_treated(two_arm, ("south", "north"), 4, seed=29, attempt=0)
    assert np.packbits(treated).tobytes().hex() == "38e54e54b56a"


def test_uniform_index_rejects_words_past_the_last_whole_multiple():
    assert _uniform_index(iter([2**64 - 1, 7]), 5) == 2


def test_probability_threshold_is_exact():
    # CT iff w * d < n * 2**64 with n/d = probability_ct.as_integer_ratio().
    # At p = 0.5 the boundary is w = 2**63: that word is TC, one below it is CT.
    assert not bernoulli_control_first(2**63, 0.5)
    assert bernoulli_control_first(2**63 - 1, 0.5)


def test_bernoulli_window_vectors_follow_the_published_draws():
    unit = SwitchbackAssignment(
        periods_per_cycle=1,
        sequence=BernoulliWindowOrder(probability_treated=0.5, independence_unit="unit_cycle"),
        window=WINDOW,
    )
    # One coin per unit-window. Treated at p = 0.5 iff w < 2**63: north T, F, T; south T, T, T.
    treated = draw_treated(unit, ("north", "south"), 3, seed=29, attempt=0)[:, :, 0]
    assert treated.tolist() == [[True, False, True], [True, True, True]]

    shared = SwitchbackAssignment(
        periods_per_cycle=1,
        sequence=BernoulliWindowOrder(probability_treated=0.5, independence_unit="shared_block"),
        window=WINDOW,
    )
    # One coin per window, shared by the roster: T, F, F.
    shared_treated = draw_treated(shared, ("north", "south"), 3, seed=29, attempt=0)[:, :, 0]
    assert shared_treated.tolist() == [[True, False, False], [True, False, False]]


def test_every_existing_law_has_a_draw():
    assert set(_DRAWS) == {
        "independent_bernoulli_order",
        "shared_schedule",
        "fixed_count",
        "bernoulli_window",
    }


def test_a_law_without_a_registered_draw_refuses(monkeypatch: pytest.MonkeyPatch):
    assignment = SwitchbackAssignment(
        sequence=IndependentBernoulliOrder(probability_ct=0.5), window=WINDOW
    )
    drawn: list[tuple] = []
    monkeypatch.setattr(
        "increment._switchback_draw.draw_word", lambda *args, **kwargs: drawn.append(args)
    )
    monkeypatch.delitem(_DRAWS, "independent_bernoulli_order")
    with pytest.raises(CodedError) as raised:
        draw_treated(assignment, ("north",), 1, seed=29, attempt=0)
    assert raised.value.code == "source.frame.switchback.assignment"
    assert raised.value.context["reason"] == "no_schedule_draw"
    assert drawn == []


def test_unranked_combinations_match_itertools_for_every_small_shape():
    for n in range(9):
        for m in range(n + 1):
            expected = list(combinations(range(n), m))
            assert [_unrank_combination(i, n, m) for i in range(len(expected))] == expected


def test_fixed_count_draw_completes_for_a_large_period_count():
    # C(48, 24) is about 3.2e13, inside the draw space: indexed directly, never enumerated.
    assignment = SwitchbackAssignment(
        periods_per_cycle=48,
        sequence=FixedCountOrder(treated_periods=24, independence_unit="unit_cycle"),
        window=WINDOW,
    )
    treated = draw_treated(assignment, ("north",), 2, seed=29, attempt=0)
    assert treated.sum(axis=2).tolist() == [[24, 24]]


def test_fixed_count_refuses_orders_beyond_the_draw_space():
    # C(68, 34) is about 2.8e19, past 2**64: the draw refuses before drawing anything.
    assignment = SwitchbackAssignment(
        periods_per_cycle=68,
        sequence=FixedCountOrder(treated_periods=34, independence_unit="unit_cycle"),
        window=WINDOW,
    )
    with pytest.raises(CodedError) as raised:
        draw_treated(assignment, ("north",), 1, seed=29, attempt=0)
    assert raised.value.code == "source.frame.switchback.assignment"
    assert raised.value.context["reason"] == "fixed_count_orders_exceed_draw_space"


def test_fixed_count_draw_needs_a_later_counter_at_large_order_counts():
    # Independent hashlib check (spec framing). C(66, 33) = 7219428434016265740.
    # Limit 14438856868032531480. Cycle 0 counter 0 (digest 31b219ce1ee17740) is accepted,
    # index 3580953026785015616. Cycle 1 counter 0 (digest e03cddde7afd935c) is rejected;
    # counter 1 (digest a0d10a4370024338): index 11588054600959279928 - C = 4368626166943014188.
    assignment = SwitchbackAssignment(
        periods_per_cycle=66,
        sequence=FixedCountOrder(treated_periods=33, independence_unit="unit_cycle"),
        window=WINDOW,
    )
    treated = draw_treated(assignment, ("north",), 2, seed=29, attempt=0)
    assert treated[0, 0].nonzero()[0].tolist() == [
        0,
        7,
        9,
        12,
        13,
        16,
        18,
        19,
        20,
        21,
        23,
        24,
        26,
        29,
        32,
        34,
        35,
        38,
        39,
        41,
        42,
        45,
        46,
        48,
        50,
        52,
        53,
        55,
        56,
        57,
        58,
        60,
        64,
    ]
    assert treated[0, 1].nonzero()[0].tolist() == [
        1,
        2,
        5,
        7,
        9,
        10,
        11,
        13,
        15,
        16,
        17,
        19,
        20,
        22,
        25,
        28,
        30,
        31,
        32,
        34,
        36,
        39,
        41,
        43,
        45,
        47,
        50,
        53,
        56,
        57,
        60,
        62,
        65,
    ]


# Treatment arms are sorted by key; the control is any one arm and never sets the digit order.
MULTI_ARM_SHAPES = (
    ({"A": 2, "B": 1, "C": 1}, "C", 12),
    ({"A": 2, "B": 2, "C": 2, "D": 2}, "D", 2520),
    ({"A": 1, "B": 1, "C": 1, "D": 1, "E": 1}, "E", 120),
)


def _all_arrangements(counts: Mapping[str, int]) -> set[tuple[str, ...]]:
    return set(permutations([arm for arm, n in counts.items() for _ in range(n)]))


def _cycle_words(seed: int, cycle: int) -> Iterator[int]:
    return (draw_word(seed, "fixed_count", "north", cycle, 0, counter) for counter in count())


@pytest.mark.parametrize(("counts", "control", "arrangements"), MULTI_ARM_SHAPES)
def test_arm_draw_index_tuples_biject_arrangements(
    counts: dict[str, int], control: str, arrangements: int
):
    positions = sum(counts.values())
    drawn = [
        _arrangement(index, counts, control, positions=positions) for index in range(arrangements)
    ]
    assert len(drawn) == arrangements
    assert set(drawn) == _all_arrangements(counts)


@pytest.mark.parametrize(("counts", "control", "arrangements"), MULTI_ARM_SHAPES)
def test_control_takes_remaining_positions(counts: dict[str, int], control: str, arrangements: int):
    positions = sum(counts.values())
    for index in range(arrangements):
        labels = _arrangement(index, counts, control, positions=positions)
        for arm, n in counts.items():
            if arm != control:
                assert labels.count(arm) == n
        assert labels.count(control) == counts[control]


@pytest.mark.parametrize("renamed", ["AAA", "zzz"])
def test_control_label_does_not_move_treatment_positions(renamed: str):
    counts = {"A": 2, "B": 1, "C": 1}
    renamed_counts = {"A": 2, "B": 1, renamed: 1}
    for cycle in range(20):
        original = draw_arm_labels(_cycle_words(29, cycle), counts, "C", positions=4)
        moved = draw_arm_labels(_cycle_words(29, cycle), renamed_counts, renamed, positions=4)
        assert tuple("C" if label == renamed else label for label in moved) == original


def _oracle_labels(index: int, counts: Mapping[str, int], control: str, positions: int):
    # Mixed-radix decode, first treatment arm most significant; subsets by list order.
    arms = sorted(arm for arm in counts if arm != control)
    labels: list[str | None] = [None] * positions
    free = list(range(positions))
    for k, arm in enumerate(arms):
        rest = [counts[later] for later in arms[k + 1 :]] + [counts[control]]
        rest_ways = factorial(sum(rest)) // prod(factorial(n) for n in rest)
        subset = list(combinations(free, counts[arm]))[index // rest_ways]
        index %= rest_ways
        for position in subset:
            labels[position] = arm
        free = [position for position in free if position not in subset]
    for position in free:
        labels[position] = control
    return tuple(str(label) for label in labels)


# SEED29 golden pins the v1 framing (_cycle_words); MULTI_ARM_SEED29 pins the frame draw.

# Cycle 0 (seed 29, north, counter 0): word 0x31b219ce1ee17740 is below the limit.
# Mod 12, 16 = 4, so word = last digit + 4 * (sum of other digits) = 0 + 4 * 101 = 8 (mod 12).
# Index 8: A takes 8 // 2 = 4 -> (1, 3); B takes 8 % 2 = 0 -> slot 0 of [0, 2]; C takes slot 2.
# Cycles 1 and 2 (indices 0 and 10) give A A B C and B C A A.
GOLDEN_K4_A2B1C1_SEED29 = ("B", "A", "C", "A", "A", "A", "B", "C", "B", "C", "A", "A")


def test_multi_arm_golden_label_sequence():
    counts = {"A": 2, "B": 1, "C": 1}
    oracle: list[str] = []
    drawn: list[str] = []
    for cycle in range(3):
        index = _uniform_index(_cycle_words(29, cycle), 12)
        oracle.extend(_oracle_labels(index, counts, "C", 4))
        drawn.extend(draw_arm_labels(_cycle_words(29, cycle), counts, "C", positions=4))
    assert tuple(oracle) == GOLDEN_K4_A2B1C1_SEED29
    assert tuple(drawn) == GOLDEN_K4_A2B1C1_SEED29


def test_multi_arm_labels_uniform():
    counts = {"A": 2, "B": 1, "C": 1}
    draws = [
        draw_arm_labels(_cycle_words(seed, 0), counts, "C", positions=4) for seed in range(60_000)
    ]
    frequencies = Counter(draws)
    assert len(frequencies) == 12
    assert stats.chisquare(list(frequencies.values())).pvalue > 1e-3
    again = [
        draw_arm_labels(_cycle_words(seed, 0), counts, "C", positions=4) for seed in range(1_000)
    ]
    assert again == draws[:1_000]


def test_multi_arm_refuses_arrangements_beyond_the_draw_space():
    # 40!/(10!)^4 is about 4.7e21, past 2**64: the draw refuses before consuming any word.
    counts = {"A": 10, "B": 10, "C": 10, "D": 10}
    assert factorial(40) // factorial(10) ** 4 > 2**64
    with pytest.raises(CodedError) as raised:
        draw_arm_labels(iter([0]), counts, "D", positions=40)
    assert raised.value.code == "source.frame.switchback.assignment"
    assert raised.value.context["reason"] == "fixed_count_orders_exceed_draw_space"


def test_draw_arm_labels_refuses_inconsistent_arguments():
    with pytest.raises(CodedError) as unknown:
        draw_arm_labels(iter([0]), {"A": 1, "B": 1}, "Z", positions=2)
    assert unknown.value.code == "source.frame.switchback.assignment"
    assert unknown.value.context["reason"] == "control_not_an_arm"
    with pytest.raises(CodedError) as short:
        draw_arm_labels(iter([0]), {"A": 2, "B": 1, "C": 1}, "C", positions=5)
    assert short.value.code == "source.frame.switchback.assignment"
    assert short.value.context["reason"] == "positions_differ_from_arm_total"


def test_draw_frame_procedure_default_keeps_two_arm_bytes():
    # The default is the two-arm procedure, so every existing two-arm draw keeps its bytes.
    default = draw_frame(29, "fixed_count", "north", 1, 0, 0)
    assert default == draw_frame(29, "fixed_count", "north", 1, 0, 0, procedure=PROCEDURE)
    assert draw_word(29, "fixed_count", "north", 1, 0, 0) == draw_word(
        29, "fixed_count", "north", 1, 0, 0, procedure=PROCEDURE
    )
    multi = draw_frame(29, "fixed_count", "north", 1, 0, 0, procedure=MULTI_ARM_PROCEDURE)
    assert multi.startswith(MULTI_ARM_PROCEDURE.encode() + b"\x00")
    assert multi != default


def test_multi_arm_draw_masks_are_disjoint_with_the_frame_counts():
    assignment = SwitchbackAssignment(
        periods_per_cycle=4,
        sequence=FixedCountOrder(treated_periods={"A": 2, "B": 1}, independence_unit="unit_cycle"),
        window=WINDOW,
    )
    masks = draw_treated_by_arm(
        assignment, ["south", "north"], 3, seed=29, attempt=0, control="C", treatments=["A", "B"]
    )
    assert set(masks) == {"A", "B"}
    assert masks["A"].shape == (2, 3, 4)
    assert not (masks["A"] & masks["B"]).any()
    assert masks["A"].sum(axis=2).tolist() == [[2, 2, 2], [2, 2, 2]]
    assert masks["B"].sum(axis=2).tolist() == [[1, 1, 1], [1, 1, 1]]
    # Units sort to (north, south): the north row carries the golden sequence.
    labels = np.where(masks["A"], "A", np.where(masks["B"], "B", "C"))
    assert tuple(labels[0].ravel().tolist()) == GOLDEN_K4_A2B1C1_MULTI_ARM_SEED29


# Derived with an independent hashlib script over the spec framing (procedure label
# MULTI_ARM_PROCEDURE, seed 29, north, counter 0 accepted in every cycle). Cycles 0, 1 and 2
# take index word % 12 = 9, 3 and 1; a mixed-radix decode (first treatment arm most
# significant, subsets in lexicographic order, control takes the rest) gives the labels.
GOLDEN_K4_A2B1C1_MULTI_ARM_SEED29 = ("C", "A", "B", "A", "A", "C", "A", "B", "A", "A", "C", "B")


def _multi_arm_cycle_words(seed: int, cycle: int) -> Iterator[int]:
    return (
        draw_word(seed, "fixed_count", "north", cycle, 0, counter, procedure=MULTI_ARM_PROCEDURE)
        for counter in count()
    )


def test_multi_arm_golden_label_sequence_under_multi_arm_procedure():
    counts = {"A": 2, "B": 1, "C": 1}
    drawn: list[str] = []
    for cycle in range(3):
        drawn.extend(draw_arm_labels(_multi_arm_cycle_words(29, cycle), counts, "C", positions=4))
    assert tuple(drawn) == GOLDEN_K4_A2B1C1_MULTI_ARM_SEED29


WINDOW_PROCEDURE = "increment.switchback.multi_arm_window.v1"


def _window_law(probability_treated: float | dict[str, float]) -> SwitchbackAssignment:
    return SwitchbackAssignment(
        periods_per_cycle=1,
        sequence=BernoulliWindowOrder(
            probability_treated=probability_treated, independence_unit="unit_cycle"
        ),
        window=WINDOW,
    )


def test_window_thresholds_are_floors_of_the_exact_cumulative_law():
    # Arm k takes words in [T_{k-1}, T_k) with T_0 = 0, arms in name order; the control takes the rest.
    first = floor(Fraction(0.3) * 2**64)
    second = floor((Fraction(0.3) + Fraction(0.3)) * 2**64)
    assert _window_thresholds({"C": 0.3, "B": 0.3}) == (("B", "C"), (first, second))
    # Floats near 0.3 scale to integers at 2**64, so only a tiny probability exposes the rounding.
    tiny = floor(Fraction(1e-20) * 2**64)
    assert _window_thresholds({"B": 1e-20}) == (("B",), (tiny,))


def test_window_thresholds_keep_each_arm_within_one_word_of_its_probability():
    _, thresholds = _window_thresholds({"B": 0.3, "C": 0.3})
    edges = (0, *thresholds)
    for low, high in zip(edges, edges[1:], strict=False):
        assert abs(Fraction(high - low, 2**64) - Fraction(0.3)) < Fraction(1, 2**64)


def test_window_labels_follow_the_categorical_thresholds(monkeypatch: pytest.MonkeyPatch):
    first = floor(Fraction(0.3) * 2**64)
    second = floor((Fraction(0.3) + Fraction(0.3)) * 2**64)
    words = iter([first - 1, first, second - 1, second, 2**64 - 1])
    calls: list[tuple] = []

    def next_word(*args, **kwargs):
        calls.append(args)
        return next(words)

    monkeypatch.setattr("increment._switchback_draw.draw_word", next_word)
    treated = draw_treated_by_arm(
        _window_law({"B": 0.3, "C": 0.3}),
        ("north",),
        5,
        seed=29,
        attempt=0,
        control="A",
        treatments=("B", "C"),
    )
    assert treated["B"][0, :, 0].tolist() == [True, False, False, False, False]
    assert treated["C"][0, :, 0].tolist() == [False, True, True, False, False]
    assert {args[-1] for args in calls} == {WINDOW_PROCEDURE}


def test_window_draw_is_insertion_order_invariant():
    units = ("north", "south")
    forward = draw_treated_by_arm(
        _window_law({"B": 0.3, "C": 0.3}),
        units,
        6,
        seed=29,
        attempt=0,
        control="A",
        treatments=("B", "C"),
    )
    reverse = draw_treated_by_arm(
        _window_law({"C": 0.3, "B": 0.3}),
        units,
        6,
        seed=29,
        attempt=0,
        control="A",
        treatments=("C", "B"),
    )
    assert forward.keys() == reverse.keys()
    for arm in forward:
        assert np.array_equal(forward[arm], reverse[arm])
