"""Unit tests for the versioned switchback schedule draw (no warehouse, no DuckDB).

Expected values come from the spec's draw procedure, version 1, and were computed
independently with hashlib; none is read back from the implementation.
"""

from __future__ import annotations

from itertools import combinations

import pytest

from increment._switchback_draw import (
    _DRAWS,
    _unrank_combination,
    bernoulli_control_first,
    draw_frame,
    draw_treated,
    draw_word,
    uniform_index,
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


def test_uniform_index_rejects_words_past_the_last_whole_multiple():
    assert uniform_index(iter([2**64 - 1, 7]), 5) == 2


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
    monkeypatch.delitem(_DRAWS, "independent_bernoulli_order")
    with pytest.raises(CodedError) as raised:
        draw_treated(assignment, ("north",), 1, seed=29, attempt=0)
    assert raised.value.code == "source.frame.switchback.assignment"
    assert raised.value.context["reason"] == "no_schedule_draw"


def test_unranked_fixed_count_order_matches_lexicographic_enumeration():
    for index, expected in enumerate(combinations(range(5), 2)):
        assert _unrank_combination(index, 5, 2) == expected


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
