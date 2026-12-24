"""Bandit arm weights from results so far."""

from decimal import Decimal
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from increment.assignment import bandit_weights, compile_allocation
from increment.errors import InvalidRequestError

CLEAN_90: dict[str, Any] = {"minimize": "cost", "require": {"clean": {"at_least": 0.9}}}


def N(n, mean, sd):
    return {"n": n, "mean": mean, "sd": sd}


def R(n, successes):
    return {"n": n, "successes": successes}


def arms_of(**metrics):
    """arms_of(cost=[x, y], clean=[p, q]) -> {"a": {"cost": x, "clean": p}, "b": {"cost": y, "clean": q}}"""
    count = len(next(iter(metrics.values())))
    return {
        "abcdefg"[i]: {name: dict(values[i]) for name, values in metrics.items()}
        for i in range(count)
    }


OWNER = arms_of(cost=[N(80, 0.23, 0.20), N(33, 8.93, 9.50)], clean=[R(80, 75), R(33, 33)])
EMPTY = arms_of(cost=[N(0, 0.0, None)] * 2, clean=[R(0, 0)] * 2)

# Expected chances: a textbook update and adaptive quadrature over the densities, cross-checked with 8,000,000 random draws.
# name, arms, goal, chance of being the right pick, chance of clearing the bar
REFERENCE = [
    ("owner history", OWNER, CLEAN_90, [0.90487, 0.09513], [0.90483, 0.99918]),
    (
        "cheap arm 9 of 10",
        arms_of(cost=[N(10, 0.23, 0.2), N(10, 12.0, 11.0)], clean=[R(10, 9), R(10, 10)]),
        CLEAN_90,
        [0.60812, 0.39188],
        [0.60742, 0.97946],
    ),
    (
        "maximize a rate, at least on a number",
        arms_of(merged=[R(40, 30), R(40, 34)], score=[N(12, 4.6, 0.8), N(12, 4.1, 0.9)]),
        {"maximize": "merged", "require": {"score": {"at_least": 4.0}}},
        [0.43622, 0.56378],
        [0.98761, 0.64618],
    ),
    (
        "no arm clears",
        arms_of(cost=[N(20, 0.23, 0.2), N(20, 8.93, 9.5)], clean=[R(20, 13), R(20, 16)]),
        CLEAN_90,
        [0.13842, 0.86158],
        [0.00202, 0.12005],
    ),
    (
        "maximize a number, at most on a number",
        arms_of(
            score=[N(30, 3.9, 1.0), N(30, 4.4, 1.0), N(30, 4.7, 1.0)],
            cost=[N(30, 0.3, 0.2), N(30, 1.2, 0.9), N(30, 9.0, 7.0)],
        ),
        {"maximize": "score", "require": {"cost": {"at_most": 2.0}}},
        [0.03113, 0.96887, 0.0],
        [1.0, 0.99998, 0.0],
    ),
    (
        "maximize a rate, no bar",
        arms_of(merged=[R(40, 20), R(40, 28)]),
        {"maximize": "merged"},
        [0.03356, 0.96644],
        None,
    ),
    (
        "minimize a number, no bar",
        arms_of(cost=[N(12, 5.0, 2.0), N(12, 6.0, 2.0)]),
        {"minimize": "cost"},
        [0.87222, 0.12778],
        None,
    ),
    (
        "at most on a rate",
        arms_of(cost=[N(40, 1.0, 0.5), N(40, 3.0, 1.0)], bug=[R(40, 2), R(40, 0)]),
        {"minimize": "cost", "require": {"bug": {"at_most": 0.10}}},
        [0.90884, 0.09116],
        [0.90883, 0.99966],
    ),
    (
        "arms with 0 and 1 results",
        arms_of(
            cost=[N(0, 0.0, None), N(1, 4.0, None), N(6, 2.0, 1.0)],
            clean=[R(0, 0), R(1, 1), R(6, 6)],
        ),
        CLEAN_90,
        [0.32963, 0.11789, 0.55248],
        [None, 0.86102, 0.95852],
    ),
    # Each metric has its own count: 40 costs and 8 quality results an arm. Using 8 for cost gives 0.700.
    (
        "more costs than quality results",
        arms_of(cost=[N(40, 5.0, 2.0), N(40, 5.6, 2.0)], clean=[R(8, 8), R(8, 8)]),
        CLEAN_90,
        [0.88233, 0.11767],
        [0.97119, 0.97119],
    ),
    # The spread is measured around the average, not the bar: measuring it around the bar gives 0.945 and 0.933.
    (
        "number bar far from the data",
        arms_of(cost=[N(3, 1.0, 0.5), N(3, 2.0, 0.5)], mins=[N(3, 10.0, 2.0), N(3, 12.0, 3.0)]),
        {"minimize": "cost", "require": {"mins": {"at_most": 30.0}}},
        [0.92587, 0.07413],
        [0.99332, 0.99262],
    ),
    # One result, so no spread to measure: 0.75249 is the Student-t (3 degrees of freedom) chance below sqrt(0.6).
    (
        "one result under a number bar",
        arms_of(cost=[N(1, 1.0, None), N(0, 0.0, None)], mins=[N(1, 4.0, None), N(0, 0.0, None)]),
        {"minimize": "cost", "require": {"mins": {"at_most": 10.0}}},
        [0.64563, 0.35437],
        [0.75249, None],
    ),
]

# Settled by symmetry, so the chances of being the right pick are exactly equal.
# An arm with no results on the bar's metric shows no chance of clearing it.
EVEN = [
    ("no results, rate bar", EMPTY, CLEAN_90, [0.5, 0.5], [None] * 2),
    (
        "no results, number bar",
        arms_of(cost=[N(0, 0.0, None)] * 3, mins=[N(0, 0.0, None)] * 3),
        {"minimize": "cost", "require": {"mins": {"at_most": 10}}},
        [1 / 3] * 3,
        [None] * 3,
    ),
    (
        "every result identical",
        arms_of(cost=[N(5, 2.0, 0.0)] * 2),
        {"minimize": "cost"},
        [0.5, 0.5],
        None,
    ),
]


def _check(arms, goal, right, clears, tolerance):
    update = bandit_weights(arms, **goal)
    keys = sorted(arms)
    assert [arm["key"] for arm in update["arms"]] == keys
    assert [update["chance_right_pick"][key] for key in keys] == pytest.approx(right, abs=tolerance)
    if clears is None:
        assert update["chance_clears_bar"] is None
    else:
        for key, expected in zip(keys, clears, strict=True):
            got = update["chance_clears_bar"][key]  # ty: ignore[not-subscriptable]
            assert (
                got is None if expected is None else got == pytest.approx(expected, abs=tolerance)
            )
    weights = [arm["weight_bps"] for arm in update["arms"]]
    assert sum(weights) == 10_000
    assert min(weights) >= 1000 // len(keys)
    assert weights == pytest.approx(
        [10_000 * (0.10 / len(keys) + 0.90 * chance) for chance in right], abs=20
    )


@pytest.mark.parametrize(
    ("arms", "goal", "right", "clears"), [c[1:] for c in REFERENCE], ids=[c[0] for c in REFERENCE]
)
def test_chances_and_weights_match_reference_values(arms, goal, right, clears):
    _check(arms, goal, right, clears, 0.002)


@pytest.mark.parametrize(
    ("arms", "goal", "right", "clears"), [c[1:] for c in EVEN], ids=[c[0] for c in EVEN]
)
def test_no_evidence_gives_an_equal_split(arms, goal, right, clears):
    _check(arms, goal, right, clears, 1e-4)


# What pandas returns for a column where every unit costs the same: the mean and sd carry rounding noise.
FLAT = [
    ("$0.10, 20 and 33 units", N(20, 0.10000000000000002, 1.4238309865648918e-17), N(33, 0.1, 0.0)),
    (
        "$0.23, 100 and 57 units",
        N(100, 0.23000000000000004, 2.7895403077993544e-17),
        N(57, 0.23, 0.0),
    ),
    ("$19.99, 7 and 10 units", N(7, 19.99, 0.0), N(10, 19.990000000000002, 3.744889033148481e-15)),
    ("$0.10, 20 units each", N(20, 0.10000000000000002, 1.4238309865648918e-17), N(20, 0.1, 0.0)),
]


@pytest.mark.parametrize(("first", "second"), [c[1:] for c in FLAT], ids=[c[0] for c in FLAT])
def test_a_flat_price_does_not_pick_a_side(first, second):
    update = bandit_weights(arms_of(cost=[first, second]), minimize="cost")
    assert list(update["chance_right_pick"].values()) == pytest.approx([0.5, 0.5], abs=1e-4)
    assert [arm["weight_bps"] for arm in update["arms"]] == [5000, 5000]


def test_two_flat_prices_still_differ():
    arms = arms_of(cost=[N(20, 0.10000000000000002, 1.4238309865648918e-17), N(33, 0.2, 0.0)])
    update = bandit_weights(arms, minimize="cost")
    assert [arm["weight_bps"] for arm in update["arms"]] == [9500, 500]


def test_flat_values_exactly_at_a_number_bar_are_a_coin_flip():
    arms = arms_of(
        cost=[N(7, 1.0, 0.1), N(20, 1.2, 0.1)],
        mins=[N(7, 0.1, 0.0), N(20, 0.10000000000000002, 1.4238309865648918e-17)],
    )
    update = bandit_weights(arms, minimize="cost", require={"mins": {"at_most": 0.1}})
    assert update["chance_clears_bar"] == pytest.approx({"a": 0.5, "b": 0.5}, abs=1e-4)


# An arm with ten results or more is judged on its own results alone, so a third arm on a very
# different scale does not change how two arms compare. Expected chances: quadrature and draws.
BESIDE = [
    ("a clear difference", [N(80, 0.23, 0.20), N(40, 0.10, 0.08)], N(33, 8.93, 9.5), [0.0, 1.0]),
    ("a close call", [N(80, 0.23, 0.20), N(40, 0.26, 0.22)], N(33, 8.93, 9.5), [0.76299, 0.23701]),
    (
        "fewer results on the cheaper arm",
        [N(200, 1.0, 0.3), N(20, 0.5, 0.15)],
        N(100, 100.0, 30.0),
        [0.0, 1.0],
    ),
]


@pytest.mark.parametrize(
    ("pair", "third", "right"), [c[1:] for c in BESIDE], ids=[c[0] for c in BESIDE]
)
def test_a_much_dearer_arm_does_not_change_how_two_arms_compare(pair, third, right):
    alone = bandit_weights(arms_of(cost=pair), minimize="cost")
    beside = bandit_weights(arms_of(cost=[*pair, third]), minimize="cost")
    assert list(alone["chance_right_pick"].values()) == pytest.approx(right, abs=0.002)
    assert list(beside["chance_right_pick"].values()) == pytest.approx([*right, 0.0], abs=0.002)


def test_an_arm_is_judged_on_its_own_results_from_ten():
    def newer_arm(n):
        arms = arms_of(cost=[N(80, 0.23, 0.20), N(n, 0.10, 0.08), N(33, 8.93, 9.5)])
        return bandit_weights(arms, minimize="cost")["chance_right_pick"]["b"]

    assert newer_arm(9) == pytest.approx(0.44767, abs=0.002)
    assert newer_arm(10) == pytest.approx(0.99925, abs=0.002)


def test_arms_on_very_different_scales_are_each_judged_against_a_number_bar():
    arms = arms_of(
        cost=[N(40, 1.0, 0.3), N(40, 2.0, 0.3)], mins=[N(40, 4.0, 1.0), N(40, 400.0, 100.0)]
    )
    update = bandit_weights(arms, minimize="cost", require={"mins": {"at_most": 10.0}})
    assert list(update["chance_clears_bar"].values()) == pytest.approx([1.0, 0.0], abs=0.002)  # ty: ignore[unresolved-attribute]


def test_a_flat_fee_arm_is_exact_beside_arms_that_vary():
    free = bandit_weights(
        arms_of(cost=[N(50, 0.0, 0.0), N(80, 0.23, 0.20), N(33, 8.93, 9.5)]), minimize="cost"
    )
    assert list(free["chance_right_pick"].values()) == pytest.approx([1.0, 0.0, 0.0], abs=0.002)
    # Two arms at the same flat price, as pandas summarizes them, beside one that varies.
    same = [N(20, 0.10000000000000002, 1.4238309865648918e-17), N(33, 0.1, 0.0), N(30, 0.3, 0.2)]
    tied = bandit_weights(arms_of(cost=same), minimize="cost")
    assert list(tied["chance_right_pick"].values()) == pytest.approx([0.5, 0.5, 0.0], abs=0.002)


def test_large_flat_values_at_a_number_bar_are_a_coin_flip():
    # The second mean is one float above the bar: rounding, not a real miss.
    arms = arms_of(
        cost=[N(100_000, 1.0, 0.1), N(100_000, 1.2, 0.1)],
        mins=[N(100_000, 1000000000000.1, 0.0), N(100_000, 1000000000000.1001, 0.0)],
    )
    update = bandit_weights(arms, minimize="cost", require={"mins": {"at_most": 1000000000000.1}})
    assert update["chance_clears_bar"] == pytest.approx({"a": 0.5, "b": 0.5}, abs=1e-4)


def test_rounding_in_a_flat_arms_mean_does_not_decide_whether_it_clears_a_bar():
    # Two arms always at 0.1, their means off by rounding as a plain running sum leaves them.
    arms = arms_of(
        cost=[N(1000, 1.0, 0.1)] * 3,
        mins=[
            N(1_000_000, 0.1000000000013, 0.0),
            N(500_000, 0.09999999999911, 0.0),
            N(1000, 0.09, 0.03),
        ],
    )
    clears = bandit_weights(arms, minimize="cost", require={"mins": {"at_most": 0.1}})[
        "chance_clears_bar"
    ]
    assert clears["a"] == pytest.approx(0.5, abs=0.05)  # ty: ignore[not-subscriptable]
    assert clears["b"] == pytest.approx(0.5, abs=0.05)  # ty: ignore[not-subscriptable]


def test_leftover_basis_points_go_to_the_earlier_keys():
    update = bandit_weights(arms_of(cost=[N(0, 0.0, None)] * 7), minimize="cost")
    assert [arm["weight_bps"] for arm in update["arms"]] == [1429] * 4 + [1428] * 3


def test_arms_with_the_same_results_tie_to_the_earlier_key():
    # Found by a seeded search: before equal arms shared one chance, "d" got one basis point more than "a".
    same = {"cost": N(10, 2.07, 1.43), "clean": R(19, 11)}
    arms = {
        "a": same,
        "b": {"cost": N(32, 7.73, 0.87), "clean": R(29, 14)},
        "c": {"cost": N(18, 7.0, 2.68), "clean": R(14, 13)},
        "d": same,
    }
    weights = {arm["key"]: arm["weight_bps"] for arm in bandit_weights(arms, **CLEAN_90)["arms"]}
    assert weights["a"] >= weights["d"]


# The same results counted as successes or as failures, with the goal reversed, are the same question.
# Expected chances when maximizing: quadrature for the first row, draws of the failure rate for the second.
MIRRORED = [
    ("moderate rates", [R(40, 31), R(40, 36)], [0.06378, 0.93622]),
    ("every unit succeeded, small arm and large arm", [R(10, 10), R(1000, 1000)], [0.0642, 0.9358]),
    ("every unit succeeded, 60,000 an arm", [R(60_000, 60_000)] * 2, [0.5, 0.5]),
    ("every unit succeeded, a trillion an arm", [R(10**12, 10**12)] * 2, [0.5, 0.5]),
    (
        "ten and twenty failures in a trillion",
        [R(10**12, 10**12 - 10), R(10**12, 10**12 - 20)],
        [0.96696, 0.03304],
    ),
]


@pytest.mark.parametrize(
    ("rates", "right"), [c[1:] for c in MIRRORED], ids=[c[0] for c in MIRRORED]
)
def test_successes_and_failures_are_mirror_images(rates, right):
    as_successes = bandit_weights(arms_of(ok=rates), maximize="ok")
    as_failures = bandit_weights(
        arms_of(ok=[R(r["n"], r["n"] - r["successes"]) for r in rates]), minimize="ok"
    )
    for update in (as_successes, as_failures):
        assert list(update["chance_right_pick"].values()) == pytest.approx(right, abs=0.002)
    assert [a["weight_bps"] for a in as_successes["arms"]] == pytest.approx(
        [a["weight_bps"] for a in as_failures["arms"]], abs=1
    )


def test_a_yes_no_main_metric_where_every_unit_succeeded_still_follows_the_bar():
    arms = arms_of(ok=[R(200_000, 200_000)] * 2, clean=[R(100, 96), R(100, 99)])
    update = bandit_weights(arms, minimize="ok", require={"clean": {"at_least": 0.9}})
    # The main metric is tied, so the chances follow the bar. From 8,000,000 draws of the failure rate.
    assert list(update["chance_right_pick"].values()) == pytest.approx([0.4955, 0.5045], abs=0.002)
    assert list(update["chance_clears_bar"].values()) == pytest.approx([0.9911, 1.0], abs=0.002)  # ty: ignore[unresolved-attribute]


def test_fifty_arms_are_accepted():
    update = bandit_weights(
        {f"arm{i:02d}": {"cost": N(0, 0.0, None)} for i in range(50)}, minimize="cost"
    )
    assert [arm["weight_bps"] for arm in update["arms"]] == [200] * 50
    compile_allocation(
        {
            "protocol": 1,
            "revision": update["revision"],
            "layers": [],
            "experiments": [{"key": "e", "enrollment_bps": 10_000, "arms": update["arms"]}],
        }
    )


def test_revision_names_the_weights():
    # "bandit-" + the first 16 hex characters of the SHA-256 of
    # [{"key":"haiku","weight_bps":5000},{"key":"opus","weight_bps":5000}], hashed by hand.
    even = bandit_weights({"haiku": EMPTY["a"], "opus": EMPTY["b"]}, **CLEAN_90)
    assert even["revision"] == "bandit-275f5738ceb01c4a"
    same_weights = {key: {"cost": N(5, 2.0, 1.0), "clean": R(5, 5)} for key in ("haiku", "opus")}
    assert bandit_weights(same_weights, **CLEAN_90)["revision"] == even["revision"]
    owner = bandit_weights({"haiku": OWNER["a"], "opus": OWNER["b"]}, **CLEAN_90)
    assert owner["revision"] != even["revision"]


def _owner(**changes):
    arms = arms_of(cost=[N(80, 0.23, 0.20), N(33, 8.93, 9.50)], clean=[R(80, 75), R(33, 33)])
    for path, value in changes.items():
        key, metric, field = path.split("__")
        arms[key][metric][field] = value
    return arms


NAN = float("nan")
ONE_RESULT = arms_of(cost=[N(1, 4.0, None), N(0, 0.0, None)], clean=[R(1, 1), R(0, 0)])
# Inputs that say the same thing in another way must give the same output.
SAME_OUTPUT = [
    ("arms in another order", dict(reversed(OWNER.items())), OWNER),
    (
        "NumPy scalars",
        _owner(
            a__cost__n=np.int64(80),
            a__cost__mean=np.float64(0.23),
            a__clean__successes=np.int64(75),
        ),
        OWNER,
    ),
    (
        "Decimal values, as a warehouse returns them",
        _owner(a__cost__mean=Decimal("0.23"), a__cost__sd=Decimal("0.2")),
        OWNER,
    ),
    ("a whole float as a count", _owner(a__cost__n=80.0), OWNER),
    ("a whole NumPy float32 as a count", _owner(a__cost__n=np.float32(80)), OWNER),
    (
        "a metric the goal does not name",
        {key: {**arm, "minutes": N(5, 3.0, 1.0)} for key, arm in OWNER.items()},
        OWNER,
    ),
    (
        "NaN mean and sd with no results",
        arms_of(cost=[N(0, NAN, NAN), N(0, 0.0, None)], clean=[R(0, 0)] * 2),
        EMPTY,
    ),
    (
        "sd left out with no results",
        {"a": {"cost": {"n": 0, "mean": 0}, "clean": R(0, 0)}, "b": EMPTY["b"]},
        EMPTY,
    ),
    (
        "NaN sd with one result",
        arms_of(cost=[N(1, 4.0, NAN), N(0, 0.0, None)], clean=[R(1, 1), R(0, 0)]),
        ONE_RESULT,
    ),
]


@pytest.mark.parametrize(
    ("arms", "same_as"), [c[1:] for c in SAME_OUTPUT], ids=[c[0] for c in SAME_OUTPUT]
)
def test_equivalent_inputs_give_the_same_output(arms, same_as):
    assert bandit_weights(arms, **CLEAN_90) == bandit_weights(same_as, **CLEAN_90)


BOTH_OPS = {"clean": {"at_least": 0.9, "at_most": 1}}
TWO_BARS = {"clean": {"at_least": 0.9}, "cost": {"at_most": 5}}
RATE_AS_NUMBER = arms_of(cost=[N(0, 0.0, None)] * 2, clean=[R(0, 0), N(0, 0.0, None)])
# arms, goal, code, field
REFUSALS = [
    (OWNER, {}, "bandit.invalid_goal", "minimize"),
    (OWNER, {"minimize": "cost", "maximize": "clean"}, "bandit.invalid_goal", "minimize"),
    (OWNER, {"maximize": ""}, "bandit.invalid_goal", "maximize"),
    (OWNER, {"minimize": "tokens"}, "bandit.invalid_goal", "minimize"),
    (
        OWNER,
        {"minimize": "cost", "require": {"speed": {"at_least": 1}}},
        "bandit.invalid_goal",
        "require",
    ),
    (OWNER, {"minimize": "cost", "require": TWO_BARS}, "bandit.invalid_goal", "require"),
    (
        OWNER,
        {"minimize": "cost", "require": {"cost": {"at_most": 5}}},
        "bandit.invalid_goal",
        "require",
    ),
    (OWNER, {"minimize": "cost", "require": BOTH_OPS}, "bandit.invalid_goal", "require.clean"),
    (
        OWNER,
        {"minimize": "cost", "require": {"clean": {"above": 0.9}}},
        "bandit.invalid_goal",
        "require.clean",
    ),
    (
        OWNER,
        {"minimize": "cost", "require": {"clean": {"at_least": "0.9"}}},
        "bandit.invalid_goal",
        "require.clean.at_least",
    ),
    (
        OWNER,
        {"minimize": "cost", "require": {"clean": {"at_least": 1.0}}},
        "bandit.invalid_goal",
        "require.clean.at_least",
    ),
    (
        OWNER,
        {"minimize": "cost", "require": {"clean": {"at_most": 0}}},
        "bandit.invalid_goal",
        "require.clean.at_most",
    ),
    (
        OWNER,
        {"maximize": "clean", "require": {"cost": {"at_most": float("inf")}}},
        "bandit.invalid_goal",
        "require.cost.at_most",
    ),
    (
        OWNER,
        {"maximize": "clean", "require": {"cost": {"at_most": 1e101}}},
        "bandit.invalid_goal",
        "require.cost.at_most",
    ),
    (
        OWNER,
        {"maximize": "clean", "require": {"cost": {"at_most": 1e-101}}},
        "bandit.invalid_goal",
        "require.cost.at_most",
    ),
    ([OWNER["a"], OWNER["b"]], CLEAN_90, "bandit.invalid_results", "arms"),
    ({"a": OWNER["a"]}, CLEAN_90, "bandit.invalid_results", "arms"),
    ({f"arm{i}": EMPTY["a"] for i in range(51)}, CLEAN_90, "bandit.invalid_results", "arms"),
    ({"": EMPTY["a"], "b": EMPTY["b"]}, CLEAN_90, "bandit.invalid_results", "arms"),
    ({"a": 3, "b": EMPTY["b"]}, CLEAN_90, "bandit.invalid_results", "arms.a"),
    (
        {"a": EMPTY["a"], "b": {"cost": N(0, 0.0, None)}},
        CLEAN_90,
        "bandit.invalid_results",
        "arms.b",
    ),
    (RATE_AS_NUMBER, CLEAN_90, "bandit.invalid_results", "arms.b.clean"),
    (_owner(a__cost__total=18.4), CLEAN_90, "bandit.invalid_results", "arms.a.cost"),
    (_owner(a__cost__n=-1), CLEAN_90, "bandit.invalid_results", "arms.a.cost.n"),
    (_owner(a__cost__n=1.5), CLEAN_90, "bandit.invalid_results", "arms.a.cost.n"),
    (_owner(a__cost__n=True), CLEAN_90, "bandit.invalid_results", "arms.a.cost.n"),
    (_owner(a__cost__n=10**12 + 1), CLEAN_90, "bandit.invalid_results", "arms.a.cost.n"),
    (_owner(a__clean__successes=81), CLEAN_90, "bandit.invalid_results", "arms.a.clean.successes"),
    (_owner(a__clean__successes=-1), CLEAN_90, "bandit.invalid_results", "arms.a.clean.successes"),
    (_owner(a__clean__successes=1.5), CLEAN_90, "bandit.invalid_results", "arms.a.clean.successes"),
    (_owner(a__cost__mean="0.23"), CLEAN_90, "bandit.invalid_results", "arms.a.cost.mean"),
    # float() raises on a signaling NaN instead of returning one.
    (_owner(a__cost__mean=Decimal("sNaN")), CLEAN_90, "bandit.invalid_results", "arms.a.cost.mean"),
    (_owner(a__cost__mean=float("inf")), CLEAN_90, "bandit.invalid_results", "arms.a.cost.mean"),
    (_owner(a__cost__mean=1e200), CLEAN_90, "bandit.invalid_results", "arms.a.cost.mean"),
    (_owner(a__cost__mean=-1e-101), CLEAN_90, "bandit.invalid_results", "arms.a.cost.mean"),
    (_owner(a__cost__sd=None), CLEAN_90, "bandit.invalid_results", "arms.a.cost.sd"),
    (_owner(a__cost__sd=-0.1), CLEAN_90, "bandit.invalid_results", "arms.a.cost.sd"),
    (_owner(a__cost__sd=NAN), CLEAN_90, "bandit.invalid_results", "arms.a.cost.sd"),
    (_owner(a__cost__sd=1e-161), CLEAN_90, "bandit.invalid_results", "arms.a.cost.sd"),
]


@pytest.mark.grid("one row for each way an input can be wrong")
@pytest.mark.parametrize(("arms", "goal", "code", "field"), REFUSALS)
def test_refusals_name_the_code_and_field(arms, goal, code, field):
    with pytest.raises(InvalidRequestError) as raised:
        bandit_weights(arms, **goal)
    assert raised.value.code == code
    assert raised.value.context["field"] == field


def test_units_and_offsets_do_not_change_the_answer():
    def weights(arms, **goal):
        return [arm["weight_bps"] for arm in bandit_weights(arms, **goal)["arms"]]

    base = [N(12, 5.0, 2.0), N(12, 6.0, 2.0), N(3, 5.5, 1.0)]
    expected = weights(arms_of(cost=base), minimize="cost")
    for factor in (1e-6, 1e6):
        scaled = [N(s["n"], s["mean"] * factor, s["sd"] * factor) for s in base]
        assert weights(arms_of(cost=scaled), minimize="cost") == pytest.approx(expected, abs=1)
    shifted = [N(s["n"], s["mean"] + 1e9, s["sd"]) for s in base]
    assert weights(arms_of(cost=shifted), minimize="cost") == pytest.approx(expected, abs=1)

    # One result under a number bar, in minutes, seconds and hours.
    cost = [N(1, 1.0, None), N(0, 0.0, None)]
    in_minutes = weights(
        arms_of(cost=cost, time=[N(1, 4.0, None), N(0, 0.0, None)]),
        minimize="cost",
        require={"time": {"at_most": 10.0}},
    )
    for factor in (60, 1 / 60):
        arms = arms_of(cost=cost, time=[N(1, 4.0 * factor, None), N(0, 0.0, None)])
        assert weights(
            arms, minimize="cost", require={"time": {"at_most": 10.0 * factor}}
        ) == pytest.approx(in_minutes, abs=1)


def test_a_billion_results_per_arm():
    arms = arms_of(
        cost=[N(10**9, 1.0, 0.5), N(10**9, 1.00001, 0.5)],
        clean=[R(10**9, 950_000_000), R(10**9, 951_000_000)],
    )
    update = bandit_weights(arms, **CLEAN_90)
    # Both arms clear, so this is the chance that a's mean cost is lower. With this many results
    # it is the normal tail of 0.00001 / (0.5 * sqrt(2 / 1e9)) = 0.447, which is 0.6726.
    assert update["chance_right_pick"] == pytest.approx({"a": 0.6726, "b": 0.3274}, abs=0.002)
    assert update["chance_clears_bar"] == {"a": 1.0, "b": 1.0}


def test_weights_feed_the_allocation_evaluator():
    update = bandit_weights(OWNER, **CLEAN_90)
    evaluator = compile_allocation(
        {
            "protocol": 1,
            "revision": update["revision"],
            "layers": [],
            "experiments": [
                {"key": "impl_model", "enrollment_bps": 10_000, "arms": update["arms"]}
            ],
        }
    )
    decision = evaluator.decide("impl_model", "task-118")
    weights = {arm["key"]: arm["weight_bps"] for arm in update["arms"]}
    assert decision["arm_bps"] == weights[decision["arm"]]  # ty: ignore[invalid-argument-type]
    assert decision["revision"] == update["revision"]


_COUNT = st.integers(min_value=0, max_value=60)
# An sd is 0 or at least 1e-100; a smaller one is refused.
_SD = st.just(0.0) | st.floats(1e-100, 20.0)


@st.composite
def _results(draw):
    arms = {}
    for index in range(draw(st.integers(min_value=2, max_value=4))):
        n, q = draw(_COUNT), draw(_COUNT)
        arms[f"arm{index}"] = {
            "cost": N(n, draw(st.floats(0.01, 50.0)), draw(_SD) if n > 1 else None),
            "clean": R(q, draw(st.integers(min_value=0, max_value=q))),
        }
    return arms


@pytest.mark.slow
@settings(deadline=None)
@given(_results())
def test_weights_always_total_ten_thousand_and_keep_the_floor(arms):
    update = bandit_weights(arms, **CLEAN_90)
    weights = [arm["weight_bps"] for arm in update["arms"]]
    assert sum(weights) == 10_000
    assert min(weights) >= 1000 // len(arms)
    compile_allocation(
        {
            "protocol": 1,
            "revision": update["revision"],
            "layers": [],
            "experiments": [{"key": "e", "enrollment_bps": 10_000, "arms": update["arms"]}],
        }
    )
