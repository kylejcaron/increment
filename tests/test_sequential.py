"""Looks: the tests that hold at any of them against outside truths, the plan's levels and families,
what one look owes the next, and every refusal with a route that works.
"""

import json
import math
from dataclasses import replace
from datetime import date, timedelta
from itertools import product

import numpy as np
import polars as pl
import pytest

import increment as incr
from increment.cells import Arms, Test
from increment.moments import centred
from increment.numerics import gap_skewness
from increment.sample_ratio import check_arms, worst
from increment.sequential import GOLDEN, _left_out
from increment.sequential.boundary import (
    LEAST,
    Boundary,
    comparable,
    contrast,
    least,
    lone_skewness,
)
from increment.sequential.counts import SeenCounts

RNG = np.random.default_rng(5)
N = 600
TREATED = RNG.permutation(N) % 2 == 1
PRE = RNG.normal(0.0, 1.0, N)
TABLE = pl.DataFrame(
    {
        "id": RNG.permutation(N),
        "arm": np.where(TREATED, "b", "a"),
        "day": RNG.integers(0, 20, N),
        "bought": RNG.random(N) < np.where(TREATED, 0.35, 0.15),
        "spend": 10.0 + 2.0 * PRE + RNG.normal(0.0, 1.0, N) + 1.0 * TREATED,
        "visits": RNG.poisson(3, N) + 1.0,
        "pre": PRE,
        "land": np.array(["us", "eu"])[RNG.integers(0, 2, N)],
        "click": (RNG.random(N) < np.where(TREATED, 0.6, 0.2)).astype(int),
    }
)
HALVES = {"allocation": {"a": 0.5, "b": 0.5}, "scheme": "independent"}
BASE = {"arm": "arm", "control": "a", "unit": "id", "exposed": "day"}
BASE |= {"design": incr.Randomized(**HALVES)}
EXACT = incr.Sequential(method="exact")
ROUGH = incr.Sequential(method="asymptotic", expected_units=N)
BOUGHT = incr.conversion("bought", role="primary", better="higher")
SPEND = incr.mean("spend", role="primary", better="higher")


def look(data=TABLE, metrics=(BOUGHT,), sequential=EXACT, **given):
    return incr.analyze(data, metrics=list(metrics), sequential=sequential, **BASE | given)


def until(day, data=TABLE):
    return data.filter(pl.col("day") <= day)


# The asymptotic method


def statistic(kind, columns, covariate):
    """Each arm's value from its columns' means, written out: both arms' means in one vector."""

    def values(means, slopes, share):
        (y0, *_), (y1, *_) = means
        x0, x1 = (m[-1] if covariate else 0.0 for m in means)
        centre = share * x1 + (1 - share) * x0
        found = []
        for m, x in zip(means, (x0, x1), strict=True):
            top = m[0] - slopes[0] * (x - centre)
            found.append(top / (m[1] - slopes[1] * (x - centre)) if kind == "ratio" else top)
        return found

    return values


@pytest.mark.parametrize(("kind", "covariate"), [("mean", None), ("mean", "x"), ("ratio", "x")])
def test_the_set_is_every_lift_within_the_boundary(kind, covariate):
    """Against the delta method with numerical derivatives, and the published boundary."""
    size, rng = (70, 130), np.random.default_rng(3)
    arms = []
    for n, move in zip(size, (1.0, 1.3), strict=True):
        x, w = rng.normal(size=n), rng.uniform(1.0, 3.0, n)
        y = move * (w if kind == "ratio" else 4.0) + x + rng.normal(0, 0.5, n)
        arms.append(
            {"y": y} | ({"w": w} if kind == "ratio" else {}) | ({"x": x} if covariate else {})
        )
    rows = [np.array(list(arm.values())) for arm in arms]
    covs = [np.cov(r, bias=True).reshape(len(r), len(r)) for r in rows]
    parts = [c / (n - 1) for c, n in zip(covs, size, strict=True)]
    slopes = [
        sum(p[j, -1] for p in parts) / sum(p[-1, -1] for p in parts) for j in range(len(rows[0]))
    ]
    values = statistic(kind, rows, covariate)
    means = np.array([r.mean(axis=1) for r in rows])
    share = size[1] / sum(size)

    def gap(m, lift):
        control, treatment = values(m.reshape(2, -1), slopes, share)
        return treatment - (1 + lift) * control

    def square(lift):
        """How many squared errors the gap lies from 0 at a lift."""
        flat, step, slope = means.ravel(), 1e-5, []
        for j in range(flat.size):
            moved = np.eye(flat.size)[j] * step
            slope.append((gap(flat + moved, lift) - gap(flat - moved, lift)) / (2 * step))
        by_arm = np.array(slope).reshape(2, -1)
        variance = sum(s @ c @ s / n for s, c, n in zip(by_arm, covs, size, strict=True))
        return gap(flat, lift) ** 2 / variance

    alpha, expected, units = 0.05, 400, sum(size)
    boundary = Boundary.tuned(alpha, expected, units)
    x = boundary.information
    bound = (1 + 1 / x) * (math.log(1 + x) - 2 * math.log(alpha))
    made = contrast(kind, tuple(map(centred, arms)), covariate, boundary, alpha, alpha)
    ((lower, upper),) = made.cut(Test(alpha)).pieces
    assert lower < float(made.lift) < upper
    for end in (lower, upper):
        assert square(end) == pytest.approx(bound, rel=1e-6)
    control, treatment = values(means, slopes, share)
    assert float(made.lift) == pytest.approx(treatment / control - 1, rel=1e-12)
    evidence = (square(0.1) * x / (1 + x) - math.log(1 + x)) / 2
    assert made.log_e(Test(alpha, null=0.1)) == pytest.approx(evidence, rel=1e-6)


FAIR = Boundary.tuned(0.05, 60, 60)


def pair(control, treatment, names=("y",)):
    return tuple(
        centred(dict(zip(names, np.atleast_2d(arm), strict=True))) for arm in (control, treatment)
    )


def test_a_ratio_waits_for_the_less_certain_of_its_denominators():
    """At 40 units an arm, the squared mean over variance of one is 4 times 40, of the other 400."""
    y, steady = np.arange(40.0), np.tile([0.9, 1.1], 20) * 5
    shaky = np.tile([0.5, 1.5], 20) * 5
    boundary = Boundary.tuned(0.05, 80, 80)
    assert 4 * 40 > boundary.square(0.05) > 4 * 40 * boundary.square(0.05) / 4000
    for arms in ((steady, shaky), (shaky, steady)):
        made = contrast(
            "ratio", pair(*((y, w) for w in arms), ("y", "w")), None, boundary, 0.05, 0.05
        )
        assert float(made.steady) == pytest.approx(4 * 40)
    # Values that follow their denominator tell two ratios apart far better than it is known.
    sharp = pair((shaky + y / 1e3, shaky), (shaky * 2 + y / 1e3, shaky), ("y", "w"))
    made = contrast("ratio", sharp, None, boundary, 0.05, 0.05)
    assert made.log_e(Test(0.05)) == boundary.log_e(made.steady)


def test_evidence_counts_only_on_the_side_tested():
    lower, higher = np.arange(30.0), np.arange(30.0) + 20
    made = contrast("mean", pair(lower, higher), None, FAIR, 0.05, 0.05)
    assert made.log_e(Test(0.05, "greater")) == made.log_e(Test(0.05)) > 0
    assert made.log_e(Test(0.05, "less")) == -math.inf


def test_a_one_sided_member_of_a_family_spends_its_level_once():
    """Its set must hold the null exactly when its evidence does not reach the level."""
    made = contrast(
        "mean", pair(np.arange(30.0) + 50, np.arange(30.0) + 58), None, FAIR, 0.05, 0.05
    )
    for use in ("member", "selected"):
        cut = made.cut(Test(0.04, "greater", use=use))
        assert cut.pieces[0][0] == made.cut(Test(0.04)).pieces[0][0]
    at = math.exp(-made.log_e(Test(0.05, "greater")))
    assert made.cut(Test(1.01 * at, "greater", use="member")).rejected
    assert not made.cut(Test(0.99 * at, "greater", use="member")).rejected
    assert not made.cut(Test(1.01 * at, "less", use="member")).rejected


def test_where_control_may_be_negative_only_some_margins_say_which_way_it_moved():
    made = contrast(
        "mean", pair(np.arange(30.0) - 14, np.arange(30.0) + 30), None, FAIR, 0.05, 0.05
    )
    ways = [made.cut(Test(0.05, null=null)) for null in (-0.2, 0.0, 0.2)]
    assert all(way.rejected for way in ways)
    assert [way.direction for way in ways] == ["higher", "higher", None]


@pytest.mark.parametrize(
    "values",
    [
        pair(np.arange(30.0) + 5, np.arange(30.0) + 12),  # a lift
        pair(np.arange(30.0) - 90, np.arange(30.0) - 50),  # control below zero: the difference
    ],
)
def test_a_one_sided_cut_shows_both_ends_unless_it_was_selected(values):
    made = contrast("mean", values, None, FAIR, 0.05, 0.05)
    two = made.cut(Test(0.05))
    for side in ("greater", "less"):
        for one_sided, both in (
            (Test(0.05, side), Test(0.10)),  # one side alone is cut at twice its level
            (Test(0.05, side, use="member"), Test(0.05, use="member")),
        ):
            cut, same = made.cut(one_sided), made.cut(both)
            assert (cut.pieces, cut.difference) == (same.pieces, same.difference)
        kept = [
            (lower, None) if side == "greater" else (None, upper)
            for lower, upper in (two.pieces[0], two.difference)
        ]
        cut = made.cut(Test(0.05, side, use="selected"))
        assert [cut.pieces[0], cut.difference] == kept


def test_a_negative_control_has_no_lift_but_a_difference_that_says_which_way_it_moved():
    made = contrast(
        "mean", pair(np.tile([-11.0, -9.0], 15), np.tile([-6.0, -4.0], 15)), None, FAIR, 0.05, 0.05
    )
    assert made.lift is None
    found = made.cut(Test(0.05))
    assert (found.rejected, found.direction) == (True, "higher")
    half = math.sqrt(FAIR.square(0.05) * 2 / 30)  # each arm's variance, 1, over its units
    assert found.difference == pytest.approx((5 - half, 5 + half)) and half < 5
    assert not made.cut(Test(0.05, "less")).rejected
    margin = made.cut(Test(0.05, "greater", -0.1))
    assert (margin.rejected, margin.reason) == (None, "nonpositive_mean")


def test_a_metric_below_zero_is_judged_by_its_difference_and_shows_no_lift():
    rng = np.random.default_rng(11)
    arm = np.where(np.arange(N) % 2 == 1, "b", "a")
    spend = np.where(arm == "b", -5.0, -10.0) + rng.normal(0.0, 1.0, N)
    data = pl.DataFrame(
        {"id": np.arange(N), "arm": arm, "day": np.zeros(N, dtype=int), "drop": spend, "dip": spend}
    )
    primary = incr.mean("drop", role="primary", better="higher")
    rise = look(data, metrics=[primary], sequential=ROUGH).row()
    assert (rise.finding, rise.lift, rise.reason) == ("better", None, "nonpositive_mean")
    kept = incr.mean("dip", role="secondary", better="higher", margin_lift=0.1)
    others = [kept, incr.mean("drop", role="secondary")]
    assert [row.selected for row in look(data, others, ROUGH).rows] == [False, True]
    fall = np.where(arm == "b", -15.0, -10.0) + rng.normal(0.0, 1.0, N)
    data = data.with_columns(drop=pl.Series(fall), dip=pl.Series(fall))
    assert look(data, metrics=[primary], sequential=ROUGH).row().finding == "worse"
    guard = incr.mean("dip", role="guardrail", better="higher", margin_lift=0.1)
    found = look(data, metrics=[primary, guard], sequential=ROUGH)
    row = found.row(metric="dip")
    assert (row.finding, row.reason) == ("unavailable", "nonpositive_mean")
    assert row.scale == "diff" and row.effect_lower < row.effect < -4  # no verdict, yet in sight
    early = look(data.head(30), metrics=[primary], sequential=ROUGH).row()
    assert (early.reason, early.scale) == ("too_few_units", "diff") and early.effect < -4


def test_a_look_is_tuned_to_the_units_of_both_arms():
    row = look(metrics=[SPEND], sequential=ROUGH).row()
    one, other = (TABLE.filter(arm=arm)["spend"].to_numpy() for arm in "ab")
    square = 0.0
    for end in (row.lift_lower, row.lift_upper):
        error = (one.var() / len(one)) * (1 + end) ** 2 + other.var() / len(other)
        square = (other.mean() - (1 + end) * one.mean()) ** 2 / error
        assert square == pytest.approx(float(Boundary.tuned(0.05, N, N).square(0.05)), rel=1e-9)


THIRDS = TABLE.with_columns(
    arm=pl.Series(np.array(["a", "a", "b", "c"])[TABLE["id"].to_numpy() % 4])
)
SPLIT = {"design": incr.Randomized(allocation={"a": 2, "b": 1, "c": 1}, scheme="independent")}


def test_each_of_several_arms_reads_as_alone_at_its_part_of_alpha():
    spend = incr.mean("spend", covariate="pre", role="primary", better="higher")
    first = look(until(9, THIRDS), [spend], ROUGH, **SPLIT)
    rows = incr.analyze(THIRDS, previous=first).rows
    assert [row.arm for row in rows] == ["b", "c"]
    for row in rows:
        design = incr.Randomized(allocation={"a": 2, row.arm: 1}, scheme="independent")
        pair = THIRDS.filter(pl.col("arm").is_in(["a", row.arm]))
        assert row == look(pair, [spend], ROUGH, design=design, alpha=0.025).row()


def test_with_nothing_in_control_only_the_side_of_the_gap_is_known():
    """Control's mean is 0, so any lift leaves the gap as it is: above 0, all are ruled out or none."""
    flat, above = np.tile([-1.0, 1.0], 20), np.tile([-1.0, 1.2], 20)
    boundary = Boundary.tuned(0.05, 80, 80)
    made = contrast("mean", pair(flat, above), None, boundary, 0.05, 0.05)
    assert made.lift is None
    assert made.cut(Test(0.05, "less")).pieces == made.cut(Test(0.1)).pieces
    below = contrast("mean", pair(flat, flat - 5), None, boundary, 0.05, 0.05)
    assert below.cut(Test(0.05, "greater")).pieces == ((None, None),)


def test_the_boundary_is_narrowest_at_the_units_expected():
    def width(units, expected):
        return float(Boundary.tuned(0.05, expected, units).square(0.05))

    assert width(1000, 1000) < min(width(1000, 700), width(1000, 1400))


@pytest.mark.slow
@pytest.mark.parametrize("skewed", [False, True])
def test_a_true_null_is_seldom_rejected_at_any_look(skewed):
    """400 looks after 5 units each, from the first at which a verdict is given."""
    rng, paths, looks = np.random.default_rng(8), 1500, np.arange(5, 2001, 5)
    values = rng.lognormal(0, 1, (paths, 2000)) if skewed else rng.normal(1, 1, (paths, 2000))
    treated = rng.random((paths, 2000)) < 0.5
    arms = []
    for arm in (treated, ~treated):
        n, one, two = (
            np.cumsum(arm * values**k, axis=1)[:, looks - 1].astype(float) for k in range(3)
        )
        mean = one / np.maximum(n, 1)
        arms.append((n, mean, (two / np.maximum(n, 1) - mean**2) / np.maximum(n, 1)))
    (n1, m1, v1), (n0, m0, v0) = arms
    with np.errstate(divide="ignore", invalid="ignore"):
        square = (m1 - m0) ** 2 / (v1 + v0)
    bound = [float(Boundary.tuned(0.05, 200, int(units)).square(0.05)) for units in looks]
    wrong = ((square > bound) & (np.minimum(n0, n1) >= LEAST)).any(axis=1).mean()
    assert wrong <= 0.05 + 3 * math.sqrt(0.05 * 0.95 / paths)


def test_a_stricter_level_needs_more_units_before_a_verdict():
    assert [least(level) for level in (0.5, 0.05, 0.005, 0.0005)] == [20, 20, 40, 80]
    assert 20 < least(0.02) < 40 and least(5e-324) > least(1e-300)
    arms = pair(np.arange(39.0), np.arange(39.0))
    reasons = [contrast("mean", arms, None, FAIR, 0.05, at).reason for at in (0.05, 0.005)]
    assert reasons == [None, "too_few_units"]
    members = [incr.mean(name, role="secondary") for name in ("visits", "pre")]  # each at 0.005
    few = look(TABLE.head(60), [SPEND, *members], ROUGH, fdr=0.01)
    assert [row.reason == "too_few_units" for row in few.rows] == [False, True, True]


def test_an_arm_needs_twenty_units_and_no_look_is_lost_before():
    few = TABLE.sort("day", "id").with_columns(day=pl.int_range(N))
    first, second = look(until(24, few), [SPEND], ROUGH), until(99, few)
    row = first.row()
    assert min(row.n_control, row.n_treatment) < 20 and row.reason == "too_few_units"
    count = np.minimum.accumulate(
        np.cumsum([few["arm"] == a for a in "ab"], axis=1).min(axis=0)[::-1]
    )
    enough = N - int((count >= 20).sum())
    assert look(until(enough - 1, few), [SPEND], ROUGH).row().reason == "too_few_units"
    assert look(until(enough, few), [SPEND], ROUGH).row().reason != "too_few_units"
    assert row.finding == "unavailable" and row.lift is not None and row.lift_lower is None
    assert incr.analyze(second, previous=first).rows == look(second, [SPEND], ROUGH).rows


STARTS = {
    "control alone": pl.col("arm") == "a",
    "the treated alone": pl.col("arm") == "b",
    "nobody": pl.lit(False),
}


@pytest.mark.parametrize(
    ("start", "metric", "plan"),
    [
        ("control alone", BOUGHT, EXACT),
        ("the treated alone", SPEND, ROUGH),
        ("nobody", SPEND, ROUGH),
        ("nobody", BOUGHT, EXACT),
    ],
)
def test_a_first_day_without_an_arm_is_a_look_like_any_other(tmp_path, start, metric, plan):
    came = STARTS[start]
    early = TABLE.with_columns(day=pl.when(came).then(0).otherwise(pl.col("day") + 1))
    day = early.filter(pl.col("day") == 0 if start != "nobody" else pl.lit(False))
    first = look(day, [metric], plan)
    row = first.row()
    assert (row.arm, row.reason, row.finding) == ("b", "too_few_units", "unavailable")
    assert (row.n_control, row.n_treatment) == tuple((day["arm"] == arm).sum() for arm in "ab")
    assert first.decision.verdict == "not_evaluated"
    first.save(tmp_path / "look")
    again = incr.analyze(early, previous=incr.load(tmp_path / "look"))
    assert again.rows == look(early, [metric], plan).rows
    assert again.row().lift is not None
    alone = look(early, [metric], plan).look  # what came before tells on the arm sizes alone
    assert {**again.look, "arms": 0, "digest": 0} == {**alone, "arms": 0, "digest": 0}


def test_a_first_day_does_not_excuse_an_arm_nobody_declared():
    for label in ("c", "A"):
        with pytest.raises(incr.InvalidData) as refused:
            look(until(0).with_columns(arm=pl.lit(label)))
        assert refused.value.code == "undeclared_arm"


# The exact method


def test_the_prior_gives_every_outcome_a_chance_and_all_of_them_one():
    for expected in (None, 0.1):
        total = sum(
            math.comb(4, x)
            * math.comb(5, y)
            * math.exp(SeenCounts((x, 4), (y, 5), expected).log_predicted)
            for x, y in product(range(5), range(6))
        )
        assert total == pytest.approx(1.0, rel=1e-12)
    one = SeenCounts((1, 1), (0, 1), 0.2)  # the rate expected is the chance of a first success
    assert one.log_predicted == pytest.approx(math.log(0.2 * 0.8))


@pytest.mark.parametrize("side", ["two-sided", "greater", "less"])
def test_the_evidence_is_the_prior_against_the_best_of_the_null(side):
    rates = np.linspace(0.001, 0.999, 700)
    for counts, null in product(
        [((3, 40), (9, 35)), ((0, 9), (4, 9)), ((9, 9), (7, 9))], (0.0, -0.2)
    ):
        (x, n), (y, m) = counts
        pair = SeenCounts(*counts, None)
        control, treatment = np.meshgrid(rates, rates, indexing="ij")
        if side == "two-sided":
            control, treatment = rates, rates * (1 + null)
        inside = treatment < 1
        inside &= treatment <= (1 + null) * control if side == "greater" else inside
        inside &= treatment >= (1 + null) * control if side == "less" else inside
        with np.errstate(divide="ignore", invalid="ignore"):
            chance = x * np.log(control) + (n - x) * np.log(1 - control)
            chance += y * np.log(treatment) + (m - y) * np.log(1 - treatment)
        best = np.nanmax(np.where(inside, chance, np.nan))
        assert pair.log_e(Test(0.05, side, null)) == pytest.approx(
            pair.log_predicted - best, abs=0.01
        )


@pytest.mark.parametrize("rate", [0.5, 0.05])
def test_every_path_of_looks_counted_out_rarely_rejects_a_true_null(rate):
    """Every order of outcomes over eight pairs, a look after each: Ville's bound, exactly."""
    alpha, test = 0.2, Test(0.2)
    alive, wrong = {(0, 0): 1.0}, 0.0
    for n in range(1, 9):
        reached = {}
        for (x, y), chance in alive.items():
            for a, b in product((0, 1), repeat=2):
                step = (rate if a else 1 - rate) * (rate if b else 1 - rate)
                reached[x + a, y + b] = reached.get((x + a, y + b), 0.0) + chance * step
        alive = {}
        for (x, y), chance in reached.items():
            if SeenCounts((x, n), (y, n), None).cut(test).rejected:
                wrong += chance
            else:
                alive[x, y] = chance
    assert 0.0 < wrong <= alpha or rate == 0.05 and wrong <= alpha


def test_an_end_is_the_last_lift_the_evidence_does_not_rule_out():
    pair, needed = SeenCounts((30, 200), (55, 210), 0.2), -math.log(0.05)
    ((lower, upper),) = pair.cut(Test(0.05)).pieces
    for end, side, inward in ((lower, "greater", 3e-8), (upper, "less", -3e-8)):
        assert (
            pair.log_e(Test(0.05, side, end)) >= needed > pair.log_e(Test(0.05, side, end + inward))
        )
    assert pair.cut(Test(0.05, "greater", use="selected")).pieces == ((lower, None),)
    assert pair.cut(Test(0.05, "less", use="selected")).pieces == ((None, upper),)
    kept = SeenCounts((300, 1000), (285, 1000), None).cut(Test(0.05, "greater", null=-0.5))
    assert (kept.rejected, kept.direction) == (
        True,
        "higher",
    )  # lower than control, within a margin
    assert SeenCounts((0, 20), (5, 20), None).cut(Test(0.05)).pieces[0][1] is None
    assert SeenCounts((1, 5), (2, 5), None).cut(Test(1e-9)).pieces[0][1] > 1e9
    assert SeenCounts((5, 20), (0, 20), None).cut(Test(0.05)).pieces[0][0] == -1.0


def test_an_exact_one_sided_cut_has_the_two_sided_ends():
    counts = SeenCounts((20, 200), (38, 200), None)
    two = counts.cut(Test(0.05)).pieces
    for side in ("greater", "less"):
        assert counts.cut(Test(0.05, side)).pieces == two
    assert counts.cut(Test(0.05, "greater", use="selected")).pieces == ((two[0][0], None),)


# The plan


THREE = {"design": incr.Randomized(allocation={"a": 2, "b": 1, "c": 1}, scheme="independent")}
CLICK = incr.conversion("click", role="secondary")
EITHER = {
    "by": "land",
    "sequential": incr.Sequential(method="exact", segments={"land": ["us", "eu"]}),
}


@pytest.mark.parametrize(
    ("metrics", "given", "levels"),
    [
        ([BOUGHT], {"alpha": 0.04}, [0.04]),
        ([BOUGHT], {"alternative": "greater"}, [0.05]),
        ([BOUGHT], THREE, [0.025, 0.025]),  # a primary shares alpha over the arms planned
        ([CLICK], THREE | {"fdr": 0.06}, [0.03, 0.03]),  # a member starts at its share of fdr
        ([CLICK], {"fdr": 0.5}, [0.05]),  # and never above alpha
        ([BOUGHT], EITHER | {"segment_correction": "bonferroni"}, [0.025, 0.025]),
        ([BOUGHT], EITHER | {"segment_correction": "none"}, [0.05, 0.05]),
        ([BOUGHT, CLICK], EITHER | {"segment_fdr": 0.04}, [0.01] * 4),
        (
            [SPEND],
            {
                "by": "land",
                "sequential": incr.Sequential(
                    method="asymptotic", expected_units=600, segments={"land": ["us", "eu"]}
                ),
            }
            | {"fdr": 0.03},
            [0.015, 0.015],
        ),
    ],
)
def test_each_row_has_the_level_the_plan_gave_it(metrics, given, levels):
    """On one arm's units under both labels nothing is found, so no row is selected and cut again."""
    same = TABLE.with_columns(bought=pl.col("day") % 5 == 0, click=pl.col("day") % 5 == 0)
    found = look(same.with_columns(spend=pl.col("id") * 1.0), metrics, **given)
    seen = [1 - row.confidence for row in found.rows if row.confidence]
    assert seen == pytest.approx(levels[: len(seen)]) and seen


def test_selected_rows_are_cut_again_at_the_level_of_the_family():
    """By hand: R is the most rows with evidence of m / (q R) or more; their level is q R / m."""
    rng = np.random.default_rng(4)
    noise = [pl.Series(f"n{i}", rng.random(N) < 0.3) for i in range(3)]
    metrics = [
        incr.conversion(name, role="secondary") for name in ("bought", "click", "n0", "n1", "n2")
    ]
    found = look(TABLE.with_columns(noise), metrics, fdr=0.1)
    evidence = sorted((row.log_evidence for row in found.rows), reverse=True)
    r = max(k for k in range(1, 6) if evidence[k - 1] >= math.log(5 / (0.1 * k)))
    chosen = [row for row in found.rows if row.selected]
    assert len(chosen) == r == 2 and {row.family_size for row in found.rows} == {5}
    for row in chosen:
        assert (
            1 - row.confidence == pytest.approx(0.1 * r / 5) == pytest.approx(row.family_threshold)
        )
        assert row.finding == "higher"
    assert all(row.finding == "inconclusive" for row in found.rows if not row.selected)


def test_a_wide_rate_never_widens_a_row_beyond_alpha():
    found = look(metrics=[incr.conversion("bought", role="secondary"), CLICK], fdr=0.8)
    assert [(row.selected, row.confidence) for row in found.rows] == [(True, 0.95)] * 2


def test_a_segment_reads_as_its_own_units_alone():
    found = look(**EITHER, segment_correction="none")
    for land in ("us", "eu"):
        alone, row = look(TABLE.filter(pl.col("land") == land)).row(), found.row(segment=land)
        for name in ("lift", "lift_lower", "n_control"):
            assert getattr(row, name) == getattr(alone, name)


def test_a_result_reads_as_any_other_and_says_what_it_lacks():
    found = look(
        metrics=[
            BOUGHT,
            incr.conversion("click", role="guardrail", better="higher", margin_lift=0.5),
        ]
    )
    assert found.decision.verdict == "pass"
    assert found.row(metric="click").finding == "no_worse"
    columns = set(found.to_frame().columns)
    assert "p_value" not in columns and {"control", "treatment"} <= columns
    other = [incr.conversion("bought")]
    for side, metrics in (("greater", [BOUGHT]), ("less", other)):
        one_sided, both = look(alternative=side, metrics=metrics).row(), look(metrics=metrics).row()
        assert (one_sided.lift_lower, one_sided.lift_upper) == (both.lift_lower, both.lift_upper)
        assert (one_sided.reason, one_sided.confidence) == (None, both.confidence)


def test_a_one_sided_row_of_the_large_sample_method_reads_both_ends_at_twice_alpha():
    guard = incr.mean("spend", role="guardrail", better="higher", margin_lift=0.3)
    rows = (
        look(sequential=ROUGH, metrics=[SPEND], alternative="greater").row(),
        look(sequential=ROUGH, metrics=[BOUGHT, guard]).row(metric="spend"),
    )
    for row in rows:
        assert None not in (row.lift_lower, row.lift_upper) and row.reason is None
        assert row.confidence == pytest.approx(0.90)


def test_a_one_sided_secondary_that_was_not_selected_reads_one_minus_its_level():
    """Two secondaries share fdr, so each is cut at 0.02 and, being in the family, not at twice it."""
    rng = np.random.default_rng(8)
    flat = [pl.Series(name, rng.normal(10.0, 1.0, N)) for name in ("x", "y")]
    metrics = [SPEND] + [incr.mean(name, role="secondary") for name in ("x", "y")]
    given = {"alternative": "greater", "fdr": 0.04}
    found = look(TABLE.with_columns(flat), metrics, ROUGH, **given)
    for name in ("x", "y"):
        row = found.row(metric=name)
        assert row.selected is False and row.reason is None
        assert None not in (row.lift_lower, row.lift_upper)
        assert row.confidence == pytest.approx(0.98)


def test_a_loss_beyond_its_margin_is_worse_at_a_look_too():
    """As are clicks if fewer are better: they rise threefold, against a margin of a half."""
    guard = incr.conversion("click", role="guardrail", better="lower", margin_lift=0.5)
    found = look(metrics=[BOUGHT, guard])
    row = found.row(metric="click")
    assert (row.finding, row.alternative) == ("worse", "greater") and row.lift_lower > 0.5
    assert (found.decision.verdict, found.decision.reasons) == ("block", ("guardrail_worse",))
    member = replace(guard, role="secondary")
    row = look(metrics=[member, replace(member, name="again")]).rows[0]
    assert (row.finding, row.selected, row.extra["family_size"]) == ("worse", False, 2)


# From one look to the next


def test_the_next_look_continues_a_saved_one_whatever_the_library_or_the_order(tmp_path, library):
    metrics = [SPEND, incr.ratio("spend", "visits", covariate="pre", name="r")]
    look(until(9), metrics, ROUGH).save(tmp_path / "look")
    table = TABLE.sample(fraction=1.0, shuffle=True, seed=1)
    again = incr.analyze(library(table), previous=incr.load(tmp_path / "look"))
    assert again.rows == look(metrics=metrics, sequential=ROUGH).rows


def test_ids_and_days_go_by_their_size_and_not_by_their_spelling():
    """Units 9 and 10 of one day, and days d9 and d10: a later one may come later."""
    table = TABLE.with_columns(id=pl.int_range(N), day=pl.format("d{}", pl.int_range(N) // 50))
    for units in (10, 500):
        first = look(table.head(units))
        assert incr.analyze(table, previous=first).rows == look(table).rows


FIRST = TABLE.sort("day", "id").row(0, named=True)["id"]
IS_FIRST = pl.col("id") == FIRST
OTHER_ARM = pl.when(pl.col("arm") == "a").then(pl.lit("b")).otherwise(pl.lit("a"))
CHANGES = {
    "arm": TABLE.with_columns(arm=pl.when(IS_FIRST).then(OTHER_ARM).otherwise("arm")),
    "value": TABLE.with_columns(bought=pl.col("bought") ^ IS_FIRST),
    "gone": TABLE.filter(~IS_FIRST),
    "renamed": TABLE.with_columns(id=pl.when(IS_FIRST).then(-1).otherwise("id")),
    "came before": pl.concat([TABLE, TABLE.filter(IS_FIRST).with_columns(id=pl.lit(-1, pl.Int64))]),
    "all gone": TABLE.head(0),
}


def test_the_two_zeros_are_one_number():
    plus, minus = (
        TABLE.with_columns(spend=pl.when(IS_FIRST).then(zero).otherwise("spend"))
        for zero in (0.0, -0.0)
    )
    assert incr.analyze(minus, previous=look(until(9, plus), [SPEND], ROUGH)).rows


@pytest.mark.parametrize("change", CHANGES)
def test_what_a_look_has_read_may_not_change(change):
    first = look(until(9))
    with pytest.raises(incr.InvalidData) as refused:
        incr.analyze(CHANGES[change], previous=first)
    assert (refused.value.code, refused.value.field) == ("changed_look", "data")
    assert refused.value.details == {"first_unit": 1, "last_unit": first.look["units"]}
    assert "previous=<an earlier look" in refused.value.route
    assert "incr.explain('changed_look')" in refused.value.route
    assert repr(FIRST) not in str(refused.value).replace("first_unit", "")


def test_a_change_is_placed_among_a_thousand_units_of_which_the_file_names_none(tmp_path):
    """The last thousand takes in the units that do not fill another, as few would give each away."""
    n = 3400
    table = pl.DataFrame({"id": range(n), "day": range(n), "arm": ["a", "b"] * (n // 2)})
    table = table.with_columns(bought=pl.col("id") % 7 == 0)
    first = look(table)
    for unit, places in ((0, (1, 1000)), (1000, (1001, 2000)), (3399, (2001, 3400))):
        changed = table.with_columns(bought=pl.col("bought") ^ (pl.col("id") == unit))
        with pytest.raises(incr.InvalidData) as refused:
            incr.analyze(changed, previous=first)
        assert tuple(refused.value.details.values()) == places
    first.save(tmp_path / "all")
    look(table.head(1999)).save(tmp_path / "fewer")
    fewer, whole = (json.loads((tmp_path / name).read_text()) for name in ("fewer", "all"))
    assert len(str(whole)) - len(str(fewer)) < 200  # it grows with thousands, not with units
    assert incr.load(tmp_path / "all") == first


def test_a_change_is_placed_by_the_dates_its_units_entered(library):
    """As dates, time stamps or text; a number may be an id, and is not said."""
    stamp = pl.datetime(2025, 3, 1, 9) + pl.duration(days="day")
    for day, said in (
        (stamp, ("2025-03-01", "2025-03-10")),
        (stamp.dt.date(), ("2025-03-01", "2025-03-10")),
        (stamp.dt.date().cast(pl.String), ("2025-03-01", "2025-03-10")),
        (pl.col("day"), ()),
    ):
        before, after = (table.with_columns(day=day) for table in (until(9), CHANGES["value"]))
        with pytest.raises(incr.InvalidData) as refused:
            incr.analyze(library(after), previous=look(before))
        assert tuple(refused.value.details.values())[2:] == said
        assert all(day in refused.value.reason for day in said)


def test_the_same_plan_on_the_corrected_table_is_the_look_it_would_have_been():
    """What `incr.explain` offers where no earlier look was saved before the change."""
    assert "same plan" in incr.explain("changed_look")
    plan, corrected = look(until(3)).spec, CHANGES["value"]
    along = incr.analyze(corrected, previous=look(until(3, corrected)))
    assert incr.analyze(corrected, plan).rows == along.rows


def test_a_day_that_was_not_over_costs_one_look_and_not_the_sequence():
    morning = TABLE.filter((pl.col("day") < 9) | (pl.col("day") == 9) & (pl.col("id") % 2 == 1))
    yesterday = look(until(8))
    today = incr.analyze(morning, previous=yesterday)
    with pytest.raises(incr.InvalidData):
        incr.analyze(until(10), previous=today)
    assert incr.analyze(until(10), previous=yesterday).rows == look(until(10)).rows


def test_a_gap_in_a_covariate_has_a_way_on_at_every_look():
    metric = incr.mean("spend", covariate="pre")
    gap = TABLE.with_columns(pre=pl.when(pl.col("day") == 15).then(None).otherwise("pre"))
    first = look(until(9), [metric], ROUGH)
    with pytest.raises(incr.InvalidData) as refused:
        incr.analyze(gap, previous=first)
    assert refused.value.code == "missing_values" and "data=" in refused.value.route
    declared = [incr.mean("spend", covariate="pre", covariate_missing="zero")]
    filled = incr.analyze(gap.with_columns(pl.col("pre").fill_null(0)), previous=first)
    assert filled.row().lift == look(gap, declared, ROUGH).row().lift


def test_an_edited_file_is_noticed(tmp_path):
    path, first = tmp_path / "look", look(until(9), alpha=0.05)
    frozen = incr.analyze(until(9), previous=first, freeze="bought")
    units = str(first.look["units"])
    for saved, old, new, code in (
        (first, '"alpha": 0.05', '"alpha": 0.2', "changed_look"),
        (first, f'"units": {units}', '"units": -1', "changed_look"),
        (first, first.look["blocks"][0], "0" * 64, "changed_look"),
        (frozen, f'"bought": {units}', '"bought": 9', "changed_look"),
        (first, '"blocks"', '"block"', "unreadable"),
    ):
        saved.save(path)
        text = path.read_text()
        assert old in text
        path.write_text(text.replace(old, new))
        with pytest.raises(incr.InvalidData) as refused:
            incr.analyze(TABLE, previous=incr.load(path))
        assert (refused.value.code, refused.value.field) == (code, "previous")


def test_a_frozen_metric_keeps_its_evidence_while_the_others_go_on():
    metrics = [incr.conversion("bought", role="secondary"), CLICK]
    first = look(until(9), metrics)
    held = incr.analyze(TABLE, previous=first, freeze="click")
    later = incr.analyze(TABLE, previous=held, freeze=["click"])  # said again, it changes nothing
    for found in (held, later):
        assert found.row(metric="click").log_evidence == first.row(metric="click").log_evidence
        assert found.row(metric="bought").n_control > first.row(metric="bought").n_control
        assert found.row(metric="bought").family_size == 2


# Other tables


def test_only_units_whose_windows_are_all_over_are_read():
    days = TABLE.join(pl.DataFrame({"after": range(4)}), how="cross")
    days = days.with_columns(
        ds=pl.col("day") + pl.col("after"), spend=pl.col("spend") * (pl.col("after") + 1)
    )
    metrics = [incr.mean("spend", days=3), incr.conversion("bought", days=1)]
    found = look(days.filter(pl.col("ds") <= 10), metrics, ROUGH, date="ds")
    final = until(8)
    whole = look(
        final.with_columns(pl.col("spend") * 6),
        [incr.mean("spend"), incr.conversion("bought")],
        ROUGH,
    )
    assert [(row.n_control, row.lift, row.lift_upper) for row in found.rows] == [
        (row.n_control, row.lift, row.lift_upper) for row in whole.rows
    ]
    assert (
        incr.analyze(days, previous=found).row(metric="spend").n_control > found.rows[0].n_control
    )


def test_an_encouragement_gives_the_effect_of_assignment_and_uptake():
    rate = incr.Sequential(method="exact", baseline_rate=0.15)
    found = look(design=incr.Encouragement(uptake="click", **HALVES), sequential=rate)
    assert [(row.metric, row.estimand) for row in found.rows] == [
        ("bought", "itt"),
        (None, "uptake"),
    ]
    assert found.row(estimand="itt").log_evidence == look(sequential=rate).row().log_evidence
    assert found.row(estimand="itt").log_evidence != look().row().log_evidence
    click = look(metrics=[incr.conversion("click")]).row()  # the rate expected is the outcome's
    uptake = found.row(estimand="uptake")
    assert (uptake.lift_lower, uptake.lift_upper) == (click.lift_lower, click.lift_upper)
    assert found.row(estimand="uptake").role is None
    assert [note.code for note in found.notes] == ["late_not_sequential"]


FIFTH = {"design": incr.Randomized(allocation={"a": 0.8, "b": 0.2}, scheme="independent")}
DRAWN = np.random.default_rng(9)
UNEVEN = TABLE.with_columns(
    arm=pl.when(pl.col("id") % 5 == 0).then(pl.lit("b")).otherwise(pl.lit("a")),
    noise=DRAWN.lognormal(0.0, 1.0, N),
    huge=DRAWN.lognormal(0.0, 1.0, N) * 1e150,
    normal=DRAWN.normal(10.0, 1.0, N),
    pre=DRAWN.normal(0.0, 1.0, N),
)
UNEVEN = UNEVEN.with_columns(
    hidden=20 + 50 * pl.col("pre") + pl.col("noise"),  # skewed once the covariate is taken out
    explained=pl.col("noise") * 5 + pl.col("normal"),  # and here no more
    each=pl.col("visits") * pl.col("noise"),
    follows=pl.col("noise") * (5 + pl.col("pre") / 9),
    apart=pl.col("normal") + 90 * (pl.col("land") == "us"),  # skewed over all, not in a segment
    rare=pl.col("id") % 97 == 0,
    below=10 + 2 * pl.col("noise") + pl.col("pre"),
).with_columns(above=5 * pl.col("below") + 20 * pl.col("noise") + pl.col("normal"))


@pytest.mark.parametrize(
    ("metric", "held"),
    [
        (incr.mean("noise"), True),
        (incr.mean("huge"), True),
        (incr.mean("normal"), False),
        (incr.mean("hidden"), False),
        (incr.mean("hidden", covariate="pre"), True),
        (incr.mean("explained"), True),
        (incr.mean("explained", covariate="noise"), False),
        (incr.ratio("each", "visits"), True),
        (incr.ratio("follows", "noise"), True),  # both skewed, and what is left of them less
        (incr.ratio("above", "below", covariate="noise"), False),
        (incr.conversion("rare"), True),
        (incr.conversion("rare", method="exact"), False),
    ],
)
def test_skewed_values_in_unequal_arms_are_compared_on_part_of_the_larger(metric, held):
    """As the test reads them: after a covariate, and a ratio after its denominator."""
    found = look(UNEVEN, [metric], ROUGH, **FIFTH)
    row, units = found.row(), dict(UNEVEN["arm"].value_counts().iter_rows())
    assert [note.code for note in found.notes] == ["skewed_for_looks"] * held
    assert row.n_treatment == units["b"] and (row.n_control < units["a"]) == held
    assert row.finding != "unavailable"
    if held:
        (note,) = found.notes
        assert note.details["units_compared"] == row.n_control
        skewness = note.details["skewness"]
        left = gap_skewness(skewness, row.n_control, row.n_treatment)
        assert left == pytest.approx(0.04, abs=0.007)  # whole units, evenly spread
    even = look(TABLE.with_columns(UNEVEN["noise"]), [incr.mean("noise")], ROUGH)
    assert even.row().n_control + even.row().n_treatment == N and not even.notes


@pytest.mark.parametrize("planned", [0.5, 0.4, 0.1, 0.9])
@pytest.mark.parametrize("came", [(60, 60), (62, 58), (58, 62), (100, 25), (25, 100)])
def test_what_is_compared_follows_from_the_units_that_came(planned, came):
    """In a segment, or by chance, they need not lie as planned; the larger arm alone is cut, and
    never below the other.
    """
    data = pl.concat([UNEVEN.head(came[0]), UNEVEN.slice(200, came[1])])
    data = data.with_columns(arm=pl.Series(["a"] * came[0] + ["b"] * came[1]))
    design = incr.Randomized(allocation={"a": 1 - planned, "b": planned}, scheme="independent")
    found = look(data, [incr.mean("noise")], ROUGH, design=design)
    kept = found.row().n_control, found.row().n_treatment
    assert min(kept) == min(came) and kept.index(min(kept)) == came.index(min(came))
    said = [note for note in found.notes if note.code == "skewed_for_looks"]
    assert bool(said) == (kept != came) == (max(came) == 100)
    assert all(note.details["units_compared"] == max(kept) for note in said)


def test_arms_named_true_and_false_are_compared_alike():
    design = incr.Randomized(allocation={"false": 0.8, "true": 0.2}, scheme="independent")
    named = UNEVEN.with_columns(arm=pl.col("arm") == "b")
    found = look(named, [incr.mean("noise")], ROUGH, control=False, design=design).row()
    same = look(UNEVEN, [incr.mean("noise")], ROUGH, **FIFTH).row()
    assert (found.n_control, found.lift_lower) == (same.n_control, same.lift_lower)


@pytest.mark.parametrize("large", ["a", "b"])
def test_a_metric_that_moves_with_time_is_no_effect(large):
    """The units of the larger arm that are compared lie evenly over all that came."""
    n, rng = 4000, np.random.default_rng(3)
    small = "b" if large == "a" else "a"
    data = pl.DataFrame({"id": range(n), "day": range(n), "at": np.arange(n) / n})
    data = data.with_columns(
        arm=np.where(rng.random(n) < 0.05, small, large),
        y=(1 + 9 * pl.col("at")) * rng.exponential(1.0, n),
    )
    shares = {large: 0.95, small: 0.05}
    design = incr.Randomized(allocation=shares, scheme="independent")
    row = look(data, [incr.mean("y")], ROUGH, design=design).row()
    kept = {"a": row.n_control, "b": row.n_treatment}
    assert kept[large] < 2000 and row.finding == "inconclusive"
    # The earliest units alone would have less than half the average.
    (first,) = (
        data.filter(pl.col("arm") == large).head(kept[large]).select(pl.col("y").mean()).row(0)
    )
    other = data.filter(pl.col("arm") == small)["y"].mean()
    assert abs(row.lift) < 0.25 < abs(first / other - 1)


@pytest.mark.parametrize("times", [0.5, 2.0])
@pytest.mark.parametrize(
    "metric", [incr.mean("y"), incr.mean("y", covariate="x"), incr.ratio("total", "visits")]
)
def test_an_effect_in_a_small_arm_is_not_taken_for_skew(metric, times):
    rng, n = np.random.default_rng(0), 1000
    x, visits, treated = rng.normal(0.0, 1.0, n), 1 + rng.exponential(3, n), np.arange(n) >= 900
    y = (10 + x + rng.normal(0.0, 1.0, n)) * np.where(treated, times, 1.0)
    data = {"id": range(n), "arm": np.where(treated, "b", "a"), "day": range(n), "x": x, "y": y}
    data = pl.DataFrame(data | {"visits": visits, "total": y * visits})
    design = incr.Randomized(allocation={"a": 0.9, "b": 0.1}, scheme="independent")
    row = look(data, [metric], ROUGH, design=design).row()
    assert (row.finding, row.reason) == ("higher" if times > 1 else "lower", None)


def test_a_comparison_on_part_of_an_arm_is_selected_by_its_own_evidence():
    moved = UNEVEN.with_columns(noise=pl.col("noise") * (1 + 8 * (pl.col("arm") == "b")))
    found = look(moved, [incr.mean("noise", role="secondary"), CLICK], ROUGH, **FIFTH)
    assert [row.selected for row in found.rows] == [True, False]
    assert found.rows[0].finding == "higher" and found.rows[0].n_control < 400


def test_a_note_says_from_how_many_units_all_are_compared():
    """The skewness of a mean of two arms' difference, written out from the arms' own numbers."""
    found = look(UNEVEN, [incr.mean("noise")], ROUGH, **FIFTH)
    (note,) = found.notes
    around = pl.col("noise") - pl.col("noise").mean().over("arm")
    skewness = float(UNEVEN.select(around)["noise"].skew())
    assert note.details["skewness"] == pytest.approx(skewness)
    needed = 0.6**2 / (0.2 * 0.8 * 0.04**2) * skewness**2  # at 20% treated
    assert note.details["units_needed"] == pytest.approx(needed, abs=1)
    assert "not all of them within this plan" in note.message
    long = incr.Sequential(method="asymptotic", expected_units=20_000)
    (note,) = look(UNEVEN, [incr.mean("noise")], long, **FIFTH).notes
    assert f"about {round(note.details['units_needed'], -3):,} units" in note.message
    many = pl.concat([UNEVEN.with_columns(id=pl.col("id") + N * k, day=k) for k in range(24)])
    first = int(note.details["units_needed"]) // N + 1
    for days, held in ((first - 1, True), (first, False)):
        row = look(many.filter(pl.col("day") < days), [incr.mean("noise")], ROUGH, **FIFTH).row()
        assert (row.n_control + row.n_treatment < days * N) == held
    rare = look(UNEVEN, [incr.conversion("rare")], ROUGH, **FIFTH)
    assert "method='exact'" in rare.notes[0].message


def test_each_segment_and_each_frozen_metric_is_held_by_its_own_values():
    named = incr.Sequential(
        method="asymptotic", expected_units=N, segments={"land": ["us", "eu", "uk"]}
    )
    one = UNEVEN.with_columns(
        some=pl.when(pl.col("land") == "eu").then("noise").otherwise(pl.col("normal") * 9)
    )
    found = look(one, [incr.mean("apart"), incr.mean("some")], named, by="land", **FIFTH)
    said = [note for note in found.notes if note.code == "skewed_for_looks"]
    assert [(note.metric, note.segment) for note in said] == [("some", "eu")]
    held, inside = found.row(metric="some", segment="eu"), one.filter(pl.col("land") == "eu")
    assert held.n_treatment == inside.filter(pl.col("arm") == "b").height
    assert held.n_control < inside.filter(pl.col("arm") == "a").height
    late = UNEVEN.with_columns(y=pl.col("normal") + (pl.col("day") > 9) * 20 * pl.col("noise"))
    late = late.with_columns(z="y")
    first = look(until(9, late), [incr.mean("y"), incr.mean("z")], ROUGH, **FIFTH)
    then = incr.analyze(late, previous=first, freeze="y")
    assert [note.metric for note in then.notes if note.code == "skewed_for_looks"] == ["z"]
    assert then.row(metric="y").n_control == first.row(metric="y").n_control


def test_a_frozen_metric_stays_as_it_was_when_the_split_goes_off_later():
    data = UNEVEN.with_columns(arm=pl.when(pl.col("day") > 9).then(pl.lit("b")).otherwise("arm"))
    first = look(until(9, data), [incr.mean("noise")], ROUGH, **FIFTH)
    assert first.sample_ratio.finding == "consistent"
    assert "skewed_for_looks" in [note.code for note in first.notes]
    off = incr.analyze(data, previous=first, freeze="noise")
    assert off.sample_ratio.finding == "mismatch"
    assert off.row() == first.row()


# A share that changes on the way


def rollout(*shares, days=5, each=400, seed=1):
    """Units of so many days for each share, whose metric grows from day to day."""
    rng, n = np.random.default_rng(seed), len(shares) * days * each
    day = np.arange(n) // each
    treated = rng.random(n) < np.repeat(shares, days * each)
    return pl.DataFrame(
        {
            "id": rng.permutation(n),
            "day": day,
            "arm": np.where(treated, "b", "a"),
            "y": (1 + day / day.max()) * rng.normal(10.0, 5.0, n),
        }
    )


TENTH = {"design": incr.Randomized(allocation={"a": 0.9, "b": 0.1}, scheme="independent")}


def test_a_share_that_rose_on_the_way_blocks_though_the_total_fits():
    data, metric = rollout(0.02, 0.18), incr.mean("y", role="primary", better="higher")
    first = look(until(4, data), [metric], ROUGH, **TENTH)
    last = incr.analyze(data, previous=first)
    counts = last.sample_ratio.counts
    assert incr.health.arm_sizes(counts, {"a": 0.9, "b": 0.1}).finding == "consistent"
    for found in (first, last):
        assert "allocation_mismatch" in found.decision.reasons
        assert "arms_off_plan" in [note.code for note in found.notes]
    assert last.sample_ratio.then == first.sample_ratio.counts  # then it was plainest
    assert "of the first 2,000" in repr(last)
    # Each share in a plan of its own is what was planned.
    alone = look(
        data.filter(pl.col("day") > 4),
        [metric],
        ROUGH,
        design=incr.Randomized(allocation={"a": 0.82, "b": 0.18}),
    )
    assert alone.decision.reasons != last.decision.reasons and not alone.notes


def test_the_arm_sizes_are_checked_when_a_day_was_over_and_not_within_it():
    data = rollout(0.1, 0.1, seed=17)
    sorted_ids = data.sort("day", "arm").with_columns(id=pl.int_range(pl.len()))
    found, other = (look(one, [incr.mean("y")], ROUGH, **TENTH) for one in (data, sorted_ids))
    assert found.sample_ratio == other.sample_ratio
    assert (found.sample_ratio.finding, found.sample_ratio.then) == ("consistent", None)


# An arm whose units all have one value


@pytest.mark.parametrize("place", [0, 1])
def test_the_other_arms_spread_stands_in_for_one_that_shows_none(place):
    values = np.tile([4.0, 6.0], 40), np.full(30, 9.0)
    arms = pair(*(values if place else values[::-1]))
    made = contrast("mean", arms, None, FAIR, 0.05, 0.05)
    half = math.sqrt(FAIR.square(0.05) * (1 / 80 + 1 / 30))  # the varied arm's variance is 1
    change = 4 if place else -4
    lower, upper = made.cut(Test(0.05, scale="diff")).difference
    assert (made.flat, lower, upper) == pytest.approx((place, change - half, change + half))


@pytest.mark.parametrize(
    "metric",
    [
        incr.mean("y", role="primary", better="higher"),
        incr.mean("y", role="primary", better="higher", covariate="pre"),
        incr.ratio("y", "visits", role="primary", better="higher"),
        incr.conversion("bought", role="primary", better="higher"),
    ],
)
def test_a_metric_that_died_in_one_arm_is_worse_and_blocks(metric):
    alive = pl.col("arm") == "a"
    data = UNEVEN.with_columns(
        y=pl.when(alive).then("noise").otherwise(0.0), bought=alive & (pl.col("id") % 3 == 0)
    )
    found = look(data, [metric], ROUGH, **FIFTH)
    row = found.row()
    assert (
        row.finding == "worse" and row.lift == pytest.approx(-1.0, abs=0.01) and row.lift_upper < 0
    )
    assert found.decision.verdict == "block"
    (note,) = [note for note in found.notes if note.code == "no_spread"]
    assert note.arm == "b" and f"{row.n_treatment} units of 'b'" in note.message


def test_a_ratio_whose_top_died_takes_the_spread_of_the_other_arms_ratio():
    """Not that of its top alone, over a bottom of another size."""
    rng, n = np.random.default_rng(4), 100
    bottom, treated = rng.uniform(2.0, 6.0, n), np.arange(n) % 2 == 1
    top = np.where(treated, 0.0, 10.0 * bottom + rng.normal(0.0, 0.2, n))
    data = {"id": range(n), "day": [0] * n, "arm": np.where(treated, "b", "a"), "top": top}
    ends = []
    for fewer in (1.0, 0.1):
        table = pl.DataFrame(data | {"bottom": bottom * np.where(treated, fewer, 1.0)})
        row = look(table, [incr.ratio("top", "bottom")], ROUGH).row()
        ends.append((row.lift_lower, row.lift_upper))
    assert ends[0] == pytest.approx((-1.0, -1.0), abs=0.01)
    assert ends[1] == pytest.approx(ends[0], rel=1e-9)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_an_arm_with_one_value_that_is_not_0_waits_until_the_other_is_symmetric(sign):
    """Its average may be the same: of values mostly 0 the few that matter have not come yet."""
    rng = np.random.default_rng(6)
    mostly = (rng.random(N) < 0.1) * rng.exponential(100.0, N)
    treated = pl.col("arm") == "b"

    def found(values, constant):
        data = TABLE.with_columns(y=sign * pl.Series(values))
        data = data.with_columns(y=pl.when(treated).then(sign * constant).otherwise("y"))
        return look(data, [incr.mean("y")], ROUGH)

    waits = found(mostly, 10.0)
    assert (waits.row().finding, waits.row().reason) == ("unavailable", "zero_variance")
    assert "no_spread" not in [note.code for note in waits.notes]
    level = found(rng.normal(50.0, 5.0, N), 60.0)
    assert (level.row().finding != "unavailable") and level.notes[-1].code == "no_spread"
    died = found(mostly, 0.0)
    assert (died.row().finding != "unavailable") and died.notes[-1].code == "no_spread"
    # A column of gains and losses is 0 on average without having died.
    around = found(mostly - 10.0, 0.0)
    assert around.row().reason == "zero_variance"


def test_what_an_earlier_look_found_of_the_arms_stands_whatever_this_one_can_say():
    plan = {"shares": {"a": 0.5, "b": 0.5}, "scheme": "independent"}
    bad = {"evidence": 20.0, "units": {"a": 90, "b": 10}}
    even = check_arms(Arms({"a": 100, "b": 100}, **plan))
    chosen = check_arms(Arms({"a": 100, "b": 100}, **plan, unchecked="observational"))
    for now in (even, chosen):  # the second is not tested at all
        kept = worst(now, bad)
        assert (kept.finding, kept.reason, kept.then) == ("mismatch", None, bad["units"])
        assert kept.counts == now.counts and kept.log_e_value == 20.0
    # Nothing is kept of a sound look but a number, and no look without a test gets one.
    sound = {"evidence": -1.0, "units": {"a": 50, "b": 50}}
    assert worst(even, sound).finding == "consistent" and worst(even, sound).then is None
    assert worst(chosen, sound) == chosen
    assert worst(even, {"evidence": None, "units": {}}) == even
    # Where nobody came since, the units then are those of now.
    again = check_arms(Arms({"a": 90, "b": 10}, **plan))
    assert worst(again, bad | {"evidence": again.log_e_value + 1.0}).then is None
    # Whom an earlier look failed, all users or those of a trigger, is still said.
    picked = worst(replace(even, picked={"a": 60, "b": 60}), bad | {"reason": "triggered"})
    assert (picked.reason, picked.tested) == ("triggered", bad["units"])


def test_the_larger_arm_keeps_as_many_as_the_smaller_and_as_a_verdict_needs():
    """At any skewness and sizes; of 65 beside 29 units at 60, evenly spread, one too few lie below."""
    rng = np.random.default_rng(10)
    cases = [(60.0, 29, 65, 0.05), (60.0, 43, 80, 0.05)]
    for _ in range(3000):
        small = int(rng.integers(1, 400))
        large = small + int(rng.integers(0, 4000 if rng.random() < 0.5 else 60))
        cases.append((rng.uniform(-80, 80), small, large, rng.choice([0.05, 0.01, 0.001])))
    for skewness, small, large, level in cases:
        part, fewest = comparable(skewness, small) / large, max(small, least(level))
        out = _left_out(large, part, fewest)
        kept, ranks = np.setdiff1d(np.arange(large), out), np.arange(large) * GOLDEN % 1.0
        assert len(kept) == min(large, max(fewest, np.count_nonzero(ranks < part)))
        assert not len(out) or ranks[kept].max() < ranks[out].min()  # those of the lowest ranks


def lone(control, treatment, **columns):
    """400 units of control and 40 of treatment, by turns."""
    arm = np.arange(440) % 11 == 10
    data = {"id": range(440), "day": range(440), "arm": np.where(arm, "b", "a")}
    y = np.empty(440)
    y[arm], y[~arm] = treatment, control
    return pl.DataFrame(data | {"y": y} | columns)


# What the cut leaves out of 400 units when 42 are compared: those of the highest fraction go first.
LAST = np.argsort(np.arange(400) * 0.6180339887498949 % 1.0)[-5:]
TENTH_EACH = {"design": incr.Randomized(allocation={"a": 10 / 11, "b": 1 / 11})}


def test_an_arm_is_judged_by_the_units_that_are_compared():
    """Not by those the cut leaves out: here the only five that are not 0, or are not like the rest."""
    outlying, spread = np.zeros(400), np.random.default_rng(1).exponential(10.0, 40)
    outlying[LAST] = 1000.0
    died = look(lone(outlying, spread), [incr.mean("y")], ROUGH, **TENTH_EACH)
    assert died.row().n_control < 100 and died.row().finding != "unavailable"
    assert [note.code for note in died.notes] == ["skewed_for_looks", "no_spread"]
    level = np.tile([8.0, 9.0, 11.0, 12.0], 100)
    level[LAST] = 5000.0
    constant = look(lone(level, 10.0), [incr.mean("y")], ROUGH, **TENTH_EACH)
    assert constant.row().finding != "unavailable"


def test_a_row_without_a_verdict_does_not_say_how_its_verdict_was_made():
    mostly = np.random.default_rng(2)
    mostly = (mostly.random(400) < 0.1) * mostly.exponential(100.0, 400)
    found = look(lone(mostly, 10.0), [incr.mean("y")], ROUGH, **TENTH_EACH)
    assert found.row().reason == "zero_variance" and not found.notes


def test_a_conversion_that_everybody_does_is_told_at_once():
    """It cannot have the average of an arm where some do not."""
    treated = pl.col("arm") == "b"
    data = TABLE.with_columns(bought=treated | (pl.col("id") % 10 > 0))
    found = look(data, [incr.conversion("bought")], ROUGH)
    assert found.row().finding == "higher" and found.notes[-1].code == "no_spread"


def test_the_skewness_of_a_gap_that_one_arm_alone_brings_in():
    """The third moment of a mean of 50, over the spread of both means."""
    third, square = 2.0 / 50**2, 1 / 50 + 1 / 10
    assert lone_skewness(2.0, 50, 10) == pytest.approx(third / square**1.5)
    assert lone_skewness(-2.0, 50, 10) == lone_skewness(2.0, 50, 10)


def test_the_note_on_a_missing_spread_says_when_a_covariate_explains_it():
    x = np.random.default_rng(8).normal(0.0, 1.0, N)
    treated = (TABLE["arm"] == "b").to_numpy()
    wave = np.empty(N)  # what is left in treatment, and has no slope on x
    wave[~treated], own = 0.0, x[treated] - x[treated].mean()
    extra = np.random.default_rng(3).normal(0.0, 1.0, treated.sum())
    extra -= extra.mean()
    wave[treated] = extra - own * (extra @ own) / (own @ own)
    data = TABLE.with_columns(y=2 * x + 10 + 2 * treated + wave, x=x)
    (note,) = look(data, [incr.mean("y", covariate="x")], ROUGH).notes
    assert (note.code, "same value" in note.message, "'x'" in note.message) == (
        "no_spread",
        False,
        True,
    )


# A margin in the metric's units


@pytest.mark.parametrize(
    ("change", "finding"), [(0.0, "no_worse"), (-1.0, "inconclusive"), (-5.0, "worse")]
)
@pytest.mark.parametrize("level", [-10.0, 0.0, 40.0])
def test_a_margin_on_the_difference_is_judged_at_any_average(level, change, finding):
    noise = np.random.default_rng(2).normal(0.0, 1.0, N)
    treated = TABLE["arm"].to_numpy() == "b"
    data = TABLE.with_columns(y=level + noise + change * treated)
    guard = incr.mean("y", role="guardrail", better="higher", margin_diff=1.0)
    found = look(data, [SPEND, guard], ROUGH)
    row, half = found.row(metric="y"), data.filter(pl.col("day") < 10)
    assert (row.finding, row.scale) == (finding, "diff")
    assert row.effect == pytest.approx(change, abs=0.3)
    assert "guardrail_worse" in found.decision.reasons or finding != "worse"
    kept = incr.mean("y", role="secondary", better="higher", margin_diff=1.0)
    assert look(data, [kept], ROUGH).row().selected == (finding == "no_worse")
    again = incr.analyze(data, previous=look(half, [SPEND, guard], ROUGH))
    assert again.row(metric="y").effect_lower == row.effect_lower


def test_a_margin_on_the_difference_shows_the_lift_too_and_matches_its_boundary():
    made = contrast(
        "mean", pair(np.tile([9.0, 11.0], 30), np.tile([8.0, 12.0], 30)), None, FAIR, 0.05, 0.05
    )
    half = math.sqrt(FAIR.square(0.10) * (1 + 4) / 60)
    for margin, rejected in ((half * 1.001, True), (half * 0.999, False)):
        cut = made.cut(Test(0.05, "greater", -margin, "diff"))
        assert cut.rejected == rejected and cut.difference == pytest.approx((-half, half))
        assert cut.pieces == made.cut(Test(0.05, "greater")).pieces
        evidence = made.log_e(Test(0.05, "greater", -margin, "diff"))
        assert (evidence > math.log(1 / 0.10)) == rejected


def test_a_conversion_may_be_tested_exactly_beside_means():
    metrics = [
        incr.mean("spend", role="secondary"),
        incr.conversion("bought", role="secondary", method="exact"),
    ]
    found = look(metrics=metrics, sequential=ROUGH)
    alone = look(metrics=[incr.conversion("bought", role="secondary"), CLICK]).rows[0]
    row = found.row(metric="bought")
    assert (row.method, row.log_evidence) == ("exact", alone.log_evidence)
    assert (row.selected, row.lift_lower) == (True, alone.lift_lower)
    assert found.row(metric="spend").method == "asymptotic"


def two_arms(n=60, **columns):
    """`n` users an arm on one day; `y` averages 10 in both, with a spread of 1 in a and 2 in b."""
    y = np.concatenate([np.tile([9.0, 11.0], n // 2), np.tile([8.0, 12.0], n // 2)])
    users = {"id": np.arange(2 * n), "arm": np.repeat(["a", "b"], n), "day": np.zeros(2 * n, int)}
    return pl.DataFrame(users | {"y": y} | columns)


def test_a_look_shows_the_arms_averages_and_keeps_their_errors():
    # The table of test_a_margin_on_the_difference_shows_the_lift_too_and_matches_its_boundary.
    data = two_arms(bought=np.concatenate([np.arange(60) < 15, np.arange(60) < 21]))
    metrics = [
        incr.mean("y", role="primary", better="higher"),
        incr.conversion("bought", role="secondary", better="higher"),
    ]
    found = look(data, metrics, ROUGH)
    mean, rate = found.row(metric="y"), found.row(metric="bought")
    assert (mean.control, mean.treatment) == pytest.approx((10.0, 10.0), abs=1e-9)
    assert mean.extra["control_se"] == pytest.approx(math.sqrt(1 / 59), rel=1e-9)
    assert mean.extra["treatment_se"] == pytest.approx(math.sqrt(4 / 59), rel=1e-9)
    assert (rate.control, rate.treatment) == pytest.approx((0.25, 0.35), abs=1e-9)
    assert rate.extra["control_se"] == pytest.approx(math.sqrt(0.25 * 0.75 / 59), rel=1e-9)
    assert rate.extra["treatment_se"] == pytest.approx(math.sqrt(0.35 * 0.65 / 59), rel=1e-9)
    assert mean.p_value is None and rate.p_value is None


def test_a_look_with_a_covariate_keeps_each_arms_plain_error():
    row = look(TABLE, [incr.mean("spend", covariate="pre")], ROUGH).row(metric="spend")
    for side, arm in (("control", "a"), ("treatment", "b")):
        spend = TABLE.filter(pl.col("arm") == arm)["spend"].to_numpy()
        assert row.extra[f"{side}_se"] == pytest.approx(
            spend.std(ddof=1) / math.sqrt(len(spend)), rel=1e-9
        )


def predicted(fitted):
    """The index 5 + 2 * y, given, or as if fitted on past users."""
    index = replace(incr.surrogate.scored("y", outcome="y_180d"), constant=5.0, weights=(2.0,))
    return replace(index, units=5, means=(10.0,), scatter=((1.0,),)) if fitted else index


@pytest.mark.parametrize("fitted", [False, True], ids=["scored", "fitted"])
def test_a_long_term_look_averages_the_predicted_outcome(fitted):
    row = look(two_arms(), [incr.long_term(predicted(fitted))], ROUGH).row()
    assert (row.control, row.treatment) == pytest.approx((25.0, 25.0), abs=1e-9)
    if fitted:  # its weights add an error that the arms' plain errors leave out
        assert "control_se" not in row.extra and "treatment_se" not in row.extra
    else:  # twice the error of y
        assert row.extra["control_se"] == pytest.approx(2 * math.sqrt(1 / 59), rel=1e-9)
        assert row.extra["treatment_se"] == pytest.approx(2 * math.sqrt(4 / 59), rel=1e-9)


def test_a_look_of_a_ratio_shows_each_arms_ratio_that_has_a_denominator():
    # The delta-method error of sum(y) / sum(d) is stdev(y - r d) / (mean(d) sqrt(n)).
    n = 60
    rng = np.random.default_rng(7)
    y = rng.gamma(2.0, 3.0, 2 * n)
    d = np.concatenate([rng.uniform(1.0, 4.0, n), np.zeros(n)])
    row = look(two_arms(y=y, d=d), [incr.ratio("y", "d", role="primary")], ROUGH).row()
    ratio = y[:n].sum() / d[:n].sum()
    se = np.std(y[:n] - ratio * d[:n], ddof=1) / (d[:n].mean() * math.sqrt(n))
    assert (row.control, row.extra["control_se"]) == pytest.approx((ratio, se), rel=1e-9)
    assert row.treatment is None and "treatment_se" not in row.extra


@pytest.mark.parametrize("arm", ["a", "b"])
def test_a_long_term_look_without_one_arm_shows_no_averages_or_errors(arm):
    data = two_arms().filter(pl.col("arm") == arm)
    row = look(data, [incr.long_term(predicted(fitted=False))], ROUGH).row()
    assert (row.control, row.treatment) == (None, None)
    assert "control_se" not in row.extra and "treatment_se" not in row.extra


def test_a_covariate_out_of_balance_is_noted():
    def notes(shift):
        moved = TABLE.with_columns(pre=pl.col("pre") + shift * (pl.col("arm") == "b"))
        return moved, look(moved, [incr.mean("spend", covariate="pre")], ROUGH).notes

    assert not notes(0.0)[1] and not notes(0.25)[1]  # the second is past 0.05 and not past 0.001
    moved, (note,) = notes(0.35)
    one, other = (moved.filter(arm=arm)["pre"].to_numpy() for arm in "ab")
    square = (other.mean() - one.mean()) ** 2 / (one.var() / len(one) + other.var() / len(other))
    x = Boundary.tuned(0.05, N, N).information
    evidence = (square * x / (1 + x) - math.log(1 + x)) / 2
    assert note.code == "covariate_imbalance"
    assert note.details["p_value"] == pytest.approx(math.exp(-evidence), rel=1e-9)


def test_units_of_a_segment_the_plan_does_not_name_are_in_no_row():
    plan = incr.Sequential(method="exact", segments={"land": ["us", "uk"]})
    found = look(by="land", sequential=plan, segment_correction="none")
    alone = look(TABLE.filter(pl.col("land") == "us")).row()
    assert found.row(segment="us").log_evidence == alone.log_evidence
    assert found.row(segment="uk").reason == "too_few_units"
    assert "eu" in next(n.message for n in found.notes if n.code == "unplanned_segments")


@pytest.mark.parametrize(
    ("table", "metric", "reason"),
    [
        (TABLE.with_columns(spend=1.0), incr.mean("spend"), "zero_variance"),
        (
            TABLE.with_columns(spend=pl.col("pre") * 3 + 9),
            incr.mean("spend", covariate="pre", better="higher", margin_lift=0.1),
            "zero_variance",
        ),
        (
            TABLE.with_columns(visits=pl.col("spend") * 3),
            incr.ratio("spend", "visits", name="m"),
            "zero_variance",
        ),
        (TABLE.with_columns(pre=1.0), incr.mean("spend", covariate="pre"), "constant_covariate"),
        (
            TABLE.with_columns(visits=0.0),
            incr.ratio("spend", "visits", name="m"),
            "zero_denominator",
        ),
        (
            TABLE.with_columns(visits=pl.col("pre") + 0.1),
            incr.ratio("spend", "visits", name="m"),
            "weak_denominator",
        ),
        (
            TABLE.with_columns(spend=pl.col("spend") * (pl.col("arm") == "b")),
            incr.mean("spend"),
            "nonpositive_mean",
        ),
        (TABLE.with_columns(spend=pl.col("pre")), incr.mean("spend"), "disconnected_interval"),
        (
            TABLE.with_columns(visits=-pl.col("visits")),
            incr.ratio("spend", "visits", name="m"),
            "nonpositive_denominator",
        ),
    ],
)
def test_a_row_without_a_number_says_why(table, metric, reason):
    assert look(table, [metric], ROUGH).row().reason == reason


def test_a_column_that_never_varies_has_no_error_whatever_its_last_digit():
    rng = np.random.default_rng(1)
    for value in rng.normal(0, 100, 300):
        arms = [{"y": np.full(n, value), "x": rng.normal(size=n)} for n in rng.integers(20, 90, 2)]
        made = contrast("mean", tuple(map(centred, arms)), "x", FAIR, 0.05, 0.05)
        assert made.cut(Test(0.05)).reason == "zero_variance"


# What is refused


DAYS = TABLE.with_columns(ds=pl.col("day"))
PLAN = {"metrics": [SPEND], "sequential": ROUGH}
REFUSED = {
    "a mean, exactly": ({"metrics": [SPEND]}, "metrics", {"sequential": ROUGH}),
    "a covariate, exactly": (
        {"metrics": [incr.conversion("bought", covariate="pre")]}, "covariate", {"sequential": ROUGH}
    ),
    "a margin in units, of one tested exactly": (
        PLAN
        | {
            "metrics": [
                incr.conversion("bought", better="higher", margin_diff=0.1, method="exact")
            ]
        },
        "margin_diff",
        {"metrics": [incr.conversion("bought", better="higher", margin_diff=0.1)]},
    ),
    "a margin in units, exactly": (
        {"metrics": [incr.conversion("bought", better="higher", margin_diff=0.1)]},
        "margin_diff",
        {"metrics": [incr.conversion("bought", better="higher", margin_lift=0.1)]},
    ),
    "units left out": (
        PLAN | {"metrics": [incr.mean("spend", missing="skip")]}, "missing", {"metrics": [incr.mean("spend", missing="zero")]}
    ),
    "a covariate's mean": (
        PLAN | {"metrics": [incr.mean("spend", covariate="pre", covariate_missing="mean")]},
        "covariate_missing",
        {"metrics": [incr.mean("spend", covariate="pre", covariate_missing="zero")]},
    ),
    "a category": (
        PLAN | {"metrics": [incr.mean("spend", covariate="land")]}, "covariate", {"metrics": [incr.mean("spend", covariate="pre")]}
    ),
    "no treatment arm": (
        {"design": incr.Randomized(allocation={"a": 1}, scheme="independent")},
        "allocation",
        {"design": incr.Randomized(**HALVES)},
    ),
    "no treatment arm, asymptotic": (
        {"design": incr.Randomized(allocation={"a": 1}, scheme="independent"), "sequential": ROUGH},
        "allocation",
        {"design": incr.Randomized(**HALVES), "sequential": ROUGH},
    ),
    "a day's rows": (
        {"date": "ds", "trend": "cumulative", "metrics": [incr.conversion("bought", days=1)]}, "trend", {"trend": None}
    ),
    "a total without an end": (
        PLAN | {"date": "ds"}, "days", {"metrics": [incr.mean("spend", days=1)]}
    ),
    "segments not asked for": (
        {"sequential": incr.Sequential(method="exact", segments={"land": ["us"]})}, "segments", {"by": "land"}
    ),
    "rough segments selected together": (
        PLAN | {"by": "land", "sequential": incr.Sequential(method="asymptotic", expected_units=600, segments={"land": ["us"]})}
        | {"segment_correction": "fdr"}, "segment_correction", {"segment_correction": "bonferroni"}
    ),
    "an encouragement's segments selected together": (
        EITHER | {"design": incr.Encouragement(uptake="click", **HALVES), "segment_correction": "fdr"},
        "segment_correction", {"segment_correction": "none"},
    ),
    "a margin with an encouragement": (
        {"design": incr.Encouragement(uptake="click", **HALVES)}
        | {"metrics": [incr.conversion("bought", better="higher", margin_lift=0.1)]},
        "margin_lift", {"metrics": [BOUGHT]},
    ),
    "a margin in units with an encouragement": (
        {"design": incr.Encouragement(uptake="click", **HALVES)}
        | {"metrics": [incr.conversion("bought", better="higher", margin_diff=0.1)], "sequential": ROUGH},
        "margin_diff", {"metrics": [BOUGHT]},
    ),
    "uptake control cannot have": (
        {"design": incr.Encouragement(uptake="click", one_sided=True, **HALVES)},
        "one_sided", {"design": incr.Encouragement(uptake="click", **HALVES)},
    ),
}  # fmt: skip


@pytest.mark.parametrize("case", REFUSED)
def test_a_plan_with_no_test_for_looks_is_refused_with_a_way_that_works(case):
    given, field, mended = REFUSED[case]
    with pytest.raises(incr.Unsupported) as refused:
        look(DAYS, **given)
    assert refused.value.field == field and refused.value.route
    assert look(DAYS, **given | mended).rows


STORES = TABLE.with_columns(store=pl.col("id") % 30).with_columns(
    arm=pl.when(pl.col("store") % 2 == 1).then(pl.lit("b")).otherwise(pl.lit("a"))
)


def test_whole_stores_with_looks_are_refused_with_the_route_that_reads_once():
    design = incr.Randomized(cluster="store", **HALVES)
    with pytest.raises(incr.Unsupported) as refused:
        look(STORES, design=design)
    assert refused.value.field == "cluster" and "without sequential=" in refused.value.route
    assert look(STORES, design=design, sequential=None).rows


def test_a_rate_too_small_to_divide_is_refused():
    metrics = [incr.conversion("bought", role="secondary"), CLICK]
    with pytest.raises(incr.OutOfRange) as refused:
        look(metrics=metrics, fdr=5e-324)
    assert refused.value.field == "fdr"


def test_rough_looks_need_the_users_expected_which_sizing_finds():
    plan = incr.Sequential(method="asymptotic")
    with pytest.raises(incr.InvalidArgument) as refused:
        look(metrics=[SPEND], sequential=plan)
    assert (refused.value.code, refused.value.field) == ("missing_option", "expected_units")
    assert "incr.sample_size(" in refused.value.route
    spec = incr.Spec(metrics=[SPEND], sequential=plan, **BASE)
    sized = incr.sample_size(incr.Baseline.mean(10.0, 2.0), spec, lift=0.1)
    assert look(metrics=[SPEND], sequential=sized.sequential).rows


def test_an_ordinary_result_is_not_continued_and_says_what_to_do_instead():
    plain = incr.analyze(TABLE, metrics=[BOUGHT], arm="arm", control="a")
    with pytest.raises(incr.InvalidArgument) as refused:
        incr.analyze(TABLE, previous=plain)
    assert (refused.value.code, refused.value.field) == ("invalid_option", "previous")
    assert "sequential=" in refused.value.route


def test_the_look_before_carries_the_plan():
    first = look(until(9))
    plain = incr.analyze(TABLE, metrics=[BOUGHT], arm="arm", control="a")
    for given, code, field in (
        ({"previous": first, "alpha": 0.1}, "conflicting_option", "alpha"),
        ({"previous": first, "spec": first.spec}, "conflicting_option", "spec"),
        ({"previous": plain}, "invalid_option", "previous"),
        ({"spec": first.spec, "freeze": ["bought"]}, "missing_option", "previous"),
        ({"previous": first, "freeze": ["sold"]}, "unknown_metric", "freeze"),
    ):
        with pytest.raises(incr.InvalidArgument) as refused:
            incr.analyze(TABLE, **given)
        assert (refused.value.code, refused.value.field) == (code, field)


def test_a_look_at_a_day_half_loaded_blocks_and_the_look_before_it_goes_on() -> None:
    """The arms are written one after the other; a look between the two finds one of them alone."""
    days = [date(2026, 1, 1) + timedelta(days=day) for day in range(4)]
    rows = [(day, arm, number % 7) for day in days for arm in ("c", "t") for number in range(500)]
    df = pl.DataFrame(rows, schema=["exposed", "arm", "y"], orient="row").with_row_index("unit")
    plan = incr.Spec(
        arm="arm",
        control="c",
        exposed="exposed",
        unit="unit",
        metrics=[incr.mean("y")],
        design=incr.Randomized(allocation={"c": 0.5, "t": 0.5}),
        sequential=incr.Sequential(method="asymptotic", expected_units=4_000),
    )
    sound = incr.analyze(df[:2_000], plan)
    early = incr.analyze(df[:2_500], previous=sound)
    assert early.sample_ratio.finding == "mismatch"
    assert incr.analyze(df, previous=early).sample_ratio.finding == "mismatch"
    assert "previous=" in next(note.message for note in early.notes if note.code == "arms_off_plan")
    assert incr.analyze(df, previous=sound).sample_ratio.finding == "consistent"
