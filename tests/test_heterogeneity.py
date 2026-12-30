"""Do effects differ between segments: values worked out by hand or by another method, what must not
matter, and each refusal with its way out."""

import copy
import math
import pickle
from dataclasses import replace

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from scipy import integrate, stats

import increment as incr
from increment import pool
from increment.plan import Decision
from increment.result import Result, ResultRow
from increment.sample_ratio import SampleRatio

HET = incr.heterogeneity
SAME = pytest.approx


def by_segment(diffs=None, errors=None, *, lifts=None, better="higher", row=None, **spec):
    """A result with one row for each segment "a", "b", ...: lifts or diffs, and their errors.

    `row` holds further columns by name, a value for each segment; names with a `_` go to `extra`.
    """
    scale, points = ("diff", diffs) if lifts is None else ("lift", lifts)
    error_of = "diff_se" if lifts is None else "log_lift_se"
    columns = row or {}
    rows = [
        ResultRow(
            metric="y",
            segment=chr(97 + i),
            arm="t",
            **{scale: point, error_of: error},
            **{name: held[i] for name, held in columns.items() if not name.startswith("_")},
            extra={name: held[i] for name, held in columns.items() if name.startswith("_")},
        )
        for i, (point, error) in enumerate(zip(points, errors, strict=True))
    ]
    spec = incr.Spec(metrics=[incr.mean("y", better=better)], by="s", **spec)
    ratio = SampleRatio({}, None, "unavailable")
    return Result(
        rows=tuple(rows), spec=spec, decision=Decision("not_evaluated"), sample_ratio=ratio
    )


def asked(result, scale="diff", **options):
    found = HET.test(result, **options)
    (row,) = (row for row in found.rows if row.scale == scale)
    return row, [one for one in found.segments if one.scale == scale]


RNG = np.random.default_rng(8)
N = 1200
USERS = pl.DataFrame(
    {
        "arm": np.tile(["c", "t"], N // 2),
        "place": np.repeat(["x", "y", "z", "lone"], [500, 400, 298, 2]),
        "spend": RNG.gamma(4.0, 5.0, N) * np.where(np.arange(N) % 2, 1.15, 1.0),
        "bought": RNG.random(N) < 0.3,
    }
).with_columns(bought=pl.col("bought") & ~((pl.col("place") == "z") & (pl.col("arm") == "t")))
METRICS = [incr.mean("spend", better="higher"), incr.conversion("bought", better="higher")]


def analyzed(data=USERS, **options):
    return incr.analyze(
        data, **({"arm": "arm", "control": "c", "by": "place", "metrics": METRICS} | options)
    )


# The test and the pooled effect


def test_the_numbers_of_three_segments_by_hand():
    """Q = 18, spread^2 = (18 - 2) / (3 - 1), and Hartung and Knapp's variance is 3."""
    row, _ = asked(by_segment([0.0, 3.0, 6.0], [1.0, 1.0, 1.0]))
    assert (row.segments, row.q, row.p_value) == (3, SAME(18.0), SAME(math.exp(-9.0)))
    assert (row.finding, row.confidence) == ("differs", 0.95)
    assert row.spread == SAME(math.sqrt(8.0))
    half = stats.t.isf(0.025, 2) * math.sqrt(3.0)
    assert (row.pooled, row.pooled_lower, row.pooled_upper) == SAME((3.0, 3.0 - half, 3.0 + half))


@pytest.mark.parametrize(
    ("q", "k", "lower", "upper"),
    [(14.4, 24, 0.0, 0.45), (81.5, 19, 0.66, 0.86), (41.5, 7, 0.72, 0.92), (130.3, 3, 0.97, 0.99)],
)
def test_i2_has_the_ends_that_higgins_and_thompson_print(q, k, lower, upper):
    side = math.sqrt(q / 2.0)
    row, _ = asked(by_segment([side, -side, *[0.0] * (k - 2)], [1.0] * k))
    assert row.q == SAME(q)
    assert (round(row.i2_lower, 2), round(row.i2_upper, 2)) == (lower, upper)
    assert row.i2 == (None if k < 5 else SAME(max(0.0, 1.0 - (k - 1) / q)))
    assert row.reason is None


def test_the_numbers_of_two_unlike_segments_by_hand():
    """Q = 4 around a mean of 1, spread^2 = 6, and the weights of the pooled mean are 1/7 and 1/9."""
    row, _ = asked(by_segment([0.0, 4.0], [1.0, math.sqrt(3.0)]))
    assert (row.q, row.spread, row.pooled) == SAME((4.0, math.sqrt(6.0), 1.75))


def test_i2_of_few_segments_and_of_little_difference():
    for k in (4, 5):
        row, _ = asked(by_segment([3.0, -3.0, *[0.0] * (k - 2)], [1.0] * k))
        assert (row.i2 is None) == (k == 4)
    row, _ = asked(by_segment([0.5**0.5, -(0.5**0.5), 0.0], [1.0] * 3))  # Q = 1, below 3
    beyond = stats.norm.isf(0.025) * math.sqrt((1.0 - 1.0 / 3.0) / 2.0)
    assert (row.i2_lower, row.i2_upper) == (0.0, SAME(1.0 - math.exp(-2.0 * beyond)))


def test_equal_segments_have_a_plain_interval_and_a_note():
    found = HET.test(by_segment([2.0] * 3, [0.5] * 3, row={"control": [9.0] * 3}))
    row = found.rows[1]
    half = stats.norm.isf(0.025) * 0.5 / math.sqrt(3.0)
    assert (row.q, row.spread, row.finding) == (0.0, 0.0, "inconclusive")
    assert (row.pooled_lower, row.pooled_upper) == SAME((2.0 - half, 2.0 + half))
    assert [note.code for note in found.notes] == ["equal_segments"]


def test_a_lift_is_compared_as_a_ratio():
    """Halving and doubling are equally far from no change."""
    row, _ = asked(by_segment(lifts=[1.0, -0.5], errors=[0.1, 0.1]), "lift")
    assert row.q == SAME(2.0 * (math.log(2.0) / 0.1) ** 2)
    assert row.pooled == SAME(0.0, abs=1e-12)


def test_the_answer_in_words_warns_only_when_nothing_was_found():
    differs = HET.test(by_segment([0.0, 9.0], [1.0, 1.0]))
    alike = HET.test(by_segment([0.0, 1.0], [1.0, 1.0]))
    assert (len(differs.summary), len(alike.summary)) == (1, 2)
    assert str(alike).startswith(alike.summary[0])


# Shrunk effects, against a sum over the spread done another way


def averaged(y, v, prior, what):
    """The mean of `what(spread)` over the spread's posterior, by adaptive quadrature."""
    y, v = np.array(y), np.array(v)

    def density(spread):
        w = 1.0 / (v + spread**2)
        centre = (w * y).sum() / w.sum()
        fit = 0.5 * (np.log(w).sum() - math.log(w.sum()) - (w * (y - centre) ** 2).sum())
        return math.exp(fit - 0.5 * (spread / prior) ** 2)

    def mean(function):
        return integrate.quad(function, 0.0, 12.0 * prior, epsabs=0.0, epsrel=1e-10, limit=400)[0]

    return mean(lambda one: density(one) * what(one)) / mean(density)


def given_spread(y, v, k, spread):
    """Morris's mean, variance and weight of segment k."""
    w = 1.0 / (np.array(v) + spread**2)
    centre, keep = (w * y).sum() / w.sum(), spread**2 / (v[k] + spread**2)
    return centre + keep * (y[k] - centre), keep * v[k] + (1.0 - keep) ** 2 / w.sum(), keep


SETS = [
    ([0.20, 0.10, -0.02, 0.05, 0.12], [0.05, 0.04, 0.06, 0.03, 0.08], 0.3),
    ([1.0, 2.5], [0.5, 1.5], 2.0),
    ([0.0, 0.0, 0.1], [0.2, 0.01, 0.1], 0.05),
]


@pytest.mark.parametrize(("y", "errors", "prior"), SETS)
def test_shrunk_effects_are_averages_over_the_spread(y, errors, prior):
    v = [one**2 for one in errors]
    _, segments = asked(by_segment(y, errors), prior_spread={"diff": prior})
    for k, one in enumerate(segments):
        mean = averaged(y, v, prior, lambda s, k=k: given_spread(y, v, k, s)[0])
        square = averaged(
            y, v, prior, lambda s, k=k: sum(np.array(given_spread(y, v, k, s))[:2] ** [2, 1])
        )
        half = stats.norm.isf(0.025) * math.sqrt(square - mean**2)
        assert one.weight == SAME(averaged(y, v, prior, lambda s, k=k: given_spread(y, v, k, s)[2]))
        assert (one.shrunk, one.shrunk_lower) == SAME((mean, mean - half), rel=1e-6, abs=1e-9)
        assert one.shrunk_upper == SAME(mean + half, rel=1e-6, abs=1e-9)


@pytest.mark.parametrize(("y", "errors", "prior"), SETS)
def test_neither_order_nor_unit_nor_offset_matters(y, errors, prior):
    row, segments = asked(by_segment(y, errors), prior_spread={"diff": prior})
    back, reversed_ = asked(by_segment(y[::-1], errors[::-1]), prior_spread={"diff": prior})
    assert (back.q, back.pooled) == SAME((row.q, row.pooled), abs=1e-12)
    assert [one.shrunk for one in reversed_[::-1]] == SAME([one.shrunk for one in segments])
    unit = 1e6
    row_, scaled = asked(
        by_segment([unit * (one + 1e3) for one in y], [unit * one for one in errors]),
        prior_spread={"diff": unit * prior},
    )
    assert row_.q == SAME(row.q, rel=1e-8, abs=1e-8)
    assert row_.pooled == SAME(unit * (row.pooled + 1e3))
    assert [one.weight for one in scaled] == SAME([one.weight for one in segments])
    assert [one.shrunk / unit - 1e3 for one in scaled] == SAME(
        [one.shrunk for one in segments], abs=1e-7
    )


def shared_given_spread(v, shared, k, spread):
    """Segment k's shared error at a spread: its own part, and the others' share of it (§4)."""
    v, shared = np.array(v), np.array(shared)
    u = 1.0 / (v + spread**2)
    keep = spread**2 / (v[k] + spread**2)
    return keep * shared[k] + (1.0 - keep) * (u / u.sum()) @ shared


def test_a_pooled_effect_holds_the_error_its_segments_share():
    diffs, errors, users = [1.0, 2.0, 4.0], [0.5, 0.5, 0.5], [0.3, 0.3, 0.3]
    shared = math.sqrt(0.5**2 - 0.3**2)  # 0.4 for every segment
    row, _ = asked(by_segment(diffs, errors, row={"_users_diff_se": users}))
    plain, _ = asked(by_segment(diffs, users))  # compared by the users' errors, as today
    assert (row.q, row.p_value) == SAME((plain.q, plain.p_value))
    half = (plain.pooled_upper - plain.pooled_lower) / 2
    z = stats.norm.isf(0.025)  # the rows have no df, so the shared error is Normal
    assert (row.pooled_upper - row.pooled_lower) / 2 == SAME(math.hypot(half, z * shared), rel=1e-9)


def test_a_pooled_lift_holds_the_log_error_its_segments_share():
    logs, users = [0.2, 0.5, 0.8], [0.1, 0.1, 0.1]
    shared = math.sqrt(0.3**2 - 0.1**2)  # the own log errors are 0.3
    lifts = np.expm1(logs).tolist()
    row, _ = asked(
        by_segment(lifts=lifts, errors=[0.3] * 3, row={"_users_log_lift_se": users}), "lift"
    )
    plain, _ = asked(by_segment(lifts=lifts, errors=users), "lift")
    half = (math.log1p(plain.pooled_upper) - math.log1p(plain.pooled_lower)) / 2  # log scale
    z = stats.norm.isf(0.025)  # the rows have no df, so the shared error is Normal
    row_half = (math.log1p(row.pooled_upper) - math.log1p(row.pooled_lower)) / 2
    assert row_half == SAME(math.hypot(half, z * shared), rel=1e-9)


def test_a_pooled_effect_takes_the_shared_error_by_the_least_index_df_of_its_rows():
    diffs, errors, users = [1.0, 2.0, 4.0], [0.5, 0.5, 0.5], [0.3, 0.3, 0.3]
    shared = math.sqrt(0.5**2 - 0.3**2)  # 0.4 for every segment
    frame = {"_users_diff_se": users, "_shared_df": [12.0, 9.0, 20.0]}
    row, _ = asked(by_segment(diffs, errors, row=frame))
    plain, _ = asked(by_segment(diffs, users))
    half = (plain.pooled_upper - plain.pooled_lower) / 2
    t = stats.t.isf(0.025, 9)  # the least of 12, 9 and 20
    assert (row.pooled_upper - row.pooled_lower) / 2 == SAME(math.hypot(half, t * shared), rel=1e-9)


def test_a_pooled_effect_of_a_few_past_users_takes_the_index_t_on_its_residual_df():
    rng = np.random.default_rng(3)
    names = ("s1", "s2", "s3")
    past = pl.DataFrame({name: rng.gamma(2.0, 1.0, 30) for name in names})
    later = past["s1"] + 2 * past["s2"] - past["s3"] + rng.normal(0.0, 3.0, 30)
    index = incr.surrogate.fit(past.with_columns(later=later), outcome="later", short_term=names)
    base = pl.DataFrame(
        {"arm": np.tile(["c", "t"], 150), **{name: rng.gamma(2.0, 1.0, 300) for name in names}}
    )
    # Three copies of the same users, so the segments agree and the pooled error is closed form.
    users = pl.concat([base.with_columns(place=pl.lit(place)) for place in ("a", "b", "c")])
    result = incr.analyze(
        users, arm="arm", control="c", by="place", metrics=[incr.long_term(index)]
    )
    row, _ = asked(result)
    segment = next(one for one in result.rows if one.segment == "a")
    users_se = segment.extra["_users_diff_se"]
    shared = math.sqrt(segment.diff_se**2 - users_se**2)
    assert segment.extra["_shared_df"] == index.units - len(names) - 1 == 26
    half = math.hypot(
        stats.norm.isf(0.025) * users_se / math.sqrt(3), stats.t.isf(0.025, 26) * shared
    )
    assert (row.pooled_upper - row.pooled_lower) / 2 == SAME(half, rel=1e-9)


@pytest.mark.parametrize(("y", "errors", "prior"), SETS)
def test_shrunk_effects_hold_the_shared_error(y, errors, prior):
    users = [0.6 * one for one in errors]
    shared = np.sqrt(np.square(errors) - np.square(users))
    _, segments = asked(
        by_segment(y, errors, row={"_users_diff_se": users}), prior_spread={"diff": prior}
    )
    found = pool.shrink(np.array(y), np.square(users), prior, shared=shared)
    z = stats.norm.isf(0.025)
    for k, one in enumerate(segments):
        width = 2 * z * math.hypot(math.sqrt(found.variances[k]), found.shared[k])
        assert one.shrunk_upper - one.shrunk_lower == SAME(width, rel=1e-6, abs=1e-9)


def test_each_shrunk_shared_error_is_the_root_mean_square_over_the_spread():
    # The shared error of a shrunken effect averages h_k² over tau, so it is not the mean of h_k.
    y, v = np.array([0.0, 0.5, 1.5]), np.array([0.04, 0.25, 0.09])
    shared, prior = np.array([0.0, 0.8, 0.1]), 0.3

    expected = [
        math.sqrt(averaged(y, v, prior, lambda s, k=k: shared_given_spread(v, shared, k, s) ** 2))
        for k in range(3)
    ]
    found = pool.shrink(y, v, prior, shared=shared)
    assert found.shared == SAME(expected, rel=1e-6)


def test_a_heavily_shrunk_segment_takes_the_mean_shared_error():
    # Equal errors and a tiny spread: each effect is the mean, so each carries the mean shared error.
    y, v = np.array([0.1, 0.3, 0.6]), np.full(3, 0.04)
    found = pool.shrink(y, v, 1e-4, shared=np.array([0.0, 1.0, 0.0]))
    assert found.shared == SAME(np.full(3, 1 / 3), abs=1e-3)


def test_a_chance_holds_the_shared_error_and_no_unit_matters():
    y, v, shared = (
        np.array([0.1, 0.3, 0.6]),
        np.array([0.04, 0.05, 0.03]),
        np.array([0.2, 0.2, 0.2]),
    )
    plain = pool.shrink(y, v, 0.3, at=0.2)
    assert pool.shrink(y, v, 0.3, at=0.2, shared=np.zeros(3)).chance == SAME(plain.chance)
    held = pool.shrink(y, v, 0.3, at=0.2, shared=shared)
    assert np.all(np.abs(held.chance - 0.5) < np.abs(plain.chance - 0.5))  # nearer to a coin
    scaled = pool.shrink(1e3 * y, 1e6 * v, 300.0, at=200.0, shared=1e3 * shared)
    assert scaled.chance == SAME(held.chance, rel=1e-9)
    assert pool.shrink(y, v, 0.3, at=0.2, shared=np.full(3, 1e6)).chance == SAME(0.5, abs=1e-5)


def test_effects_are_taken_to_vary_by_0_3_unless_told():
    result = by_segment(lifts=SETS[0][0], errors=SETS[0][1])
    own = HET.test(result, prior_spread={"lift": 0.3})
    assert HET.test(result) == HET.test(result, prior_spread=0.3) == own
    assert HET.rollout(result) == HET.rollout(result, prior_spread=0.3)


def test_segments_far_beyond_the_prior_keep_their_own_estimates():
    """A narrow spike far out in the prior's tail: the spread must be found there."""
    _, segments = asked(
        by_segment([5e5, -4e5, -2e5], [0.01, 7.0, 0.03]), prior_spread={"diff": 0.3}
    )
    assert [one.weight for one in segments] == SAME([1.0] * 3, abs=1e-3)
    assert segments[0].shrunk == SAME(5e5)


def test_a_spread_that_takes_many_steps_to_average_is_averaged():
    result = by_segment([4.068, -3.68], [0.0085, 0.4462])
    _, segments = asked(result, prior_spread={"diff": 0.0234})
    assert [one.reason for one in segments] == [None, None]
    assert segments[0].shrunk == SAME(4.068, abs=0.01)
    assert -3.68 < segments[1].shrunk < 4.068


def test_what_cannot_be_averaged_leaves_the_test_standing():
    row, segments = asked(by_segment([1e152, -1e152, 0.0], [1.0] * 3), prior_spread={"diff": 1.0})
    assert {one.reason for one in segments} == {"not_integrated"}
    assert row.pooled == SAME(0.0, abs=1e140)


def shown(one):
    return one.shrunk, one.shrunk_lower, one.shrunk_upper


def test_a_difference_is_shrunk_by_a_share_of_controls_mean():
    """So it does not depend on the unit, and segments that clearly differ stay apart."""
    dollars = {"control": [150.0, 250.0], "n_control": [300, 100]}  # a mean of 175
    result = by_segment([20.0, 0.0], [2.0, 2.0], row=dollars)
    _, (found, _) = asked(result)
    _, (told, _) = asked(result, prior_spread={"diff": 0.3 * 175.0})
    assert shown(found) == SAME(shown(told)) and found.shrunk > 19.0
    hundreds = {"control": [-1.5, -2.5], "n_control": [300, 100]}  # below zero is as good a scale
    _, (scaled, _) = asked(by_segment([0.2, 0.0], [0.02, 0.02], row=hundreds))
    assert [100.0 * one for one in shown(scaled)] == SAME(shown(found))
    _, (narrow, _) = asked(result, prior_spread=0.01)
    _, (told, _) = asked(result, prior_spread={"diff": 1.75})
    assert shown(narrow) == SAME(shown(told))


@pytest.mark.parametrize(
    "control", [None, [0.0, 0.0], [2.0, 2.0], [100.0, -60.0], [100.0, None]], ids=str
)
def test_a_mean_at_or_near_zero_is_no_scale(control):
    """Near: within two errors, or by segments above and below zero that cancel."""
    result = by_segment([20.0, 0.0], [2.0, 2.0], row={"control": control} if control else None)
    found = HET.test(result)
    diffs = [one for one in found.segments if one.scale == "diff"]
    assert {(one.shrunk, one.reason) for one in diffs} == {(None, "no_scale")}
    (note,) = (note for note in found.notes if note.code == "no_scale")
    assert "prior_spread={'diff': " in note.message
    assert found.rows[1].finding == "differs"
    own = HET.test(result, prior_spread={"diff": 60.0})
    assert own.segments[2].shrunk is not None and not own.notes


def test_two_segments_pool_to_a_point_without_an_interval():
    two, _ = asked(by_segment([1.0, 2.0], [1.0, 1.0]))
    assert (two.pooled, two.pooled_lower, two.pooled_upper) == (1.5, None, None)
    assert two.reason == "interval_needs_three_segments"
    three, _ = asked(by_segment([1.0, 2.0, 3.0], [1.0] * 3))
    assert three.reason is None and three.pooled_lower is not None


@pytest.mark.parametrize("apart", [0.1, 0.001])
def test_a_pooled_interval_may_be_narrower_than_known_errors_give(apart):
    """Q = 0.02 on 2 degrees of freedom: Hartung and Knapp's variance is 0.01 / 3, with no floor."""
    row, _ = asked(by_segment([1.0 - apart, 1.0, 1.0 + apart], [1.0] * 3))
    half = stats.t.isf(0.025, 2) * apart / math.sqrt(3.0)
    assert row.q == SAME(2.0 * apart**2)
    assert (row.pooled_lower, row.pooled_upper) == SAME((1.0 - half, 1.0 + half))


def test_the_level_is_the_results_own_unless_given():
    """Q = 2.0 has p = 0.157."""
    result = by_segment(lifts=np.expm1([0.0, 0.2]).tolist(), errors=[0.1, 0.1], alpha=0.2)
    row, segments = asked(result, "lift")
    assert (row.finding, row.confidence) == ("differs", 0.8)
    assert asked(result, "lift", alpha=0.05)[0].finding == "inconclusive"
    # The ends of an interval lie z standard deviations from the middle, on the log scale.
    wide = asked(result, "lift", alpha=0.05)[1][0]
    halves = [math.log1p(one.shrunk_upper) - math.log1p(one.shrunk) for one in (segments[0], wide)]
    z = stats.norm.isf([0.1, 0.025])
    assert halves[0] / halves[1] == SAME(z[0] / z[1])
    assert HET.contrast(result, "a", "b") == HET.contrast(result, "a", "b", alpha=0.2)
    assert HET.contrast(result, "a", "b").confidence == 0.8


def test_two_levels_side_by_side_are_labelled():
    for own, codes in ((0.9, ["two_levels"]), (0.95, [])):
        levels = {"confidence": [own] * 2}
        found = HET.test(by_segment(lifts=[0.1, 0.2], errors=[0.1, 0.1], row=levels))
        assert {one.confidence for one in found.segments} == {own}
        assert [note.code for note in found.notes] == codes
        assert "confidence" in found.to_frame("segments", backend="polars").columns


def test_small_segments_are_cautioned_about_wherever_they_are_used():
    few = USERS.filter((pl.col("place") != "y") | (pl.int_range(pl.len()).over("place") < 90))
    result = analyzed(few, metrics=METRICS[:1])
    (theirs,) = (note for note in result.notes if note.code == "small_segments")
    for found in (HET.test(result), HET.rollout(result)):
        (note,) = (note for note in found.notes if note.code == "small_segments")
        assert (note.metric, note.details) == ("spend", theirs.details)
        assert note.message in str(found)
    assert [*HET.contrast(result, "x", "y").notes[0].details["units"]] == ["y"]
    assert HET.contrast(result, "x", "z").notes == ()


def test_an_end_that_no_number_holds_costs_only_its_own_row():
    """At this level t on 2 degrees of freedom puts the pooled lift's upper end past the floats."""
    y, z = [0.0, 0.2, 0.9], {"metric": "z"}
    fine = by_segment(lifts=[0.10, 0.11, 0.12], errors=[1e-4] * 3, alpha=1e-9)
    wide = [replace(row, **z) for row in by_segment(lifts=y, errors=[0.1] * 3).rows]
    both = replace(fine, rows=(*fine.rows, *wide))
    rows = {row.metric: row for row in HET.test(both).rows if row.scale == "lift"}
    assert rows["z"].reason == "not_representable"
    assert (rows["z"].pooled_lower, rows["z"].pooled_upper) == (None, None)
    assert rows["z"].p_value is not None and rows["z"].pooled is not None
    assert rows["y"] == HET.test(fine).rows[0] and rows["y"].reason is None


@pytest.mark.parametrize("size", [1e-300, 1e-160, 1e160, 1e300])
def test_estimates_whose_squares_no_number_holds_are_given_no_test(size):
    row, segments = asked(by_segment([size, 2.0 * size], [0.1 * size] * 2))
    assert (row.finding, row.segments, row.p_value) == ("unavailable", 0, None)
    assert {one.reason for one in segments} == {"not_representable"}


def test_one_segment_with_nearly_all_the_weight_leaves_the_spread_right():
    """With two segments spread^2 is (y1 - y2)^2 / 2 less the mean of their variances."""
    for error in (1e-3, 1e-9, 1e-12):
        row, _ = asked(by_segment([5.0, 1.0], [error, 1.0]))
        assert row.spread == SAME(math.sqrt(8.0 - (1.0 + error**2) / 2.0), rel=1e-9)


@pytest.mark.parametrize("size", [1e-150, 1e150])
def test_estimates_whose_squares_are_numbers_are_tested_as_any_other(size):
    """Q = 42, and spread^2 = (42 - 2) / (27 - 9) in this unit."""
    y = [size, 2.0 * size, 4.0 * size]
    row, segments = asked(by_segment(y, [size / 3.0] * 3), prior_spread={"diff": size})
    assert (row.q, row.spread / size) == SAME((42.0, math.sqrt(20.0) / 3.0))
    _, plain = asked(by_segment([1.0, 2.0, 4.0], [1.0 / 3.0] * 3), prior_spread={"diff": 1.0})
    assert [one.shrunk / size for one in segments] == SAME([one.shrunk for one in plain])


def test_estimates_too_far_apart_for_a_number_are_given_no_test():
    for size, error in ((1e140, 1e-100), (1e100, 1e-60)):  # the mean has none; only Q has none
        result = by_segment([size, -size, 0.0], [error] * 3)
        row, _ = asked(result, prior_spread={"diff": 1.0})
        assert (row.finding, row.reason) == ("unavailable", "not_representable")


def test_a_label_does_not_break_a_line_or_vanish():
    result = by_segment(lifts=[0.1, 0.3, 0.2], errors=[0.01] * 3)
    odd = ["new\nline", "", "plain"]
    result = replace(
        result,
        rows=tuple(
            replace(row, arm="", segment=s) for row, s in zip(result.rows, odd, strict=True)
        ),
    )
    text = str(HET.rollout(result))
    assert text.startswith("y, '': ")
    assert "'new\\nline' (chance 99%), '' (chance 99%), plain (chance 99%)" in text
    assert len(text.splitlines()) == 9  # words, one row and three segments, with their headings
    assert "\n" not in str(HET.contrast(result, "new\nline", ""))
    assert [one.segment for one in HET.rollout(result).segments] == odd


# Whole clusters

SHOP = np.arange(2400) % 120  # 60 in each arm
SHOPS = pl.DataFrame(
    {
        "arm": np.where(SHOP % 2, "t", "c"),
        "shop": SHOP,
        "spend": 20.0 + SHOP % 7 + np.arange(2400) % 11 + 3.0 * (SHOP % 4 == 1),
        "town": np.where(SHOP % 4 < 2, "x", "y"),
        "device": np.where(np.arange(2400) % 240 < 120, "x", "y"),  # each shop has both
    }
)


def of_shops(data=SHOPS, **options):
    given = {"by": "town", "design": incr.Randomized(cluster="shop"), "metrics": METRICS[:1]}
    return analyzed(data, **(given | options))


def test_segments_that_share_no_cluster_are_compared_on_their_differences():
    result = of_shops()
    x, y = result.rows
    apart, variance = x.diff - y.diff, x.diff_se**2 + y.diff_se**2
    row, _ = asked(result)
    assert row.q == SAME(apart**2 / variance)
    found = HET.contrast(result, "x", "y", scale="diff")
    half = stats.norm.isf(0.025) * math.sqrt(variance)
    assert (found.effect, found.effect_upper) == SAME((apart, apart + half))
    free = HET.rollout(result).rows[0]
    assert (free.scale, free.verdict) == ("diff", "gains")


def test_few_clusters_are_cautioned_about():
    result = of_shops(SHOPS.filter(pl.col("shop") < 60))
    (theirs,) = (note for note in result.notes if note.code == "few_clusters")
    (note,) = (note for note in HET.test(result).notes if note.code == "few_clusters")
    assert note.details == theirs.details


def spanning_and_missing():
    """Shops 0 and 1 count twice, and shops 2 and 3 not at all: the sums are right by accident."""
    twice = pl.col("shop").is_in([0, 1]) & (pl.int_range(pl.len()) < 1200)
    return SHOPS.with_columns(
        town=pl.when(twice).then(pl.lit("y")).otherwise("town"),
        spend=pl.when(pl.col("shop").is_in([2, 3])).then(None).otherwise("spend"),
    )


@pytest.mark.parametrize(
    "result",
    [
        lambda: of_shops(by="device"),
        lambda: of_shops(
            spanning_and_missing(), metrics=[incr.mean("spend", better="higher", missing="skip")]
        ),
        # Two shops of a third town: their segment has no estimate, and so no count.
        lambda: of_shops(
            SHOPS.with_columns(town=pl.when(pl.col("shop") < 2).then(pl.lit("z")).otherwise("town"))
        ),
    ],
    ids=["spanning", "missing", "too few in one"],
)
def test_segments_that_may_share_a_cluster_are_not_compared(result):
    found = result()
    for ask in (HET.test, HET.rollout, lambda one: HET.contrast(one, "x", "y")):
        with pytest.raises(incr.Unsupported) as refused:
            ask(found)
        assert (refused.value.code, refused.value.field) == ("unsupported", "by")


# Which segments take part


def test_lost_segments_are_counted_by_what_lost_them():
    found = HET.test(analyzed())
    rows = {(row.metric, row.scale): row for row in found.rows}
    # "lone" has one unit in each arm. Nobody bought in z under treatment: no lift, but a diff.
    assert [
        (row.segments, row.lost_to_counts, row.lost_to_outcomes, row.reason)
        for row in map(rows.get, [("spend", "lift"), ("bought", "lift"), ("bought", "diff")])
    ] == [
        (3, 1, 0, None),
        (2, 0, 2, "lost_to_outcomes"),
        (3, 0, 1, "lost_to_outcomes"),
    ]
    assert rows["bought", "lift"].spread is None and rows["bought", "lift"].q is not None
    reasons = {one.segment: one.reason for one in found.segments if one.metric == "spend"}
    assert reasons == {"lone": "too_few_units", "x": None, "y": None, "z": None}


def test_a_segment_without_one_of_the_arms_is_lost_to_counts():
    lone = USERS.filter(~((pl.col("place") == "lone") & (pl.col("arm") == "t")))
    row = HET.test(analyzed(lone, metrics=METRICS[:1])).rows[0]
    assert (row.segments, row.lost_to_counts, row.lost_to_outcomes) == (3, 1, 0)
    assert row.spread is not None


def test_a_segments_own_effect_is_the_results():
    result = analyzed()
    for one in HET.test(result).segments:
        row = result.row(metric=one.metric, segment=one.segment)
        ends = (getattr(row, f"{one.scale}{end}") for end in ("", "_lower", "_upper"))
        assert (one.effect, one.effect_lower, one.effect_upper) == tuple(ends)


def bought(n, *hits):
    """Two segments of two arms of n units, with this many who bought in each."""
    return pl.DataFrame(
        {
            "arm": np.tile(np.repeat(["c", "t"], n), 2),
            "place": np.repeat(["x", "y"], 2 * n),
            "bought": np.concatenate([np.arange(n) < one for one in hits]),
        }
    )


def test_a_segment_of_small_counts_has_the_error_of_large_ones():
    found = HET.test(analyzed(bought(100, 20, 30, 40, 25), metrics=METRICS[1:])).rows[0]
    apart = math.log(30 / 20) - math.log(25 / 40)
    variance = 1 / 30 + 1 / 20 + 1 / 25 + 1 / 40 - 4 / 100
    assert found.q == SAME(apart**2 / variance)


def test_segments_of_a_long_term_metric_are_compared_without_the_weights_shared_error():
    noise = pl.Series(np.random.default_rng(5).normal(0.0, 30.0, N))
    past = USERS.with_columns(later=2 * pl.col("spend") + noise)
    index = incr.surrogate.fit(past, outcome="later", short_term=["spend"])
    wide = replace(index, covariance=tuple(map(tuple, 400 * np.array(index.covariance))))
    users = USERS.with_columns(  # one segment in which nobody differs
        spend=pl.when(pl.col("place") == "y").then(5.0).otherwise("spend")
    )
    long_term = analyzed(users, metrics=[incr.long_term(wide)])
    scored = analyzed(wide.score(users), metrics=[incr.mean("later_index")])
    wider, own = (
        next(row.diff_se for row in result.rows if row.segment == "x")
        for result in (long_term, scored)
    )
    assert wider > 2 * own

    found, expected = HET.test(long_term), HET.test(scored)

    assert [row.q for row in found.rows] == SAME([row.q for row in expected.rows], rel=1e-9)
    lost = [(row.lost_to_counts, row.lost_to_outcomes) for row in expected.rows]
    assert [(row.lost_to_counts, row.lost_to_outcomes) for row in found.rows] == lost
    reasons = [one.reason for one in expected.segments]
    assert [one.reason for one in found.segments] == reasons
    pair = HET.contrast(long_term, "x", "z", scale="diff")
    for answer in (found, pair):
        assert [note.code for note in answer.notes].count("weights_error_left_out") == 1
    same = by_segment([1.0, 2.0, 4.0], [0.5] * 3, row={"_users_diff_se": [0.3] * 3})
    assert "weights_error_left_out" in [note.code for note in HET.test(same).notes]
    rolled = HET.rollout(same, prior_spread={"diff": 0.3})
    assert "weights_error_left_out" not in [note.code for note in rolled.notes]
    known = incr.long_term(incr.surrogate.scored("spend", outcome="later"))
    for answer in (expected, HET.test(analyzed(users, metrics=[known]))):
        codes = [note.code for note in answer.notes]
        assert "weights_error_left_out" not in codes
        assert "shared_error_unknown" not in codes


def test_a_frame_of_an_index_says_the_shared_error_is_unknown():
    noise = pl.Series(np.random.default_rng(5).normal(0.0, 30.0, N))
    past = USERS.with_columns(later=2 * pl.col("spend") + noise)
    index = incr.surrogate.fit(past, outcome="later", short_term=["spend"])
    wide = replace(index, covariance=tuple(map(tuple, 400 * np.array(index.covariance))))
    result = analyzed(USERS, metrics=[incr.long_term(wide, better="higher")])
    frame = result.to_frame(detail="full", backend="polars").with_columns(better=pl.lit("higher"))
    for answer in (HET.test(frame), HET.rollout(frame)):
        assert "shared_error_unknown" in [note.code for note in answer.notes]
    for answer in (HET.test(result), HET.rollout(result)):
        assert "shared_error_unknown" not in [note.code for note in answer.notes]
    contrast = HET.contrast(frame, "x", "y", scale="diff")
    assert "shared_error_unknown" not in [note.code for note in contrast.notes]


def test_too_few_segments_is_a_row_and_no_refusal():
    row, (one,) = asked(by_segment([1.0], [0.5]))
    assert (row.finding, row.reason, row.q) == ("unavailable", "too_few_segments", None)
    assert (one.effect, one.shrunk, one.reason) == (1.0, None, "too_few_segments")
    found = HET.rollout(by_segment(lifts=[0.5], errors=[0.1]))
    assert (found.rows[0].verdict, found.rows[0].reason) == ("not_evaluated", "too_few_segments")
    assert (found.segments[0].chosen, found.segments[0].reason) == (None, "too_few_segments")


@pytest.mark.parametrize("library", [pl.DataFrame, pd.DataFrame, pa.table])
def test_frames_come_back_in_the_datas_own_library(library):
    data = library({name: USERS[name].to_list() for name in USERS.columns})
    result = analyzed(data)
    assert HET.test(result).rows == HET.test(analyzed()).rows
    for answer in (HET.test(result), HET.rollout(result)):
        for of, rows in (("rows", answer.rows), ("segments", answer.segments)):
            for detail in ("default", "full"):
                frame = answer.to_frame(of, detail=detail)
                assert type(frame) is type(data) and len(frame) == len(rows)


def test_a_saved_result_gives_the_same_answers(tmp_path):
    result = analyzed()
    result.save(tmp_path / "saved")
    again = incr.load(tmp_path / "saved")
    assert HET.test(again) == HET.test(result) and HET.rollout(again) == HET.rollout(result)


@pytest.mark.parametrize("library", [pl.DataFrame, pd.DataFrame, pa.table])
def test_a_table_of_estimates_is_answered_as_the_result_it_came_from(library):
    result = analyzed()
    full = result.to_frame(detail="full")
    better = {"better": ["higher"] * len(full)}
    table = library({name: full[name].to_list() for name in full.columns} | better)
    for answer in (HET.test, HET.rollout):
        assert answer(table) == replace(answer(result), backend=answer(table).backend)
    pair = {"metric": "spend", "scale": "diff"}
    assert HET.contrast(table, "x", "y", **pair) == HET.contrast(result, "x", "y", **pair)


def test_a_table_needs_no_more_than_segments_estimates_and_errors():
    table = pl.DataFrame({"segment": ["a", "b", "c"], "diff": [0.0, 3.0, 6.0], "diff_se": 1.0})
    lift, diff = HET.test(table).rows
    assert (lift.reason, diff.q, diff.metric, diff.arm) == (
        "too_few_segments",
        SAME(18),
        None,
        None,
    )
    assert HET.contrast(table, "b", "a", scale="diff").effect == 3.0
    rates = pl.DataFrame({"segment": ["a", "b"], "lift": [0.5, 0.4], "log_lift_se": [0.1, None]})
    assert [one.reason for one in HET.test(rates).segments[:2]] == ["too_few_segments", "no_error"]

    # The segments of one experiment stay segments beside its name.
    assert HET.test(table.with_columns(experiment=pl.lit("e"))) == HET.test(table)
    past = table.rename({"segment": "experiment"})
    said = HET.test(past)
    assert [row.q for row in said.rows] == [row.q for row in HET.test(table).rows]
    assert "experiments" in str(said) and "segment" not in "\n".join(said.summary)
    # Small and equal ones, a row without an estimate, and too few to compare.
    # A small note counts them beyond 20, where it no longer lists them.
    names = [f"e{k}" for k in range(22)]
    small = pl.DataFrame({"experiment": names, "diff": [1.0] * 21 + [None], "diff_se": 1.0})
    small = small.with_columns(
        n_control=pl.lit(5), n_treatment=pl.lit(5), reason=pl.lit("no_units")
    )
    for found in (HET.test(small), HET.test(past.head(1))):
        words = "\n".join([*found.summary, *(note.message for note in found.notes)])
        assert "experiments" in words and "segment" not in words
    diff = HET.test(small).rows[1]
    assert (diff.segments, diff.lost_to_counts) == (21, 1)
    for wrong in (past.select("experiment"), pl.concat([past, past])):
        with pytest.raises(incr.IncrementError) as refused:
            HET.test(wrong)
        assert "experiment" in refused.value.route and "segment" not in str(refused.value)


# Two segments


def test_a_contrast_is_the_ratio_of_the_two_changes():
    result = by_segment(lifts=[0.21, 0.10, 0.0], errors=[0.03, 0.04, 0.02])
    found = HET.contrast(result, "a", "b")
    half = stats.norm.isf(0.025) * 0.05
    assert (found.effect, found.scale) == (SAME(0.10), "lift")
    assert found.effect_lower == SAME(1.1 * math.exp(-half) - 1.0)
    assert HET.contrast(result, "b", "a").effect_upper == SAME(math.exp(half) / 1.1 - 1.0)
    found = HET.contrast(by_segment([3.0, 1.0], [0.3, 0.4]), "a", "b", scale="diff", alpha=0.1)
    half = stats.norm.isf(0.05) * 0.5
    assert (found.effect, found.effect_lower) == SAME((2.0, 2.0 - half))


def test_a_contrast_says_whether_the_segments_differ():
    result = by_segment([3.0, 1.0, 1.1], [0.3, 0.3, 0.3])
    said = {
        ("a", "b"): "higher in a than in b",
        ("b", "a"): "lower in b than in a",
        ("b", "c"): "not shown to differ",
    }
    for (one, other), words in said.items():
        assert words in str(HET.contrast(result, one, other, scale="diff"))


def test_a_contrast_of_conversions_takes_its_error_from_the_counts():
    found = HET.contrast(analyzed(), "x", "y", metric="bought")
    counts = USERS.group_by("place", "arm").agg(pl.col("bought").sum(), n=pl.len())
    k, n = ({row[:2]: row[at] for row in counts.iter_rows()} for at in (2, 3))
    rate = {cell: k[cell] / n[cell] for cell in k if cell[0] in ("x", "y")}
    lift = {place: rate[place, "t"] / rate[place, "c"] for place in ("x", "y")}
    half = stats.norm.isf(0.025) * math.sqrt(sum(1.0 / k[one] - 1.0 / n[one] for one in rate))
    apart = lift["x"] / lift["y"]
    assert (found.effect, found.effect_lower, found.effect_upper) == SAME(
        (apart - 1.0, apart * math.exp(-half) - 1.0, apart * math.exp(half) - 1.0)
    )
    apart = rate["x", "t"] - rate["x", "c"] - rate["y", "t"] + rate["y", "c"]
    assert HET.contrast(analyzed(), "x", "y", metric="bought", scale="diff").effect == SAME(apart)


def test_segments_may_have_the_names_of_the_arms():
    named = USERS.with_columns(place=pl.col("place").replace({"x": "t", "y": "c"}))
    found = HET.contrast(analyzed(named), "t", "c", metric="spend")
    assert found.effect == HET.contrast(analyzed(), "x", "y", metric="spend").effect


def test_a_contrast_is_of_the_arm_asked_for():
    three = USERS.with_columns(arm=pl.Series(np.array(["c", "t", "b"])[np.arange(N) % 3]))
    result = analyzed(three, metrics=METRICS[:1])
    for arm in ("t", "b"):
        one, other = (1.0 + result.row(arm=arm, segment=place).lift for place in "xy")
        found = HET.contrast(result, "x", "y", arm=arm)
        assert (found.arm, found.effect) == (arm, SAME(one / other - 1.0))


def test_uptake_is_named_by_its_estimand_alone():
    """It belongs to no metric."""
    result = by_segment([3.0, 1.0], [0.3, 0.4])
    itt = [replace(row, estimand="itt") for row in result.rows]
    uptake = [replace(row, metric=None, estimand="uptake", diff=2.0 * row.diff) for row in itt]
    result = replace(result, rows=(*uptake, *itt))
    found = HET.contrast(result, "a", "b", estimand="uptake", scale="diff")
    assert (found.metric, found.effect) == (None, SAME(4.0))
    assert HET.contrast(result, "a", "b", metric="y", scale="diff").effect == SAME(2.0)


def test_large_counts_have_an_error_also_where_the_exact_test_gave_the_p_value():
    result = analyzed(bought(8000, 3200, 3520, 3200, 3360), metrics=METRICS[1:])
    assert {row.method for row in result.rows} == {"exact"}
    assert HET.contrast(result, "x", "y").effect == SAME(3520 / 3360 - 1.0)


# Rolling out


@pytest.mark.parametrize(("y", "errors", "prior"), SETS)
def test_the_value_has_the_luck_of_choosing_taken_out(y, errors, prior):
    v, least = [one**2 for one in errors], 0.04
    found = HET.rollout(
        by_segment(lifts=np.expm1(y).tolist(), errors=errors),
        cost_lift=math.expm1(least),
        prior_spread=prior,
    ).rows[0]

    def luck(spread):
        parts = [given_spread(y, v, k, spread)[:2] for k in range(len(y))]
        return sum(
            v[k] * stats.norm.pdf(least, mean, math.sqrt(v[k] + var))
            for k, (mean, var) in enumerate(parts)
        )

    bias = averaged(y, v, prior, luck)
    plain = sum(one - least for one in y if one > least)
    assert found.above_cost == sum(one > least for one in y)
    assert (found.selection_bias, found.value_uncorrected) == SAME((bias, plain), rel=1e-6)
    assert found.value == SAME(plain - bias, rel=1e-6)
    assert (found.verdict == "no_gain") == (plain <= bias)


def test_a_cost_two_errors_above_the_segments_is_not_priced():
    result = by_segment(lifts=[0.0] * 4, errors=[0.1] * 4)
    below, at = (
        HET.rollout(result, cost_lift=math.expm1(0.2 * by)).rows[0] for by in (1 - 1e-9, 1 + 1e-9)
    )
    assert (below.verdict, below.value_uncorrected, below.bias_share) == ("no_gain", 0, None)
    assert (at.verdict, at.reason, at.value) == ("not_evaluated", "noise_dominated", None)


def test_the_chance_of_a_gain_by_segment():
    y, errors = [0.10, 0.02, -0.05], [0.03, 0.04, 0.05]
    v, least = [one**2 for one in errors], math.log1p(0.01)
    found = HET.rollout(by_segment(lifts=np.expm1(y).tolist(), errors=errors), cost_lift=0.01)

    def gains(spread, k):
        mean, var, _ = given_spread(y, v, k, spread)
        return stats.norm.sf(least, mean, math.sqrt(var))

    chances = [averaged(y, v, 0.3, lambda s, k=k: gains(s, k)) for k in range(3)]
    assert [one.chance for one in found.segments] == SAME(chances, rel=1e-6)


SHARED_CASE = {
    "y": [0.10, 0.02, -0.05],
    "users": [0.03, 0.04, 0.05],
    "own": [0.03, 0.09, 0.07],  # the shared errors are 0, 0.08 and 0.05
    "cost": 0.01,
    "prior": 0.3,
}


def _shared_case():
    case = SHARED_CASE
    y, users = np.array(case["y"]), np.array(case["users"])
    own = np.array(case["own"])
    v = users**2
    shared = np.sqrt(own**2 - v)
    result = by_segment(case["y"], case["own"], row={"_users_diff_se": case["users"]})
    return y, v, shared, result


def test_a_rollout_chance_holds_each_segments_shared_error():
    y, v, shared, result = _shared_case()
    cost, prior = SHARED_CASE["cost"], SHARED_CASE["prior"]
    found = HET.rollout(result, cost_diff=cost, prior_spread={"diff": prior})

    def gains(spread, k):
        mean, var, _ = given_spread(y, v, k, spread)
        share = shared_given_spread(v, shared, k, spread)
        return stats.norm.sf(cost, mean, math.hypot(math.sqrt(var), share))

    chances = [averaged(y, v, prior, lambda s, k=k: gains(s, k)) for k in range(3)]
    assert [one.chance for one in found.segments] == SAME(chances, rel=1e-6)


def test_a_rollout_selection_bias_holds_each_segments_shared_error():
    y, v, shared, result = _shared_case()
    cost, prior = SHARED_CASE["cost"], SHARED_CASE["prior"]
    found = HET.rollout(result, cost_diff=cost, prior_spread={"diff": prior}).rows[0]

    def luck(spread):
        total = 0.0
        for k in range(3):
            mean, var, _ = given_spread(y, v, k, spread)
            share = shared_given_spread(v, shared, k, spread)
            own = v[k] + shared[k] ** 2
            total += own * stats.norm.pdf(cost, mean, math.sqrt(own + var + share**2))
        return total

    assert found.reason is None
    assert found.selection_bias == SAME(averaged(y, v, prior, luck), rel=1e-6)


def test_a_rollout_offset_holds_the_shared_error_in_its_spread():
    y, v, shared, result = _shared_case()
    cost, prior = SHARED_CASE["cost"], SHARED_CASE["prior"]
    found = HET.rollout(result, cost_diff=cost, prior_spread={"diff": prior}).rows[0]

    def centre(spread):
        w = 1.0 / (v + spread**2)
        return (w @ y) / w.sum()

    expected = (cost - averaged(y, v, prior, centre)) / math.sqrt(np.mean(v + shared**2))
    assert found.offset == SAME(expected, rel=1e-6)


def test_a_rollout_claims_a_gain_only_where_it_is_all_but_certain():
    """By hand: segments this far apart are each judged by their own estimate alone."""
    z = stats.norm.isf(0.05)
    errors_above = [700.0, z + 0.02, z - 0.02, 1.0, -700.0]
    lifts = np.expm1(1e-3 * np.array(errors_above)).tolist()
    found = HET.rollout(by_segment(lifts=lifts, errors=[1e-3] * 5))
    (said,) = found.summary
    assert found.rows[0].verdict == "gains"
    assert "gains in a (chance 99%), b (chance 95%); expected to gain in c (chance 94%)" in said
    assert "d (chance 84%), not certain enough to act on" in said
    assert " e " not in said  # it is not chosen
    found = HET.rollout(by_segment(lifts=[0.02, -0.01], errors=[0.02, 0.02]))
    assert found.rows[0].verdict == "expected_gain" and found.segments[0].chance < 0.9
    assert "expected to gain in a (chance " in found.summary[0]
    assert found.summary[0].endswith("nothing here is certain enough to act on")


def test_a_segment_not_chosen_is_not_named_whatever_its_chance():
    """The others say that it gains, its own estimate does not."""
    result = by_segment(lifts=[-0.01, 0.2, 0.2, 0.2], errors=[0.5, 0.01, 0.01, 0.01])
    found = HET.rollout(result)
    assert (found.segments[0].chosen, found.segments[0].chance > 0.5) == (False, True)
    assert " a " not in found.summary[0] and " b " in found.summary[0]


def test_a_segment_not_chosen_has_no_reason_and_a_tie_with_the_cost_is_not_chosen():
    result = by_segment(lifts=[0.25, 0.8, 0.0], errors=[0.1] * 3)
    found = HET.rollout(result, cost_lift=0.25)
    assert [one.chosen for one in found.segments] == [False, True, False]
    assert {one.reason for one in found.segments} == {None}


def test_the_offset_is_from_the_centre_of_the_posterior():
    y, errors = [0.0, 0.1, 0.3], [0.02, 0.1, 0.1]
    v = [one**2 for one in errors]

    def centre(spread):
        w = 1.0 / (np.array(v) + spread**2)
        return (w * y).sum() / w.sum()

    found = HET.rollout(by_segment(lifts=np.expm1(y).tolist(), errors=errors)).rows[0]
    assert found.offset == SAME(-averaged(y, v, 0.3, centre) / math.sqrt(np.mean(v)), rel=1e-6)


def test_uptake_is_left_out_of_a_rollout():
    result = by_segment(lifts=[0.1, 0.2], errors=[0.1, 0.1])
    itt = [replace(row, estimand="itt") for row in result.rows]
    uptake = [replace(row, metric=None, estimand="uptake") for row in result.rows]
    found = HET.rollout(replace(result, rows=(*uptake, *itt)))
    assert [row.estimand for row in found.rows] == ["itt"]


def test_a_cost_in_the_metrics_units_is_weighed_on_differences():
    """The same as in any other unit, and by a lift where all segments have the same control."""
    y, errors, control = [0.9, 0.4, -0.2], [0.1, 0.1, 0.1], [12.0] * 3
    found = HET.rollout(by_segment(y, errors, row={"control": control}), cost_diff=0.3)
    (row,), (a, b, c) = found.rows, found.segments
    assert (row.scale, row.cost, row.verdict) == ("diff", 0.3, "gains")
    assert ", cost 0.3 per unit (2.5% of control): gains in a (chance 99%)" in found.summary[0]
    assert row.value_uncorrected == SAME(0.6 + 0.1) and [a.effect, b.effect] == y[:2]
    own = HET.rollout(by_segment(y, errors), cost_diff=0.3, prior_spread={"diff": 3.6})
    assert (own.segments, own.rows[0].value) == (found.segments, SAME(row.value))
    cents = [[100.0 * one for one in given] for given in (y, errors, control)]
    scaled = HET.rollout(by_segment(*cents[:2], row={"control": cents[2]}), cost_diff=30.0)
    assert [one.chance for one in scaled.segments] == SAME([one.chance for one in (a, b, c)])
    assert scaled.rows[0].value == SAME(100.0 * row.value)
    lost = HET.rollout(by_segment(y, errors), cost_diff=0.3)
    assert (lost.rows[0].verdict, lost.rows[0].reason) == ("not_evaluated", "no_scale")
    assert [note.code for note in lost.notes] == ["no_scale"]


def test_a_segment_is_chosen_only_where_a_gain_is_as_good_as_certain():
    """What a program filters on: not every segment whose estimate is above the cost."""
    sure = HET.rollout(by_segment(lifts=[0.3, 0.02, -0.2], errors=[0.02, 0.1, 0.02]))
    assert [one.chosen for one in sure.segments] == [True, False, False]
    assert (sure.rows[0].verdict, sure.rows[0].chosen, sure.rows[0].above_cost) == ("gains", 1, 2)
    unsure = HET.rollout(by_segment(lifts=[0.02, -0.01], errors=[0.02, 0.02]))
    assert [one.chosen for one in unsure.segments] == [False, False]
    assert (unsure.rows[0].verdict, unsure.rows[0].chosen) == ("expected_gain", 0)
    far = HET.rollout(by_segment(lifts=[0.0] * 4, errors=[0.1] * 4), cost_lift=0.5)
    assert {(one.chosen, one.reason) for one in far.segments} == {(None, "noise_dominated")}


def test_a_cost_is_said_on_both_scales():
    result = by_segment(lifts=[0.3, 0.2], errors=[0.02] * 2, row={"control": [12.0, 12.0]})
    result = replace(result, rows=tuple(replace(r, diff=1.0, diff_se=0.1) for r in result.rows))
    assert (
        "y, t, cost 2.5% of control (0.3 per unit): "
        in HET.rollout(result, cost_lift=0.025).summary[0]
    )
    assert HET.rollout(result).summary[0].startswith("y, t: ")


def test_a_cost_goes_to_its_metric_and_a_lost_segment_is_not_chosen():
    found = HET.rollout(analyzed(), cost_lift={"spend": 0.05})
    assert [(row.metric, row.cost) for row in found.rows] == [("spend", 0.05), ("bought", 0.0)]
    chosen = {one.segment: one.chosen for one in found.segments if one.metric == "bought"}
    assert chosen["z"] is chosen["lone"] is None


# Sizing


MEAN = incr.Baseline.mean(10.0, 5.0)
HALVES = {"us": 0.5, "eu": 0.5}


def normal_power(lift, variance, level=0.05):
    away, beyond = math.log1p(lift) / math.sqrt(variance), stats.norm.isf(level / 2.0)
    return stats.norm.sf(beyond - away) + stats.norm.sf(beyond + away)


def test_a_pair_of_typed_baselines_is_sized_beside_a_long_term_metric():
    """It takes a lift alone, which the metric of the plan does not change."""
    pair = HET.Pair(MEAN, shares=HALVES)
    long_term = incr.long_term(incr.surrogate.scored("spend", outcome="later"))
    spec = incr.Spec(metrics=[long_term])
    plan, plain = incr.sample_size(pair, spec, lift=0.05), incr.sample_size(pair, lift=0.05)
    assert (plan.n_total, plan.power) == (plain.n_total, plain.power)


def test_a_pair_of_segments_is_sized_on_whole_cells():
    pair = HET.Pair({"us": MEAN, "eu": incr.Baseline.mean(10.0, 10.0)}, shares=HALVES)

    def by_hand(n):  # an odd unit goes to the first segment
        first, second = n - n // 2, n // 2
        return normal_power(0.10, 0.25 * 2 / first + 1.0 * 2 / second)

    plan = incr.sample_size(pair, lift=0.10)
    n = plan.n_treatment
    assert (plan.n_control, plan.power) == (n, SAME(by_hand(n)))
    assert by_hand(n) >= 0.8 > by_hand(n - 1)
    assert incr.power(pair, lift=0.10, n_control=101).power == SAME(by_hand(101))
    plan = incr.power(pair, lift=0.10, n_control=300, n_treatment=100)
    variance = (0.25 + 1.0) * (1 / 50 + 1 / 150)
    assert plan.power == SAME(normal_power(0.10, variance))
    either = incr.mde(pair, n_control=500)
    assert either.lift > 0.0 and either.power == SAME(0.8)
    found = incr.mde(pair, n_control=500, alternative="less")
    assert found.lift < 0.0 and found.power == SAME(0.8)
    assert (
        incr.power(pair, lift=found.lift * (1 - 1e-6), n_control=500, alternative="less").power
        < 0.8
    )


@pytest.mark.parametrize(
    ("baseline", "least"),
    [
        (MEAN, 4),
        (incr.Baseline.mean(10.0, 5.0, cluster_size=20.0, icc=0.1), 42),  # two clusters a cell
        (incr.Baseline.conversion(0.3), 4 * math.ceil(145 * stats.norm.isf(0.025) ** 4)),
        (incr.Baseline.conversion(0.3, rho=0.5), 4),
    ],
)
def test_a_segment_too_small_to_analyse_is_refused(baseline, least):
    pair = HET.Pair(baseline, shares=HALVES)
    assert incr.power(pair, lift=0.1, n_control=least).n_treatment == least
    with pytest.raises(incr.OutOfRange):
        incr.power(pair, lift=0.1, n_control=least - 1)
    assert incr.sample_size(pair, lift=1e6).n_control == least


@pytest.mark.slow
@pytest.mark.parametrize("spread", [0.0, 0.2])
def test_the_power_of_the_test_is_what_simulation_finds(spread):
    errors, draws = np.array([0.5, 0.6, 0.7]), 40_000
    truth = spread * RNG.standard_normal((draws, 3))
    y, w = truth + errors * RNG.standard_normal((draws, 3)), errors**-2.0
    q = (w * (y - (y @ w / w.sum())[:, None]) ** 2).sum(axis=1)
    rate = (q > stats.chi2.isf(0.1, 2)).mean()
    found = HET.test_power(errors.tolist(), spread=spread, alpha=0.1)
    assert found == SAME(rate, abs=0.01)


def test_the_power_of_the_test_for_two_segments_is_that_of_a_normal_test():
    for shift in (0.0, 1e9):
        found = HET.test_power([0.3, 0.4], diffs=[shift, shift + 1.25])
        assert found == SAME(normal_power(math.expm1(1.25), 0.25), rel=1e-6)
    lifts = HET.test_power([0.1, 0.2, 0.2], lifts=[0.1, 0.0, -0.1])
    logs = HET.test_power([0.1, 0.2, 0.2], diffs=[math.log(1.1), 0.0, math.log(0.9)])
    assert lifts == SAME(logs)
    assert HET.test_power([0.1] * 4, spread=0.2) == SAME(
        stats.chi2.sf(stats.chi2.isf(0.05, 3) / 5, 3)
    )
    assert HET.test_power([0.1, 0.1], diffs=[0.0, 1e149]) == 1.0


def test_a_plan_rests_on_the_smaller_pilot_of_its_segments():
    few, many = (
        incr.Baseline.from_data(pl.DataFrame({"y": RNG.gamma(2.0, 5.0, n)}), incr.mean("y"))
        for n in (12, 5000)
    )
    alone = incr.sample_size(few, lift=0.1)
    assert [note.code for note in alone.notes] == ["small_pilot"]
    for baseline in ({"us": few, "eu": many}, {"us": many, "eu": few}, {"us": MEAN, "eu": few}):
        found = incr.sample_size(HET.Pair(baseline, shares=HALVES), lift=0.1)
        assert (found.pilot_units, found.notes) == (12, alone.notes)
    typed = incr.sample_size(TWO, lift=0.1)
    assert (typed.pilot_units, typed.notes) == (None, ())


def test_both_baselines_must_be_of_the_metric_they_size():
    """Also the one with the larger pilot, which a plan does not name."""
    data = pl.DataFrame({"y": RNG.gamma(2.0, 5.0, 900), "other": RNG.gamma(9.0, 5.0, 900)})
    few = incr.Baseline.from_data(data.head(300), incr.mean("y"))
    many, other = (incr.Baseline.from_data(data, incr.mean(name)) for name in ("y", "other"))
    spec = incr.Spec(metrics=[incr.mean("y", better="higher", name="spend")])
    assert incr.sample_size(HET.Pair({"us": few, "eu": many}, HALVES), spec, lift=0.1).pilot_units
    for ask in (incr.sample_size, incr.power, incr.mde):
        given = {} if ask is incr.mde else {"lift": 0.1}
        given |= {} if ask is incr.sample_size else {"n_control": 5000}
        for baseline in ({"us": few, "eu": other}, {"us": other, "eu": few}):
            with pytest.raises(incr.IncrementError) as refused:
                ask(HET.Pair(baseline, HALVES), spec, **given)
            assert (refused.value.code, refused.value.field) == ("conflicting_option", "baseline")


def test_the_way_out_of_a_wrong_baseline_keeps_its_clusters():
    data = SHOPS.with_columns(other=pl.col("spend") * 2.0)
    shops = {"design": incr.Randomized(cluster="shop"), "arm": "arm", "control": "c"}
    right, wrong = (
        incr.Baseline.from_data(data, incr.mean(name), **shops) for name in ("spend", "other")
    )
    spec = incr.Spec(metrics=[incr.mean("spend")], design=shops["design"])
    assert incr.sample_size(HET.Pair(right, HALVES), spec, lift=0.1).pilot_clusters == 60
    with pytest.raises(incr.IncrementError) as refused:
        incr.sample_size(HET.Pair({"us": right, "eu": wrong}, HALVES), spec, lift=0.1)
    assert refused.value.code == "conflicting_option" and "design=" in refused.value.route


# Refusals

RESULT = by_segment(lifts=[0.1, 0.2], errors=[0.1, 0.1])
TWO = HET.Pair(MEAN, shares={"us": 0.4, "eu": 0.3})
LOOKS = {"allocation": {"c": 0.5, "t": 0.5}, "scheme": "independent"}
SEQUENTIAL = {
    "unit": "u",
    "exposed": "e",
    "design": incr.Randomized(**LOOKS),
    "sequential": incr.Sequential(
        method="asymptotic", expected_units=600, segments={"s": ["a", "b"]}
    ),
}
REFUSED = {
    "no result": (lambda: HET.test(None), "invalid_option", "result"),
    "a table of units": (lambda: HET.test(USERS), "unknown_column", "result"),
    "a segment twice": (
        lambda: HET.test(pl.DataFrame({"segment": ["a", "a"], "diff": 1.0, "diff_se": 1.0})),
        "ambiguous_labels",
        "segment",
    ),
    "an experiment without a name": (
        lambda: HET.test(pl.DataFrame({"experiment": ["a", None], "diff": 1.0, "diff_se": 1.0})),
        "ambiguous_labels",
        "experiment",
    ),
    "an empty table": (
        lambda: HET.test(pl.DataFrame({"segment": [], "diff": [], "diff_se": []})),
        "ambiguous_labels",
        "segment",
    ),
    "an error below zero": (
        lambda: HET.test(pl.DataFrame({"segment": ["a", "b"], "diff": 1.0, "diff_se": -1.0})),
        "out_of_range",
        "diff_se",
    ),
    "the error of the lift itself": (
        lambda: HET.test(pl.DataFrame({"segment": ["a", "b"], "lift": 0.5, "lift_se": 0.1})),
        "unknown_column",
        "result",
    ),
    "no segments": (lambda: HET.test(analyzed(by=None)), "missing_option", "by"),
    "days": (
        lambda: HET.rollout(
            by_segment([1.0], [1.0], trend="daily", date="d", exposed="e", unit="u")
        ),
        "unsupported",
        "trend",
    ),
    "looks": (
        lambda: HET.test(by_segment([1.0], [1.0], **SEQUENTIAL)),
        "unsupported",
        "sequential",
    ),
    "metric": (lambda: HET.test(RESULT, "z"), "unknown_metric", "metric"),
    "alpha": (lambda: HET.test(RESULT, alpha=1.0), "out_of_range", "alpha"),
    "prior": (lambda: HET.test(RESULT, prior_spread=0.0), "out_of_range", "prior_spread"),
    "a contrast past the floats": (
        lambda: HET.contrast(by_segment(lifts=[0.1, 0.2], errors=[300.0] * 2), "a", "b"),
        "not_representable",
        "alpha",
    ),
    "a segment and itself": (
        lambda: HET.contrast(RESULT, "a", "a"),
        "conflicting_option",
        "against",
    ),
    "segment": (lambda: HET.contrast(RESULT, "a", "z"), "invalid_option", "against"),
    "which metric": (lambda: HET.contrast(analyzed(), "x", "y"), "missing_option", "metric"),
    "arm": (lambda: HET.contrast(RESULT, "a", "b", arm="z"), "invalid_option", "arm"),
    "scale": (lambda: HET.contrast(RESULT, "a", "b", scale="log"), "invalid_option", "scale"),
    "no estimate": (lambda: HET.contrast(RESULT, "a", "b", scale="diff"), "unsupported", "segment"),
    "an arm without conversions": (
        lambda: HET.contrast(analyzed(), "x", "z", metric="bought"),
        "unsupported",
        "against",
    ),
    "a table of a result over clusters": (
        lambda: HET.test(of_shops().to_frame(detail="full")),
        "unsupported",
        "result",
    ),
    "a lift over clusters": (lambda: HET.contrast(of_shops(), "x", "y"), "unsupported", "segment"),
    "arms": (lambda: HET.contrast(analyzed(), "t", "c"), "unsupported", "against"),
    "arms of a result without segments": (
        lambda: HET.contrast(analyzed(by=None), "t", "c"),
        "unsupported",
        "against",
    ),
    "a cost of everything": (
        lambda: HET.rollout(RESULT, cost_lift=-1.0),
        "out_of_range",
        "cost_lift",
    ),
    "a cost of no metric": (
        lambda: HET.rollout(RESULT, cost_diff={"z": 0.1}),
        "unknown_metric",
        "cost_diff",
    ),
    "two costs": (
        lambda: HET.rollout(RESULT, cost_lift=0.1, cost_diff={"y": 1.0}),
        "conflicting_option",
        "cost_diff",
    ),
    "no better": (
        lambda: HET.rollout(by_segment(lifts=[0.2, 0.3], errors=[0.1, 0.1], better=None)),
        "missing_option",
        "better",
    ),
    "no better in a table": (
        lambda: HET.rollout(RESULT.to_frame(detail="full", backend="polars")),
        "missing_option",
        "better",
    ),
    "better both ways": (
        lambda: HET.rollout(
            RESULT.to_frame(detail="full", backend="polars").with_columns(
                better=pl.Series(["higher", "lower"])
            )
        ),
        "conflicting_option",
        "better",
    ),
    "a prior on no scale": (
        lambda: HET.test(RESULT, prior_spread={"y": 1.0}),
        "invalid_option",
        "prior_spread",
    ),
    "a metric to lower": (
        lambda: HET.rollout(by_segment([1.0], [1.0], better="lower")),
        "unsupported",
        "better",
    ),
    "one share": (lambda: HET.Pair(MEAN, shares={"us": 0.5}), "invalid_option", "shares"),
    "shares above one": (
        lambda: HET.Pair(MEAN, shares={"us": 0.7, "eu": 0.4}),
        "out_of_range",
        "shares",
    ),
    "other segments": (lambda: HET.Pair({"us": MEAN}, shares=HALVES), "invalid_option", "baseline"),
    "uptake": (
        lambda: HET.Pair(incr.Baseline.mean(1.0, 1.0, uptake=0.5), shares=HALVES),
        "unsupported",
        "uptake",
    ),
    "no lift to find": (lambda: incr.sample_size(TWO, lift=0.0), "conflicting_option", "lift"),
    "the other side": (
        lambda: incr.sample_size(TWO, lift=0.1, alternative="less"),
        "conflicting_option",
        "lift",
    ),
    "a lift past counting": (lambda: incr.sample_size(TWO, lift=1e-200), "out_of_range", "lift"),
    "a diff": (lambda: incr.power(TWO, diff=1.0, n_control=100), "unsupported", "diff"),
    "power at no lift": (lambda: incr.mde(TWO, n_control=100, power=0.04), "out_of_range", "power"),
    "a lift past the floats": (
        lambda: incr.mde(HET.Pair(incr.Baseline.mean(1e-3, 1e3), HALVES), n_control=4),
        "out_of_range",
        "power",
    ),
    "exact": (
        lambda: incr.sample_size(
            TWO, incr.Spec(metrics=[incr.conversion("y", method="exact")]), lift=0.1
        ),
        "unsupported",
        "metric",
    ),
    "a margin": (
        lambda: incr.sample_size(
            TWO,
            incr.Spec(metrics=[incr.mean("y", role="guardrail", better="higher", margin_lift=0.1)]),
            lift=0.1,
        ),
        "unsupported",
        "margin",
    ),
    "no truth": (lambda: HET.test_power([0.1, 0.1]), "missing_option", "lifts"),
    "two truths": (
        lambda: HET.test_power([0.1, 0.1], lifts=[0.0, 0.1], spread=0.1),
        "conflicting_option",
        "lifts",
    ),
    "one number for errors": (
        lambda: HET.test_power(0.1, spread=0.1),
        "invalid_option",
        "errors",
    ),
    "one number for lifts": (
        lambda: HET.test_power([0.1, 0.1], lifts=0.1),
        "invalid_option",
        "lifts",
    ),
    "one number for diffs": (
        lambda: HET.test_power([0.1, 0.1], diffs=0.1),
        "invalid_option",
        "diffs",
    ),
    "one error": (lambda: HET.test_power([0.1], spread=0.1), "out_of_range", "errors"),
    "no error": (lambda: HET.test_power([0.1, 0.0], spread=0.1), "out_of_range", "errors"),
    "lengths": (lambda: HET.test_power([0.1, 0.1], diffs=[0.1]), "conflicting_option", "diffs"),
    "a spread below zero": (
        lambda: HET.test_power([0.1, 0.1], spread=-0.1),
        "out_of_range",
        "spread",
    ),
}


@pytest.mark.parametrize("case", REFUSED)
def test_a_refusal_names_the_field_and_the_way_out(case):
    call, code, field = REFUSED[case]
    with pytest.raises(incr.IncrementError) as caught:
        call()
    error = caught.value
    assert (error.code, error.field) == (code, field)
    assert error.route
    for again in (pickle.loads(pickle.dumps(error)), copy.deepcopy(error)):
        assert str(again) == str(error)
