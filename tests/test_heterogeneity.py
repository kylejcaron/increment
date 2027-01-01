"""Do effects differ between segments: values worked out by hand or by another method, what must not
matter, and each refusal with its way out."""

import copy
import datetime as dt
import functools
import math
import pickle
from dataclasses import replace

import ibis
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from scipy import integrate, stats

import increment as incr
from increment.plan import Decision
from increment.result import DEGREES, Result, ResultRow
from increment.sample_ratio import SampleRatio

from .warehouse_support import connect

HET = incr.heterogeneity
SAME = pytest.approx


def by_segment(
    diffs=None, errors=None, *, lifts=None, shared=None, better="higher", row=None, df=None, **spec
):
    """A result with one row for each segment "a", "b", ...: lifts or diffs, and their errors.

    `row` holds further columns by name, a value for each segment. `shared` is what the error of an
    index with 9 degrees of freedom adds to each of `errors`, which are then those of the users.
    """
    scale, points = ("diff", diffs) if lifts is None else ("lift", lifts)
    error_of = "diff_se" if lifts is None else "log_lift_se"
    rows = [
        ResultRow(
            metric="y",
            segment=chr(97 + i),
            arm="t",
            **{scale: point, error_of: math.hypot(error, shared[i] if shared else 0.0)},
            **{name: held[i] for name, held in (row or {}).items()},
            extra=({f"users_{error_of}": error, "weights_df": 9} if shared else {})
            | ({DEGREES[scale]: df[i]} if df else {}),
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


def welch_p(y, v, df):
    """Welch (1951) on estimates with variances v, each on df degrees of freedom (inf: known)."""
    y, v, df = (np.asarray(one, dtype=float) for one in (y, v, df))
    w, k = 1.0 / v, len(y)
    q = (w * (y - w @ y / w.sum()) ** 2).sum()
    lam = ((1.0 - w / w.sum()) ** 2 / df).sum()
    return stats.f.sf(q / ((k - 1) + 2 * (k - 2) * lam / (k + 1)), k - 1, (k * k - 1) / (3 * lam))


# Four groups that R's oneway.test(var.equal = FALSE) gives F 0.262858582649788 on 3 and
# 13.5694626558992 degrees of freedom, and p 0.850952203956762: their means, variances and sizes.
R_MEANS = [-0.390403996437171, -0.32792386539069623, -0.16481399365209595, 0.10589485383108019]
R_VARIANCES = [0.42038023287866499, 3.7024659025688087, 0.13684072694171673, 8.9269646742407467]
R_SIZES = [5, 8, 12, 30]
R_W = np.array(R_SIZES) / R_VARIANCES
CHI_SQUARE = stats.chi2.sf((R_W * (R_MEANS - R_W @ R_MEANS / R_W.sum()) ** 2).sum(), 3)


@pytest.mark.parametrize(
    ("df", "expected"),
    [
        ([4.0, 7.0, 11.0, 29.0], 0.850952203956762),  # R's
        ([4.0, 7.0, 11.0, None], None),  # an empty cell is an error taken as known
        ([1e200] * 4, CHI_SQUARE),  # so many are as good as known
    ],
)
def test_welchs_test_takes_each_segments_degrees_of_freedom(df, expected):
    errors = [math.sqrt(v / n) for v, n in zip(R_VARIANCES, R_SIZES, strict=True)]
    table = pl.DataFrame({"segment": [*"abcd"], "diff": R_MEANS, "diff_se": errors, "diff_df": df})
    _, row = HET.test(table).rows
    known = [math.inf if one is None else one for one in df]
    expected = expected or welch_p(R_MEANS, [e * e for e in errors], known)
    assert row.p_value == SAME(expected, rel=1e-9)


TWO_SEGMENTS = pl.DataFrame(
    {
        "s": ["a"] * 10 + ["b"] * 10,
        "arm": (["c"] * 5 + ["t"] * 5) * 2,
        "y": [8.0, 10, 9, 12, 11, 13, 16, 12, 15, 14, 10, 9, 11, 10, 12, 10, 13, 9, 12, 11],
    }
)


def two_by_hand(scale):
    """Each segment's estimate, its variance, and Welch and Satterthwaite's degrees of freedom;
    for a lift, the log of the ratio of the means with the delta method's variance."""
    found = []
    for s in "ab":
        c, t = (
            TWO_SEGMENTS.filter((pl.col("s") == s) & (pl.col("arm") == arm))["y"].to_numpy()
            for arm in ("c", "t")
        )
        if scale == "diff":
            point, parts = t.mean() - c.mean(), (t.var(ddof=1) / 5, c.var(ddof=1) / 5)
        else:
            point = math.log(t.mean() / c.mean())
            parts = (t.var(ddof=1) / (5 * t.mean() ** 2), c.var(ddof=1) / (5 * c.mean() ** 2))
        found.append((point, sum(parts), sum(parts) ** 2 / sum(one * one / 4 for one in parts)))
    return found


@pytest.mark.parametrize("scale", ["lift", "diff"])
def test_two_small_segments_are_compared_by_welchs_t(scale):
    """At alpha 0.02 the Normal finds a difference (p 0.0182 on lift, 0.0104 on diff); Student's t
    at 14.6 and 15.2 degrees of freedom does not (0.0325, 0.0215)."""
    given = {"arm": "arm", "control": "c", "metrics": [incr.mean("y")]}
    result = incr.analyze(TWO_SEGMENTS, by="s", **given)
    (y_a, v_a, df_a), (y_b, v_b, df_b) = two_by_hand(scale)
    apart, variance = y_a - y_b, v_a + v_b
    df = variance**2 / (v_a**2 / df_a + v_b**2 / df_b)
    row, _ = asked(result, scale, alpha=0.02)
    assert row.p_value == SAME(2 * stats.t.sf(abs(apart) / math.sqrt(variance), df), rel=1e-9)
    assert row.finding == "inconclusive"
    assert {"diff_df", "log_lift_df"} <= {*result.columns("full")}
    assert not {"diff_df", "log_lift_df"} & {*incr.analyze(TWO_SEGMENTS, **given).columns("full")}
    half = stats.t.isf(0.01, df) * math.sqrt(variance)
    ends = np.array([apart - half, apart + half])
    pair = HET.contrast(result, "a", "b", scale=scale, alpha=0.02)
    shown = np.expm1(ends) if scale == "lift" else ends
    assert (pair.effect_lower, pair.effect_upper) == SAME(tuple(shown), rel=1e-9)
    assert pair.effect_lower < 0.0 < pair.effect_upper  # the test's answer, inconclusive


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


@pytest.mark.parametrize("scale", ["lift", "diff"])
def test_a_pooled_effect_holds_the_error_its_segments_share(scale):
    """Weighted as the mean is, by the t of the index and not of the segments."""
    y, errors, shared = np.array([0.2, 0.5, 0.9]), [0.1, 0.3, 0.1], [0.3, 0.1, 0.0]
    given = {"lifts" if scale == "lift" else "diffs": np.expm1(y) if scale == "lift" else y}
    plain, row = (
        asked(by_segment(**given, errors=errors, shared=one), scale)[0] for one in (None, shared)
    )
    assert (row.q, row.spread, row.pooled) == SAME((plain.q, plain.spread, plain.pooled))
    ends = np.array([[one.pooled_lower, one.pooled_upper] for one in (plain, row)])
    alone, half = np.ptp(np.log1p(ends) if scale == "lift" else ends, axis=1) / 2.0
    share = np.average(shared, weights=1.0 / (np.square(errors) + plain.spread**2))
    assert half == SAME(math.hypot(alone, stats.t.isf(0.025, 9) * share))


def test_a_pooled_effect_of_few_past_users_takes_the_t_of_the_index():
    """Three copies of the same users agree, so both parts of the interval are known."""
    noise = pl.Series(np.random.default_rng(3).normal(0.0, 30.0, 30))
    past = USERS.head(30).with_columns(later=2 * pl.col("spend") + noise)
    index = incr.surrogate.fit(past, outcome="later", short_term=["spend"])
    users = pl.concat([USERS.with_columns(place=pl.lit(place)) for place in "abc"])
    result = analyzed(users, metrics=[incr.long_term(index)])
    scored = analyzed(index.score(users), metrics=[incr.mean("later_index")])
    own, alone = (one.rows[0].diff_se for one in (result, scored))
    shared = stats.t.isf(0.025, 30 - 1 - 1) * math.sqrt(own**2 - alone**2)
    row, _ = asked(result)
    half = math.hypot(stats.norm.isf(0.025) * alone / math.sqrt(3.0), shared)
    assert row.pooled_upper - row.pooled == SAME(half)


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
    """Morris's mean, variance and weight of segment k. The mean of shared errors is k's own."""
    w = 1.0 / (np.array(v) + spread**2)
    centre, keep = (w * y).sum() / w.sum(), spread**2 / (v[k] + spread**2)
    return centre + keep * (y[k] - centre), keep * v[k] + (1.0 - keep) ** 2 / w.sum(), keep


SETS = [
    ([0.20, 0.10, -0.02, 0.05, 0.12], [0.05, 0.04, 0.06, 0.03, 0.08], 0.3),
    ([1.0, 2.5], [0.5, 1.5], 2.0),
    ([0.0, 0.0, 0.1], [0.2, 0.01, 0.1], 0.05),
]


@pytest.mark.parametrize("share", [0.0, 2.0])
@pytest.mark.parametrize(("y", "errors", "prior"), SETS)
def test_shrunk_effects_are_averages_over_the_spread(y, errors, prior, share):
    v, shared = [one**2 for one in errors], [share * one for one in errors[::-1]]
    _, segments = asked(by_segment(y, errors, shared=shared), prior_spread={"diff": prior})

    def squared(spread, k):
        mean, var, _ = given_spread(y, v, k, spread)
        return mean**2 + var + given_spread(shared, v, k, spread)[0] ** 2

    for k, one in enumerate(segments):
        mean = averaged(y, v, prior, lambda s, k=k: given_spread(y, v, k, s)[0])
        square = averaged(y, v, prior, lambda s, k=k: squared(s, k))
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


def test_a_contrast_asks_for_no_more_than_its_scale_needs():
    table = pl.DataFrame(
        {"segment": ["a", "b"], "diff": [0.0, 1.0], "diff_se": 1.0, "lift": [0.0, 0.1]}
    ).with_columns(log_lift_se=pl.lit(0.1), n_control=pl.lit(5), n_treatment=pl.lit(5))

    def said(given):
        (note,) = HET.contrast(given, "a", "b", scale="diff").notes
        return note.message

    without = said(table)
    assert said(table.with_columns(diff_df=pl.lit(8.0))) != without
    assert said(table.with_columns(diff_df=pl.lit(None, pl.Float64))) != without


def test_a_rollout_says_the_same_of_errors_with_degrees_of_freedom_or_without():
    table = pl.DataFrame({"segment": ["a", "b"], "diff": [0.0, 1.0], "diff_se": 1.0}).with_columns(
        better=pl.lit("higher"), n_control=pl.lit(5), n_treatment=pl.lit(5)
    )
    assert HET.rollout(table.with_columns(diff_df=pl.lit(8.0))).notes == HET.rollout(table).notes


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
        row, _ = asked(by_segment([5.0, 1.0], [error, 1.0], df=[4.0, 4.0]))
        df = (1.0 + error**2) ** 2 / ((error**4 + 1.0) / 4.0)
        assert row.p_value == SAME(2 * stats.t.sf(4.0 / math.sqrt(1.0 + error**2), df), rel=1e-9)
        assert row.spread == SAME(math.sqrt(8.0 - (1.0 + error**2) / 2.0), rel=1e-9)


@pytest.mark.parametrize("size", [1e-150, 1e150])
def test_estimates_whose_squares_are_numbers_are_tested_as_any_other(size):
    """Q = 42, and spread^2 = (42 - 2) / (27 - 9) in this unit."""
    y = [size, 2.0 * size, 4.0 * size]
    result = by_segment(y, [size / 3.0] * 3, shared=[0.0, size, size / 2.0])
    row, segments = asked(result, prior_spread={"diff": size})
    assert (row.q, row.spread / size) == SAME((42.0, math.sqrt(20.0) / 3.0))
    plain = by_segment([1.0, 2.0, 4.0], [1.0 / 3.0] * 3, shared=[0.0, 1.0, 0.5])
    one_row, ones = asked(plain, prior_spread={"diff": 1.0})
    assert row.pooled_upper / size == SAME(one_row.pooled_upper)
    assert np.array([*map(shown, segments)]) / size == SAME(np.array([*map(shown, ones)]))
    chances = [
        [one.chance for one in HET.rollout(given, prior_spread={"diff": unit}).segments]
        for given, unit in ((result, size), (plain, 1.0))
    ]
    assert chances[0] == SAME(chances[1])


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
    df = variance**2 / (x.diff_se**4 / x.diff_df + y.diff_se**4 / y.diff_df)
    half = stats.t.isf(0.025, df) * math.sqrt(variance)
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


STEADY = {"y": [3.0, 8.0] * 5, "w": [1.0, 2.0] * 5}  # each arm's mean denominator is 9 errors off


def of_places(arms, **given):
    """A ratio by segment, from each segment's control and treatment columns."""
    parts = [
        pl.DataFrame({"place": place, "arm": arm, **values})
        for place, pair in arms.items()
        for arm, values in zip(("c", "t"), pair, strict=True)
    ]
    call = {"arm": "arm", "control": "c", "metrics": [incr.ratio("y", "w", better="higher")]}
    return incr.analyze(pl.concat(parts), **call, by="place", **given)


def test_a_segment_whose_denominator_is_too_close_to_zero_is_lost_with_that_reason():
    """In "z" treatment's mean denominator lies 1.5 of its errors above zero, below t(0.025, 9)."""
    arms = {"x": (STEADY, STEADY), "y": (STEADY, {"y": [4.0, 9.0] * 5, "w": [1.0, 2.0] * 5})}
    arms["z"] = STEADY, {"y": [15.0, 20.0, *[0.0] * 8], "w": [5.0, 5.0, *[0.0] * 8]}
    result = of_places(arms)
    for row in HET.test(result).rows:
        assert (row.lost_to_outcomes, row.reason) == (1, "lost_to_outcomes")
    reasons = {(one.segment, one.scale): one.reason for one in HET.test(result).segments}
    assert reasons["z", "lift"] == reasons["z", "diff"] == "weak_denominator"


def test_a_segment_is_compared_whatever_the_selection_withholds(tmp_path):
    """ "z" lies at 2.6 times control, 2.449 errors of its denominators above zero: not too close at
    t(0.025, 9) = 2.262, but at the cut of one selected segment of ten, t(0.005, 9) = 3.25.
    """
    small = {"w": [2.0] * 4 + [0.0] * 6}
    arms = dict.fromkeys("abcdefghi", (STEADY, STEADY))
    arms["z"] = (
        {"y": [2.0, 3.0, 2.0, 3.0, *[0.0] * 6], **small},
        {"y": [6.0, 7.0, 6.0, 7.0, *[0.0] * 6], **small},
    )
    picked, plain = of_places(arms), of_places(arms, segment_correction="none")
    assert picked.row(segment="z").reason == "weak_denominator"
    assert plain.row(segment="z").reason is None
    kept, shown = picked.row(segment="z"), plain.row(segment="z")
    assert (kept.log_lift_se, kept.diff_se, kept.df) == (shown.log_lift_se, shown.diff_se, shown.df)
    picked.save(tmp_path / "result.json")
    expected = HET.test(plain)
    assert [row.finding for row in expected.rows] == ["differs"] * 2

    def learned(answer):
        """What the others teach of each segment: its drawn value and weight."""
        return [(one.segment, one.scale, one.shrunk, one.weight) for one in answer.segments]

    frame = picked.to_frame("full")
    for source in (picked, incr.load(tmp_path / "result.json"), frame):
        found = HET.test(source)
        assert (found.rows, learned(found)) == (expected.rows, learned(expected))
        own = [one for one in found.segments if one.segment == "z"]
        assert [(one.effect_lower, one.reason) for one in own] == [(None, "weak_denominator")] * 2
    assert HET.rollout(picked).rows == HET.rollout(plain).rows
    alone = HET.test(frame.filter(pl.col("segment") == "z")).segments
    assert [(one.shrunk, one.reason) for one in alone] == [(None, "too_few_segments")] * 2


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
    index = index_of_later()
    wide = replace(index, covariance=tuple(map(tuple, 400 * np.array(index.covariance))))
    users = USERS.with_columns(  # one segment in which nobody differs
        spend=pl.when(pl.col("place") == "y").then(5.0).otherwise("spend")
    )
    long_term = analyzed(users, metrics=[incr.long_term(wide, better="higher")])
    scored = analyzed(wide.score(users), metrics=[incr.mean("later_index")])
    wider, own = (
        next(row.diff_se for row in result.rows if row.segment == "x")
        for result in (long_term, scored)
    )
    assert wider > 2 * own

    found, expected = HET.test(long_term), HET.test(scored)

    assert [row.q for row in found.rows] == SAME([row.q for row in expected.rows], rel=1e-9)
    assert [row.p_value for row in found.rows] == SAME(
        [row.p_value for row in expected.rows], rel=1e-9
    )
    lost = [(row.lost_to_counts, row.lost_to_outcomes) for row in expected.rows]
    assert [(row.lost_to_counts, row.lost_to_outcomes) for row in found.rows] == lost
    reasons = [one.reason for one in expected.segments]
    assert [one.reason for one in found.segments] == reasons

    frame = long_term.to_frame(detail="full", backend="polars")
    frame = frame.with_columns(better=pl.lit("higher"))
    scored = incr.long_term(incr.surrogate.scored("spend", outcome="later"), better="higher")
    scored_result = analyzed(users, metrics=[scored])
    scored_frame = scored_result.to_frame(detail="full", backend="polars")
    scored_frame = scored_frame.with_columns(better=pl.lit("higher"))
    left_out, unknown = "weights_error_left_out", "shared_error_unknown"
    nulled = frame.drop("weights_df").with_columns(
        users_diff_se=pl.lit(None, pl.Float64), users_log_lift_se=pl.lit(None, pl.Float64)
    )
    for given, of_test, of_contrast, of_rollout in (
        (long_term, [left_out], [left_out], []),
        (frame, [left_out], [left_out], []),
        (frame.drop("users_diff_se", "users_log_lift_se", "weights_df"), [unknown], [], [unknown]),
        (nulled, [unknown], [], [unknown]),
        (frame.drop("weights_df"), [left_out, unknown], [left_out], [unknown]),
        (scored_result, [], [], []),
        (scored_frame, [], [], []),
    ):
        pair = HET.contrast(given, "x", "z", scale="diff")
        said = [
            [note.code for note in answer.notes if note.code in (left_out, unknown)]
            for answer in (HET.test(given), pair, HET.rollout(given))
        ]
        assert said == [of_test, of_contrast, of_rollout]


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


@functools.cache
def index_of_later(seed: int = 5):
    noise = pl.Series(np.random.default_rng(seed).normal(0.0, 30.0, N))
    past = USERS.with_columns(later=2 * pl.col("spend") + noise)
    return incr.surrogate.fit(past, outcome="later", short_term=["spend"])


@pytest.mark.parametrize("library", [pl.DataFrame, pd.DataFrame, pa.table])
def test_a_table_of_estimates_is_answered_as_the_result_it_came_from(library):
    long_term = incr.long_term(index_of_later(), better="higher")
    result = analyzed(metrics=[*METRICS, long_term])
    full = result.to_frame(detail="full")
    better = {"better": ["higher"] * len(full)}
    table = library({name: full[name].to_list() for name in full.columns} | better)
    for answer in (HET.test, HET.rollout):
        assert answer(table) == replace(answer(result), backend=answer(table).backend)
    for metric in dict.fromkeys(row.metric for row in result.rows):
        pair = {"metric": metric, "scale": "diff"}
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
    # Experiments of separate indexes share no error: stacked, they answer as without the columns.
    stacked = []
    for name, seed in (("a", 5), ("b", 6)):
        result = analyzed(metrics=[incr.long_term(index_of_later(seed), better="higher")])
        frame = result.to_frame(detail="full", backend="polars")
        named = pl.format("{}-{}", pl.lit(name), pl.col("segment"))
        stacked.append(frame.with_columns(experiment=named).drop("segment"))
    table = pl.concat(stacked)
    plain = table.drop("users_diff_se", "users_log_lift_se", "weights_df")
    found = HET.test(table)
    assert found.rows == HET.test(plain).rows
    assert "shared_error_unknown" in [note.code for note in found.notes]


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


@pytest.mark.parametrize("share", [0.0, 2.0])
@pytest.mark.parametrize(("y", "errors", "prior"), SETS)
def test_the_value_has_the_luck_of_choosing_taken_out(y, errors, prior, share):
    v, least, shared = [one**2 for one in errors], 0.04, [share * one for one in errors[::-1]]
    own = np.add(v, np.square(shared))
    found = HET.rollout(
        by_segment(lifts=np.expm1(y).tolist(), errors=errors, shared=shared),
        cost_lift=math.expm1(least),
        prior_spread=prior,
    ).rows[0]

    def luck(spread):
        total = 0.0
        for k in range(len(y)):
            mean, var, _ = given_spread(y, v, k, spread)
            beside = own[k] + var + given_spread(shared, v, k, spread)[0] ** 2
            total += own[k] * stats.norm.pdf(least, mean, math.sqrt(beside))
        return total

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


@pytest.mark.parametrize("shared", [None, [0.0, 0.08, 0.05]])
def test_the_chance_of_a_gain_by_segment(shared):
    y, errors = [0.10, 0.02, -0.05], [0.03, 0.04, 0.05]
    v, least = [one**2 for one in errors], math.log1p(0.01)
    result = by_segment(lifts=np.expm1(y).tolist(), errors=errors, shared=shared)
    found = HET.rollout(result, cost_lift=0.01)

    def gains(spread, k):
        mean, var, _ = given_spread(y, v, k, spread)
        share = given_spread(shared or [0.0] * 3, v, k, spread)[0]
        return stats.norm.sf(least, mean, math.hypot(math.sqrt(var), share))

    chances = [averaged(y, v, 0.3, lambda s, k=k: gains(s, k)) for k in range(3)]
    assert [one.chance for one in found.segments] == SAME(chances, rel=1e-6)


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
    y, errors, shared = [0.0, 0.1, 0.3], [0.02, 0.1, 0.1], [0.1, 0.0, 0.2]
    v = [one**2 for one in errors]

    def centre(spread):
        w = 1.0 / (np.array(v) + spread**2)
        return (w * y).sum() / w.sum()

    result = by_segment(lifts=np.expm1(y).tolist(), errors=errors, shared=shared)
    own = math.sqrt(np.mean(np.add(v, np.square(shared))))
    found = HET.rollout(result).rows[0]
    assert found.offset == SAME(-averaged(y, v, 0.3, centre) / own, rel=1e-6)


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


def t_power(lift, cells, level=0.05):
    """Student's t moved by the distance at Welch and Satterthwaite's degrees of freedom over the
    four cells, each (variance of one unit over the mean squared, units, units or clusters)."""
    c = np.array([u / n for u, n, _ in cells])
    m = np.array([one for _, _, one in cells], dtype=float)
    df = c.sum() ** 2 / (c * c / (m - 1)).sum()
    away, beyond = math.log1p(lift) / math.sqrt(c.sum()), stats.t.isf(level / 2.0, df)
    return stats.nct.sf(beyond, df, away) + stats.nct.cdf(-beyond, df, away)


def test_a_pair_of_typed_baselines_is_sized_beside_a_long_term_metric():
    """It takes a lift alone, which the metric of the plan does not change."""
    pair = HET.Pair(MEAN, shares=HALVES)
    long_term = incr.long_term(incr.surrogate.scored("spend", outcome="later"))
    spec = incr.Spec(metrics=[long_term])
    plan, plain = incr.sample_size(pair, spec, lift=0.05), incr.sample_size(pair, lift=0.05)
    assert (plan.n_total, plan.power) == (plain.n_total, plain.power)


def test_two_segments_sized_together_take_no_traffic():
    pair = HET.Pair(MEAN, shares=HALVES)
    with pytest.raises(incr.Unsupported) as refused:
        incr.sample_size(pair, lift=0.1, traffic=incr.Traffic.weekly(35_000))
    assert (refused.value.field, refused.value.route) == ("traffic", "without traffic=")
    with pytest.raises(incr.Unsupported) as refused:
        incr.power(pair, lift=0.1, n_total=400, weeks=2)
    assert (refused.value.field, refused.value.route) == ("weeks", "without weeks=")
    assert incr.power(pair, lift=0.1, n_total=400).n_total == 400
    assert incr.sample_size(pair, lift=0.1).n_total


def test_a_pair_of_segments_is_sized_on_whole_cells():
    pair = HET.Pair({"us": MEAN, "eu": incr.Baseline.mean(10.0, 10.0)}, shares=HALVES)

    def by_hand(n):  # an odd unit goes to the first segment
        first, second = n - n // 2, n // 2
        return t_power(0.10, [(0.25, first, first)] * 2 + [(1.0, second, second)] * 2)

    plan = incr.sample_size(pair, lift=0.10)
    n = plan.n_treatment
    assert (plan.n_control, plan.power) == (n, SAME(by_hand(n)))
    assert by_hand(n) >= 0.8 > by_hand(n - 1)
    assert incr.power(pair, lift=0.10, n_control=101).power == SAME(by_hand(101))
    plan = incr.power(pair, lift=0.10, n_control=300, n_treatment=100)
    assert plan.power == SAME(
        t_power(0.10, [(0.25, 50, 50), (0.25, 150, 150), (1.0, 50, 50), (1.0, 150, 150)])
    )
    either = incr.mde(pair, n_control=500)
    assert either.lift > 0.0 and either.power == SAME(0.8)
    found = incr.mde(pair, n_control=500, alternative="less")
    assert found.lift < 0.0 and found.power == SAME(0.8)
    assert (
        incr.power(pair, lift=found.lift * (1 - 1e-6), n_control=500, alternative="less").power
        < 0.8
    )
    few = incr.power(pair, lift=2.0, n_control=10, n_treatment=10).power  # the Normal says 0.3425
    assert few == SAME(t_power(2.0, [(0.25, 5, 5)] * 2 + [(1.0, 5, 5)] * 2))  # 0.2977
    shops = incr.Baseline.mean(10.0, 5.0, cluster_size=20.0, icc=0.1)
    unit = shops.effective_variance / shops.average**2
    found = incr.power(HET.Pair(shops, shares=HALVES), lift=0.5, n_control=84).power
    assert found == SAME(t_power(0.5, [(unit, 42, 3)] * 4))  # 0.2751, on 8 degrees of freedom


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
    "degrees of freedom below 1": (
        lambda: HET.test(
            pl.DataFrame(
                {"segment": ["a", "b"], "diff": [0.0, 1.0], "diff_se": 1.0, "diff_df": [0.5, 3.0]}
            )
        ),
        "out_of_range",
        "diff_df",
    ),
    "a shared error below zero": (
        lambda: HET.test(
            pl.DataFrame(
                {"segment": ["a", "b"], "diff": 1.0, "diff_se": 1.0, "users_diff_se": -0.5}
            )
        ),
        "out_of_range",
        "users_diff_se",
    ),
    "a shared log error below zero": (
        lambda: HET.test(
            pl.DataFrame(
                {"segment": ["a", "b"], "diff": 1.0, "diff_se": 1.0, "users_log_lift_se": -0.5}
            )
        ),
        "out_of_range",
        "users_log_lift_se",
    ),
    "weights with no degrees of freedom": (
        lambda: HET.test(
            pl.DataFrame({"segment": ["a", "b"], "diff": 1.0, "diff_se": 1.0, "weights_df": 0.0})
        ),
        "out_of_range",
        "weights_df",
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
    "looks, rollout": (
        lambda: HET.rollout(by_segment([1.0], [1.0], **SEQUENTIAL)),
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


def _stores_with_a_trigger(shared):
    """Per arm 12 stores of 20 users, of which `shared` hold both countries and the rest one, and as
    many stores more, at least one, in which nobody fires the trigger."""
    users, events, rng = [], [], np.random.default_rng(1)
    at = dt.datetime(2025, 3, 3, 5)
    for arm in "ct":
        for store in range(12 + max(shared, 1)):
            for k in range(20):
                user = len(users)
                country = ("br", "us")[(k if store < shared else store) % 2]
                users.append((user, arm, f"{arm}{store}", country, at))
                if store < 12:
                    events.append((user, "open", 0.0, at + dt.timedelta(hours=1)))
                events.append((user, "pay", 20.0 + rng.normal(), at + dt.timedelta(hours=4)))
    events.append((-1, "pay", 1.0, dt.datetime(2025, 3, 10, 23)))
    con = connect()
    log = con.create_table(
        "u", pl.DataFrame(users, schema=["user", "arm", "store", "country", "at"], orient="row")
    )
    paid = con.create_table(
        "e", pl.DataFrame(events, schema=["user", "kind", "y", "at"], orient="row")
    )
    read = incr.measure.Events(paid, time="at")
    return incr.Exposures(
        log,
        unit="user",
        arm="arm",
        exposed="at",
        start="2025-03-03",
        end="2025-03-03",
        observed_through="2025-03-10",
        trigger=incr.measure.occurred(read, where=ibis._.kind == "open"),
        measures={"y": incr.measure.total(read, "y", days=7, where=ibis._.kind == "pay")},
    )


@pytest.mark.integration
@pytest.mark.parametrize("shared", [0, 3])
def test_the_clusters_of_triggered_units_are_compared_with_all_that_a_trigger_picked(shared):
    log = _stores_with_a_trigger(shared)
    plan = incr.Spec(
        control="c",
        by="country",
        metrics=[incr.mean("y")],
        design=incr.Randomized(cluster="store"),
    )
    found = incr.analyze(log, plan)
    if shared:  # the silent stores must not make room for a store in two segments
        with pytest.raises(incr.Unsupported) as refused:
            HET.contrast(found, "br", "us", scale="diff")
        assert refused.value.field == "by"
        return
    by_hand = incr.analyze(log.units(plan), plan, arm="arm", unit="user")
    asked = [HET.contrast(one, "br", "us", scale="diff") for one in (found, by_hand)]
    assert asked[0].effect == SAME(asked[1].effect)
