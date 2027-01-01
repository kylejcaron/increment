"""The exact test of two conversion rates, held against its promise and published values."""

import contextlib
import itertools
import math
import tracemalloc
from fractions import Fraction

import numpy as np
import polars as pl
import pytest
from scipy import stats

import increment as incr
from increment import compare as rows
from increment import exact
from increment.cells import SIZE, Key, Test
from increment.exact import Counts, compare, interval, p_value
from increment.moments import bernoulli, centred
from validation._tools import cases

BOTH = (0.025, 0.025)
TABLES = [
    Counts(12, 200, 25, 200),
    Counts(22, 100, 39, 300),
    Counts(180, 200, 195, 200),
    Counts(1, 5, 4, 4),
    Counts(7, 400, 0, 20),
    Counts(0, 40, 6, 40),
]


def chances(rejected, rates, others):
    """The chance of these tables at each pair of the arms' rates."""
    n, m = (size - 1 for size in rejected.shape)
    control = stats.binom.pmf(np.arange(n + 1), n, np.asarray(rates)[:, None])
    treatment = stats.binom.pmf(np.arange(m + 1), m, np.asarray(others)[:, None])
    return np.einsum("ij,jk,ik->i", control, rejected, treatment)


def in_fractions(rejected, rate, other):
    """The same at one pair of rates, without rounding."""
    arms = zip(rejected.shape, (rate, other), strict=True)
    control, treatment = (
        [math.comb(size - 1, k) * p**k * (1 - p) ** (size - 1 - k) for k in range(size)]
        for size, p in arms
    )
    return sum(control[i] * treatment[j] for i, j in np.argwhere(rejected).tolist())


def pairs_with(effect, scale):
    """Rates with this effect from end to end, and in fractions the two where one is 0 or 1."""
    exact_effect = Fraction(effect)
    times, plus = (1 + exact_effect, 0) if scale == "lift" else (1, exact_effect)
    low, high = max(Fraction(0), -plus / times), min(Fraction(1), (1 - plus) / times)
    rates = float(low) + float(high - low) * np.sin(np.linspace(0.0, math.pi / 2, 90)) ** 2
    others = np.clip(rates * float(times) + float(plus), 0.0, 1.0)
    return (rates, others), [(q, q * times + plus) for q in (low, high)]


@pytest.mark.parametrize("scale", ["lift", "diff"])
@pytest.mark.parametrize(
    ("n", "m", "tail"),
    [(10, 10, 0.05), (11, 5, 0.05), (4, 16, 0.025), (15, 3, 0.05), (11, 11, 0.0005)],
)
def test_an_interval_misses_the_true_effect_no_more_often_than_it_says(n, m, tail, scale):
    """Summed over every table, right beside each end, where misses are most; at rates of 0 and 1
    too, where one arm's count is certain and the chance has a corner.
    """
    ends = [
        [interval(Counts(x, n, y, m), scale, (tail, tail)) for y in range(m + 1)]
        for x in range(n + 1)
    ]
    lower = np.array([[one[0] for one in row] for row in ends])
    upper = np.array([[math.inf if one[1] is None else one[1] for one in row] for row in ends])
    most = 0.0
    for found, step in ((lower, -1e-9), (upper, 1e-9)):
        inside = (found > -1.0) & (found < (math.inf if scale == "lift" else 1.0))
        for effect in np.unique(found[inside]) + step:
            missed = found > effect if step < 0 else found < effect
            rates, corners = pairs_with(effect, scale)
            at_corners = [float(in_fractions(missed, *pair)) for pair in corners]
            most = max(most, *chances(missed, *rates), *at_corners)
    assert 0.5 * tail < most <= tail


@pytest.mark.parametrize("scale", ["lift", "diff"])
@pytest.mark.parametrize("small_is_control", [True, False])
def test_a_small_arm_at_none_or_all_beside_a_large_one_misses_no_more(small_is_control, scale):
    """Where the small arm's rate is 0 or 1 its count is certain, and the misses are a sum over the
    large arm alone, 200 times its size.
    """
    small, large, tail = 5, 1000, 0.025
    beside, looked_at = 60, 0
    counts = np.array([*range(beside), *range(large - beside + 1, large + 1)])
    for rate in (0, 1):
        if scale == "lift" and rate == 0:
            continue  # there is no lift from or to an arm that never converts
        known = (rate * small, small)
        tables = [
            Counts(*known, count, large) if small_is_control else Counts(count, large, *known)
            for count in counts.tolist()
        ]
        lower, upper = zip(*(interval(table, scale, BOTH) for table in tables), strict=True)
        upper = [math.inf if end is None else end for end in upper]
        for ends, step in ((np.array(lower), -1e-9), (np.array(upper), 1e-9)):
            for effect in np.unique(np.concatenate([ends[:9], ends[-9:]])) + step:
                if scale == "lift":
                    other = rate * (1 + effect) if small_is_control else rate / (1 + effect)
                else:
                    other = rate + effect if small_is_control else rate - effect
                if not 0.0 <= other <= 1.0:
                    continue  # no rate has an effect beyond the scale's own limits
                chance = stats.binom.pmf(counts, large, other)
                if chance.sum() < 0.999:
                    continue  # an end set by the small arm, with the large one's rate halfway
                missed = ends > effect if step < 0 else ends < effect
                assert chance[missed].sum() + 1 - chance.sum() <= tail
                looked_at += 1
    assert looked_at >= 16


EXTREMES = [
    *(Counts(5, 5, y, 1000) for y in (0, 3, 999, 1000)),
    *(Counts(0, 5, y, 1000) for y in (0, 1, 997, 1000)),
    *(Counts(5, 5, y, 300_000) for y in (0, 299_990, 300_000)),
    Counts(60, 60, 300_000, 300_000),
    Counts(4, 4, 2, 2000),
    Counts(1000, 1000, 5, 5),
]


def test_every_interval_holds_its_estimate():
    rng = np.random.default_rng(26)
    tables = list(EXTREMES)
    for _ in range(30):
        sizes = np.exp(rng.uniform(np.log(3), np.log(20_000), 2)).astype(int)
        shares = rng.choice([0.0, 1.0, 1e-4, 0.9999, 0.3], 2)
        x, y = rng.binomial(sizes, shares).tolist()
        tables.append(Counts(x, int(sizes[0]), y, int(sizes[1])))
    for counts in (arms for table in tables for arms in (table, table.turned)):
        x_c, n_c, x_t, n_t = counts
        low, high = interval(counts, "diff", BOTH)
        assert low <= float(Fraction(x_t, n_t) - Fraction(x_c, n_c)) <= high, counts
        if x_c:
            low, high = interval(counts, "lift", BOTH)
            assert low <= float(Fraction(x_t * n_c, x_c * n_t) - 1) <= high, counts


def test_a_null_above_one_beside_an_end_is_left_out_when_it_is_rejected():
    """5 against 30 of 40: the lift of +183.05% is only just rejected, by both."""
    counts, null = Counts(5, 40, 30, 40), 1.8305
    assert p_value(counts, "lift", "greater", null) < 0.025
    found = compare(counts, "lift", "greater", null, (0.025, None))
    assert found.direction == "higher" and found.p_value < 0.025


@pytest.mark.parametrize("side", ["two-sided", "greater", "less"])
@pytest.mark.parametrize(
    ("scale", "null"), [("lift", 0.0), ("lift", 0.5), ("lift", -0.3), ("diff", 0.1)]
)
@pytest.mark.parametrize(("n", "m"), [(14, 9), (18, 2), (6, 6)])
def test_a_true_null_is_rejected_no_more_often_than_any_level(n, m, scale, null, side):
    found = np.array(
        [
            [p_value(Counts(x, n, y, m), scale, side, null) for y in range(m + 1)]
            for x in range(n + 1)
        ]
    )
    rates, corners = pairs_with(null, scale)
    for level in np.unique(found):
        assert chances(found <= level, *rates).max() <= level + 1e-12
        assert max(in_fractions(found <= level, *pair) for pair in corners) <= level


@pytest.mark.parametrize(("scale", "null"), [("lift", 0.0), ("lift", -0.3), ("diff", 0.1)])
def test_what_is_shown_is_found_only_by_both_and_is_a_p_value_at_every_cut(scale, null):
    """The interval ranks the tables a little differently than the p-value does; 0.047 can stand
    beside an interval that holds the null. Then nothing is found, and nothing shown says so.
    """
    n, m, level = 14, 9, 0.05
    shown = np.empty((n + 1, m + 1))
    for x in range(n + 1):
        for y in range(m + 1):
            counts = Counts(x, n, y, m)
            found = compare(counts, scale, "two-sided", null, BOTH)
            alone = p_value(counts, scale, "two-sided", null)
            low, high = interval(counts, scale, BOTH)
            leaves_out = low > null or (high is not None and high < null)
            assert (found.direction is not None) == (alone < level and leaves_out)
            assert found.p_value >= alone and (found.p_value < level) == (
                alone < level and leaves_out
            )
            beyond = found.lower > null or (found.upper is not None and found.upper < null)
            assert beyond == (found.direction is not None)
            shown[x, y] = found.p_value
    rates, _ = pairs_with(null, scale)
    for cut in (0.02, level, 1.02 * level, 1.3 * level):
        assert chances(shown <= cut, *rates).max() <= cut


def test_without_an_effect_and_with_equal_arms_it_is_the_pooled_test_of_barnard():
    for x, y, n in [(3, 12, 400), (12, 25, 200), (0, 6, 40)]:
        published = stats.barnard_exact([[x, y], [n - x, n - y]], alternative="less", n=128)
        # Rates that the data all but rule out are not tried here, which can only lower it.
        found = p_value(Counts(x, n, y, n), "lift", "greater", 0.0)
        assert 0.9 * published.pvalue < found < 1.005 * published.pvalue


def test_hand_worked_p_values():
    # One unit an arm, one conversion, in control: q(1 - q) is at most 1/4.
    assert p_value(Counts(1, 1, 0, 1), "lift", "less", 0.0) == pytest.approx(1 / 4, rel=5e-3)
    assert p_value(Counts(1, 1, 0, 1), "diff", "two-sided", 0.0) == pytest.approx(1 / 2, rel=5e-3)
    # Three of three against none of three: q^3 (1 - q)^3 is at most 1/64.
    assert p_value(Counts(0, 3, 3, 3), "lift", "greater", 0.0) == pytest.approx(1 / 64, rel=5e-3)
    assert compare(Counts(0, 40, 0, 40), "lift", "two-sided", 0.0, BOTH).p_value == 1.0


@pytest.mark.parametrize("counts", TABLES, ids=str)
def test_exchanging_the_arms_turns_the_answer_round(counts):
    one, other = (interval(arms, "diff", BOTH) for arms in (counts, counts.turned))
    assert one == pytest.approx([-other[1], -other[0]], rel=1e-9)
    p = p_value(counts, "lift", "two-sided", 0.0)
    assert p == pytest.approx(p_value(counts.turned, "lift", "two-sided", 0.0), rel=1e-6)
    # Units that do not convert, with the arms exchanged, differ by just as much.
    x_c, n_c, x_t, n_t = counts
    others = Counts(n_t - x_t, n_t, n_c - x_c, n_c)
    assert one == pytest.approx(interval(others, "diff", BOTH), rel=1e-6)
    assert p == pytest.approx(p_value(others, "diff", "two-sided", 0.0), rel=1e-6)


@pytest.mark.parametrize(
    ("counts", "lower", "upper_open", "direction"),
    [
        ((12, 200, 25, 200), "found", False, "higher"),
        ((60, 200, 20, 200), "found", False, "lower"),
        ((25, 200, 0, 200), -1.0, False, "lower"),
        ((0, 40, 10, 40), "found", True, "higher"),
        ((0, 40, 0, 40), -1.0, True, None),
    ],
)
def test_the_shape_of_the_interval_of_a_lift(counts, lower, upper_open, direction):
    found = compare(Counts(*counts), "lift", "two-sided", 0.0, BOTH)
    assert ("found" if found.lower > -1.0 else found.lower, found.upper is None) == (
        lower,
        upper_open,
    )
    assert found.direction == direction


def test_a_lower_end_of_the_difference_is_found_beside_minus_one():
    lower, _ = interval(Counts(5, 5, 30, 1000), "diff", BOTH)
    assert -0.99 < lower < 0.03 - 1.0


@pytest.mark.parametrize(
    "counts",
    [
        Counts(0, 100_000, 98_000, 100_000),
        Counts(5, 100_000, 30_000, 100_000),
        Counts(100, 10**6, 10**5, 10**6),
        Counts(3, 10**9, 10**9 - 5, 10**9),
    ],
    ids=str,
)
def test_arms_that_are_worlds_apart_take_little_memory(counts):
    """As with a button that only treatment has. What is measured is what the calls allocate."""
    tracemalloc.start()
    try:
        found = compare(counts, "lift", "two-sided", 0.0, BOTH)
        interval(counts, "diff", BOTH)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert found.direction == "higher" and peak < 32 * 2**20


def test_a_much_stricter_level_widens_the_interval():
    counts = Counts(25, 300, 41, 280)
    cuts = [interval(counts, "lift", (tail, tail)) for tail in (0.1, 0.025, 0.005, 5e-5, 5e-7)]
    for (low, high), (inner_low, inner_high) in zip(cuts[1:], cuts, strict=False):
        assert low < inner_low and high > inner_high


def test_few_conversions_among_very_many_units():
    """The counts are Poisson then, and given their sum of 30 the test is near a coin's."""
    found = compare(Counts(5, 10**9, 25, 10**9), "lift", "two-sided", 0.0, BOTH)
    coin = 2 * stats.binom.sf(24, 30, 0.5)
    assert 0.5 * coin < found.p_value < coin
    assert found.direction == "higher" and 0.0 < found.lower < 4.0 < found.upper


def test_what_the_test_cannot_resolve():
    assert exact.resolves(Counts(12, 200, 25, 200), 5e-7)
    assert not exact.resolves(Counts(12, 200, 25, 200), 1e-9)
    assert not exact.resolves(Counts(5, 10**9 + 1, 9, 100), 0.025)


@pytest.mark.parametrize("use", ["alone", "member", "selected"])
@pytest.mark.parametrize("side", ["two-sided", "greater", "less"])
@pytest.mark.parametrize(("scale", "null"), [("lift", 0.0), ("lift", -0.3), ("diff", 0.02)])
def test_every_kind_of_row_is_tested_at_its_own_level(scale, null, side, use):
    """Its p-value, its finding and the end it is tested at agree, wherever the counts put it."""
    test, found = Test(0.05, side, null, scale, use=use), set()
    places = [(0, k) for k in range(7)] + [(k, 0) for k in range(1, 12)]
    for x_c, x_t in places + [(k, 12) for k in range(3, 31, 3)]:
        counts = Counts(x_c, 80, x_t, 70)
        arms = bernoulli("y", 80, x_c), bernoulli("y", 70, x_t)
        row = rows.compare(Key("y", "treatment"), "conversion", *arms).cut(test)
        assert row.method == "exact"
        assert row.rejected == (row.p_value < test.level), counts
        assert row.scale == scale, counts
        shown = row.lift if row.scale == "lift" else row.diff
        ends = interval(counts, row.scale, (test.tail, test.tail))
        for end, own, way in ((shown.lower, ends[0], "greater"), (shown.upper, ends[1], "less")):
            if side in (way, "two-sided"):
                assert end == own or (not row.rejected and end == null), counts
        found.add((row.rejected, not x_c, not x_t))
    assert len(found) >= 3


@pytest.mark.parametrize(
    ("n_c", "n_t", "control", "treatment"), [(12, 12, 0.0015, 0.49), (8, 20, 0.355, 0.12)]
)
def test_the_interval_a_row_shows_holds_the_truth_in_95_of_100(n_c, n_t, control, treatment):
    """The request decides the scale of the interval shown, so the data cannot choose it."""
    covered = 0.0
    for x_c, x_t in itertools.product(range(n_c + 1), range(n_t + 1)):
        arms = bernoulli("y", n_c, x_c), bernoulli("y", n_t, x_t)
        row = rows.compare(Key("y", "treatment"), "conversion", *arms).cut(Test(0.05))
        if row.scale == "lift":
            shown, truth = row.lift, treatment / control - 1
        else:
            shown, truth = row.diff, treatment - control
        lower = -math.inf if shown.lower is None else shown.lower
        upper = math.inf if shown.upper is None else shown.upper
        if lower <= truth <= upper:
            covered += stats.binom.pmf(x_c, n_c, control) * stats.binom.pmf(x_t, n_t, treatment)
    assert covered >= 0.95, covered


def held(x_c, n_c, x_t, n_t):
    arms = [("a", x_c, n_c), ("b", x_t, n_t)]
    rows = [(arm, int(k < x)) for arm, x, n in arms for k in range(n)]
    return pl.DataFrame(rows, schema=["arm", "y"], orient="row")


def test_a_margin_of_the_lift_is_shown_on_the_lift_where_control_converts_no_one():
    guard = incr.conversion("y", role="guardrail", better="higher", margin_lift=0.5)
    row = incr.analyze(held(0, 50, 2, 50), arm="arm", control="a", metrics=[guard]).rows[0]
    assert (row.finding, row.scale, row.effect) == ("no_worse", "lift", None)
    assert row.effect_lower > -0.5 and row.p_value < 0.05


@pytest.mark.slow
def test_the_interval_a_guardrail_shows_holds_the_truth_as_often_as_it_says():
    """Every table's interval covers the truth at least as often as the least confidence it reads."""
    guard = incr.conversion("y", role="guardrail", better="higher", margin_lift=0.5)
    truth, covered, confidences = 0.2 / 0.5 - 1, 0.0, []
    for x_c, x_t in itertools.product(range(13), range(13)):
        row = incr.analyze(held(x_c, 12, x_t, 12), arm="arm", control="a", metrics=[guard]).rows[0]
        assert row.scale == "lift"
        lower = -math.inf if row.effect_lower is None else row.effect_lower
        upper = math.inf if row.effect_upper is None else row.effect_upper
        if lower <= truth <= upper:
            covered += stats.binom.pmf(x_c, 12, 0.5) * stats.binom.pmf(x_t, 12, 0.2)
        confidences.append(row.confidence)
    assert covered >= min(confidences), (covered, min(confidences))


@pytest.mark.parametrize(
    ("margin", "largest", "beyond"),
    [("margin_lift", 1e6, 1e16), ("margin_diff", math.nextafter(1.0, 0.0), 1e160)],
)
def test_the_largest_margins_are_tested_and_larger_ones_refused(margin, largest, beyond):
    """Past the floats' room for 1 plus a lift, or past any rate, there is nothing to test."""

    def ask(size):
        guard = incr.conversion("y", role="guardrail", better="lower", **{margin: size})
        return incr.analyze(held(10, 50, 15, 50), arm="arm", control="a", metrics=[guard]).rows[0]

    assert ask(largest).finding == "no_worse"
    for size in (1.001 * largest, beyond):
        with pytest.raises(incr.OutOfRange) as refused:
            ask(size)
        assert (refused.value.code, refused.value.field) == ("out_of_range", margin)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("counts", [(0, 3, 3, 3), (0, 50, 2, 40), (2, 2, 0, 1), (30, 60, 25, 60)])
def test_an_extreme_option_is_answered_or_refused(counts):
    table = held(*counts)
    margins = [{}] + [
        {"better": better, margin: size}
        for better in ("higher", "lower")
        for margin in ("margin_lift", "margin_diff")
        for size in (5e-324, 1e-17, 1.0 - 2.0**-53, 1e6, 1e16, 1.7e308)
    ]
    answered = 0
    for options, alpha in itertools.product(margins, (1e-300, 5e-9, 0.05, 0.999)):
        with contextlib.suppress(incr.IncrementError):
            metric = incr.conversion("y", **options)
            row = incr.analyze(table, arm="arm", control="a", metrics=[metric], alpha=alpha).rows[0]
            answered += row.finding is not None
    assert answered > 40


@pytest.mark.parametrize("use", ["alone", "member", "selected"])
@pytest.mark.parametrize("side", ["two-sided", "greater", "less"])
@pytest.mark.parametrize(("scale", "null"), [("lift", 0.0), ("lift", -0.02), ("diff", 0.01)])
@pytest.mark.parametrize("source", ["mean", "conversion", "no lift", "clusters"])
def test_a_large_row_is_tested_at_its_own_level_too(source, scale, null, side, use):
    """The same of Welch's and Fieller's tests, by estimates from far below to far above the null."""
    test, seen = Test(0.05, side, null, scale, use=use), set()
    base = -5.0 if source == "no lift" else 5.0  # below zero there is no lift to test
    noise = np.random.default_rng(3).normal(size=(2, 60))
    sizes = np.tile([3.0, 5.0], 30)
    for z in np.arange(-3.2, 3.3, 0.4):
        if source == "conversion":
            middle = 30_000 + 100_000 * null if scale == "diff" else 30_000 * (1 + null)
            arms = [bernoulli("y", 100_000, k) for k in (30_000, round(middle + 205 * z))]
            of = "conversion"
        else:
            shift = null + z / 7 if scale == "diff" else base * null + z / 7
            values, of = (noise[0] + base, noise[1] + base + shift), "mean"
            arms = [centred({"y": y}) for y in values]
            if source == "clusters":
                arms = [
                    centred({"y": y * sizes, SIZE: sizes}, third=True, units=240) for y in values
                ]
        row = rows.compare(Key("y", "treatment"), of, *arms).cut(test)
        if source == "no lift" and scale == "lift" and null:
            assert (row.p_value, row.rejected) == (1.0, None)  # no lift to hold the margin against
            continue
        shown = row.diff if row.scale == "diff" else row.lift
        above = side != "less" and shown.lower > null
        below = side != "greater" and shown.upper < null
        assert row.rejected == (above or below), z
        if row.p_value is not None:  # over clusters a margin in points has none
            assert row.rejected == (row.p_value < test.level), z
        seen.add(row.rejected)
    assert seen <= {False, True} and (len(seen) == 2 or not seen)


@pytest.mark.parametrize("case", cases("conversion_exact"))
def test_the_p_value_of_no_effect_agrees_with_r_exact2x2(case):
    """Every table of 30 against 30: the p-value's side of each level, and on the tables that are
    their own mirror image a p-value at least R's and at most 1% above it. Not at 1e-9: the package
    raises its largest chance by 0.4% and tries only rates the data allow, which exact2x2 does not."""
    inputs, expected = case["inputs"], case["expected"]
    n, m = inputs["n_control"], inputs["n_treatment"]
    theirs = np.array(expected["p_values"])
    ours = np.array(
        [
            [p_value(Counts(x, n, y, m), "lift", "two-sided", 0.0) for y in range(m + 1)]
            for x in range(n + 1)
        ]
    )
    for level in inputs["levels"]:
        differ = [
            (x, y, ours[x, y], theirs[x, y])
            for x, y in np.argwhere((ours < level) != (theirs < level)).tolist()
        ]
        assert not differ, (level, differ)
    # exact2x2 breaks the tie between a table and its mirror image by rounding, so only x + y = n,
    # where there is no tie, is held to 1%; below 1e-6 the 2e-9 the package adds itself is too
    # large a share to compare.
    off = [
        (x, n - x, ours[x, n - x], theirs[x, n - x])
        for x in range(n + 1)
        if theirs[x, n - x] >= 1e-6
        and not theirs[x, n - x] <= ours[x, n - x] <= 1.01 * theirs[x, n - x]
    ]
    assert not off, off
