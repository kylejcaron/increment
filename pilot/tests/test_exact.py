"""The exact test of two conversion rates, held against its definition and hand-worked values."""

import math

import numpy as np
import pytest
from incr.errors import OutOfRange
from incr.exact import Conversions, Counts, difference, difference_p_value
from scipy import stats

SIDES = ("two-sided", "greater", "less")
TABLES = [
    Counts(12, 200, 25, 200),
    Counts(22, 100, 39, 300),
    Counts(30, 300, 15, 290),  # more units than are always summed in full
    Counts(180, 200, 195, 200),
    Counts(1, 5, 4, 4),
    Counts(7, 400, 0, 20),
    Counts(0, 40, 6, 40),
]


def by_definition(counts, side, null, beta):
    """The largest tail of n_c X_t - n_t X_c over control rates, from the whole joint table."""
    x_c, n_c, x_t, n_t = counts
    i, j = np.arange(n_c + 1), np.arange(n_t + 1)
    order, seen = n_c * j[None] - n_t * i[:, None], n_c * x_t - n_t * x_c
    low = stats.beta.ppf(beta / 2, x_c, n_c - x_c + 1) if x_c else 0.0
    high = stats.beta.isf(beta / 2, x_c + 1, n_c - x_c) if x_c < n_c else 1.0
    if side == "less":
        high = min(high, 1 / (1 + null))
        if high < low:  # control alone rules the null out
            return beta
    found = 0.0
    for q in np.linspace(low, high, 400):
        control = stats.binom.pmf(i, n_c, q)
        treatment = stats.binom.pmf(j, n_t, min(q * (1 + null), 1.0))
        tail = order >= seen if side == "greater" else order <= seen
        found = max(found, float(control @ tail @ treatment))
    return min(1.0, beta + found)


@pytest.mark.parametrize(
    ("counts", "null"),
    [*zip(TABLES, [0.0, -0.2, 0.0, 0.0, 0.5, -0.2, 0.0], strict=True), (TABLES[3], 0.5)],
    ids=str,
)
def test_the_p_value_is_the_largest_over_the_control_rate(counts, null):
    sides = {side: by_definition(counts, side, null, 1e-6) for side in ("greater", "less")}
    sides["two-sided"] = min(1.0, 2 * min(sides.values()))
    for side, wanted in sides.items():
        found = Conversions(counts).p_value(0.05, side, null)
        # Never below, and above by at most what the search and this grid leave.
        assert wanted * (1 - 1e-9) <= found <= wanted + 2e-3 * max(wanted, 0.05), side


def test_the_control_share_of_beta_is_a_thirty_second_of_a_small_level():
    """At level 1e-5 the control rate takes level / 32 of the chance, not 1e-6; the p-value shows it."""
    counts = Counts(0, 80, 6, 80)
    found = Conversions(counts).p_value(1e-5, "greater", 0.0)
    wanted = by_definition(counts, "greater", 0.0, 1e-5 / 32)
    assert wanted * (1 - 1e-9) <= found <= wanted + 2e-3 * wanted


def test_hand_worked_p_values():
    # One unit an arm, one conversion, in control: q(1 - q) is at most 1/4.
    one = Conversions(Counts(1, 1, 0, 1))
    assert one.p_value(0.05, "less") == pytest.approx(1 / 4 + 1e-6, abs=2e-5)
    assert one.p_value(0.05) == pytest.approx(1 / 2 + 2e-6, abs=4e-5)
    assert one.p_value(0.05, "greater") == 1.0
    # Three of three against none of three: q^3 (1 - q)^3 is at most 1/64.
    assert Conversions(Counts(0, 3, 3, 3)).p_value(0.05, "greater") == pytest.approx(
        1 / 64 + 1e-6, abs=4e-6
    )
    # Nobody converts: the data say nothing.
    assert Conversions(Counts(0, 40, 0, 40)).cut(0.05).p_value == 1.0


@pytest.mark.parametrize(
    ("counts", "side"),
    [*((one, "two-sided") for one in TABLES), (TABLES[1], "greater"), (TABLES[3], "less")],
    ids=str,
)
def test_the_set_holds_the_lifts_not_rejected(counts, side):
    level, pair = 0.05, Conversions(counts)
    found = pair.cut(level, side)

    def rejected(null):
        return Conversions(counts).p_value(level, side, null) < level

    if found.lower not in (None, -1.0):
        assert rejected(found.lower - 1e-9)
        assert not rejected((1 + found.lower) * 1.001 - 1)
    if found.upper is not None:
        assert rejected(found.upper + 1e-9 * (1 + found.upper))
        assert not rejected((1 + found.upper) / 1.001 - 1)
    if found.point is not None:
        assert found.lower is None or found.lower <= found.point
        assert found.upper is None or found.point <= found.upper
    assert (found.direction is not None) == (found.p_value < level)


@pytest.mark.parametrize(
    ("counts", "side", "point", "lower", "upper_open", "direction"),
    [
        ((12, 200, 25, 200), "two-sided", 25 / 12 - 1, "found", False, None),
        ((12, 200, 30, 200), "greater", 30 / 12 - 1, "found", True, "higher"),
        ((12, 200, 25, 200), "less", 25 / 12 - 1, None, False, None),
        ((100, 200, 60, 200), "two-sided", 60 / 100 - 1, "found", False, "lower"),
        # The order used, the plain difference of the rates, does not rule out a rate of 0 here.
        ((60, 200, 20, 200), "two-sided", 20 / 60 - 1, -1.0, False, "lower"),
        ((25, 200, 0, 200), "two-sided", -1.0, -1.0, False, "lower"),
        ((0, 40, 10, 40), "two-sided", None, "found", True, "higher"),
        ((0, 40, 10, 40), "less", None, None, True, None),
        ((0, 40, 0, 40), "two-sided", None, -1.0, True, None),
    ],
)
def test_the_shape_of_the_set(counts, side, point, lower, upper_open, direction):
    """An end the test did not ask for is None; -1 is a bound that was looked for, and is no higher."""
    found = Conversions(Counts(*counts)).cut(0.05, side)
    assert found.point == (None if point is None else pytest.approx(point, rel=1e-12))
    ends = "found" if found.lower not in (None, -1.0) else found.lower
    assert (ends, found.upper is None) == (lower, upper_open)
    assert found.direction == direction


@pytest.mark.parametrize("side", SIDES)
def test_the_verdict_agrees_with_the_set_however_near_the_null_is_to_its_end(side):
    pair = Conversions(Counts(22, 100, 39, 300))
    ends = pair.cut(0.05, side)[1:3]
    for end in (end for end in ends if end not in (None, -1.0)):
        for off in (-1e-3, -1e-4, -1e-5, -1e-7, 0.0, 1e-7, 1e-5, 1e-4, 1e-3):
            null = (1 + end) * (1 + off) - 1
            found = pair.cut(0.05, side, null)
            below = found.lower is not None and null < found.lower
            outside = below or (found.upper is not None and null > found.upper)
            assert (found.direction is not None) == outside, off


def test_a_later_cut_is_the_one_a_fresh_pair_gives():
    for counts in (Counts(25, 300, 41, 280), Counts(150, 300, 160, 300)):
        kept = Conversions(counts)
        for level, side, null in [
            (0.05, "two-sided", 0.0),
            (0.05, "two-sided", 0.0),
            (0.01, "two-sided", 0.0),
            (1e-5, "greater", -0.1),
            (0.2, "less", 0.3),
            (0.05, "greater", 0.0),
        ]:
            found = kept.cut(level, side, null)
            assert found == Conversions(counts).cut(level, side, null)
            assert found.p_value == kept.p_value(level, side, null)


def test_a_stricter_level_widens_the_set():
    pair = Conversions(Counts(25, 300, 41, 280))
    cuts = [pair.cut(level) for level in (0.2, 0.05, 0.01, 1e-4, 1e-6)]
    for wide, narrow in zip(cuts[1:], cuts, strict=False):
        assert wide.lower < narrow.lower and wide.upper > narrow.upper


def test_few_conversions_among_very_many_units():
    """The counts are Poisson then, and the difference of two is Skellam's."""
    found = Conversions(Counts(5, 10**9, 25, 10**9)).cut(0.05)
    most = stats.chi2.isf(5e-7, 12) / 2  # the largest mean that gives 5 or fewer this rarely
    assert found.point == 4.0 and found.direction == "higher"
    assert found.p_value == pytest.approx(2 * (1e-6 + stats.skellam.sf(19, most, most)), rel=1e-3)


@pytest.mark.parametrize(
    ("counts", "level", "field"),
    [
        (Counts(12, 200, 25, 200), 1e-12, "alpha"),
        (Counts(60_000_000, 10**8, 60_000_100, 10**8), 5e-8, "alpha"),
        (Counts(5, 10**9 + 1, 9, 100), 0.05, "units"),
    ],
)
def test_what_the_test_cannot_resolve_is_refused_with_a_route(counts, level, field):
    for ask in (Conversions(counts).cut, Conversions(counts).p_value):
        with pytest.raises(OutOfRange) as refused:
            ask(level)
        assert refused.value.field == field and refused.value.route


def test_the_difference_is_the_published_score_interval():
    # Newcombe (1998), table II, the Miettinen-Nurminen rows: treatment first there.
    for counts, lower, upper in [
        (Counts(48, 80, 56, 70), 0.0528, 0.3382),
        (Counts(3, 10, 9, 10), 0.1700, 0.8406),
        (Counts(0, 29, 5, 56), -0.0326, 0.1933),
    ]:
        _, _, *ends = difference(counts, 0.05)
        assert ends == pytest.approx([lower, upper], abs=5e-5)


@pytest.mark.parametrize("counts", [TABLES[1], *TABLES[5:]], ids=str)
def test_the_score_test_of_the_difference(counts):
    x_c, n_c, x_t, n_t = counts
    point, se, lower, upper = difference(counts, 0.1)
    assert point == pytest.approx(x_t / n_t - x_c / n_c, rel=1e-12)
    arms = [np.repeat([1.0, 0.0], [x, n - x]) for x, n in ((x_c, n_c), (x_t, n_t))]
    assert se == pytest.approx(math.sqrt(sum(a.var(ddof=1) / len(a) for a in arms)), rel=1e-12)
    # At no difference the likeliest rate is the pooled one.
    units, pooled = n_c + n_t, (x_c + x_t) / (n_c + n_t)
    error = math.sqrt(pooled * (1 - pooled) * (1 / n_c + 1 / n_t) * units / (units - 1))
    for side, tail in [("greater", stats.norm.sf), ("less", stats.norm.cdf)]:
        assert difference_p_value(counts, side, 0.0) == pytest.approx(tail(point / error), rel=1e-9)
    for end in (lower, upper):
        assert difference_p_value(counts, "two-sided", end) == pytest.approx(0.1, rel=1e-7)


def test_a_difference_at_the_edge():
    point, se, lower, upper = difference(Counts(0, 1, 1, 1), 0.05)
    assert (point, se, upper) == (1.0, None, 1.0) and -1.0 < lower < 1.0
    assert difference(Counts(4, 4, 5, 5), 0.05)[:2] == (0.0, None)
    assert difference_p_value(Counts(3, 10, 4, 10), "greater", -1.5) == 0.0
    assert difference_p_value(Counts(3, 10, 3, 10), "two-sided", 0.0) == 1.0
