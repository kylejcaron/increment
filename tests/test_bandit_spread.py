"""Whether a table shows that arms were handed out by a property, and the weights that spread each
arm over the bins of the properties as the compared units are spread."""

import numpy as np
import pytest
from scipy import stats

from increment.assignment import spread

FLAG = 0.001  # the chance under which the table shows that arms were handed out by a property


def units_of(table):
    """One entry per unit of a table of counts: its row (the bin) and its column (the arm)."""
    bins, arms = np.indices(table.shape)
    return np.repeat(bins.ravel(), table.ravel()), np.repeat(arms.ravel(), table.ravel())


def chance_of(table):
    """SciPy's chance that a table's rows and columns are independent, by Pearson's chi-square."""
    return stats.chi2_contingency(np.asarray(table), correction=False).pvalue


def yes(k, n):
    """n outcomes of a yes or no metric, k of them yes."""
    return [1.0] * k + [0.0] * (n - k)


def per_unit(rows):
    """Each unit's cell, arm and outcome, from rows of (cell, arm, outcomes)."""
    cell = np.concatenate([np.full(len(y), c) for c, _, y in rows])
    arm = np.concatenate([np.full(len(y), a) for _, a, y in rows])
    y = np.concatenate([np.asarray(v, dtype=float) for _, _, v in rows])
    return cell, arm, y


def sums_of(cell, arm, y, cells, arms):
    """The (cell, arm) counts, sums and sums of squares that `weigh` takes."""
    key = cell * arms + arm
    shape = (cells, arms)
    n = np.bincount(key, minlength=cells * arms).reshape(shape).astype(float)
    s = np.bincount(key, weights=y, minlength=cells * arms).reshape(shape)
    q = np.bincount(key, weights=y * y, minlength=cells * arms).reshape(shape)
    return n, s, q


def weight_by_bin(bin_, arm):
    """One property: a unit weighs the set's units in its bin over its arm's units in its bin."""
    key = bin_ * (int(arm.max()) + 1) + arm
    return np.bincount(bin_)[bin_] / np.bincount(key)[key]


def estimates_of(y, w):
    """The mean, the variance of the mean and the effective count, from the definitions."""
    sw = w.sum()
    m = (w * y).sum() / sw
    return m, (w * w * (y - m) ** 2).sum() / sw**2, sw**2 / (w * w).sum()


def expected_of(cell, arm, y, w, compared):
    """Each compared arm's (mean, variance, count) from per-unit outcomes and weights."""
    rows = [estimates_of(y[arm == a], w[arm == a]) for a in compared]
    mean, variance, count = (np.array(column) for column in zip(*rows, strict=True))
    return mean, variance, count


def assert_weighed(got, expected):
    mean, variance, count = expected
    np.testing.assert_allclose(got.mean, mean, rtol=1e-9)
    np.testing.assert_allclose(got.variance, variance, rtol=1e-9)
    np.testing.assert_allclose(got.count, count, rtol=1e-9)


# handed_out_by


def test_arms_spread_alike_over_the_bins_are_not_handed_out():
    code, arm = units_of(np.array([[50, 50], [30, 30], [20, 20]]))
    assert not spread.handed_out_by(code, arm, 2)


def test_an_arm_with_most_of_one_bin_was_handed_out():
    # arm 0 has 93 of the 100 units of bin 0 and 3 of the 100 units of bin 1
    code, arm = units_of(np.array([[93, 7], [3, 97]]))
    assert spread.handed_out_by(code, arm, 2)


# A chance just above the limit, one just under it, and a clear case.
NEAR_LIMIT = [
    [[69, 181], [104, 146]],
    [[81, 169], [117, 133]],
    [[100, 20, 20], [20, 100, 20], [20, 20, 100]],
]


@pytest.mark.parametrize("table", NEAR_LIMIT)
def test_the_flag_is_scipys_chi_square_under_the_limit(table):
    code, arm = units_of(np.array(table))
    assert spread.handed_out_by(code, arm, len(table[0])) == (chance_of(table) < FLAG)


# Its bin expects 150 * 160 / 10160 < 5 units of the rarest arm and leaves the test. With it
# in, the table's chance is under the limit; without it, the units are spread alike.
THIN = np.array([[5, 5000], [5, 5000], [150, 0]])


def test_a_bin_expecting_under_five_units_of_the_rarest_arm_is_left_out():
    code, arm = units_of(THIN)
    assert chance_of(THIN) < FLAG
    assert spread.handed_out_by(code, arm, 2) == (chance_of(THIN[:2]) < FLAG)
    assert not spread.handed_out_by(code, arm, 2)


# Arms 0 and 1 are handed out by the bins; arm 2 has 4 units in each bin, under the 5 a bin
# expects of the rarest arm, so both bins would leave the test if every arm were kept in it.
HANDFUL = np.array([[900, 100, 4], [100, 900, 4]])


def test_a_third_arm_with_a_handful_of_units_does_not_hide_a_property_the_others_show():
    code, arm = units_of(HANDFUL)
    assert chance_of(HANDFUL[:, :2]) < FLAG
    assert spread.handed_out_by(code, arm, 3)


def test_a_third_arm_with_a_handful_of_units_does_not_flag_arms_spread_alike():
    code, arm = units_of(np.array([[500, 500, 4], [500, 500, 4]]))
    assert not spread.handed_out_by(code, arm, 3)


# Bin `free` holds 1,006 of the 1,262 units, about 80%. Arms 0 and 1 are handed out 90/10 on free
# and 10/90 on pro; arm 2 has 6 units in each bin. Pro expects 2.4 units of arm 2, under the 5 the
# flag asks, so pro leaves the test and `free` alone holds most units. The two arms in the two
# bins still show the dependence, so the property is flagged.
MAJORITY = np.array([[900, 100, 6], [25, 225, 6]])


def test_a_bin_left_out_beside_a_rare_arm_is_tested_again_without_that_arm():
    code, arm = units_of(MAJORITY)
    assert chance_of(MAJORITY[:, :2]) < FLAG
    assert spread.handed_out_by(code, arm, 3)


def test_a_flag_the_bins_show_before_the_rarest_arm_leaves_is_kept():
    """Arms A and B are spread over two large bins; the rarest arm C has 40 units, all in the first.
    Ten small bins expect under 5 of C and leave; then C is the rarest, and without it A and B look
    spread alike. The two large bins alone show C's dependence (chi-square about 40, 2 df), so the
    property stays flagged.
    """
    table = np.array([[1000, 1000, 40], [1000, 1000, 0]] + [[250, 250, 0]] * 10)
    code, arm = units_of(table)
    assert chance_of(table[:2]) < FLAG
    assert spread.handed_out_by(code, arm, 3)


def test_one_bin_or_one_arm_with_units_is_not_handed_out():
    code, arm = units_of(np.array([[93, 7]]))
    assert not spread.handed_out_by(code, arm, 2)
    code, arm = units_of(np.array([[93, 0], [3, 0]]))
    assert not spread.handed_out_by(code, arm, 2)


def test_an_arm_with_no_unit_changes_nothing():
    code, arm = units_of(np.array([[93, 7], [3, 97]]))
    assert spread.handed_out_by(code, arm, 3)


# weigh


@pytest.mark.parametrize("kind", ["yes_or_no", "number"])
def test_one_property_weights_each_arm_over_the_bins_of_the_set(kind):
    # arm 0 has 90 units in bin 0 and 10 in bin 1; arm 1 has 10 and 90, as in the brief
    if kind == "yes_or_no":
        outcomes = [yes(72, 90), yes(3, 10), yes(2, 10), yes(54, 90)]
    else:
        outcomes = [
            np.linspace(2.0, 6.0, 90),
            np.linspace(0.5, 3.5, 10),
            np.linspace(1.0, 10.0, 10),
            np.linspace(4.0, 8.0, 90),
        ]
    cell, arm, y = per_unit(
        [(0, 0, outcomes[0]), (0, 1, outcomes[1]), (1, 0, outcomes[2]), (1, 1, outcomes[3])]
    )
    n, s, q = sums_of(cell, arm, y, cells=2, arms=2)
    compared = np.array([0, 1])
    got = spread.weigh(n, s, q, [np.array([0, 1])], compared)
    w = weight_by_bin(cell, arm)
    assert_weighed(got, expected_of(cell, arm, y, w, compared))


def test_arms_spread_alike_in_every_cell_keep_every_weight_at_one():
    rows = [
        (0, 0, yes(7, 10)),
        (0, 1, yes(4, 10)),
        (1, 0, yes(5, 20)),
        (1, 1, yes(16, 20)),
        (2, 0, yes(12, 30)),
        (2, 1, yes(20, 30)),
        (3, 0, yes(1, 5)),
        (3, 1, yes(3, 5)),
    ]  # four cells of two properties, each spread alike over the two arms
    cell, arm, y = per_unit(rows)
    n, s, q = sums_of(cell, arm, y, cells=4, arms=2)
    compared = np.array([0, 1])
    bins = [np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])]
    got = spread.weigh(n, s, q, bins, compared)
    ones = np.ones(y.size)
    assert_weighed(got, expected_of(cell, arm, y, ones, compared))
    np.testing.assert_allclose(got.count, n.sum(axis=0))


def test_a_bin_where_a_compared_arm_has_no_unit_leaves_for_every_arm():
    # arm 1 is compared and has no unit in bin 2, so bin 2 leaves; arm 2 is not compared
    rows = [
        (0, 0, yes(6, 20)),
        (0, 1, yes(3, 10)),
        (0, 2, yes(2, 5)),
        (1, 0, yes(10, 30)),
        (1, 1, yes(12, 30)),
        (1, 2, yes(4, 10)),
        (2, 0, yes(5, 12)),
        (2, 2, yes(6, 8)),
    ]
    cell, arm, y = per_unit(rows)
    n, s, q = sums_of(cell, arm, y, cells=3, arms=3)
    compared = np.array([0, 1])
    got = spread.weigh(n, s, q, [np.array([0, 1, 2])], compared)
    kept = cell < 2
    w = weight_by_bin(cell[kept], arm[kept])
    assert_weighed(got, expected_of(cell[kept], arm[kept], y[kept], w, compared))


def test_a_bin_missing_an_arm_not_compared_stays():
    # arm 2 is not compared and has no unit in bin 2; both compared arms are in every bin
    rows = [
        (0, 0, yes(6, 20)),
        (0, 1, yes(3, 10)),
        (0, 2, yes(2, 5)),
        (1, 0, yes(10, 30)),
        (1, 1, yes(12, 30)),
        (1, 2, yes(4, 10)),
        (2, 0, yes(5, 12)),
        (2, 1, yes(6, 8)),
    ]
    cell, arm, y = per_unit(rows)
    n, s, q = sums_of(cell, arm, y, cells=3, arms=3)
    compared = np.array([0, 1])
    got = spread.weigh(n, s, q, [np.array([0, 1, 2])], compared)
    w = weight_by_bin(cell, arm)
    assert_weighed(got, expected_of(cell, arm, y, w, compared))


def test_a_bin_with_no_unit_of_a_compared_arm_leaves_as_if_its_units_were_absent():
    # the first property's value 2 is held by cell 3 alone, and only arm 2, not compared, is there
    counts = np.array([[30, 10, 5], [10, 40, 5], [20, 5, 10], [0, 0, 8]], dtype=float)
    bins = [np.array([0, 0, 1, 2]), np.array([0, 1, 0, 1])]
    compared = np.array([0, 1])
    keep, w = spread.weights_of(counts, bins, compared)
    ref_keep, ref_w = spread.weights_of(counts[:3], [b[:3] for b in bins], compared)
    assert keep.tolist() == [True, True, True, False]
    assert ref_keep.all()
    np.testing.assert_allclose(w, ref_w, rtol=1e-9)


def test_a_bin_left_bare_by_a_leaving_bin_leaves_in_the_next_round():
    # the first property's bin 1 holds cells 2 and 3; cell 3 leaves in round one, through the
    # second property's bin 2, and cell 2 has no unit of arm 0, so that bin leaves in round two
    counts = np.array([[30, 10, 5], [10, 40, 5], [0, 10, 5], [5, 0, 8]], dtype=float)
    bins = [np.array([0, 0, 1, 1]), np.array([0, 1, 1, 2])]
    keep, _ = spread.weights_of(counts, bins, np.array([0, 1]))
    assert keep.tolist() == [True, True, False, False]


def test_no_cell_left_gives_none():
    # each bin holds one compared arm and not the other, so both bins leave
    cell, arm, y = per_unit([(0, 0, yes(3, 10)), (1, 1, yes(4, 10))])
    n, s, q = sums_of(cell, arm, y, cells=2, arms=2)
    assert spread.weigh(n, s, q, [np.array([0, 1])], np.array([0, 1])) is None


def test_two_properties_spread_each_compared_arm_over_each_property():
    counts = np.array([[30, 10, 5], [10, 40, 5], [20, 5, 10], [5, 15, 20]], dtype=float)
    bins = [np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])]
    compared = np.array([0, 1])
    keep, w = spread.weights_of(counts, bins, compared)
    assert keep.all()
    total = counts.sum()
    for b in bins:
        for k, a in enumerate(compared):
            weighted = counts[:, a] * w[:, k]
            for value in np.unique(b):
                share = weighted[b == value].sum() / weighted.sum()
                target = counts[b == value].sum() / total
                assert share == pytest.approx(target, abs=1e-6)


def test_the_count_is_never_above_the_arm_units():
    compared = np.array([0, 1])
    cell, arm, y = per_unit(
        [
            (0, 0, yes(6, 20)),
            (0, 1, yes(3, 10)),
            (0, 2, yes(2, 5)),
            (1, 0, yes(10, 30)),
            (1, 1, yes(12, 30)),
            (1, 2, yes(4, 10)),
            (2, 0, yes(5, 12)),
            (2, 1, yes(6, 8)),
            (2, 2, yes(1, 4)),
        ]
    )
    n, s, q = sums_of(cell, arm, y, cells=3, arms=3)
    got = spread.weigh(n, s, q, [np.array([0, 1, 2])], compared)
    assert np.all(got.count <= n[:, compared].sum(axis=0) + 1e-9)
    counts = np.array([[30, 10, 5], [10, 40, 5], [20, 5, 10], [5, 15, 20]], dtype=float)
    bins = [np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])]
    # every outcome is 1, so the sums of outcomes and of their squares are the counts
    two = spread.weigh(counts, counts, counts, bins, compared)
    assert np.all(two.count <= counts[:, compared].sum(axis=0) + 1e-9)


# cells_of


def test_cells_are_the_combinations_of_bins_that_occur():
    first = np.array([0, 0, 1, 1, 2, 2])
    second = np.array([0, 1, 0, 0, 1, 1])
    cells = spread.cells_of([first, second])
    np.testing.assert_array_equal(cells.of, [0, 1, 2, 2, 3, 3])
    np.testing.assert_array_equal(cells.bins[0], [0, 0, 1, 2])
    np.testing.assert_array_equal(cells.bins[1], [0, 1, 0, 1])
    np.testing.assert_array_equal(cells.bins[0][cells.of], first)
    np.testing.assert_array_equal(cells.bins[1][cells.of], second)
