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


# handed_out_by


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


# kept_cells


def test_a_bin_left_bare_by_a_leaving_bin_leaves_in_the_next_round():
    # the first property's bin 1 holds cells 2 and 3; cell 3 leaves in round one, through the
    # second property's bin 2, and cell 2 has no unit of arm 0, so that bin leaves in round two
    counts = np.array([[30, 10, 5], [10, 40, 5], [0, 10, 5], [5, 0, 8]], dtype=float)
    bins = [np.array([0, 0, 1, 1]), np.array([0, 1, 1, 2])]
    keep = spread.kept_cells(counts, bins, np.array([0, 1]))
    assert keep.tolist() == [True, True, False, False]


# cells_of


def test_cells_are_the_combinations_of_bins_that_occur():
    first = np.array([0, 0, 1, 1, 2, 2])
    second = np.array([0, 1, 0, 0, 1, 1])
    of, bins = spread.cells_of([first, second])
    np.testing.assert_array_equal(of, [0, 1, 2, 2, 3, 3])
    np.testing.assert_array_equal(bins[0], [0, 0, 1, 2])
    np.testing.assert_array_equal(bins[1], [0, 1, 0, 1])


def test_many_properties_keep_each_unit_in_a_cell_of_its_own_bins():
    # Units share 200 profiles on the last 16 properties and differ in the first four. A product
    # of 20 widths of 16 wraps past 64 bits and drops the first four, so units that differ only
    # there would merge.
    rng = np.random.default_rng(20261230)
    profiles = rng.integers(0, 16, size=(200, 16))
    heads = rng.integers(0, 16, size=(3000, 4))
    rows = np.hstack([heads, profiles[rng.integers(0, 200, size=3000)]])
    of, bins = spread.cells_of([rows[:, p] for p in range(20)])
    for p in range(20):
        np.testing.assert_array_equal(bins[p][of], rows[:, p])
    assert len(bins[0]) == len(np.unique(rows, axis=0))
