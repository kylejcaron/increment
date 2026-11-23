"""A prespecified interaction uses four assigned means, not three arm lifts."""

from math import sqrt

import pytest

from increment.errors import CodedError
from increment.estimators import (
    FactorialDesign,
    FactorialUnit,
    estimate_factorial_interaction,
)

_DESIGN = FactorialDesign(
    first_factor="checkout",
    second_factor="offer",
    first_levels=("old", "new"),
    second_levels=("none", "offer"),
    cell_probabilities=(0.4, 0.1, 0.1, 0.4),
)


def _units(*outcomes):
    cells = (("old", "none"), ("new", "none"), ("old", "offer"), ("new", "offer"))
    return [
        FactorialUnit(f"{key}-{i}", *cell, value)
        for key, (cell, values) in enumerate(zip(cells, outcomes, strict=True))
        for i, value in enumerate(values)
    ]


def test_interaction_is_unweighted_and_uses_unequal_cell_variances():
    units = _units((-1, 1), (0, 2), (1, 3), (5, 9))
    result = estimate_factorial_interaction(units, design=_DESIGN)
    assert result.effect == pytest.approx(4)
    assert result.standard_error == pytest.approx(sqrt(7))
    assert result.df == pytest.approx(49 / 19)
    assert result.lower == pytest.approx(-5.2536904800)
    assert result.upper == pytest.approx(13.2536904800)


def test_reversed_cells_change_the_interaction_and_row_order_does_not():
    units = _units((-1, 1), (0, 2), (6, 8), (1, 3))
    result = estimate_factorial_interaction(units[::-1], design=_DESIGN)
    assert result.effect == pytest.approx(-6)
    assert result.lower == pytest.approx(-11.5528902104)
    assert result.upper == pytest.approx(-0.4471097896)


def test_reordering_identical_large_cells_does_not_create_an_interaction():
    units = _units((1.0, 1e16), (1e16, 1.0), (0.0, 0.0), (0.0, 0.0))
    result = estimate_factorial_interaction(units, design=_DESIGN)
    assert result.effect == pytest.approx(0.0, abs=1e-12)


def test_exact_point_without_variation_has_no_fitted_interval():
    result = estimate_factorial_interaction(
        _units((1, 1), (2, 2), (3, 3), (10, 10)), design=_DESIGN
    )
    assert result.effect == pytest.approx(6)
    assert result.lower is result.upper is result.df is None
    assert result.interval_unavailable_reason == "zero_within_cell_variation"


def test_positive_standard_error_does_not_produce_a_rounded_point_interval():
    units = _units((1.0, 1.0), (-1e-20, 1e-20), (0.0, 0.0), (0.0, 0.0))
    result = estimate_factorial_interaction(units, design=_DESIGN)
    assert result.effect == pytest.approx(1.0)
    assert result.standard_error == pytest.approx(1e-20, rel=1e-12, abs=0)
    assert result.lower is result.upper is None
    assert result.interval_unavailable_reason == "interval_endpoints_unrepresentable"


def test_common_large_offset_does_not_round_each_cell_mean_before_contrasting():
    a = 2.0**52
    units = _units((a, a + 1), (a, a), (a, a), (a, a + 1))
    assert estimate_factorial_interaction(units, design=_DESIGN).effect == pytest.approx(1)


@pytest.mark.parametrize("invalid", ["missing_cell", "duplicate_unit"])
def test_refuses_incomplete_or_non_independent_assignments(invalid):
    units = _units((-1, 1), (0, 2), (1, 3), (6, 8))
    if invalid == "missing_cell":
        units = units[:-2]
    else:
        units[-1] = FactorialUnit(units[0].unit_id, "new", "offer", 8)
    with pytest.raises(CodedError) as exc:
        estimate_factorial_interaction(units, design=_DESIGN)
    assert exc.value.code == f"estimation.factorial.{invalid}"
