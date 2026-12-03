"""Switchback contrast rows that exercise the percent-lift readout cases."""

from __future__ import annotations

from increment.estimation.contrast import estimate_contrast
from increment.estimation.contrast_results import ContrastResult
from tests.estimation.test_contrast import (
    RATIO_UNITS,
    _make_window_stats,
    _percent_row,
    _sample,
    _window_procedure,
)


def bounded_row(alternative: str = "two-sided") -> ContrastResult:
    """Percent lift 2/11 with bounded Fieller set (Task 4's bounded example)."""
    return _percent_row(_sample((2, 3, 1), (10, 12, 11)), alternative=alternative)


def point_only_row(alternative: str = "two-sided") -> ContrastResult:
    """Percent point 2 with an unbounded kept set (Task 4's weak example)."""
    return _percent_row(_sample((2, 3, 1), (2, 0, 1)), alternative=alternative)


def ratio_row() -> ContrastResult:
    """A ratio-aggregated window row: no percent point."""
    stats = _make_window_stats(*RATIO_UNITS, aggregation="ratio")
    (row,) = estimate_contrast(stats, _window_procedure()).results
    return row
