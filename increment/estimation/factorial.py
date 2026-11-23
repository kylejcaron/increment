"""Analyze a fixed-horizon interaction in a randomized two-by-two experiment."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import fsum, isclose, isfinite, ulp
from typing import Literal

from increment.errors import InvalidRequestError, raiser, refusals
from increment.estimation._fixed_horizon import _joint_additive_bounds
from increment.estimation.armstats import IndependentMeanComponent, IndependentMeanReference

_REFUSALS = refusals(
    InvalidRequestError,
    {
        "estimation.factorial.invalid_design": (
            "Name two distinct factors and two levels per factor. Supply four positive "
            "joint assignment probabilities summing to one in order 00, 10, 01, 11."
        ),
        "estimation.factorial.invalid_unit": (
            "Unit {unit_id!r} must have a nonempty ID, two declared levels and a finite outcome."
        ),
        "estimation.factorial.duplicate_unit": (
            "Unit {unit_id!r} is listed more than once. Use one outcome per assigned unit."
        ),
        "estimation.factorial.missing_cell": (
            "Factor levels {levels} have {count} observations; include at least two "
            "independently assigned units per combination."
        ),
        "estimation.factorial.numeric_range": (
            "The interaction or its sampling variance is outside the supported numeric range."
        ),
        "estimation.factorial.invalid_alpha": (
            "Choose an error probability strictly between zero and one, with a representable half."
        ),
    },
)
_raise = raiser(_REFUSALS)


@dataclass(frozen=True, slots=True)
class FactorialDesign:
    """The two ordered factors and joint probabilities in order 00, 10, 01, 11."""

    first_factor: str
    second_factor: str
    first_levels: tuple[str, str]
    second_levels: tuple[str, str]
    cell_probabilities: tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class FactorialUnit:
    """One complete outcome for a unit assigned to both factor levels."""

    unit_id: str
    first_level: str
    second_level: str
    outcome: float


@dataclass(frozen=True, slots=True)
class FactorialCell:
    """The observed count and mean for one declared factor combination."""

    first_level: str
    second_level: str
    count: int
    mean: float


@dataclass(frozen=True, slots=True)
class FactorialInteraction:
    """Additive difference of differences with an approximate Welch interval, if estimable."""

    design: FactorialDesign
    cells: tuple[FactorialCell, ...]
    effect: float
    standard_error: float
    df: float | None
    alpha: float
    lower: float | None
    upper: float | None
    interval_unavailable_reason: (
        Literal["zero_within_cell_variation", "interval_endpoints_unrepresentable"] | None
    )


def _declared_levels(design: FactorialDesign) -> tuple[tuple[str, str], ...]:
    factors = (design.first_factor, design.second_factor)
    names = (factors, design.first_levels, design.second_levels)
    probabilities = design.cell_probabilities
    if (
        any(len(pair) != 2 or not all(pair) or pair[0] == pair[1] for pair in names)
        or len(probabilities) != 4
        or not all(0.0 < p < 1.0 for p in probabilities)
        or not isclose(fsum(probabilities), 1.0, rel_tol=0.0, abs_tol=4 * ulp(1.0))
    ):
        _raise("estimation.factorial.invalid_design")
    return tuple(
        (first, second) for second in design.second_levels for first in design.first_levels
    )


def _assigned_outcomes(
    units: Sequence[FactorialUnit], levels: tuple[tuple[str, str], ...]
) -> dict[tuple[str, str], list[float]]:
    groups: dict[tuple[str, str], list[float]] = {cell: [] for cell in levels}
    seen: set[str] = set()
    for unit in units:
        cell = (unit.first_level, unit.second_level)
        if not unit.unit_id or cell not in groups or not isfinite(unit.outcome):
            _raise("estimation.factorial.invalid_unit", unit_id=unit.unit_id)
        if unit.unit_id in seen:
            _raise("estimation.factorial.duplicate_unit", unit_id=unit.unit_id)
        seen.add(unit.unit_id)
        groups[cell].append(unit.outcome)
    for cell, values in groups.items():
        if len(values) < 2:
            _raise("estimation.factorial.missing_cell", levels=cell, count=len(values))
    return groups


def _summarize(
    values: list[float], *, group_id: str, coefficient: float
) -> tuple[IndependentMeanComponent, Fraction]:
    n = len(values)
    try:
        mean = sum((Fraction(value) for value in values), Fraction()) / n
        center = float(mean)
        correction = float(mean - Fraction(center))
        ss = fsum(fsum((value, -center, -correction)) ** 2 for value in values)
    except (OverflowError, ValueError):
        _raise("estimation.factorial.numeric_range")
    if not isfinite(ss) or (ss == 0.0 and any(value != center for value in values)):
        _raise("estimation.factorial.numeric_range")
    component = IndependentMeanComponent(
        group_id=group_id, n=n, mean=center, centered_sum_squares=ss, coefficient=coefficient
    )
    return component, mean


def estimate_factorial_interaction(
    units: Sequence[FactorialUnit], *, design: FactorialDesign, alpha: float = 0.05
) -> FactorialInteraction:
    """Estimate how the effect of the first factor changes at the second factor's other level.

    Args:
        units: Complete, independent assigned-unit outcomes at the same fixed horizon.
        design: Joint cell assignments fixed before enrollment; they need not factorize.
        alpha: Two-sided error probability for the approximate Welch interval.

    Returns:
        FactorialInteraction: The additive interaction, cell summaries and sampling uncertainty.
    """
    if not 0.0 < alpha < 1.0 or alpha / 2 == 0.0:
        _raise("estimation.factorial.invalid_alpha")
    groups = _assigned_outcomes(units, _declared_levels(design))
    cells = []
    components = []
    contrast = Fraction()
    for i, (levels, coefficient) in enumerate(zip(groups, (1, -1, -1, 1), strict=True)):
        component, mean = _summarize(groups[levels], group_id=str(i), coefficient=coefficient)
        cells.append(FactorialCell(*levels, component.n, component.mean))
        components.append(component)
        contrast += coefficient * mean
    try:
        effect = float(contrast)
    except OverflowError:
        _raise("estimation.factorial.numeric_range")
    if not any(component.centered_sum_squares > 0 for component in components):
        return FactorialInteraction(
            design, tuple(cells), effect, 0.0, None, alpha, None, None, "zero_within_cell_variation"
        )
    # The reference depends on cell residuals and weights, not their rounded levels.
    reference = IndependentMeanReference(
        alpha=alpha, components=tuple(c.model_copy(update={"mean": 0.0}) for c in components)
    )
    se, df = reference.se(), reference.df
    lower, upper = _joint_additive_bounds(effect, se, alpha, "two-sided", df)
    if lower is None or upper is None or not lower < effect < upper:
        return FactorialInteraction(
            design,
            tuple(cells),
            effect,
            se,
            df,
            alpha,
            None,
            None,
            "interval_endpoints_unrepresentable",
        )
    return FactorialInteraction(design, tuple(cells), effect, se, df, alpha, lower, upper, None)
