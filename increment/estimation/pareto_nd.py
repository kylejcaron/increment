"""Joint-normal Pareto probabilities for an ordered vector of effects."""

from __future__ import annotations

from itertools import combinations
from math import isfinite, sqrt
from typing import TYPE_CHECKING

import numpy as np

from increment.errors import refuse
from increment.estimation.pareto import (
    _MATH,
    ParetoProbabilities,
    _covariance_root,
    _probability,
    _projection,
    _standard_draws,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

    _FloatArray = NDArray[np.float64]
    _Mask = np.bool_ | NDArray[np.bool_]

PARETO_ND_METHOD = "joint_normal_nd_v1"


def _dominance(
    noise: _FloatArray, radius: float, offset: _FloatArray, direction: _FloatArray
) -> tuple[_Mask, _Mask]:
    nonnegative = nonpositive = np.bool_(True)
    positive = negative = np.bool_(False)
    for shift, coefficients in zip(offset, direction, strict=True):
        comparison = _projection(noise, radius, shift, coefficients)
        nonnegative = nonnegative & (comparison >= 0)
        nonpositive = nonpositive & (comparison <= 0)
        positive = positive | (comparison > 0)
        negative = negative | (comparison < 0)
        if (
            isinstance(nonnegative, np.bool_)
            and not nonnegative
            and isinstance(nonpositive, np.bool_)
            and not nonpositive
        ):
            break
    return nonnegative & positive, nonpositive & negative


def pareto_probabilities_nd(
    means: _FloatArray,
    covariance: _FloatArray,
    *,
    guardrail: tuple[int, float] | None,
) -> ParetoProbabilities:
    """Calculate feasibility and feasibility-and-nondominance, control first."""
    if (
        means.ndim != 2
        or means.shape[0] not in (1, 2)
        or means.shape[1] < 2
        or covariance.shape != (means.size, means.size)
    ):
        refuse(
            _MATH,
            reason="expected at least two outcomes for one or two alternatives and their covariance",
        )
    alternatives, width = means.shape
    if not np.isfinite(means).all() or not np.isfinite(covariance).all():
        refuse(_MATH, reason="effect estimates and covariance must be finite")
    if guardrail is not None and not (0 <= guardrail[0] < width and isfinite(guardrail[1])):
        refuse(_MATH, reason="use a finite bound on one of the outcomes")

    root = _covariance_root(covariance)
    options = alternatives + 1
    rank = root.shape[1]
    means = np.vstack((np.zeros(width), means))
    root = np.vstack((np.zeros((width, rank)), root)).reshape(options, width, rank)
    noise, radius = _standard_draws(rank)
    feasible: list[_Mask] = [np.bool_(True)] * options
    if guardrail is not None:
        column, threshold = guardrail
        with np.errstate(over="ignore"):
            distances = means[:, column] - threshold
        feasible = [
            _projection(noise, radius, distance, coefficients) >= 0
            for distance, coefficients in zip(distances, root[:, column, :], strict=True)
        ]
    visible = feasible.copy()
    for left, right in combinations(range(options), 2):
        if all(isinstance(feasible[i], np.bool_) and not feasible[i] for i in (left, right)):
            continue
        # Difference before projection preserves ties; overflow keeps the correct sign.
        with np.errstate(over="ignore"):
            offset = means[right] - means[left]
        right_dominates, left_dominates = _dominance(
            noise, radius, offset, root[right] - root[left]
        )
        visible[left] = visible[left] & ~(right_dominates & feasible[right])
        visible[right] = visible[right] & ~(left_dominates & feasible[left])
    return ParetoProbabilities(
        feasible=tuple(_probability(value, len(noise)) for value in feasible),
        feasible_and_nondominated=tuple(_probability(value, len(noise)) for value in visible),
        max_mc_standard_error=0.5 / sqrt(len(noise)) if rank else 0.0,
    )
