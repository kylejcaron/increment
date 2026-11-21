"""Joint-normal frontier probabilities on oriented additive effects."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from math import hypot, isfinite, sqrt

import numpy as np
from numpy.typing import NDArray

from increment.errors import InvalidRequestError, RefusalSpec, refuse

PARETO_METHOD = "joint_normal_v1"
PARETO_DRAWS = 100_000
PARETO_SEED = 20261120
_MATH = RefusalSpec(
    "portfolio.frontier.invalid_joint_distribution",
    InvalidRequestError,
    template="Cannot calculate joint trade-off probabilities: {reason}.",
)

_FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class ParetoProbabilities:
    feasible: tuple[float, ...]
    feasible_and_nondominated: tuple[float, ...]
    max_mc_standard_error: float


def _covariance_root(covariance: _FloatArray) -> _FloatArray:
    variance = covariance.diagonal()
    if np.any(variance < 0) or not np.array_equal(covariance, covariance.T):
        refuse(_MATH, reason="the covariance must be symmetric with nonnegative variances")
    if np.any(covariance[variance == 0] != 0):
        refuse(_MATH, reason="a constant outcome cannot have nonzero covariance")
    if not np.any(variance):
        return np.empty((len(variance), 0))

    # Bound factorization error in correlation units, regardless of either outcome's scale.
    sd = np.sqrt(variance)
    divisor = np.where(sd > 0, sd, 1.0)
    tolerance = 8 * len(variance) * np.finfo(np.float64).eps
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        correlation = (covariance / divisor[:, None]) / divisor[None, :]
    if not np.all(np.abs(correlation) <= 1 + tolerance):
        refuse(_MATH, reason="the covariance does not describe a joint distribution")
    values, vectors = np.linalg.eigh((correlation + correlation.T) * 0.5)
    if values[0] < -tolerance:
        refuse(_MATH, reason="the covariance does not describe a joint distribution")
    positive = values > 0
    root = (vectors[:, positive] * np.sqrt(values[positive])) * sd[:, None]
    for column in range(1, len(variance)):
        for earlier in range(column):
            if np.array_equal(covariance[column], covariance[earlier]):
                # Identical noise is a mathematical tie, not a small random difference.
                root[column] = root[earlier]
                break
    return root


@cache
def _standard_draws(rank: int) -> tuple[_FloatArray, float]:
    draws = PARETO_DRAWS if rank else 1
    result = np.random.Generator(np.random.PCG64(PARETO_SEED)).standard_normal((draws, rank))
    result.flags.writeable = False
    radius = float(np.sqrt(np.max(np.einsum("ij,ij->i", result, result)))) + 1e-12
    return result, radius


def _projection(
    noise: _FloatArray, radius: float, offset: np.float64, direction: _FloatArray
) -> np.float64 | _FloatArray:
    # Skip a comparison only if every draw in this exact finite stream has the same sign.
    # The radius bounds all Euclidean lengths; hypot avoids squaring tiny coefficients.
    bound = radius * hypot(*direction)
    if abs(offset) > bound or bound == 0:
        return offset
    return noise @ direction + offset


def _probability(values: np.bool_ | NDArray[np.bool_], n: int) -> float:
    return float(values) if isinstance(values, np.bool_) else int(np.count_nonzero(values)) / n


def pareto_probabilities(
    means: _FloatArray,
    covariance: _FloatArray,
    *,
    guardrail: tuple[int, float] | None,
) -> ParetoProbabilities:
    """Calculate feasibility and feasibility-and-nondominance, control first."""
    if means.shape not in {(1, 2), (2, 2)} or covariance.shape != (means.size, means.size):
        refuse(
            _MATH, reason="expected two outcomes for one or two alternatives and their covariance"
        )
    if not np.isfinite(means).all() or not np.isfinite(covariance).all():
        refuse(_MATH, reason="effect estimates and covariance must be finite")
    if guardrail is not None and (guardrail[0] not in (0, 1) or not isfinite(guardrail[1])):
        refuse(_MATH, reason="use a finite bound on one of the two outcomes")

    root = _covariance_root(covariance)
    options = means.shape[0] + 1
    rank = root.shape[1]
    means = np.vstack((np.zeros(2), means))
    root = np.vstack((np.zeros((2, rank)), root)).reshape(options, 2, rank)
    pairs = tuple((left, right) for left in range(options) for right in range(left + 1, options))
    # Differences before noise preserve exact ties. An overflowing point difference
    # retains the correct sign: finite normal noise cannot reverse it.
    with np.errstate(over="ignore"):
        offsets = tuple(means[right] - means[left] for left, right in pairs)
        guard_offsets = None if guardrail is None else means[:, guardrail[0]] - guardrail[1]
    noise, radius = _standard_draws(rank)
    feasible = (
        [np.bool_(True)] * options
        if guardrail is None or guard_offsets is None
        else [
            _projection(noise, radius, distance, coefficients) >= 0
            for distance, coefficients in zip(guard_offsets, root[:, guardrail[0], :], strict=True)
        ]
    )
    visible = feasible.copy()
    for (left, right), offset in zip(pairs, offsets, strict=True):
        if all(isinstance(feasible[i], np.bool_) and not feasible[i] for i in (left, right)):
            continue
        direction = root[right] - root[left]
        x = _projection(noise, radius, offset[0], direction[0])
        y = _projection(noise, radius, offset[1], direction[1])
        right_dominates = (x >= 0) & (y >= 0) & ((x > 0) | (y > 0))
        left_dominates = (x <= 0) & (y <= 0) & ((x < 0) | (y < 0))
        visible[left] = visible[left] & ~(right_dominates & feasible[right])
        visible[right] = visible[right] & ~(left_dominates & feasible[left])
    return ParetoProbabilities(
        feasible=tuple(_probability(value, len(noise)) for value in feasible),
        feasible_and_nondominated=tuple(_probability(value, len(noise)) for value in visible),
        max_mc_standard_error=0.5 / sqrt(len(noise)) if rank else 0.0,
    )
