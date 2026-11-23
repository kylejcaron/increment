"""Joint additive contrasts for an ordered vector of matched outcomes."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from math import fsum, isfinite
from sys import float_info

import numpy as np
from numpy.typing import NDArray

from increment.errors import refuse
from increment.estimation.portfolio_joint import _PAIRING

_Array = NDArray[np.float64]


def _upper_triangle(width: int) -> Iterator[tuple[int, int]]:
    return ((i, j) for i in range(width) for j in range(i, width))


def _covariance_matrix(scatter: tuple[float, ...], width: int, divisor: int) -> _Array:
    if len(scatter) != width * (width + 1) // 2 or not all(map(isfinite, scatter)):
        refuse(_PAIRING, reason="the centered arm scatter is outside numeric range")
    matrix = np.empty((width, width), dtype=np.float64)
    for (i, j), entry in zip(_upper_triangle(width), scatter, strict=True):
        matrix[i, j] = matrix[j, i] = entry / divisor
    variance = matrix.diagonal()
    if (variance < 0).any():
        refuse(_PAIRING, reason="the centered arm scatter is outside numeric range")
    positive = variance > 0
    if np.any(matrix[~positive]):
        refuse(_PAIRING, reason="the paired arm covariance is not positive semidefinite")
    if not positive.any():
        return matrix
    # Check correlation, so a large variance cannot hide an invalid smaller block.
    # Divide in two steps to avoid rounding the product of tiny standard deviations.
    scale = np.sqrt(variance)
    scale[~positive] = 1.0
    with np.errstate(over="ignore", under="ignore"):
        correlation = matrix / scale[:, None] / scale
    np.fill_diagonal(correlation, positive)
    if np.max(np.abs(correlation)) > 1.0 + 4 * float_info.epsilon:
        refuse(_PAIRING, reason="the paired arm covariance is not positive semidefinite")
    try:
        eigenvalues = np.linalg.eigvalsh(correlation)
    except np.linalg.LinAlgError:
        refuse(_PAIRING, reason="the paired arm covariance is outside numeric range")
    # A rank-deficient block can acquire a small negative eigenvalue from rounding.
    if eigenvalues[0] < -8 * float_info.epsilon * eigenvalues[-1]:
        refuse(_PAIRING, reason="the paired arm covariance is not positive semidefinite")
    return matrix


@dataclass(frozen=True, slots=True)
class _PairedArmND:
    count: int
    reference: tuple[float, ...]
    offset: tuple[float, ...]
    scatter: tuple[float, ...]

    def __post_init__(self) -> None:
        width = len(self.reference)
        if (
            type(self.count) is not int
            or not 2 <= self.count <= 2**53 - 1
            or width < 2
            or len(self.offset) != width
            or not all(
                isfinite(value) and isfinite(residual) and isfinite(value + residual)
                for value, residual in zip(self.reference, self.offset, strict=True)
            )
        ):
            refuse(_PAIRING, reason="arm needs two or more units and finite outcome moments")
        _covariance_matrix(self.scatter, width, 1)

    def mean_covariance(self) -> _Array:
        return _covariance_matrix(self.scatter, len(self.reference), self.count * (self.count - 1))


def paired_arm_from_observations_nd(values: Sequence[tuple[float, ...]]) -> _PairedArmND:
    """Reduce aligned finite outcome vectors around a representable reference."""
    if len(values) < 2:
        refuse(_PAIRING, reason="each assigned arm needs at least two matched units")
    width = len(values[0])
    if width < 2 or any(len(row) != width for row in values):
        refuse(_PAIRING, reason="each assigned unit needs all measured outcomes")
    data = np.asarray(values, dtype=np.float64)
    if not np.isfinite(data).all():
        refuse(_PAIRING, reason="each assigned unit needs finite outcomes")
    reference = data[0].copy()
    with np.errstate(over="ignore", invalid="ignore"):
        data -= reference
        offset = data.mean(axis=0)
        data -= offset
        scatter = data.T @ data
    return _PairedArmND(
        len(values),
        tuple(map(float, reference)),
        tuple(map(float, offset)),
        tuple(float(scatter[i, j]) for i, j in _upper_triangle(width)),
    )


def joint_contrasts_nd(
    arms: Mapping[str, _PairedArmND], *, control: str, alternatives: tuple[str, ...]
) -> tuple[_Array, _Array]:
    """Return effects and shared-control covariance in arm then metric order."""
    if len(alternatives) not in (1, 2) or len({control, *alternatives}) != len(alternatives) + 1:
        refuse(_PAIRING, reason="choose one control and one or two distinct alternatives")
    if {control, *alternatives} != arms.keys():
        refuse(_PAIRING, reason="every compared arm needs two or more matched units")
    incumbent = arms[control]
    width = len(incumbent.reference)
    if any(len(arm.reference) != width for arm in arms.values()):
        refuse(_PAIRING, reason="every arm must have the same measured outcomes")
    try:
        points = np.array(
            [
                [
                    fsum((a, -c, da, -dc))
                    for a, c, da, dc in zip(
                        arms[arm].reference,
                        incumbent.reference,
                        arms[arm].offset,
                        incumbent.offset,
                        strict=True,
                    )
                ]
                for arm in alternatives
            ]
        )
    except OverflowError:
        refuse(_PAIRING, reason="the joint contrast is outside numeric range")
    # Every contrast subtracts the same control, including between alternatives.
    covariance = np.tile(incumbent.mean_covariance(), (len(alternatives), len(alternatives)))
    with np.errstate(over="ignore"):
        for index, arm in enumerate(alternatives):
            component = slice(width * index, width * (index + 1))
            covariance[component, component] += arms[arm].mean_covariance()
    if not np.isfinite(points).all() or not np.isfinite(covariance).all():
        refuse(_PAIRING, reason="the joint contrast is outside numeric range")
    return points, covariance
