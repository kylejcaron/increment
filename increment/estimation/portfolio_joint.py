"""Joint additive contrasts from complete, paired arm summaries."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import chain, repeat
from math import copysign, fsum, isfinite, sqrt, sumprod
from sys import float_info

import numpy as np
from numpy.typing import NDArray

from increment.errors import CapabilityError, RefusalSpec, refuse

_PAIRING = RefusalSpec(
    "portfolio.joint.incomplete_pairing",
    CapabilityError,
    template="Joint effects require both outcomes on each assigned unit: {reason}.",
)

_Array = NDArray[np.float64]
_Scatter = tuple[float, float, float]


def _checked_scatter(scatter: _Scatter) -> _Scatter:
    xx, xy, yy = scatter
    if not all(map(isfinite, scatter)) or min(xx, yy) < 0:
        refuse(_PAIRING, reason="the centered arm scatter is outside numeric range")
    # Avoid overflow or underflow from multiplying the two variances first.
    bound = xx if xx == yy else sqrt(xx) * sqrt(yy)
    cross = abs(xy)
    if cross <= bound:
        return scatter
    if cross - bound > 4 * float_info.epsilon * bound:
        refuse(_PAIRING, reason="the paired arm covariance is not positive semidefinite")
    # A rank-one block may cross the boundary by a few rounding units.
    return xx, copysign(bound, xy), yy


@dataclass(frozen=True, slots=True)
class _PairedArm:
    count: int
    reference: tuple[float, float]
    offset: tuple[float, float]
    scatter: _Scatter

    def __post_init__(self) -> None:
        if (
            type(self.count) is not int
            or self.count < 2
            or not all(map(isfinite, (*self.reference, *self.offset)))
        ):
            refuse(_PAIRING, reason="arm needs two or more units and finite outcome moments")
        object.__setattr__(self, "scatter", _checked_scatter(self.scatter))

    def mean_covariance(self) -> _Array:
        xx, xy, yy = self.scatter
        denominator = self.count * (self.count - 1)
        vx, cov, vy = _checked_scatter((xx / denominator, xy / denominator, yy / denominator))
        return np.array(((vx, cov), (cov, vy)))


def _center_paired(data: _Array) -> tuple[_Array, _Array]:
    count, width = data.shape
    reference = np.empty(width, dtype=np.float64)
    offset = np.empty_like(reference)
    for index, column in enumerate(data.T):
        values = memoryview(column)
        try:
            mean = fsum(values) / count
        except OverflowError:
            # An unscaled sum can overflow even for a constant arm.
            mean = float(column[0])
        # Sum the original values and the reference terms separately within
        # fsum; subtracting first would round away the low bits of the mean.
        try:
            residual = fsum(chain.from_iterable(zip(values, repeat(-mean, count), strict=True)))
        except OverflowError:
            refuse(_PAIRING, reason="the centered arm scatter is outside numeric range")
        reference[index] = mean
        offset[index] = residual / count
    data -= reference
    data -= offset
    return reference, offset


def _paired_scatter(data: _Array) -> tuple[float, ...]:
    """Return centered cross-products in upper-triangular order."""
    columns = tuple(map(memoryview, data.T))
    return tuple(
        sumprod(left, columns[j]) for i, left in enumerate(columns) for j in range(i, len(columns))
    )


def paired_arm_from_observations(values: Sequence[tuple[float, float]]) -> _PairedArm:
    """Reduce aligned finite paired observations around a representable reference."""
    if len(values) < 2:
        refuse(_PAIRING, reason="each assigned arm needs at least two matched units")
    data = np.asarray(values, dtype=np.float64)
    if not np.isfinite(data).all():
        refuse(_PAIRING, reason="each assigned unit needs two finite outcomes")
    with np.errstate(over="ignore", invalid="ignore"):
        reference, offset = _center_paired(data)
        xx, xy, yy = _paired_scatter(data)
    return _PairedArm(
        len(values),
        (float(reference[0]), float(reference[1])),
        (float(offset[0]), float(offset[1])),
        (xx, xy, yy),
    )


def joint_contrasts(
    arms: Mapping[str, _PairedArm], *, control: str, alternatives: tuple[str, ...]
) -> tuple[_Array, _Array]:
    """Return treatment-minus-control points and covariance in arm × metric order."""
    if len(alternatives) not in (1, 2) or len({control, *alternatives}) != len(alternatives) + 1:
        refuse(_PAIRING, reason="choose one control and one or two distinct alternatives")
    if {control, *alternatives} != arms.keys() or any(arm.count < 2 for arm in arms.values()):
        refuse(_PAIRING, reason="every compared arm needs two or more matched units")
    incumbent = arms[control]
    with np.errstate(over="ignore", invalid="ignore"):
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
        # The same control is subtracted in both contrasts, hence its positive cross block.
        covariance = np.tile(incumbent.mean_covariance(), (len(alternatives), len(alternatives)))
        for index, arm in enumerate(alternatives):
            component = slice(2 * index, 2 * index + 2)
            covariance[component, component] += arms[arm].mean_covariance()
    if not np.isfinite(points).all() or not np.isfinite(covariance).all():
        refuse(_PAIRING, reason="the joint contrast is outside numeric range")
    return points, covariance
