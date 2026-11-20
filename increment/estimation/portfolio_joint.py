"""Joint additive contrasts from complete, paired arm summaries."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import fsum

import numpy as np
from numpy.typing import NDArray

from increment.errors import CapabilityError, RefusalSpec, refuse

_PAIRING = RefusalSpec(
    "portfolio.joint.incomplete_pairing",
    CapabilityError,
    template="Joint effects require both outcomes on each assigned unit: {reason}.",
)

_Array = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class _PairedArm:
    count: int
    reference: tuple[float, float]
    offset: tuple[float, float]
    scatter: tuple[float, float, float]  # xx, xy, yy

    def mean_covariance(self) -> _Array:
        xx, xy, yy = self.scatter
        return np.array(((xx, xy), (xy, yy))) / (self.count * (self.count - 1))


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
