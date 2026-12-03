"""Simulate three-arm fixed-count switchback decisions for calibration.

A vectorised float64 copy of the shipped fixed-count contrast, restricted to one
treatment arm's positions against the control's. Parity with the runtime route
is pinned in ``tests/simulate/test_switchback_multiple_arms_campaign.py``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter
from scipy.special import stdtr

from increment._literals import Alternative

UNIT_MEAN = 100.0
UNIT_SD = 15.0
NOISE_SD = 10.0


@dataclass(frozen=True)
class ArmContrast:
    """Per-replicate fixed-count contrast of one arm against the control."""

    point: np.ndarray
    se: np.ndarray
    dof: np.ndarray
    p: np.ndarray


def draw_schedule(
    rng: np.random.Generator,
    *,
    reps: int,
    units: int,
    cycles: int,
    counts: Mapping[str, int],
    shared: bool,
) -> np.ndarray:
    """Draw arm labels with shape ``(reps, units, cycles, K)``.

    Each unit-cycle gets an independent uniform permutation of the base multiset.
    With ``shared`` every unit in a cycle receives one common permutation.
    """
    if reps < 1 or units < 1 or cycles < 1:
        raise ValueError("reps, units and cycles must be positive")
    if not counts or any(isinstance(c, bool) or c < 1 for c in counts.values()):
        raise ValueError("every arm needs a positive integer count")
    base = np.repeat(np.array(list(counts)), list(counts.values()))
    width = base.shape[0]
    if shared:
        order = np.argsort(rng.random((reps, 1, cycles, width)), axis=-1)
        labels = base[np.broadcast_to(order, (reps, units, cycles, width))]
        return labels.copy()
    order = np.argsort(rng.random((reps, units, cycles, width)), axis=-1)
    return base[order]


def simulate_outcomes(
    rng: np.random.Generator,
    labels: np.ndarray,
    *,
    effects: Mapping[str, float],
    rho: float,
    carryover: float,
) -> np.ndarray:
    """Simulate outcomes for labels with shape ``(reps, units, cycles, K)``.

    Each unit has a normal level. Period noise is AR(1) with stationary SD
    ``NOISE_SD`` over the unit's cycle-major time. A period's effect spills
    ``carryover`` times into the next position of the same cycle only.
    """
    if not 0.0 <= rho < 1.0:
        raise ValueError("rho must lie in [0, 1)")
    if carryover < 0.0:
        raise ValueError("carryover must be non-negative")
    reps, units, cycles, width = labels.shape
    effect = np.zeros(labels.shape, dtype=float)
    for arm in np.unique(labels):
        effect[labels == arm] = effects[str(arm)]
    innovations = rng.standard_normal((reps, units, cycles * width))
    scaled = NOISE_SD * math.sqrt(1.0 - rho * rho) * innovations
    scaled[..., 0] = NOISE_SD * innovations[..., 0]
    noise = lfilter([1.0], [1.0, -rho], scaled, axis=-1).reshape(labels.shape)
    spill = np.zeros(labels.shape, dtype=float)
    spill[..., 1:] = carryover * effect[..., :-1]
    level = UNIT_MEAN + UNIT_SD * rng.standard_normal((reps, units))
    return level[:, :, None, None] + noise + effect + spill


def arm_contrast(
    labels: np.ndarray,
    totals: np.ndarray,
    arm: str,
    control: str,
    *,
    shared: bool,
    alternative: Alternative,
) -> ArmContrast:
    """Fixed-count contrast of ``arm`` against ``control`` from positions alone.

    The arm and control must occupy the same number of positions in every
    unit-cycle. Replicates are cycles when ``shared`` (roster sums over units) and
    units otherwise (unit sums over cycles), mirroring the shipped route's grouping.
    """
    labels = np.asarray(labels)
    totals = np.asarray(totals, dtype=float)
    if arm == control:
        raise ValueError("arm and control must differ")
    if labels.ndim != 4 or labels.shape != totals.shape:
        raise ValueError("labels and totals must share shape (reps, units, cycles, K)")
    in_arm = labels == arm
    in_control = labels == control
    treated = in_arm.sum(axis=-1)
    subset = treated + in_control.sum(axis=-1)
    m = int(treated.flat[0])
    k = int(subset.flat[0])
    if m < 1 or k - m < 1 or np.any(treated != m) or np.any(subset != k):
        raise ValueError("arm and control must hold a fixed count of positions per unit-cycle")
    arm_sum = np.where(in_arm, totals, 0.0).sum(axis=-1)
    control_sum = np.where(in_control, totals, 0.0).sum(axis=-1)
    numerator = (k - m) * arm_sum - m * control_sum
    if shared:
        replicate = numerator.sum(axis=1)
        per_replicate = labels.shape[1]
    else:
        replicate = numerator.sum(axis=2)
        per_replicate = labels.shape[2]
    x = replicate / (per_replicate * m * (k - m))
    n = x.shape[-1]
    if n < 2:
        raise ValueError("at least two replicates are needed for a standard error")
    point = x.mean(axis=-1)
    centred = ((x - point[:, None]) ** 2).sum(axis=-1)
    se = np.sqrt(centred) / math.sqrt(n - 1) / math.sqrt(n)
    if not np.all(np.isfinite(se)) or np.any(se <= 0.0):
        raise ValueError("standard error must be positive and finite")
    dof = np.full(point.shape, float(n - 1))
    t = point / se
    if alternative == "two-sided":
        p = 2.0 * stdtr(dof, -np.abs(t))
    elif alternative == "greater":
        p = stdtr(dof, -t)
    else:
        p = stdtr(dof, t)
    return ArmContrast(point=point, se=se, dof=dof, p=p)


def familywise_error(rejected: np.ndarray, point: np.ndarray, null_arms: np.ndarray) -> np.ndarray:
    """Per replicate, whether any null-arm comparison rejected.

    Any rejected null-arm comparison counts, whatever the sign of its point;
    ``point`` is checked for shape only.
    """
    rejected = np.asarray(rejected, dtype=bool)
    point = np.asarray(point, dtype=float)
    null_arms = np.asarray(null_arms, dtype=bool)
    if point.shape != rejected.shape:
        raise ValueError("point and rejected must share shape")
    if null_arms.shape != rejected.shape[-1:]:
        raise ValueError("null_arms must align with the comparison axis")
    return np.any(rejected & null_arms, axis=-1)
