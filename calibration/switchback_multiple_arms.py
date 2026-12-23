"""Simulate three-to-five-arm fixed-count switchback decisions for calibration.

Vectorised float64 copies of the shipped contrasts, restricted to one treatment arm's
positions against the control's: total, ratio, forecast-adjusted and percent-lift metrics on
fixed-count schedules, and total metrics on per-window coin flips. Parity with the runtime
route is pinned in ``tests/simulate/test_switchback_multiple_arms_campaign.py``.

One metric kind across worker processes (``--workers N`` runs cells in N spawned
processes; every record matches the serial run except ``wall_seconds``):

    uv run python -m calibration.switchback_multiple_arms --out DIR --metric-kinds total --workers <N>

``--confirm RECORDS...`` draws every judged record of each candidate design cell in the given
records files again, at ten times the draws (``calibration/protocols/switchback_multiple_arms.md``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import brentq
from scipy.signal import lfilter
from scipy.special import stdtr
from scipy.stats import beta, binom
from scipy.stats import t as student_t

from increment._literals import Alternative
from increment.compatibility import _conservative_divide

UNIT_MEAN = 100.0
UNIT_SD = 15.0
NOISE_SD = 10.0
DENOMINATOR_MEAN = 20.0
# Forecast correlation with the outcome's period noise: within a unit, corr(forecast - level,
# outcome - level) equals this value under the null.
FORECAST_CORRELATION = 0.8
# A window is WINDOW_STEPS consecutive periods sharing one arm; WINDOWS_PER_CYCLE windows fill
# a cycle.
WINDOW_STEPS = 3
WINDOWS_PER_CYCLE = 8


@dataclass(frozen=True)
class ArmContrast:
    """Fixed-count contrast of one arm against the control, per Monte Carlo draw."""

    point: np.ndarray
    se: np.ndarray
    dof: np.ndarray
    p: np.ndarray
    available: np.ndarray
    refused: np.ndarray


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


def arm_effects(labels: np.ndarray, effects: Mapping[str, float]) -> np.ndarray:
    """Per-position effect of each label, with shape ``labels.shape``.

    A label with no declared effect raises ``KeyError``.
    """
    labels = np.asarray(labels)
    effect = np.zeros(labels.shape, dtype=float)
    covered = 0
    for arm, value in effects.items():
        in_arm = labels == arm
        effect = np.where(in_arm, value, effect)
        covered += int(np.count_nonzero(in_arm))
    if covered != labels.size:
        undeclared = set(labels.ravel().tolist()) - set(effects)
        raise KeyError(sorted(undeclared)[0])
    return effect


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
    return _simulate_level_and_outcomes(rng, labels, effects=effects, rho=rho, carryover=carryover)[
        2
    ]


def _period_noise(rng: np.random.Generator, shape: tuple[int, ...], rho: float) -> np.ndarray:
    """AR(1) noise shaped ``(reps, units, cycles, K)`` with stationary SD ``NOISE_SD``."""
    reps, units, cycles, width = shape
    innovations = rng.standard_normal((reps, units, cycles * width))
    scaled = NOISE_SD * math.sqrt(1.0 - rho * rho) * innovations
    scaled[..., 0] = NOISE_SD * innovations[..., 0]
    return lfilter([1.0], [1.0, -rho], scaled, axis=-1).reshape(shape)


def _simulate_level_and_outcomes(
    rng: np.random.Generator,
    labels: np.ndarray,
    *,
    effects: Mapping[str, float],
    rho: float,
    carryover: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit level, period noise and outcomes for labels shaped ``(reps, units, cycles, K)``."""
    if not 0.0 <= rho < 1.0:
        raise ValueError("rho must lie in [0, 1)")
    if carryover < 0.0:
        raise ValueError("carryover must be non-negative")
    reps, units = labels.shape[:2]
    effect = arm_effects(labels, effects)
    noise = _period_noise(rng, labels.shape, rho)
    spill = np.zeros(labels.shape, dtype=float)
    spill[..., 1:] = carryover * effect[..., :-1]
    level = (UNIT_MEAN + UNIT_SD * rng.standard_normal((reps, units)))[:, :, None, None]
    return level, noise, level + noise + effect + spill


METRIC_KINDS = ("total", "ratio", "forecast_adjusted", "percent_lift")


def simulate_metric_outcomes(
    rng: np.random.Generator,
    labels: np.ndarray,
    *,
    metric_kind: str,
    effects: Mapping[str, float],
    rho: float,
    carryover: float,
) -> dict[str, np.ndarray]:
    """Simulate the columns one metric kind reads, for labels shaped ``(reps, units, cycles, K)``.

    ``total`` gives the ``outcome`` alone.
    ``ratio`` gives a ``denominator`` D drawn Poisson with mean ``DENOMINATOR_MEAN`` per
    unit-period, independent of the arms and the outcome, and a ``numerator`` D * Y where
    Y is the period outcome.
    ``forecast_adjusted`` gives ``outcome`` and a pre-assignment ``forecast``: the unit level
    plus ``FORECAST_CORRELATION`` times the outcome's period noise plus an independent AR(1) of
    the same SD and rho, so the forecast contrast has design expectation zero.
    ``percent_lift`` gives ``outcome`` and each unit's ``level``, shaped ``(reps, units)``.
    """
    if metric_kind not in METRIC_KINDS:
        raise ValueError(f"unknown metric kind {metric_kind!r}")
    level, noise, outcome = _simulate_level_and_outcomes(
        rng, labels, effects=effects, rho=rho, carryover=carryover
    )
    if metric_kind == "total":
        return {"outcome": outcome}
    if metric_kind == "percent_lift":
        return {"outcome": outcome, "level": level[:, :, 0, 0]}
    if metric_kind == "ratio":
        denominator = rng.poisson(DENOMINATOR_MEAN, labels.shape).astype(float)
        return {"numerator": denominator * outcome, "denominator": denominator}
    zeta = _period_noise(rng, labels.shape, rho)
    residual = FORECAST_CORRELATION * noise + math.sqrt(1.0 - FORECAST_CORRELATION**2) * zeta
    return {"outcome": outcome, "forecast": level + residual}


def draw_window_labels(
    rng: np.random.Generator,
    *,
    reps: int,
    units: int,
    cycles: int,
    probabilities: Mapping[str, float],
    control: str,
) -> np.ndarray:
    """Draw one arm label per window, shaped ``(reps, units, cycles, WINDOWS_PER_CYCLE)``.

    Each window independently takes arm ``a`` with probability ``probabilities[a]`` and the
    control with the remainder: the law of the window route's Bernoulli window order.
    """
    if reps < 1 or units < 1 or cycles < 1:
        raise ValueError("reps, units and cycles must be positive")
    if control in probabilities or not probabilities:
        raise ValueError("probabilities must name the treated arms, not the control")
    if any(not 0.0 < p < 1.0 for p in probabilities.values()) or sum(probabilities.values()) >= 1.0:
        raise ValueError("arm probabilities must lie in (0, 1) and sum to less than one")
    arms = list(probabilities)
    edges = np.cumsum([probabilities[arm] for arm in arms])
    draw = rng.random((reps, units, cycles, WINDOWS_PER_CYCLE))
    index = np.searchsorted(edges, draw, side="right")
    return np.array([*arms, control])[index]


def _masked_sum(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.where(mask, values, 0.0).sum(axis=-1)


def window_arm_contrast(
    window_labels: np.ndarray,
    outcome: np.ndarray,
    arm: str,
    control: str,
    *,
    alternative: Alternative,
) -> ArmContrast:
    """Contrast of a total metric for ``arm`` against ``control`` over each unit's windows.

    ``outcome`` holds ``WINDOW_STEPS`` periods per window; a window's outcome is their mean.
    Each unit is one series: its windows of the two arms set its weight, and a unit with fewer
    than two windows on either side drops out. A Monte Carlo draw that keeps no unit is refused.
    Degrees of freedom are Welch-Satterthwaite over the weighted arm variances.
    """
    window_labels = np.asarray(window_labels)
    reps, units, cycles, windows = window_labels.shape
    labels = window_labels.reshape(reps, units, cycles * windows)
    periods = np.asarray(outcome, dtype=float).reshape(*labels.shape, WINDOW_STEPS)
    y = periods.sum(axis=-1) / WINDOW_STEPS
    in_arm, in_control = labels == arm, labels == control
    counts = [mask.sum(axis=-1).astype(float) for mask in (in_arm, in_control)]
    kept = (counts[0] >= 2) & (counts[1] >= 2)
    refused = ~kept.any(axis=-1)
    pair = np.where(kept, counts[0] + counts[1], 0.0)
    total = pair.sum(axis=-1, keepdims=True)
    weights = pair / np.where(total > 0, total, 1.0)

    levels: list[np.ndarray] = []
    variance = np.zeros(refused.shape)
    spent = np.zeros(refused.shape)
    for mask, count in zip((in_arm, in_control), counts, strict=True):
        n = np.where(kept, count, 2.0)
        mean = _masked_sum(y, mask) / np.where(count > 0, count, 1.0)
        deviation = y - mean[..., None]
        term = np.where(kept, _masked_sum(deviation * deviation, mask) / (n - 1.0) / n, 0.0)
        levels.append(_masked_sum(weights * mean, kept))
        variance += (weights**2 * term).sum(axis=-1)
        spent += (weights**4 * term**2 / (n - 1.0)).sum(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        dof = variance**2 / spent
    result = _t_result(levels[0] - levels[1], np.sqrt(variance), dof, alternative)
    return replace(
        result,
        p=np.where(refused, 1.0, result.p),
        available=result.available & ~refused,
        refused=refused,
    )


def arm_contrasts(
    labels: np.ndarray,
    totals: np.ndarray,
    arms: Sequence[str],
    control: str,
    *,
    shared: bool,
    alternative: Alternative,
) -> dict[str, ArmContrast]:
    """Fixed-count contrast of each arm in ``arms`` against ``control``, from positions alone.

    Each entry equals ``arm_contrast`` for that arm, bit for bit; the control's positions
    are summed once for all arms. The arm and control must occupy the same number of
    positions in every unit-cycle. Replicates are cycles when ``shared`` (roster sums over
    units) and units otherwise (unit sums over cycles), mirroring the shipped route's
    grouping.
    """
    if control in arms:
        raise ValueError("arm and control must differ")
    labels = np.asarray(labels)
    totals = np.asarray(totals, dtype=float)
    if labels.ndim != 4 or labels.shape != totals.shape:
        raise ValueError("labels and totals must share shape (reps, units, cycles, K)")
    in_control = labels == control
    control_count = in_control.sum(axis=-1)
    control_sum = np.where(in_control, totals, 0.0).sum(axis=-1)
    contrasts: dict[str, ArmContrast] = {}
    for arm in arms:
        in_arm = labels == arm
        treated = in_arm.sum(axis=-1)
        subset = treated + control_count
        m = int(treated.flat[0])
        k = int(subset.flat[0])
        if m < 1 or k - m < 1 or np.any(treated != m) or np.any(subset != k):
            raise ValueError("arm and control must hold a fixed count of positions per unit-cycle")
        arm_sum = np.where(in_arm, totals, 0.0).sum(axis=-1)
        numerator = (k - m) * arm_sum - m * control_sum
        contrasts[arm] = _contrast_from_numerator(
            numerator, m=m, k=k, shared=shared, alternative=alternative
        )
    return contrasts


def _contrast_from_numerator(
    numerator: np.ndarray, *, m: int, k: int, shared: bool, alternative: Alternative
) -> ArmContrast:
    """Replicate means, standard errors and p-values of ``numerator`` (reps, units, cycles)."""
    if shared:
        replicate = numerator.sum(axis=1)
        per_replicate = numerator.shape[1]
    else:
        replicate = numerator.sum(axis=2)
        per_replicate = numerator.shape[2]
    x = replicate / (per_replicate * m * (k - m))
    n = x.shape[-1]
    if n < 2:
        raise ValueError("at least two replicates are needed for a standard error")
    point = x.mean(axis=-1)
    centred = ((x - point[:, None]) ** 2).sum(axis=-1)
    se = np.sqrt(centred) / math.sqrt(n - 1) / math.sqrt(n)
    return _t_result(point, se, np.full(point.shape, float(n - 1)), alternative)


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

    A Monte Carlo draw whose standard error is zero or non-finite is unavailable:
    its ``p`` is 1, a non-rejection, and ``available`` is False.
    """
    contrast = arm_contrasts(
        labels, totals, (arm,), control, shared=shared, alternative=alternative
    )
    return contrast[arm]


def _t_result(
    point: np.ndarray, se: np.ndarray, dof: np.ndarray, alternative: Alternative
) -> ArmContrast:
    """Student-t p-value of ``point`` against zero; a draw with no usable SE has p = 1."""
    available = np.isfinite(se) & (se > 0.0)
    t = point / np.where(available, se, 1.0)
    if alternative == "two-sided":
        p = 2.0 * stdtr(dof, -np.abs(t))
    elif alternative == "greater":
        p = stdtr(dof, -t)
    else:
        p = stdtr(dof, t)
    p = np.where(available, p, 1.0)
    return ArmContrast(
        point=point,
        se=se,
        dof=dof,
        p=p,
        available=available,
        refused=np.zeros(point.shape, dtype=bool),
    )


def _t_from_influence(
    point: np.ndarray, influence: np.ndarray, alternative: Alternative
) -> ArmContrast:
    """Contrast from per-replicate influence values that sum to zero over replicates."""
    n = influence.shape[-1]
    if n < 2:
        raise ValueError("at least two replicates are needed for a standard error")
    se = np.sqrt((influence * influence).sum(axis=-1)) / math.sqrt(n - 1) / math.sqrt(n)
    return _t_result(point, se, np.full(point.shape, float(n - 1)), alternative)


def _fixed_count(labels: np.ndarray, arm: str, control: str):
    """Masks of the arm and control positions, and their fixed counts per unit-cycle ``(m, k)``."""
    if arm == control:
        raise ValueError("arm and control must differ")
    in_arm = labels == arm
    in_control = labels == control
    treated = in_arm.sum(axis=-1)
    subset = treated + in_control.sum(axis=-1)
    m = int(treated.flat[0])
    k = int(subset.flat[0])
    if m < 1 or k - m < 1 or np.any(treated != m) or np.any(subset != k):
        raise ValueError("arm and control must hold a fixed count of positions per unit-cycle")
    return in_arm, in_control, m, k


def _arm_and_control_levels(
    values: np.ndarray, labels: np.ndarray, arm: str, control: str, *, shared: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Per-replicate mean of ``values`` over the arm and over the control, each ``(reps, n)``.

    Replicates are cycles when ``shared`` (roster sums over units) and units otherwise.
    """
    in_arm, in_control, m, k = _fixed_count(labels, arm, control)
    arm_level = _replicate_level(values, in_arm, m, shared=shared)
    control_level = _replicate_level(values, in_control, k - m, shared=shared)
    return arm_level, control_level


def _replicate_level(
    values: np.ndarray, mask: np.ndarray, count: int, *, shared: bool
) -> np.ndarray:
    """Per-replicate mean over the ``mask`` positions of each unit-cycle, shape ``(reps, n)``."""
    total = np.where(mask, values, 0.0).sum(axis=-1)
    if shared:
        return total.sum(axis=1) / (total.shape[1] * count)
    return total.sum(axis=2) / (total.shape[2] * count)


def _weak_denominator(d: np.ndarray, critical: float) -> np.ndarray:
    """Replicates whose arm denominator is too weak for its t reference, shape ``(reps,)``.

    The squared coefficient of variation of the arm's mean denominator is
    sum((n d - S)^2) / (n (n - 1) S^2), with S the sum over the n rows. The shipped
    ratio route refuses the arm when ``critical**2`` times it is at least one.
    """
    n = d.shape[-1]
    total = d.sum(axis=-1)
    centered = n * d - total[:, None]
    rel_var = (centered * centered).sum(axis=-1) / (n * (n - 1) * total * total)
    return critical * critical * rel_var >= 1.0


def _ratio_unrefused(
    labels: np.ndarray,
    numerator: np.ndarray,
    denominator: np.ndarray,
    arm: str,
    control: str,
    *,
    shared: bool,
    alternative: Alternative,
) -> tuple[ArmContrast, np.ndarray, np.ndarray]:
    """Ratio-of-means contrast of ``arm`` against ``control`` before refusal, with its denominators.

    The point is the arm's summed numerator over its summed denominator, minus the same
    quantity for the control. The standard error is the delta-method linearisation over
    replicates, on n - 1 degrees of freedom.
    """
    labels = np.asarray(labels)
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)
    if numerator.shape != labels.shape or denominator.shape != labels.shape:
        raise ValueError(
            "labels, numerator and denominator must share shape (reps, units, cycles, K)"
        )
    y_arm, y_control = _arm_and_control_levels(numerator, labels, arm, control, shared=shared)
    d_arm, d_control = _arm_and_control_levels(denominator, labels, arm, control, shared=shared)
    rate_arm = y_arm.sum(axis=-1) / d_arm.sum(axis=-1)
    rate_control = y_control.sum(axis=-1) / d_control.sum(axis=-1)
    influence = (y_arm - rate_arm[:, None] * d_arm) / d_arm.mean(axis=-1, keepdims=True) - (
        y_control - rate_control[:, None] * d_control
    ) / d_control.mean(axis=-1, keepdims=True)
    return _t_from_influence(rate_arm - rate_control, influence, alternative), d_arm, d_control


def _ratio_refusal(d_arm: np.ndarray, d_control: np.ndarray, level: float) -> np.ndarray:
    """Replicates refused at ``level``: an arm's denominator too weak for its t reference."""
    critical = float(student_t.isf(level / 2.0, d_arm.shape[-1] - 1))
    return _weak_denominator(d_arm, critical) | _weak_denominator(d_control, critical)


def arm_contrast_ratio(
    labels: np.ndarray,
    numerator: np.ndarray,
    denominator: np.ndarray,
    arm: str,
    control: str,
    *,
    shared: bool,
    alternative: Alternative,
    level: float,
) -> ArmContrast:
    """Ratio-of-means contrast with refusal at ``level``.

    A Monte Carlo draw is refused when an arm's denominator is too weak for its t reference at
    ``level`` (the two-sided ``level / 2`` quantile): its point is kept, its p is 1, a
    non-rejection, and ``refused`` is set.
    """
    unrefused, d_arm, d_control = _ratio_unrefused(
        labels, numerator, denominator, arm, control, shared=shared, alternative=alternative
    )
    refused = _ratio_refusal(d_arm, d_control, level)
    return replace(unrefused, p=np.where(refused, 1.0, unrefused.p), refused=refused)


def arm_contrast_forecast(
    labels: np.ndarray,
    outcome: np.ndarray,
    forecast: np.ndarray,
    arm: str,
    control: str,
    *,
    shared: bool,
    alternative: Alternative,
) -> ArmContrast:
    """Forecast-adjusted contrast of ``arm`` against ``control`` from positions alone.

    Regresses each replicate's outcome contrast on its forecast contrast and reports the
    intercept as the adjusted contrast. The standard error is the delete-one jackknife, on
    n - 2 degrees of freedom. The forecast contrast must have design expectation zero.
    """
    y_arm, y_control = _arm_and_control_levels(
        np.asarray(outcome, dtype=float), labels, arm, control, shared=shared
    )
    f_arm, f_control = _arm_and_control_levels(
        np.asarray(forecast, dtype=float), labels, arm, control, shared=shared
    )
    y = y_arm - y_control
    x = f_arm - f_control
    n = x.shape[-1]
    if n < 3:
        raise ValueError(
            "at least three replicates are needed for a forecast-adjusted standard error"
        )
    sx = x.sum(axis=-1, keepdims=True)
    sy = y.sum(axis=-1, keepdims=True)
    sxx = (x * x).sum(axis=-1, keepdims=True)
    sxy = (x * y).sum(axis=-1, keepdims=True)
    intercept = (sxx * sy - sx * sxy) / (n * sxx - sx * sx)
    deleted = ((sxx - x * x) * (sy - y) - (sx - x) * (sxy - x * y)) / (
        (n - 1) * (sxx - x * x) - (sx - x) ** 2
    )
    spread = deleted - deleted.mean(axis=-1, keepdims=True)
    se = np.sqrt((n - 1) / n * (spread * spread).sum(axis=-1))
    point = intercept[:, 0]
    return _t_result(point, se, np.full(point.shape, float(n - 2)), alternative)


@dataclass(frozen=True)
class PercentLift:
    """Percent lift of one arm against the control, with its published set.

    ``lower`` and ``upper`` bound the central set's hull, infinite where it is unbounded.
    ``contains`` applies the shipped relative set's rule: the central set for a two-sided
    alternative, and its closure toward the alternative for a directional one. ``available``
    is False where the point is undefined or the joint reference is degenerate.
    """

    point: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    bounded: np.ndarray
    nonempty: np.ndarray
    lead: np.ndarray
    mid: np.ndarray
    const: np.ndarray
    alternative: Alternative
    available: np.ndarray

    def contains(self, theta: float | np.ndarray) -> np.ndarray:
        """Per draw, whether ``theta`` is in the published set; False where it is empty."""
        if self.alternative == "greater":
            return self.nonempty & (theta >= self.lower)
        if self.alternative == "less":
            return self.nonempty & (theta <= self.upper)
        return (self.lead * theta + self.mid) * theta + self.const <= 0.0

    def geometry(self) -> np.ndarray:
        """Per Monte Carlo draw, the central set's shape, whatever the alternative.

        ``bounded`` is nonempty with a finite hull. Otherwise a negative leading coefficient with
        real roots gives ``disconnected``, a zero one ``one_sided``, and the rest ``all_real`` or
        ``empty``. A directional set is the central set closed toward the alternative, so its shape
        is read the same way.
        """
        disc = self.mid * self.mid - 4.0 * self.lead * self.const
        split = np.where(
            self.lead < 0.0,
            np.where(disc >= 0.0, "disconnected", "all_real"),
            np.where(self.mid != 0.0, "one_sided", "all_real"),
        )
        shape = np.where(self.bounded, "bounded", split)
        return np.where(~self.available, "unavailable", np.where(~self.nonempty, "empty", shape))


def _central_set(lead, mid, const):
    """Hull ends, non-emptiness and boundedness of ``{t: lead*t^2 + mid*t + const <= 0}`` per row.

    The hull is infinite where the set is unbounded in that direction; a negative leading
    coefficient gives the complement of an interval, whose hull is the whole line.
    """
    convex = lead > 0.0
    concave = lead < 0.0
    disc = mid * mid - 4.0 * lead * const
    root = np.sqrt(np.where(disc >= 0.0, disc, 0.0))
    # Stable roots: q / lead and const / q, with q = -(mid + sign(mid) * root) / 2.
    q = -(mid + np.where(mid >= 0.0, root, -root)) / 2.0
    first = np.where(convex, q / np.where(convex, lead, 1.0), 0.0)
    second = np.where(convex & (q != 0.0), const / np.where(q != 0.0, q, 1.0), 0.0)
    roots_lo = np.minimum(first, second)
    roots_hi = np.maximum(first, second)
    linear = -const / np.where(mid != 0.0, mid, 1.0)
    nonempty = np.where(convex, disc >= 0.0, np.where(concave, True, (mid != 0.0) | (const <= 0.0)))
    lower = np.where(convex, roots_lo, np.where(concave | (mid >= 0.0), -np.inf, linear))
    upper = np.where(convex, roots_hi, np.where(concave | (mid <= 0.0), np.inf, linear))
    bounded = nonempty & np.isfinite(lower) & np.isfinite(upper)
    return lower, upper, nonempty, bounded


@dataclass(frozen=True)
class _PercentMoments:
    """Level-free moments of a percent lift: arm and control means, their variances and covariance."""

    a: np.ndarray
    c: np.ndarray
    var_a: np.ndarray
    var_c: np.ndarray
    cov: np.ndarray
    n: int
    available: np.ndarray


def _percent_moments(
    labels: np.ndarray, outcome: np.ndarray, arm: str, control: str, *, shared: bool
) -> _PercentMoments:
    """Arm-minus-control and control means over replicates, their variances and covariance.

    A Monte Carlo draw is available when its point and both variances are finite, the variances are
    positive, the control level is positive and the joint covariance is nondegenerate.
    """
    y_arm, y_control = _arm_and_control_levels(
        np.asarray(outcome, dtype=float), labels, arm, control, shared=shared
    )
    x = y_arm - y_control
    n = x.shape[-1]
    if n < 2:
        raise ValueError("at least two replicates are needed for a percent-lift set")
    a = x.mean(axis=-1)
    c = y_control.mean(axis=-1)
    dx = x - a[:, None]
    dc = y_control - c[:, None]
    pairs = n * (n - 1)
    var_a = (dx * dx).sum(axis=-1) / pairs
    var_c = (dc * dc).sum(axis=-1) / pairs
    cov = (dx * dc).sum(axis=-1) / pairs
    available = (
        np.isfinite(a)
        & np.isfinite(c)
        & (var_a > 0.0)
        & (var_c > 0.0)
        & (c > 0.0)
        & (var_a * var_c - cov * cov > 0.0)
    )
    return _PercentMoments(a=a, c=c, var_a=var_a, var_c=var_c, cov=cov, n=n, available=available)


def _percent_set(moments: _PercentMoments, alternative: Alternative, alpha: float) -> PercentLift:
    """Percent-lift set at ``alpha``, inverting the joint quadratic at the reference tail.

    The tail is ``alpha / 2`` two-sided and ``alpha`` directional, on n - 1 degrees of freedom.
    """
    tail = alpha / 2.0 if alternative == "two-sided" else alpha
    q2 = float(student_t.isf(tail, moments.n - 1)) ** 2
    a, c = moments.a, moments.c
    lead = c * c - q2 * moments.var_c
    mid = -2.0 * a * c + 2.0 * q2 * moments.cov
    const = a * a - q2 * moments.var_a
    lower, upper, nonempty, bounded = _central_set(lead, mid, const)
    return PercentLift(
        point=a / c,
        lower=lower,
        upper=upper,
        bounded=bounded,
        nonempty=nonempty,
        lead=lead,
        mid=mid,
        const=const,
        alternative=alternative,
        available=moments.available,
    )


def arm_contrast_percent(
    labels: np.ndarray,
    outcome: np.ndarray,
    arm: str,
    control: str,
    *,
    shared: bool,
    alternative: Alternative,
    alpha: float = 0.05,
) -> PercentLift:
    """Percent lift of ``arm`` over ``control`` and its central set, from positions alone.

    The lift is the arm-minus-control level over the control's mean level. ``bounded`` marks a
    finite, nonempty hull; ``available`` marks the Monte Carlo draws whose set is defined.
    """
    return _percent_set(
        _percent_moments(labels, outcome, arm, control, shared=shared), alternative, alpha
    )


def familywise_error(rejected: np.ndarray, null_arms: np.ndarray) -> np.ndarray:
    """Per Monte Carlo draw, whether any null-arm comparison rejected.

    Any rejected null-arm comparison counts, whatever the sign of its point.
    """
    rejected = np.asarray(rejected, dtype=bool)
    null_arms = np.asarray(null_arms, dtype=bool)
    if null_arms.shape != rejected.shape[-1:]:
        raise ValueError("null_arms must align with the comparison axis")
    return np.any(rejected & null_arms, axis=-1)


NULL_REPS = 20_000
ALTERNATIVE_REPS = 5_000
CHUNK_ELEMENTS = 2_000_000
CONFIDENCE = 0.99
CONFIDENCE_TAIL = (1.0 - CONFIDENCE) / 2.0
SCHEDULES: dict[str, dict[str, int]] = {
    "K6_A2_B2_C2": {"A": 2, "B": 2, "C": 2},
    "K4_A2_B1_C1": {"A": 2, "B": 1, "C": 1},
    "K3_A1_B1_C1": {"A": 1, "B": 1, "C": 1},
    "K4_A1_B1_C1_D1": {"A": 1, "B": 1, "C": 1, "D": 1},
    "K8_A2_B2_C2_D2": {"A": 2, "B": 2, "C": 2, "D": 2},
    "K5_A2_B1_C1_D1": {"A": 2, "B": 1, "C": 1, "D": 1},
    "K5_A1_B1_C1_D1_E1": {"A": 1, "B": 1, "C": 1, "D": 1, "E": 1},
}
GRAINS = {"unit": "unit_cycle", "shared": "shared_block"}
ALTERNATIVES: tuple[Alternative, ...] = ("two-sided", "greater", "less")
WINDOW_GRAIN = "window"
# Window designs: each treatment arm's probability per window; control A takes the remainder.
WINDOW_SCHEDULES: dict[str, dict[str, float]] = {
    "J2": {"B": 0.2, "C": 0.2},
    "J3": {"B": 0.15, "C": 0.15, "D": 0.15},
    "J4": {"B": 0.12, "C": 0.12, "D": 0.12, "E": 0.12},
}
RHOS = (0.0, 0.5)
UNITS = (4, 10, 40, 200)
CYCLES = (14, 28, 56, 112)
# Carryover 0 is the analysis's assumption and is judged; carryover 0.5 reaching retained windows
# is a sensitivity scenario, summarized and never judged.
JUDGED_CARRYOVERS = (0.0,)
SENSITIVITY_CARRYOVERS = (0.5,)
# To bound the run's cost, sensitivity records stop at these sizes and the largest grid units
# run only the autocorrelated law.
SENSITIVITY_MAX_UNITS = 40
SENSITIVITY_MAX_CYCLES = 56
LARGEST_UNITS_RHOS = (0.5,)
# A cell id starts with one of these, and its seed is a hash of the id, so each set of records has
# its own draws. Percent lift on shared schedules has its own prefix because its records were
# drawn again when they came to be judged for the participating units (protocol, History).
# Confirmation records run CONFIRMATION_DRAW_FACTOR times the draws.
CELL_ID_PREFIX = "v3/"
SHARED_LIFT_PREFIX = "v3r/"
CONFIRMATION_PREFIX = "v3c/"
CONFIRMATION_DRAW_FACTOR = 10
ALPHAS = ("0.01", "0.05", "0.10")


def level_keys(comparisons: int) -> tuple[str, ...]:
    """Return alpha and Bonferroni-split keys for a comparison count."""
    splits = tuple(dict.fromkeys((1, comparisons, 2 * comparisons, 3 * comparisons)))
    return tuple(
        f"{alpha}" if split == 1 else f"{alpha}/{split}" for alpha in ALPHAS for split in splits
    )


def original_prefix(metric_kind: str, grain: str) -> str:
    """Cell id prefix of a design cell's first records."""
    shared_lift = metric_kind == "percent_lift" and grain == GRAINS["shared"]
    return SHARED_LIFT_PREFIX if shared_lift else CELL_ID_PREFIX


@dataclass(frozen=True)
class Cell:
    """One simulated design: arm layout, grain, alternative and draw settings."""

    kind: str
    schedule: str
    units: int
    cycles: int
    grain: str
    alternative: Alternative
    rho: float
    carryover: float
    effects: Mapping[str, float]
    metric_kind: str
    prefix: str

    @property
    def cell_id(self) -> str:
        suffix = "" if self.metric_kind == "total" else f"/kind={self.metric_kind}"
        return (
            f"{self.prefix}{self.kind}/{self.schedule}/U{self.units}/C{self.cycles}/{self.grain}"
            f"/{self.alternative}/rho{self.rho}/carry{self.carryover}{suffix}"
        )


def schedule_arms(schedule: str) -> tuple[str, ...]:
    """Arms of ``schedule``, control first."""
    if schedule in WINDOW_SCHEDULES:
        return ("A", *WINDOW_SCHEDULES[schedule])
    return tuple(SCHEDULES[schedule])


def make_cell(
    kind: str,
    schedule: str,
    units: int,
    cycles: int,
    grain: str,
    alternative: Alternative,
    rho: float,
    carryover: float,
    metric_kind: str = "total",
) -> Cell:
    """Build a cell with its frozen effects.

    The null has no effect and no carryover. An alternative puts effect 2 on
    arm B (10 with carryover 0.5), negative for ``less``; other arms are null.
    """
    arms = schedule_arms(schedule)
    if kind == "null":
        if carryover != 0.0:
            raise ValueError("the null has no effect to carry over")
        effects = dict.fromkeys(arms, 0.0)
    elif kind == "alternative":
        size = 2.0 if carryover == 0.0 else 10.0
        sign = -1.0 if alternative == "less" else 1.0
        effects = {arm: sign * size if arm == "B" else 0.0 for arm in arms}
    else:
        raise ValueError(f"unknown cell kind {kind!r}")
    return Cell(
        kind,
        schedule,
        units,
        cycles,
        grain,
        alternative,
        rho,
        carryover,
        effects,
        metric_kind,
        original_prefix(metric_kind, grain),
    )


def rhos_for(units: int) -> tuple[float, ...]:
    """Autocorrelations run at ``units``: only the autocorrelated law at the largest grid units."""
    return LARGEST_UNITS_RHOS if units == UNITS[-1] else RHOS


def carryovers_for(units: int, cycles: int) -> tuple[float, ...]:
    """Alternative-record carryovers run at a size: sensitivity only up to its largest sizes."""
    if units <= SENSITIVITY_MAX_UNITS and cycles <= SENSITIVITY_MAX_CYCLES:
        return (*JUDGED_CARRYOVERS, *SENSITIVITY_CARRYOVERS)
    return JUDGED_CARRYOVERS


def expected_sets(units: int, cycles: int) -> set[tuple[str, float, float]]:
    """The (kind, rho, carryover) records one design cell at (units, cycles) holds."""
    rhos = rhos_for(units)
    return {("null", rho, 0.0) for rho in rhos} | {
        ("alternative", rho, carryover)
        for rho in rhos
        for carryover in carryovers_for(units, cycles)
    }


def _cells(designs: Sequence[tuple[str, str]], metric_kind: str) -> tuple[Cell, ...]:
    cells: list[Cell] = []
    for units, cycles, (schedule, grain), alternative in product(
        UNITS, CYCLES, designs, ALTERNATIVES
    ):
        for rho in rhos_for(units):
            cells.append(
                make_cell(
                    "null",
                    schedule,
                    units,
                    cycles,
                    grain,
                    alternative,
                    rho,
                    0.0,
                    metric_kind=metric_kind,
                )
            )
            cells.extend(
                make_cell(
                    "alternative",
                    schedule,
                    units,
                    cycles,
                    grain,
                    alternative,
                    rho,
                    carryover,
                    metric_kind=metric_kind,
                )
                for carryover in carryovers_for(units, cycles)
            )
    return tuple(cells)


_FIXED_DESIGNS = [(schedule, grain) for schedule in SCHEDULES for grain in GRAINS.values()]
_WINDOW_DESIGNS = [(schedule, WINDOW_GRAIN) for schedule in WINDOW_SCHEDULES]
# Every metric kind on fixed-count schedules, and total metrics on per-window coin flips.
GRID = tuple(
    cell
    for metric_kind in METRIC_KINDS
    for cell in (
        *_cells(_FIXED_DESIGNS, metric_kind),
        *(_cells(_WINDOW_DESIGNS, metric_kind) if metric_kind == "total" else ()),
    )
)


def level_for(key: str) -> float:
    """Return the level a key names: ``"<alpha>"`` or ``"<alpha>/<n>"``, rounded down."""
    alpha, _, split = key.partition("/")
    if not split:
        return float(alpha)
    return _conservative_divide(float(alpha), int(split))


def reps_for(cell: Cell) -> int:
    reps = NULL_REPS if cell.kind == "null" else ALTERNATIVE_REPS
    return reps * CONFIRMATION_DRAW_FACTOR if cell.prefix == CONFIRMATION_PREFIX else reps


def seed_for(cell_id: str) -> int:
    """First eight bytes of sha256(cell_id), read as a big-endian unsigned integer."""
    return int.from_bytes(hashlib.sha256(cell_id.encode()).digest()[:8], "big")


def clopper_pearson(k: float, n: int, confidence: float) -> tuple[float, float]:
    """Exact two-sided binomial interval for ``k`` successes in ``n`` trials."""
    if n < 1 or not 0 <= k <= n:
        raise ValueError("need 0 <= k <= n and n >= 1")
    tail = (1.0 - confidence) / 2.0
    lower = 0.0 if k == 0 else float(beta.ppf(tail, k, n - k + 1))
    upper = 1.0 if k == n else float(beta.ppf(1.0 - tail, k + 1, n - k))
    return lower, upper


def detectable_rate(bound: float, *, reps: int) -> float:
    """Smallest true rejection rate that a check flags with probability at least 1/2.

    A check flags a rate when its 99% Clopper-Pearson lower bound over ``reps`` Monte Carlo
    draws exceeds ``bound``.
    """
    counts = np.arange(1, reps + 1)
    lower = beta.ppf(CONFIDENCE_TAIL, counts, reps - counts + 1)
    failing = counts[lower > bound]
    if failing.size == 0:
        raise ValueError("no count exceeds this bound")
    k = int(failing[0])
    return float(brentq(lambda q: binom.sf(k - 1, reps, q) - 0.5, 1e-9, 1.0 - 1e-9))


def counted_rejections(
    p: np.ndarray, point: np.ndarray, level: float, effects: np.ndarray
) -> np.ndarray:
    """Rejections that count toward each comparison's rate, shape (reps, comparisons).

    A null comparison (effect 0) counts any rejection. A non-null comparison counts
    only a rejection whose point estimate has the sign of its effect: a significant
    estimate in the wrong direction is not power.
    """
    correct_sign = np.sign(point) == np.sign(effects)
    return (p <= level) & (correct_sign | (effects == 0.0))


PERCENT_TALLIES = (
    "noncover",
    "bounded",
    "noncover_bounded",
    "one_sided",
    "disconnected",
    "all_real",
    "empty",
    "disagreements",
)


def _judged_arms(cell: Cell, comparisons: Sequence[str]) -> list[str]:
    """Arms whose percent-lift coverage the summary judges: null arms, and B at zero carryover."""
    judged = {arm for arm in comparisons if cell.effects[arm] == 0.0}
    if cell.carryover == 0.0 and "B" in comparisons:
        judged.add("B")
    return [arm for arm in comparisons if arm in judged]


def _draw_columns(
    cell: Cell, rng: np.random.Generator, labels: np.ndarray
) -> dict[str, np.ndarray]:
    """The metric kind's columns for one chunk; a window's arm covers ``WINDOW_STEPS`` periods."""
    windowed = cell.grain == WINDOW_GRAIN
    return simulate_metric_outcomes(
        rng,
        np.repeat(labels, WINDOW_STEPS, axis=-1) if windowed else labels,
        metric_kind=cell.metric_kind,
        effects=cell.effects,
        rho=cell.rho,
        carryover=cell.carryover,
    )


def _draw_contrasts(
    cell: Cell,
    labels: np.ndarray,
    columns: Mapping[str, np.ndarray],
    comparisons: Sequence[str],
    *,
    shared: bool,
) -> tuple[dict[str, ArmContrast], dict[str, Callable[[float], np.ndarray]]]:
    """Level-free contrast of each comparison arm, and for ratio cells its refusal rule per level."""
    if cell.grain == WINDOW_GRAIN:
        contrasts = {
            arm: window_arm_contrast(
                labels, columns["outcome"], arm, "A", alternative=cell.alternative
            )
            for arm in comparisons
        }
        return contrasts, {}
    if cell.metric_kind == "ratio":
        parts = {
            arm: _ratio_unrefused(
                labels,
                columns["numerator"],
                columns["denominator"],
                arm,
                "A",
                shared=shared,
                alternative=cell.alternative,
            )
            for arm in comparisons
        }
        contrasts = {arm: part[0] for arm, part in parts.items()}
        rules: dict[str, Callable[[float], np.ndarray]] = {
            arm: partial(_ratio_refusal, part[1], part[2]) for arm, part in parts.items()
        }
        return contrasts, rules
    if cell.metric_kind == "forecast_adjusted":
        contrasts = {
            arm: arm_contrast_forecast(
                labels,
                columns["outcome"],
                columns["forecast"],
                arm,
                "A",
                shared=shared,
                alternative=cell.alternative,
            )
            for arm in comparisons
        }
        return contrasts, {}
    contrasts = arm_contrasts(
        labels, columns["outcome"], comparisons, "A", shared=shared, alternative=cell.alternative
    )
    return contrasts, {}


def _percent_tally(
    moments: _PercentMoments,
    alternative: Alternative,
    level: float,
    theta: float | np.ndarray,
    rejects: np.ndarray,
) -> np.ndarray:
    """Counts over the Monte Carlo draws, one arm at one level, in ``PERCENT_TALLIES`` order.

    Coverage is tested at ``theta``, one value or one per draw. A draw is bounded when
    c² > q²·var_c, that is when the leading coefficient is positive; an empty set there is a
    failure to cover, not a skipped draw.
    Agreement is judged over the available draws: a two-sided set excludes zero exactly when
    the additive test rejects, and a directional set excludes zero only when that test rejects.
    """
    lift = _percent_set(moments, alternative, level)
    covered = lift.contains(theta)
    shape = lift.geometry()
    bounded = (lift.lead > 0.0) & lift.available
    excludes_zero = ~lift.contains(0.0)
    if alternative == "two-sided":
        disagree = excludes_zero != rejects
    else:
        disagree = excludes_zero & ~rejects
    counts = (
        ~covered,
        bounded,
        ~covered & bounded,
        shape == "one_sided",
        shape == "disconnected",
        shape == "all_real",
        shape == "empty",
        disagree & lift.available,
    )
    return np.array([int(np.sum(count)) for count in counts], dtype=np.int64)


def _b_target_per_draw(cell: Cell) -> bool:
    """Whether B's judged percent lift is the participating units' lift, set per Monte Carlo draw.

    Every unit of a shared schedule runs the same arm at the same time, so its interval describes
    the units enrolled, not the population they came from.
    """
    return (
        cell.metric_kind == "percent_lift"
        and cell.grain == GRAINS["shared"]
        and cell.kind == "alternative"
        and cell.carryover == 0.0
    )


def _percent_targets(
    cell: Cell, comparisons: Sequence[str], unit_level: np.ndarray
) -> dict[str, float | np.ndarray]:
    """Each comparison's judged percent lift: its effect over ``UNIT_MEAN``.

    Where ``_b_target_per_draw``, B's is instead its effect over the mean level of each
    draw's units, ``unit_level`` shaped ``(reps, units)``.
    """
    targets: dict[str, float | np.ndarray] = {
        arm: cell.effects[arm] / UNIT_MEAN for arm in comparisons
    }
    if _b_target_per_draw(cell):
        targets["B"] = cell.effects["B"] / unit_level.mean(axis=-1)
    return targets


def _add_percent_tallies(
    out: np.ndarray,
    moments: Mapping[str, _PercentMoments],
    cell: Cell,
    targets: Mapping[str, float | np.ndarray],
    level: float,
    p: np.ndarray,
) -> None:
    """Add each comparison's percent-lift tallies at one level to ``out``, one row per comparison."""
    for i, (arm, theta) in enumerate(targets.items()):
        out[i] += _percent_tally(moments[arm], cell.alternative, level, theta, p[:, i] <= level)


def _percent_blocks(
    cell: Cell, comparisons: Sequence[str], judged: Sequence[str], tallies: np.ndarray
) -> dict[str, object]:
    """Each comparison's percent-lift value, judged flag and tallies at one level key.

    ``theta`` is null where the judged value differs per draw (``_b_target_per_draw``).
    """
    per_draw = _b_target_per_draw(cell)
    return {
        arm: {
            "theta": None if per_draw and arm == "B" else cell.effects[arm] / UNIT_MEAN,
            "judged": arm in judged,
            "counts": dict(zip(PERCENT_TALLIES, tallies[i].tolist(), strict=True)),
        }
        for i, arm in enumerate(comparisons)
    }


def _count_block(count: int, reps: int) -> dict[str, object]:
    """A count of ``reps`` draws with its rate and 99% Clopper–Pearson interval.

    With no draws the rate and interval are null.
    """
    if reps == 0:
        return {"k": count, "n": 0, "rate": None, "ci99": None}
    lower, upper = clopper_pearson(count, reps, CONFIDENCE)
    return {"k": count, "n": reps, "rate": count / reps, "ci99": [lower, upper]}


def _availability(
    contrasts: Mapping[str, ArmContrast], comparisons: Sequence[str], *, window: bool
) -> tuple[list[np.ndarray], np.ndarray]:
    """Per-arm availability, and the refused draws per arm.

    A refused window draw has no interval, so it counts as settled rather than unavailable.
    Outside window cells nothing is refused and the counts are zero.
    """
    if not window:
        available = [contrasts[arm].available for arm in comparisons]
        return available, np.zeros(len(comparisons), dtype=np.int64)
    refused = np.stack([contrasts[arm].refused for arm in comparisons], axis=-1)
    available = [contrasts[arm].available | contrasts[arm].refused for arm in comparisons]
    return available, refused.sum(axis=0)


def _window_fields(
    cell: Cell, comparisons: Sequence[str], window_refused: np.ndarray, reps: int
) -> dict[str, object]:
    """Window-only record fields: the schedule's window probabilities and refused draws per arm."""
    return {
        "window_probabilities": dict(WINDOW_SCHEDULES[cell.schedule]),
        "window_refused_by_comparison": {
            arm: _count_block(int(window_refused[i]), reps) for i, arm in enumerate(comparisons)
        },
    }


def _accumulate_point(
    totals: np.ndarray,
    draws: np.ndarray,
    contrasts: Mapping[str, ArmContrast],
    comparisons: Sequence[str],
    point: np.ndarray,
) -> None:
    """Add each arm's point estimate, on the Monte Carlo draws it did not refuse.

    A refused window draw has no estimate, so it adds neither to the sum nor to the count.
    """
    refused = np.stack([contrasts[arm].refused for arm in comparisons], axis=-1)
    totals += np.where(refused, 0.0, point).sum(axis=0)
    draws += (~refused).sum(axis=0)


def _bias(total: float, draws: int, effect: float) -> float | None:
    """B's mean estimate minus its true effect over admitted draws; null when none was admitted."""
    return total / draws - effect if draws else None


def _count_b_noncoverage(
    noncovered: dict[str, list[int]] | None,
    contrasts: Mapping[str, ArmContrast],
    cell: Cell,
    levels: Mapping[str, float],
) -> None:
    """Add, per level key, the B intervals that miss the true effect and the intervals drawn.

    A refused draw has no interval and is skipped. Each level key holds
    ``[misses, draws with an interval]``.
    """
    if noncovered is None:
        return
    b = contrasts["B"]
    interval = _t_result(b.point - cell.effects["B"], b.se, b.dof, cell.alternative)
    usable = ~b.refused
    for key, level in levels.items():
        noncovered[key][0] += int(np.sum(usable & (interval.p <= level)))
        noncovered[key][1] += int(np.sum(usable))


def _level_entry(
    cell: Cell,
    comparisons: Sequence[str],
    judged: Sequence[str],
    reps: int,
    level: float,
    familywise: int,
    rejections: np.ndarray,
    refusals: np.ndarray,
    tallies: np.ndarray,
    noncovered: list[int] | None = None,
) -> dict[str, object]:
    """One level key's rates, and the metric kind's refusal or percent-lift counts."""
    entry: dict[str, object] = {"level": level, "familywise": _count_block(familywise, reps)}
    by_comparison = {
        arm: _count_block(int(rejections[i]), reps) for i, arm in enumerate(comparisons)
    }
    if cell.kind == "null":
        entry["type_one_by_comparison"] = by_comparison
    else:
        entry["partial_null_by_comparison"] = {
            arm: by_comparison[arm] for arm in comparisons if cell.effects[arm] == 0.0
        }
        entry["power_by_comparison"] = {
            arm: by_comparison[arm] for arm in comparisons if cell.effects[arm] != 0.0
        }
    if cell.metric_kind == "ratio":
        entry["weak_denominator_by_comparison"] = {
            arm: _count_block(int(refusals[i]), reps) for i, arm in enumerate(comparisons)
        }
    if cell.metric_kind == "percent_lift":
        entry["percent_lift_by_comparison"] = _percent_blocks(cell, comparisons, judged, tallies)
    if noncovered is not None:
        misses, draws = noncovered
        entry["noncoverage_by_comparison"] = {"B": _count_block(misses, draws)}
    return entry


def _periods_per_cycle(cell: Cell) -> int:
    """Simulated values per unit-cycle: a window cycle's steps, or a schedule's periods."""
    if cell.grain == WINDOW_GRAIN:
        return WINDOWS_PER_CYCLE * WINDOW_STEPS
    return sum(SCHEDULES[cell.schedule].values())


def run_cell(cell: Cell, *, reps: int) -> dict[str, Any]:
    """Simulate ``reps`` Monte Carlo draws of ``cell``, tabulating every level on each."""
    started = time.perf_counter()
    seed = seed_for(cell.cell_id)
    rng = np.random.default_rng(seed)
    window = cell.grain == WINDOW_GRAIN
    shared = cell.grain == "shared_block"
    comparisons = [arm for arm in schedule_arms(cell.schedule) if arm != "A"]
    null_arms = np.array([cell.effects[arm] == 0.0 for arm in comparisons])
    effect_values = np.array([cell.effects[arm] for arm in comparisons])
    chunk = max(1, CHUNK_ELEMENTS // (cell.units * cell.cycles * _periods_per_cycle(cell)))
    level_names = level_keys(len(comparisons))
    levels = {key: level_for(key) for key in level_names}
    rejections = {key: np.zeros(len(comparisons), dtype=np.int64) for key in level_names}
    familywise = dict.fromkeys(level_names, 0)
    refusals = {key: np.zeros(len(comparisons), dtype=np.int64) for key in level_names}
    tallies = {
        key: np.zeros((len(comparisons), len(PERCENT_TALLIES)), dtype=np.int64)
        for key in level_names
    }
    unavailable = np.zeros(len(comparisons), dtype=np.int64)
    window_refused = np.zeros(len(comparisons), dtype=np.int64)
    noncovered = (
        {key: [0, 0] for key in level_names} if window and cell.kind == "alternative" else None
    )
    point_total, point_draws = (
        np.zeros(len(comparisons)),
        np.zeros(len(comparisons), dtype=np.int64),
    )
    done = 0
    while done < reps:
        size = min(chunk, reps - done)
        if window:
            labels = draw_window_labels(
                rng,
                reps=size,
                units=cell.units,
                cycles=cell.cycles,
                probabilities=WINDOW_SCHEDULES[cell.schedule],
                control="A",
            )
        else:
            labels = draw_schedule(
                rng,
                reps=size,
                units=cell.units,
                cycles=cell.cycles,
                counts=SCHEDULES[cell.schedule],
                shared=shared,
            )
        columns = _draw_columns(cell, rng, labels)
        contrasts, refusal = _draw_contrasts(cell, labels, columns, comparisons, shared=shared)
        point = np.stack([contrasts[arm].point for arm in comparisons], axis=-1)
        p = np.stack([contrasts[arm].p for arm in comparisons], axis=-1)
        moments = None
        if cell.metric_kind == "percent_lift":
            moments = {
                arm: _percent_moments(labels, columns["outcome"], arm, "A", shared=shared)
                for arm in comparisons
            }
            targets = _percent_targets(cell, comparisons, columns["level"])
            available = [moments[arm].available for arm in comparisons]
        else:
            available, refused_counts = _availability(contrasts, comparisons, window=window)
            window_refused += refused_counts
        unavailable += np.stack([~flag for flag in available], axis=-1).sum(axis=0)
        _accumulate_point(point_total, point_draws, contrasts, comparisons, point)
        _count_b_noncoverage(noncovered, contrasts, cell, levels)
        for key, level in levels.items():
            if cell.metric_kind == "ratio":
                refused = np.stack([refusal[arm](level) for arm in comparisons], axis=-1)
                refusals[key] += refused.sum(axis=0)
                level_p = np.where(refused, 1.0, p)
            else:
                level_p = p
            counted = counted_rejections(level_p, point, level, effect_values)
            rejections[key] += counted.sum(axis=0)
            familywise[key] += int(familywise_error(counted, null_arms).sum())
            if moments is not None:
                _add_percent_tallies(tallies[key], moments, cell, targets, level, p)
        done += size
    judged = _judged_arms(cell, comparisons)

    record: dict[str, object] = {
        "cell": cell.cell_id,
        "kind": cell.kind,
        "schedule": cell.schedule,
        "units": cell.units,
        "cycles": cell.cycles,
        "grain": cell.grain,
        "alternative": cell.alternative,
        "metric_kind": cell.metric_kind,
        "rho": cell.rho,
        "carryover": cell.carryover,
        "effects": dict(cell.effects),
        "seed": seed,
        "reps": reps,
        "chunk": chunk,
        "bias_b_vs_a": _bias(
            float(point_total[comparisons.index("B")]),
            int(point_draws[comparisons.index("B")]),
            cell.effects["B"],
        ),
        "unavailable": {arm: int(unavailable[i]) for i, arm in enumerate(comparisons)},
    }
    if window:
        record.update(_window_fields(cell, comparisons, window_refused, reps))
    for key, level in levels.items():
        record[key] = _level_entry(
            cell,
            comparisons,
            judged,
            reps,
            level,
            familywise[key],
            rejections[key],
            refusals[key],
            tallies[key],
            noncovered=None if noncovered is None else noncovered[key],
        )
    record["wall_seconds"] = time.perf_counter() - started
    return record


def _token_matches(token: str, cell: Cell) -> bool:
    if token in ("null", "alternative"):
        return cell.kind == token
    if token in ALTERNATIVES:
        return cell.alternative == token
    if token in GRAINS:
        return cell.grain == GRAINS[token]
    if token == WINDOW_GRAIN:
        return cell.grain == WINDOW_GRAIN
    if token in SCHEDULES or token in WINDOW_SCHEDULES:
        return cell.schedule == token
    if token.startswith("K"):
        return cell.schedule.split("_")[0] == token
    if token.startswith("U") and token[1:].isdigit():
        return cell.units == int(token[1:])
    if token.startswith("C") and token[1:].isdigit():
        return cell.cycles == int(token[1:])
    if token.startswith("rho="):
        return cell.rho == float(token[len("rho=") :])
    if token.startswith("carry="):
        return cell.carryover == float(token[len("carry=") :])
    raise ValueError(f"unknown cell token {token!r}")


def select_cells(
    universe: Sequence[Cell], selectors: str | None, metric_kind: str | None
) -> list[Cell]:
    """Cells of ``universe`` of ``metric_kind`` (any when None) named by ``selectors``, each once.

    ``selectors`` is comma-separated (all cells when None); a cell matches a selector when it
    matches each of its space-separated tokens.
    """
    cells = [cell for cell in universe if metric_kind is None or cell.metric_kind == metric_kind]
    if selectors is None:
        return cells
    selected: dict[str, Cell] = {}
    for selector in selectors.split(","):
        tokens = selector.split()
        matched = [cell for cell in cells if all(_token_matches(token, cell) for token in tokens)]
        if not matched:
            raise ValueError(f"no cell matches {selector!r}")
        selected.update((cell.cell_id, cell) for cell in matched)
    return list(selected.values())


type DesignIdentity = tuple[str, str, int, int, str, str]


def design_identity(cell: Cell) -> DesignIdentity:
    """A cell's design cell: (metric kind, schedule, units, cycles, grain, alternative)."""
    return (cell.metric_kind, cell.schedule, cell.units, cell.cycles, cell.grain, cell.alternative)


def confirmation_cells(designs: Iterable[DesignIdentity]) -> list[Cell]:
    """Every judged record of each design cell in ``designs``, drawn again with fresh seeds.

    A confirmation record runs ``CONFIRMATION_DRAW_FACTOR`` times the draws. Cells come in grid
    order.
    """
    wanted = set(designs)
    return [
        replace(cell, prefix=CONFIRMATION_PREFIX)
        for cell in GRID
        if cell.carryover in JUDGED_CARRYOVERS and design_identity(cell) in wanted
    ]


def run_cells(cells: Sequence[Cell], *, workers: int) -> Iterator[dict[str, Any]]:
    """Yield the record of each cell, in the order of ``cells``.

    With ``workers > 1`` cells are submitted in order and each record is yielded as soon
    as it and every cell before it have finished, so the output order never depends on
    completion order and a failed run keeps the finished prefix, as a serial run does.
    """
    if workers == 1:
        for cell in cells:
            yield run_cell(cell, reps=reps_for(cell))
        return
    executor = ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"))
    try:
        futures = [executor.submit(run_cell, cell, reps=reps_for(cell)) for cell in cells]
        for future in futures:
            yield future.result()
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Simulate several-arm switchback comparisons over the calibration grid."
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="directory for records.jsonl (must not contain one)",
    )
    parser.add_argument(
        "--cells",
        help="comma-separated selectors, e.g. 'null K6 U40 C56 unit two-sided rho=0.0'; default all",
    )
    parser.add_argument(
        "--metric-kinds",
        choices=METRIC_KINDS,
        help="run only this metric kind's cells; default every kind",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="worker processes; 1 runs serially.",
    )
    parser.add_argument(
        "--confirm",
        nargs="+",
        type=Path,
        metavar="RECORDS",
        help="records.jsonl files of finished runs: draw every judged record of each candidate "
        "design cell again at ten times the draws; --cells and --metric-kinds narrow it",
    )
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    universe: Sequence[Cell] = GRID
    if args.confirm:
        from calibration.switchback_multiple_arms_summary import candidate_designs

        universe = confirmation_cells(candidate_designs(args.confirm))
    cells = select_cells(universe, args.cells, args.metric_kinds)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "records.jsonl").open("x") as handle:
        for record in run_cells(cells, workers=args.workers):
            handle.write(json.dumps(record, sort_keys=True) + "\n")
            handle.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
