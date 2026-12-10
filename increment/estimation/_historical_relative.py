"""Relative-lift posterior under a prior learned from past experiments.

Work is in prior-scale units: the population center is ``mu ~ N(0, 1)`` and its
spread ``tau ~ HalfNormal(1)``. Past estimates are ``y_i ~ N(r_i, se_i^2)`` and true
effects ``r_i, r | mu, tau`` are Normal or Student-t(4) with location ``mu`` and scale
``tau``, independently per experiment. The new fractional-lift measurement
``x ~ N(r, s^2)`` enters once, so the posterior density of ``r`` is proportional to
``N(x; r, s^2) p(r | history)``. For Student-t effects ``p(r | history)`` averages the
closed-form t4 density, so the new experiment's own latent precision is integrated
exactly and reweighted by its measurement.

The spread integral uses a Gauss rule in ``tau`` near zero and panels in ``log tau``
above, refined adaptively for Normal effects and, for Student-t effects, where the
Normal-effects analog changes quickly. Student-t histories integrate each latent
precision on panels in ``log lambda`` placed around ``2 log(tau / se)`` and
``2 log(tau / distance)``, and the location on adaptive panels per spread node.
Queries integrate the posterior density over ``r`` with panel breaks at every
threshold. Two independent discretizations estimate the quadrature error; omitted
spread, pruned spread nodes, dropped panels and the range of ``r`` are bounded
separately. Error estimates are estimates, not certificates.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq
from scipy.special import log_ndtr, roots_hermitenorm, roots_legendre

from increment.estimation._relative_posterior import (
    _Estimate,
    _invalid,
    _PosteriorNumericalError,
    _tail_bracket,
    _unavailable,
)
from increment.estimation.historical_effects import _Kernel
from increment.estimation.priors import LiftPosterior

_Array = NDArray[np.float64]
_LOG_2PI = math.log(2 * math.pi)
_LOG_T4 = math.log(3 / 8)
_EPS = sys.float_info.epsilon
# Beyond unit distance from every location, neither a Normal nor a t4 density with
# any scale exceeds 1/4 of its mixing mass.
_LOG_DENSITY_CEILING = math.log(0.25)
_PROBABILITY = 1e-10
_RELATIVE = 1e-6
# Estimated errors may use at most this share of a query's budget.
_MARGIN = 0.5


@dataclass(frozen=True, slots=True)
class _Level:
    """One discretization; two levels with different rules estimate quadrature error.

    Normal histories refine spread panels adaptively from ``spread_width``; Student-t
    histories integrate the shared spread panels with ``spread_order``.
    """

    spread_width: float
    spread_order: int
    zero_order: int
    spread_tolerances: tuple[float, float]
    location_order: int
    location_tolerances: tuple[float, float]
    cutoff: float
    hermite_order: int
    body_width: float
    feature_width: float
    gap_width: float
    tail_width: float
    tail_length: float
    precision_order: int
    near_order: int
    resolved: float


_COARSE = _Level(
    spread_width=1.5,
    spread_order=10,
    zero_order=12,
    spread_tolerances=(1e-9, 1e-12),
    location_order=8,
    location_tolerances=(1e-10, 1e-12),
    cutoff=46.0,
    hermite_order=24,
    body_width=1.5,
    feature_width=1.5,
    gap_width=2.5,
    tail_width=2.0,
    tail_length=13.0,
    precision_order=10,
    near_order=8,
    resolved=0.6,
)
_FINE = _Level(
    spread_width=1.0,
    spread_order=14,
    zero_order=16,
    spread_tolerances=(1e-12, 1e-15),
    location_order=10,
    location_tolerances=(1e-12, 1e-14),
    cutoff=50.0,
    hermite_order=32,
    body_width=1.0,
    feature_width=1.0,
    gap_width=2.5,
    tail_width=2.0,
    tail_length=15.0,
    precision_order=10,
    near_order=10,
    resolved=0.5,
)
# Refinement of the Student-t spread panels by its Normal-effects analog.
_ANALOG_TOLERANCES = (1e-10, 1e-13)
_EFFECT_ORDER = 12
_EFFECT_TOLERANCES = (1e-8, 1e-14)
_EFFECT_CUTOFF = 50.0
_EFFECT_REACH = 14.0
# Allowance, in log units, for a dropped panel's density between its checked nodes.
_DROPPED_MARGIN = 4.0
# Largest temporary array in the history likelihood, in elements.
_WORKSPACE = 1 << 20


@cache
def _legendre(order: int) -> tuple[_Array, _Array, _Array]:
    nodes, weights = roots_legendre(order)
    differences = nodes[:, None] - nodes[None, :]
    np.fill_diagonal(differences, 1.0)
    barycentric = 1.0 / np.prod(differences, axis=1)
    return nodes, weights, barycentric / np.abs(barycentric).max()


@cache
def _hermite(order: int) -> tuple[_Array, _Array]:
    nodes, weights = roots_hermitenorm(order)
    return nodes, np.log(weights) - 0.5 * _LOG_2PI


def _lse(values: _Array, axis: int | tuple[int, ...] | None = None) -> _Array:
    peak = np.max(values, axis=axis, keepdims=True)
    peak = np.where(np.isfinite(peak), peak, 0.0)
    with np.errstate(divide="ignore", under="ignore"):
        total = np.log(np.sum(np.exp(values - peak), axis=axis, keepdims=True)) + peak
    return total.squeeze(axis) if axis is not None else total.reshape(())


def _log_sum(*values: float) -> float:
    return float(_lse(np.array(values, dtype=float)))


def _nodes(lower: _Array, upper: _Array, order: int) -> tuple[_Array, _Array]:
    """Gauss-Legendre nodes and log weights on each panel."""
    nodes, weights, _ = _legendre(order)
    half = (upper - lower) / 2
    with np.errstate(divide="ignore"):
        return lower[:, None] + half[:, None] * (1 + nodes), np.log(half)[:, None] + np.log(weights)


def _interpolate(values: _Array, lower: _Array, upper: _Array, points: _Array) -> _Array:
    """Barycentric interpolation of each panel's node values at its points."""
    nodes, _, barycentric = _legendre(values.shape[1])
    unit = (2 * points - (lower + upper)[:, None]) / (upper - lower)[:, None]
    offsets = unit[..., None] - nodes
    exact = offsets == 0
    offsets[exact] = 1.0
    terms = barycentric / offsets
    result = (terms * values[:, None, :]).sum(-1) / terms.sum(-1)
    if exact.any():
        panel, point, node = np.nonzero(exact)
        result[panel, point] = values[panel, node]
    return result


class _Panels:
    """Adaptive panels for a smooth log density, each kept with its two halves.

    A panel is accepted when its interpolant reproduces the values at its halves'
    nodes and its integral matches theirs. Panels below ``cutoff`` of the peak are
    dropped and kept as bounds; the tolerance on log values relaxes with distance
    below the peak.
    """

    def __init__(
        self,
        log_density: Callable[[_Array], _Array],
        edges: _Array,
        order: int,
        tolerances: tuple[float, float],
        cutoff: float,
    ) -> None:
        log_tolerance, mass_tolerance = tolerances
        _, weights, _ = _legendre(order)
        log_weights = np.log(weights)
        lower, upper = edges[:-1], edges[1:]
        parent_nodes, _ = _nodes(lower, upper, order)
        parent = log_density(parent_nodes.ravel()).reshape(parent_nodes.shape)
        peak = float(parent.max())
        if not math.isfinite(peak):
            raise ArithmeticError("density is not positive on its panels")
        accepted: list[tuple[_Array, _Array, _Array, _Array, _Array]] = []
        dropped: list[tuple[_Array, _Array, _Array]] = []
        for _ in range(48):
            # Far panels whose parent values are all negligible need no halves.
            screened = parent.max(axis=1) < peak - cutoff - 20
            dropped.append((lower[screened], upper[screened], parent.max(axis=1)[screened]))
            lower, upper, parent = lower[~screened], upper[~screened], parent[~screened]
            if not len(lower):
                break
            middle = (lower + upper) / 2
            halves = np.stack(
                (_nodes(lower, middle, order)[0], _nodes(middle, upper, order)[0]), axis=1
            )
            child = log_density(halves.ravel()).reshape(halves.shape)
            peak = max(peak, float(child.max()))
            fitted = _interpolate(parent, lower, upper, halves.reshape(len(lower), -1))
            allowed = np.minimum(1e-6, log_tolerance * np.exp(np.minimum(peak - child, 700)))
            with np.errstate(invalid="ignore"):
                rough = (
                    (np.abs(fitted.reshape(child.shape) - child) > allowed)
                    & (child > peak - cutoff)
                ).any(axis=(1, 2))
            coarse = _lse(parent + (np.log((upper - lower) / 2)[:, None] + log_weights), 1)
            fine = _lse(child + (np.log((upper - lower) / 4)[:, None, None] + log_weights), (1, 2))
            total = float(_lse(np.concatenate([fine, *(item[4] for item in accepted)])))
            with np.errstate(divide="ignore", invalid="ignore"):
                gap = np.maximum(coarse, fine) + np.log(-np.expm1(-np.abs(coarse - fine)))
            negligible = np.maximum(parent.max(axis=1), child.max(axis=(1, 2))) < peak - cutoff
            done = (~rough & (gap - total <= math.log(mass_tolerance))) | negligible
            accepted.append((lower[done], upper[done], parent[done], child[done], fine[done]))
            if done.all():
                break
            split = ~done
            lower, upper = (
                np.stack((lower[split], middle[split]), axis=1).ravel(),
                np.stack((middle[split], upper[split]), axis=1).ravel(),
            )
            parent = child[split].reshape(-1, order)
        else:
            raise ArithmeticError("density panels did not resolve")
        lows = np.concatenate([item[0] for item in accepted])
        index = np.argsort(lows)
        lows = lows[index]
        highs = np.concatenate([item[1] for item in accepted])[index]
        parents = np.concatenate([item[2] for item in accepted])[index]
        children = np.concatenate([item[3] for item in accepted])[index]
        highest = np.maximum(parents.max(axis=1), children.max(axis=(1, 2)))
        keep = highest >= peak - cutoff
        if not keep.any():
            raise ArithmeticError("density panels lost their mass")
        dropped.append((lows[~keep], highs[~keep], highest[~keep]))
        self.lower, self.upper = lows[keep], highs[keep]
        self.parent, self.child = parents[keep], children[keep]
        self.peak = peak
        self.order = order
        self.dropped_lower = np.concatenate([item[0] for item in dropped])
        self.dropped_upper = np.concatenate([item[1] for item in dropped])
        # A smooth density between checked nodes stays within a small factor of them.
        self.dropped_peak = np.concatenate([item[2] for item in dropped]) + _DROPPED_MARGIN

    def log_dropped(self, log_factor: _Array | float = 0.0) -> float:
        """Bound on the dropped integral of the density times exp(log_factor) per panel."""
        width = np.log(self.dropped_upper - self.dropped_lower)
        return float(_lse(np.append(self.dropped_peak + width + log_factor, -np.inf)))

    def halves(self) -> tuple[_Array, _Array, _Array]:
        middle = (self.lower + self.upper) / 2
        lower = np.stack((self.lower, middle), axis=1).ravel()
        upper = np.stack((middle, self.upper), axis=1).ravel()
        return lower, upper, self.child.reshape(-1, self.order)


def _spread_split(se: _Array, counts: _Array) -> float:
    """Spread below which the integrand is analytic in tau; integrated linearly."""
    center_sd = 1 / math.sqrt(1 + float(counts @ se**-2.0))
    return min(center_sd, float(se.min())) / 8


def _spread_limit(y: _Array, x: float, s: float) -> float:
    return max(12.0, 2 * abs(x) + 8 * s + 2 * float(np.abs(y).max()))


def _zero_rule(split: float, level: _Level) -> tuple[_Array, _Array]:
    """Spread nodes on [0, split] with log weights including the HalfNormal kernel."""
    taus, log_weights = _nodes(np.array([0.0]), np.array([split]), level.zero_order)
    return taus.ravel(), log_weights.ravel() - 0.5 * taus.ravel() ** 2


# ---------------------------------------------------------------- Normal effects


def _normal_spread(
    y: _Array, se: _Array, x: float, s: float
) -> tuple[_Kernel, Callable[[_Array], _Array]]:
    """History kernel and the unnormalized posterior of log tau for Normal effects."""
    kernel = _Kernel(np.concatenate(([0.0], y)), np.log(se))

    def log_posterior(log_tau: _Array) -> _Array:
        mean, log_variance, determinant, quadratic = kernel.states(log_tau)
        variance = np.exp(2 * log_tau) + np.exp(log_variance) + s * s
        target = -0.5 * (x - mean) ** 2 / variance - 0.5 * np.log(variance)
        return log_tau - 0.5 * np.exp(2 * log_tau) - determinant - 0.5 * quadratic + target

    return kernel, log_posterior


class _NormalHistory:
    """Predictive density of a new Normal effect, with spread panels for one target."""

    def __init__(self, y: _Array, se: _Array, x: float, s: float, level: _Level) -> None:
        kernel, log_posterior = _normal_spread(y, se, x, s)
        split = _spread_split(se, np.ones(len(se)))
        limit = _spread_limit(y, x, s)

        count = max(1, math.ceil(math.log(limit / split) / level.spread_width))
        panels = _Panels(
            log_posterior,
            np.linspace(math.log(split), math.log(limit), count + 1),
            level.spread_order,
            level.spread_tolerances,
            level.cutoff,
        )
        lower, upper, _ = panels.halves()
        logs, log_weights = _nodes(lower, upper, panels.order)
        zero, zero_weights = _zero_rule(split, level)
        taus = np.concatenate((zero, np.exp(logs.ravel())))
        weights = np.concatenate(
            (zero_weights, (log_weights + logs - 0.5 * np.exp(2 * logs)).ravel())
        )
        mean, log_variance, determinant, quadratic = kernel.states(np.log(taus))
        self.log_weights = weights - determinant - 0.5 * quadratic
        self.mean = mean
        self.variance = taus * taus + np.exp(log_variance)
        self.log_history = float(_lse(self.log_weights))
        # Above the limit each likelihood is at most 1/sqrt(2 pi tau^2) and the target
        # marginal at most 1/tau, in the units of log_posterior times s.
        self.log_omitted = _log_sum(
            -(len(y) + 1) * math.log(limit) + 0.5 * _LOG_2PI + float(log_ndtr(-limit)),
            panels.log_dropped(),
        ) + math.log(s)
        self.bulk = (min(0.0, float(y.min())) - 3, max(0.0, float(y.max())) + 3)

    def __call__(self, r: _Array) -> _Array:
        deviation = r[:, None] - self.mean
        return _lse(
            self.log_weights
            - 0.5 * deviation * deviation / self.variance
            - 0.5 * np.log(self.variance)
            - 0.5 * _LOG_2PI,
            axis=1,
        )


# ---------------------------------------------------------------- Student-t effects


def _precision_rule(tau: float, se: _Array, reach: _Array, level: _Level) -> tuple[_Array, _Array]:
    """Nodes in log precision for each study, with Gamma(2, rate 2) log weights.

    Features sit at ``2 log(tau / se)``, where the sampling variance takes over, and
    at ``2 log(tau / d)`` for distances up to ``reach``, where a distant estimate is
    explained by a small precision. The integrand decays as exp(2.5 v) below both.
    """
    count = len(se)
    variance_turn = 2 * np.log(tau / se)
    distance_turn = np.where(reach > se, 2 * np.log(tau / np.maximum(reach, se)), variance_turn)
    feature_low = distance_turn - 4
    feature_high = np.maximum(np.minimum(variance_turn + 4, -4.0), feature_low)
    bottom = np.minimum(feature_low, -4.0)
    zones = (
        (bottom - level.tail_length, bottom, level.tail_width),
        (feature_low, feature_high, level.feature_width),
        (np.minimum(feature_high, -4.0), np.full(count, -4.0), level.gap_width),
        (np.full(count, -4.0), np.full(count, 4.5), level.body_width),
    )
    nodes, weights, _ = _legendre(level.precision_order)
    points, log_weights = [], []
    for low, high, width in zones:
        span = np.maximum(high - low, 0.0)
        panels = math.ceil(float(span.max()) / width - 1e-9)
        if panels <= 0:
            continue
        step = span / panels
        starts = low[:, None] + step[:, None] * np.arange(panels)
        zone = starts[:, :, None] + (step / 2)[:, None, None] * (1 + nodes)
        with np.errstate(divide="ignore"):
            zone_weights = np.log((step / 2)[:, None, None] * weights) + np.zeros_like(zone)
        points.append(zone.reshape(count, -1))
        log_weights.append(zone_weights.reshape(count, -1))
    v = np.concatenate(points, axis=1)
    return v, np.concatenate(log_weights, axis=1) + math.log(4) + 2 * v - 2 * np.exp(v)


def _log_likelihood(
    distance: _Array, tau: float, se: _Array, reach: _Array, level: _Level
) -> _Array:
    """log of the t4(tau) and Normal(se) convolution at each row's distances."""
    result = np.empty(distance.shape)
    smooth = tau >= 2 * se
    if smooth.any():
        # The t4 density is smooth on the sampling scale: Gauss-Hermite in the error.
        nodes, log_weights = _hermite(level.hermite_order)
        rows, scales = distance[smooth], se[smooth][:, None, None] * nodes
        density = np.empty(rows.shape)
        for block in _blocks(rows.shape, len(nodes)):
            shifted = (rows[:, block, None] - scales) / (2 * tau)
            shrink = 1 / (1 + shifted * shifted)
            density[:, block] = (shrink * shrink * np.sqrt(shrink)) @ np.exp(log_weights)
        result[smooth] = np.log(density) + _LOG_T4 - math.log(tau)
    sharp = ~smooth
    if sharp.any():
        v, log_weights = _precision_rule(tau, se[sharp], reach[sharp], level)
        variance = se[sharp][:, None] ** 2 + np.exp(2 * math.log(tau) - v)
        base = log_weights - 0.5 * np.log(2 * math.pi * variance)
        anchor = base.max(axis=1)
        scaled_weights = np.exp(base - anchor[:, None])
        squared = distance[sharp] ** 2
        total = np.empty(squared.shape)
        for block in _blocks(squared.shape, v.shape[1]):
            with np.errstate(under="ignore"):
                terms = np.exp(squared[:, block, None] * (-0.5 / variance)[:, None, :])
                total[:, block] = np.einsum("kij,kj->ki", terms, scaled_weights)
        with np.errstate(divide="ignore"):
            values = np.log(total) + anchor[:, None]
        # Distances so large that every term underflows are summed in log space.
        lost = ~(total > 1e-280)
        if lost.any():
            row, column = np.nonzero(lost)
            values[row, column] = _lse(
                base[row] - 0.5 * squared[row, column][:, None] / variance[row], 1
            )
        result[sharp] = values
    return result


def _blocks(shape: tuple[int, ...], nodes: int) -> list[slice]:
    """Column blocks that keep a rows x columns x nodes workspace bounded."""
    width = max(1, _WORKSPACE // (shape[0] * nodes))
    return [slice(start, start + width) for start in range(0, shape[1], width)]


class _Location:
    """History weight of the population center at one spread, on adaptive panels."""

    def __init__(
        self,
        tau: float,
        history: tuple[_Array, _Array, _Array, _Array],
        edges: _Array,
        level: _Level,
    ) -> None:
        y, se, counts, reach = history
        self.tau = tau

        def log_weight(mu: _Array) -> _Array:
            distance = np.abs(y[:, None] - mu[None, :])
            return -0.5 * mu * mu + counts @ _log_likelihood(distance, tau, se, reach, level)

        panels = _Panels(
            log_weight, edges, level.location_order, level.location_tolerances, level.cutoff
        )
        self.lower, self.upper, self.values = panels.halves()
        self.edges = np.unique(np.concatenate((panels.lower, panels.upper)))
        self.points, log_weights = _nodes(self.lower, self.upper, panels.order)
        self.log_weights = self.values + log_weights
        self.log_mass = float(_lse(self.log_weights))
        self.peak = float(self.log_weights.max())
        with np.errstate(under="ignore"):
            self.linear = np.exp(self.log_weights - self.peak)
        self.log_dropped = panels.log_dropped
        self.dropped_lower, self.dropped_upper = panels.dropped_lower, panels.dropped_upper

    def interpolate(self, mu: _Array) -> _Array:
        flat = mu.ravel()
        index = np.searchsorted(self.lower, flat, side="right") - 1
        index = np.clip(index, 0, len(self.lower) - 1)
        inside = (flat >= self.lower[index]) & (flat <= self.upper[index])
        result = np.full(flat.shape, -np.inf)
        if inside.any():
            panel = index[inside]
            result[inside] = _interpolate(
                self.values[panel], self.lower[panel], self.upper[panel], flat[inside][:, None]
            )[:, 0]
        return result.reshape(mu.shape)

    def log_convolution(self, r: _Array, level: _Level) -> _Array:
        """log of the integral over mu of the weight times t4(r - mu; tau)."""
        tau = self.tau
        width = self.upper - self.lower
        distance = np.maximum(
            np.maximum(self.lower[None, :] - r[:, None], r[:, None] - self.upper[None, :]), 0.0
        )
        # Panels wider than the t4 scale near r cannot carry its peak; an r-centered
        # rule covers their hull instead.
        unresolved = width[None, :] > level.resolved * (tau + distance)
        near = unresolved.any(axis=1)
        count = len(width)
        first = np.where(near, np.argmax(unresolved, axis=1), count)
        last = np.where(near, count - 1 - np.argmax(unresolved[:, ::-1], axis=1), -1)
        index = np.arange(count)
        far = (index[None, :] < first[:, None]) | (index[None, :] > last[:, None])
        scaled = (r[:, None, None] - self.points[None]) / (2 * tau)
        shrink = 1 / (1 + scaled * scaled)
        panels = (self.linear[None] * (shrink * shrink * np.sqrt(shrink))).sum(axis=2)
        total = (panels * far).sum(axis=1) * (3 / (8 * tau))
        rows = np.flatnonzero(near)
        if len(rows):
            point = r[rows]
            low = (point - self.upper[last[rows]]) / tau
            high = (point - self.lower[first[rows]]) / tau
            extent = max(float(np.abs(low).max()), float(np.abs(high).max()), 1.0)
            positive = np.concatenate(
                ([0.0], 2.0 ** np.arange(-1, math.ceil(math.log2(extent)) + 2))
            )
            edges = np.concatenate((-positive[::-1], positive[1:]))
            left = np.clip(edges[None, :-1], low[:, None], high[:, None])
            right = np.clip(edges[None, 1:], low[:, None], high[:, None])
            used = (right > left).any(axis=0)
            left, right = left[:, used], right[:, used]
            nodes, weights, _ = _legendre(level.near_order)
            half = (right - left) / 2
            u = left[:, :, None] + half[:, :, None] * (1 + nodes)
            log_center = self.interpolate(point[:, None, None] - tau * u)
            u_scaled = 1 / (1 + u * u / 4)
            with np.errstate(under="ignore"):
                values = np.exp(log_center - self.peak) * (u_scaled * u_scaled * np.sqrt(u_scaled))
            total[rows] += (values * (half[:, :, None] * (3 / 8 * weights))).sum(axis=(1, 2))
        with np.errstate(divide="ignore"):
            return np.log(total) + self.peak


class _StudentModel:
    """Deduplicated history and target in prior-scale units; rows keep their counts."""

    def __init__(self, y: _Array, se: _Array, x: float, s: float) -> None:
        rows, counts = np.unique(np.column_stack((se, y)), axis=0, return_counts=True)
        self.se, self.y, self.counts = rows[:, 0], rows[:, 1], counts.astype(float)
        self.x, self.s = x, s
        self.split = _spread_split(self.se, self.counts)
        self.limit = _spread_limit(self.y, x, s)

    def reach(self, level: _Level) -> tuple[float, _Array, _Array]:
        """Location bound, and the largest distance each likelihood is evaluated at."""
        bound = math.sqrt(2 * level.cutoff) + float(np.abs(self.y).max()) + 1
        history = np.maximum(np.abs(self.y - bound), np.abs(self.y + bound))
        return bound, history, np.array([bound + abs(self.x)])

    def target(self, location: _Location, level: _Level) -> float:
        """log of the location weight times the measurement's marginal likelihood."""
        _, _, reach = self.reach(level)
        distance = np.abs(self.x - location.points.ravel())[None, :]
        likelihood = _log_likelihood(distance, location.tau, np.array([self.s]), reach, level)
        return float(_lse(location.log_weights.ravel() + likelihood[0]))

    def target_peak(self, tau: float, level: _Level) -> float:
        """log of the measurement's marginal likelihood at zero distance, its largest."""
        _, _, reach = self.reach(level)
        return float(_log_likelihood(np.zeros((1, 1)), tau, np.array([self.s]), reach, level)[0, 0])

    def omitted(self, location: _Location, level: _Level) -> float:
        """Bound on location mass times the target likelihood outside the kept panels.

        Dropped panels use their checked values; beyond the location bound every
        likelihood is at most its value at the nearest distance.
        """
        bound, reach, target_reach = self.reach(level)
        s = np.array([self.s])
        gap = np.maximum(
            np.maximum(location.dropped_lower - self.x, self.x - location.dropped_upper), 0.0
        )
        dropped = location.log_dropped(
            _log_likelihood(gap[None, :], location.tau, s, target_reach, level)[0]
        )
        nearest = np.maximum(bound - np.abs(self.y), 0.0)[:, None]
        history = self.counts @ _log_likelihood(nearest, location.tau, self.se, reach, level)[:, 0]
        target = _log_likelihood(
            np.array([[max(bound - abs(self.x), 0.0)]]), location.tau, s, target_reach, level
        )[0, 0]
        beyond = math.log(2) + 0.5 * _LOG_2PI + float(log_ndtr(-bound)) + float(history) + target
        return _log_sum(dropped, beyond)

    def ceiling(self, tau: float, level: _Level) -> float:
        """Every likelihood peaks at zero distance, which bounds a spread node's mass."""
        _, reach, _ = self.reach(level)
        history = _log_likelihood(np.zeros((len(self.y), 1)), tau, self.se, reach, level)
        return 0.5 * _LOG_2PI + float(self.counts @ history[:, 0]) + self.target_peak(tau, level)

    def locations(self, level: _Level) -> Callable[[float], _Location]:
        """Builder of location panels that starts from the nearest spread already built."""
        bound, reach, _ = self.reach(level)
        history = (self.y, self.se, self.counts, reach)
        grid = np.linspace(-bound, bound, math.ceil(2 * bound) + 1)
        built: list[_Location] = []

        def build(tau: float) -> _Location:
            start = grid
            if built:
                inner = min(built, key=lambda item: abs(math.log(item.tau / tau))).edges
                outer = grid[(grid < inner[0] - 0.5) | (grid > inner[-1] + 0.5)]
                start = np.unique(np.concatenate((inner, outer)))
            location = _Location(tau, history, start, level)
            built.append(location)
            return location

        return build


def _student_spread_edges(model: _StudentModel) -> _Array:
    """Panels in log tau shared by both discretizations, which use different orders.

    A uniform grid is refined where the Normal-effects posterior of the spread, with
    matched variance (a t4 scale tau has the variance of a Normal scale sqrt(2) tau),
    changes quickly; with many studies it falls off sharply above its mode.
    """
    span = math.log(model.limit / model.split)
    count = max(1, math.ceil(span / _COARSE.spread_width))
    uniform = np.linspace(math.log(model.split), math.log(model.limit), count + 1)
    repeats = model.counts.astype(int)
    _, analog = _normal_spread(
        np.repeat(model.y, repeats), np.repeat(model.se, repeats), model.x, model.s
    )
    panels = _Panels(
        lambda logs: analog(logs + 0.5 * math.log(2)),
        uniform,
        _COARSE.spread_order,
        _ANALOG_TOLERANCES,
        _COARSE.cutoff,
    )
    return np.unique(np.concatenate((uniform, panels.lower, panels.upper)))


class _StudentHistory:
    """Predictive density of a new Student-t effect, with spread nodes for one target."""

    def __init__(self, model: _StudentModel, level: _Level, edges: _Array) -> None:
        self.level = level
        zero, zero_weights = _zero_rule(model.split, level)
        logs, log_weights = _nodes(edges[:-1], edges[1:], level.spread_order)
        taus = np.concatenate((zero, np.exp(logs.ravel())))
        spread_weights = np.concatenate(
            (zero_weights, (log_weights + logs - 0.5 * np.exp(2 * logs)).ravel())
        )
        ceilings = np.array(
            [
                weight + model.ceiling(tau, level)
                for tau, weight in zip(taus, spread_weights, strict=True)
            ]
        )
        build = model.locations(level)
        built: list[tuple[_Location, float, float]] = []
        best = -math.inf
        pruned = []
        for k in np.argsort(-ceilings):
            if ceilings[k] < best - level.cutoff:
                pruned.append(float(ceilings[k]))
                continue
            location = build(float(taus[k]))
            posterior = float(spread_weights[k]) + model.target(location, level)
            best = max(best, posterior)
            built.append((location, float(spread_weights[k]), posterior))
        kept = [item for item in built if item[2] >= best - level.cutoff]
        self.nodes = tuple((location, weight) for location, weight, _ in kept)
        self.log_history = _log_sum(
            *(location.log_mass + weight for location, weight in self.nodes)
        )
        # Above the limit each likelihood is at most the t4 peak 3 / (8 tau).
        spread_tail = (
            _LOG_2PI
            + float(log_ndtr(-model.limit))
            + (model.counts.sum() + 1) * (_LOG_T4 - math.log(model.limit))
        )
        dropped = [posterior for _, _, posterior in built if posterior < best - level.cutoff]
        locations = [weight + model.omitted(location, level) for location, weight in self.nodes]
        # Node masses are posterior weights; the density integrates to sqrt(2 pi) s times them.
        self.log_omitted = (
            _log_sum(*pruned, *dropped, *locations, spread_tail)
            + 0.5 * _LOG_2PI
            + math.log(model.s)
        )
        self.bulk = (
            min(location.lower[0] for location, _ in self.nodes),
            max(location.upper[-1] for location, _ in self.nodes),
        )

    def __call__(self, r: _Array) -> _Array:
        contributions = [
            weight + location.log_convolution(r, self.level) for location, weight in self.nodes
        ]
        return _lse(np.array(contributions), axis=0)


_History = _NormalHistory | _StudentHistory


# ---------------------------------------------------------------- posterior of the effect


@dataclass(frozen=True, slots=True)
class _Moments:
    """An integral of the density: fine rule, fine values on parent panels, coarse values."""

    fine: float
    parent: float
    coarse: float


class _Density:
    """Posterior density of the new effect on panels, at two discretizations."""

    def __init__(self, x: float, s: float, coarse: _History, fine: _History) -> None:
        self.x, self.s = x, s
        self._coarse, self._fine = coarse, fine
        center = x + s * np.array(
            [-_EFFECT_REACH, -8, -6, -4, -3, -2, -1, -0.5, 0, 0.5, 1, 2, 3, 4, 6, 8, _EFFECT_REACH]
        )
        low = min(coarse.bulk[0], fine.bulk[0]) - 1
        high = max(coarse.bulk[1], fine.bulk[1]) + 1
        self.lower, self.upper = min(float(center[0]), low), max(float(center[-1]), high)
        # Edges doubling away from the bulk keep each tail panel no wider than its
        # distance from the bulk, so its nodes resolve the predictive tail it may hold.
        steps = 2.0 ** np.arange(64)
        outward = np.concatenate((low - steps, high + steps))
        outward = outward[(outward > self.lower) & (outward < self.upper)]
        edges = np.unique(np.concatenate((center, np.linspace(low, high, 17), outward)))
        self.panels = _Panels(
            self._log_fine, edges, _EFFECT_ORDER, _EFFECT_TOLERANCES, _EFFECT_CUTOFF
        )
        self.anchor = self.panels.peak
        lower, upper, values = self.panels.halves()
        points, log_weights = _nodes(lower, upper, self.panels.order)
        shape = (len(self.panels.lower), 2, self.panels.order)
        self._points = points.reshape(shape)
        self._fine_values = (values + log_weights - self.anchor).reshape(shape)
        coarse_values = self._log_coarse(points.ravel()).reshape(points.shape)
        self._coarse_values = (coarse_values + log_weights - self.anchor).reshape(shape)
        parent_points, parent_weights = _nodes(
            self.panels.lower, self.panels.upper, self.panels.order
        )
        self._parent_points = parent_points
        self._parent_values = self.panels.parent + parent_weights - self.anchor
        # Beyond the panels each predictive is below its density ceiling times its
        # mixing mass, and the likelihood contributes a Normal tail.
        tails = np.logaddexp(log_ndtr((self.lower - x) / s), log_ndtr((x - self.upper) / s))
        effect = (
            max(coarse.log_history, fine.log_history)
            + _LOG_DENSITY_CEILING
            + 0.5 * _LOG_2PI
            + math.log(s)
            + float(tails)
        )
        self.log_omitted = (
            _log_sum(coarse.log_omitted, fine.log_omitted, effect, self.panels.log_dropped())
            - self.anchor
        )
        self.normalizer = self.integrate(-math.inf, math.inf, 0)

    def _log_fine(self, r: _Array) -> _Array:
        return self._fine(r) - 0.5 * ((r - self.x) / self.s) ** 2

    def _log_coarse(self, r: _Array) -> _Array:
        return self._coarse(r) - 0.5 * ((r - self.x) / self.s) ** 2

    def segment(self, lower: float, upper: float, power: int, *, checked: bool = True) -> _Moments:
        """Integral over a partial panel by direct evaluation, with its two halves."""
        middle = (lower + upper) / 2
        points, log_weights = _nodes(
            np.array([lower, lower, middle]), np.array([upper, middle, upper]), self.panels.order
        )
        factor = points**power
        rows = slice(None) if checked else slice(1, None)
        fine = np.full(points.shape, -np.inf)
        fine[rows] = self._log_fine(points[rows].ravel()).reshape(points[rows].shape)
        with np.errstate(under="ignore"):
            fine_terms = np.exp(fine + log_weights - self.anchor) * factor
        halves = float(fine_terms[1:].sum())
        if not checked:
            return _Moments(halves, halves, halves)
        coarse = self._log_coarse(points[1:].ravel()).reshape(points[1:].shape)
        with np.errstate(under="ignore"):
            coarse_terms = np.exp(coarse + log_weights[1:] - self.anchor) * factor[1:]
        return _Moments(halves, float(fine_terms[0].sum()), float(coarse_terms.sum()))

    def integrate(
        self, lower: float, upper: float, power: int, *, checked: bool = True
    ) -> _Moments:
        """Integrals of r**power times the density over [lower, upper], over exp(anchor)."""
        inside = (self.panels.lower >= lower) & (self.panels.upper <= upper)
        factor = self._points[inside] ** power
        with np.errstate(under="ignore"):
            fine = [float((np.exp(self._fine_values[inside]) * factor).sum())]
            coarse = [float((np.exp(self._coarse_values[inside]) * factor).sum())]
            parent = [
                float(
                    (
                        np.exp(self._parent_values[inside]) * self._parent_points[inside] ** power
                    ).sum()
                )
            ]
        partial = ~inside & (self.panels.upper > lower) & (self.panels.lower < upper)
        for index in np.flatnonzero(partial):
            low = max(lower, float(self.panels.lower[index]))
            high = min(upper, float(self.panels.upper[index]))
            part = self.segment(low, high, power, checked=checked)
            fine.append(part.fine)
            coarse.append(part.coarse)
            parent.append(part.parent)
        return _Moments(math.fsum(fine), math.fsum(parent), math.fsum(coarse))

    def ratio(self, lower: float, upper: float, power: int, *, checked: bool = True) -> _Estimate:
        """Posterior expectation of r**power on [lower, upper] with its error bound."""
        part = self.integrate(lower, upper, power, checked=checked)
        total = self.normalizer
        value = part.fine / total.fine
        if not checked:
            return _Estimate(value, value, value)
        reach = max(abs(self.lower), abs(self.upper)) ** power
        error = (
            abs(value - part.parent / total.parent)
            + abs(value - part.coarse / total.coarse)
            + math.exp(self.log_omitted) * reach / total.fine
            + 64 * _EPS * abs(value)
        )
        return _Estimate(value, value - error, value + error)

    def candidate(self, alpha: float, *, survival: bool) -> float:
        """The fine rule's quantile: interpolated within a half-panel, then a Newton step."""
        lows, highs, values = self.panels.halves()
        order = self.panels.order
        total = self.normalizer.fine
        with np.errstate(under="ignore"):
            masses = np.exp(self._fine_values.reshape(-1, order)).sum(axis=1) / total
        cumulative = np.cumsum(masses[::-1] if survival else masses)
        rank = min(int(np.searchsorted(cumulative, alpha)), len(masses) - 1)
        index = len(masses) - 1 - rank if survival else rank
        before = float(cumulative[rank - 1]) if rank else 0.0
        low, high = np.array([lows[index]]), np.array([highs[index]])
        density = values[index][None] - self.anchor

        def excess(t: float) -> float:
            points, log_weights = _nodes(low, np.array([t]), order)
            with np.errstate(under="ignore"):
                part = float(np.exp(_interpolate(density, low, high, points) + log_weights).sum())
            inside = masses[index] - part / total if survival else part / total
            return before + inside - alpha

        start = brentq(excess, float(low[0]), float(high[0]), xtol=1e-15 * float(high[0] - low[0]))
        # One Newton step on directly evaluated tails removes the interpolation error.
        bounds = (start, math.inf) if survival else (-math.inf, start)
        tail = self.ratio(*bounds, 0, checked=False).value
        slope = math.exp(float(self._log_fine(np.array([start]))[0]) - self.anchor) / total
        if not slope > 0:
            return start
        step = (tail - alpha) / slope
        return start + step if survival else start - step


# ---------------------------------------------------------------- public protocol object


@dataclass(frozen=True, eq=False)
class _HistoricalRelativePosterior:
    """Learned-prior posterior of a fractional lift; queries are on the linear scale."""

    effect_distribution: Literal["normal", "student_t"]
    prior_scale: float
    likelihood_point: float
    likelihood_se: float
    _density: _Density

    def _query(
        self, operation: str, parameters: dict[str, object], function: Callable[[], float]
    ) -> float:
        try:
            return function()
        except _PosteriorNumericalError as error:
            _unavailable(
                operation,
                str(error.context["reason"]),
                **parameters,
                effect_distribution=self.effect_distribution,
                prior_scale=self.prior_scale,
                likelihood_point=self.likelihood_point,
                likelihood_se=self.likelihood_se,
            )

    def _probability(self, value: float, *, survival: bool, relative: bool = False) -> _Estimate:
        if value == (-math.inf if survival else math.inf):
            return _Estimate(1.0, 1.0, 1.0)
        if value == (math.inf if survival else -math.inf):
            return _Estimate(0.0, 0.0, 0.0)
        scaled = value / self.prior_scale
        if not math.isfinite(scaled):
            scaled = math.copysign(math.inf, value)
        lower, upper = (scaled, math.inf) if survival else (-math.inf, scaled)
        estimate = self._density.ratio(lower, upper, 0)
        if not math.isfinite(estimate.value):
            _unavailable("integration", "accuracy_unresolved")
        return _accepted(estimate, relative=relative)

    def cdf(self, value: float) -> float:
        """Probability at or below a fractional-lift threshold."""
        if math.isnan(value):
            _invalid("cdf", "threshold must not be NaN", threshold=value)
        return self._query(
            "cdf", {"threshold": value}, lambda: self._probability(value, survival=False).value
        )

    def survival(self, value: float) -> float:
        """Probability above a fractional-lift threshold, evaluated directly."""
        if math.isnan(value):
            _invalid("survival", "threshold must not be NaN", threshold=value)
        return self._query(
            "survival", {"threshold": value}, lambda: self._probability(value, survival=True).value
        )

    def probability_between(self, lower: float, upper: float) -> float:
        """Mass between two thresholds, integrated directly rather than subtracted."""
        if math.isnan(lower) or math.isnan(upper) or lower > upper:
            _invalid(
                "probability_between",
                "bounds must be ordered and not NaN",
                lower=lower,
                upper=upper,
            )
        if lower == upper:
            return 0.0
        if lower == -math.inf and upper == math.inf:
            return 1.0

        def mass() -> float:
            low, high = lower / self.prior_scale, upper / self.prior_scale
            return _accepted(self._density.ratio(low, high, 0), relative=False).value

        return self._query("probability_between", {"lower": lower, "upper": upper}, mass)

    def expected_positive_part(self, *, scale: Literal["linear", "log"]) -> float:
        """Expected positive fractional effect."""
        return self._loss(positive=True, scale=scale)

    def expected_negative_part(self, *, scale: Literal["linear", "log"]) -> float:
        """Expected magnitude of a negative fractional effect."""
        return self._loss(positive=False, scale=scale)

    def _loss(self, *, positive: bool, scale: str) -> float:
        operation = "expected_positive_part" if positive else "expected_negative_part"
        if scale != "linear":
            _invalid(operation, "relative losses require linear scale", scale=scale)

        def loss() -> float:
            lower, upper = (0.0, math.inf) if positive else (-math.inf, 0.0)
            estimate = self._density.ratio(lower, upper, 1)
            sign = self.prior_scale if positive else -self.prior_scale
            value = sign * estimate.value
            error = self.prior_scale * estimate.error
            if not (math.isfinite(value) and math.isfinite(error)):
                _unavailable("integration", "result_unrepresentable")
            value = max(value, 0.0)
            if error > _MARGIN * (_PROBABILITY + _RELATIVE * max(0.0, value - error)):
                _unavailable("integration", "accuracy_unresolved")
            return value

        return self._query(operation, {"scale": scale}, loss)

    def quantile(self, probability: float) -> float:
        """Effect with the requested lower-tail probability, with a value bracket."""
        if not 0 < probability < 1:
            _invalid("quantile", "probability must be in (0, 1)", probability=probability)
        return self._query(
            "quantile",
            {"probability": probability},
            lambda: self._invert(probability, survival=False),
        )

    def isf(self, tail_probability: float) -> float:
        """Effect with the requested upper-tail probability, without complement rounding."""
        if not 0 < tail_probability < 1:
            _invalid("isf", "tail probability must be in (0, 1)", tail_probability=tail_probability)
        return self._query(
            "isf",
            {"tail_probability": tail_probability},
            lambda: self._invert(tail_probability, survival=True),
        )

    def _invert(self, alpha: float, *, survival: bool) -> float:
        if alpha > 0.5:
            alpha, survival = 1 - alpha, not survival
        try:
            scaled = self._density.candidate(alpha, survival=survival)
        except (ArithmeticError, ValueError, RuntimeError):
            _unavailable("inversion", "accuracy_unresolved")
        result = scaled * self.prior_scale
        if not math.isfinite(result):
            _unavailable("inversion", "result_unrepresentable")
        tolerance = 1e-9 + _RELATIVE * abs(result)
        low = math.nextafter(result - tolerance / 4, -math.inf)
        high = math.nextafter(result + tolerance / 4, math.inf)
        if not (math.isfinite(low) and math.isfinite(high)):
            _unavailable("inversion", "result_unrepresentable")
        first = self._probability(low, survival=survival, relative=True)
        second = self._probability(high, survival=survival, relative=True)
        if not _tail_bracket(first, second, alpha, survival=survival):
            _unavailable("inversion", "accuracy_unresolved")
        minimum = 0.0 if low <= 0 <= high else min(abs(low), abs(high))
        if max(result - low, high - result) > 1e-9 + _RELATIVE * minimum:
            _unavailable("inversion", "accuracy_unresolved")

        def accepted(value: float) -> bool:
            pair = self._probability(value, survival=survival, relative=True)
            if abs(pair.value - alpha) + pair.error <= min(_PROBABILITY, _RELATIVE * alpha):
                return True
            # A residual may be impossible at every representable effect.
            previous = math.nextafter(value, -math.inf)
            following = math.nextafter(value, math.inf)
            before = self._probability(previous, survival=survival, relative=True)
            after = self._probability(following, survival=survival, relative=True)
            adjacent = _tail_bracket(before, pair, alpha, survival=survival) or _tail_bracket(
                pair, after, alpha, survival=survival
            )
            closest = 0.0 if previous <= 0 <= following else min(abs(previous), abs(following))
            return (
                adjacent and max(value - previous, following - value) <= 1e-9 + _RELATIVE * closest
            )

        if accepted(result):
            return result
        try:
            result = brentq(
                lambda value: (
                    self._probability(value, survival=survival, relative=True).value - alpha
                ),
                low,
                high,
                xtol=math.ulp(0.0),
                rtol=8 * _EPS,
                maxiter=256,
            )
        except (ValueError, RuntimeError):
            _unavailable("inversion", "accuracy_unresolved")
        if max(result - low, high - result) <= 1e-9 + _RELATIVE * minimum and accepted(result):
            return result
        _unavailable("inversion", "accuracy_unresolved")


def _accepted(estimate: _Estimate, *, relative: bool) -> _Estimate:
    """Clip a probability estimate to [0, 1] after checking it against its budget."""
    lower = max(0.0, estimate.lower)
    if lower and (relative or lower <= 1e-4):
        requested = min(_PROBABILITY, _RELATIVE * lower)
    else:
        requested = _PROBABILITY
    if estimate.error > _MARGIN * requested and not (relative and lower == 0):
        _unavailable("integration", "accuracy_unresolved")
    value = min(1.0, max(0.0, estimate.value))
    return _Estimate(value, max(0.0, estimate.lower), min(1.0, estimate.upper))


def _finite(values: _Array, field: str) -> None:
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        _invalid("construction", f"{field} must be a nonempty sequence of finite numbers")


def historical_relative_posterior(
    effects: Sequence[float] | _Array,
    standard_errors: Sequence[float] | _Array,
    *,
    prior_scale: float,
    effect_distribution: Literal["normal", "student_t"],
    point: float,
    se: float,
) -> LiftPosterior:
    """Posterior of a new fractional lift given past fractional lifts and their SEs.

    ``effects`` and ``standard_errors`` are past estimates in fractional-lift units;
    ``point`` and ``se`` are the new experiment's estimate, used once as its
    likelihood. ``prior_scale`` is the prior SD of the population center and the
    HalfNormal scale of its spread, in the same units.
    """
    y = np.asarray(effects, dtype=float)
    errors = np.asarray(standard_errors, dtype=float)
    _finite(y, "effects")
    _finite(errors, "standard_errors")
    if y.shape != errors.shape or (errors <= 0).any():
        _invalid("construction", "standard_errors must be positive and align with effects")
    if effect_distribution not in ("normal", "student_t"):
        _invalid(
            "construction",
            "effect_distribution must be 'normal' or 'student_t'",
            effect_distribution=effect_distribution,
        )
    if not (math.isfinite(prior_scale) and prior_scale > 0):
        _invalid("construction", "prior_scale must be finite and positive", prior_scale=prior_scale)
    if not (math.isfinite(point) and math.isfinite(se) and se > 0):
        _invalid(
            "construction",
            "the measurement needs a finite point and positive SE",
            point=point,
            se=se,
        )
    context = {
        "effect_distribution": effect_distribution,
        "prior_scale": prior_scale,
        "likelihood_point": point,
        "likelihood_se": se,
    }
    with np.errstate(over="ignore", under="ignore"):
        y, errors = y / prior_scale, errors / prior_scale
        x, s = point / prior_scale, se / prior_scale
    if not (np.isfinite(y).all() and np.isfinite(errors).all() and (errors > 0).all()):
        _unavailable("construction", "result_unrepresentable", **context)
    if not (math.isfinite(x) and math.isfinite(s) and s > 0):
        _unavailable("construction", "result_unrepresentable", **context)
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            if effect_distribution == "student_t":
                model = _StudentModel(y, errors, x, s)
                edges = _student_spread_edges(model)
                coarse: _History = _StudentHistory(model, _COARSE, edges)
                fine: _History = _StudentHistory(model, _FINE, edges)
            else:
                coarse = _NormalHistory(y, errors, x, s, _COARSE)
                fine = _NormalHistory(y, errors, x, s, _FINE)
            density = _Density(x, s, coarse, fine)
    except (ArithmeticError, FloatingPointError):
        _unavailable("construction", "accuracy_unresolved", **context)
    return _HistoricalRelativePosterior(effect_distribution, prior_scale, point, se, density)
