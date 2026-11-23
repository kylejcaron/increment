"""Student-t(4) population effects with Normal errors on experiment estimates."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from math import exp, inf, log, ulp

import numpy as np
from scipy.special import log_ndtr, logsumexp, ndtr, roots_hermitenorm, roots_legendre, stdtr

from increment.estimation.historical_effects import (
    _Array,
    _invert_tail,
    _positive_scale_in_baseline_units,
    _scaled,
)

_BOUND = 40.0
_TOLERANCE = 2e-6
_HYPERPRIOR_LOG_TAIL = float(log_ndtr(-_BOUND))
_WORKSPACE_ELEMENTS = 65_536


def _rule(edges: _Array, order: int, *, subdivisions: int = 1) -> tuple[_Array, _Array]:
    if subdivisions > 1:
        starts = edges[:-1, None] + np.diff(edges)[:, None] * (
            np.arange(subdivisions) / subdivisions
        )
        edges = np.append(starts.ravel(), edges[-1])
    nodes, weights = roots_legendre(order)
    half = np.diff(edges) * 0.5
    return (edges[:-1, None] + half[:, None] * (1 + nodes)).ravel(), (
        half[:, None] * weights
    ).ravel()


@cache
def _precision_rule(order: int, lower: float) -> tuple[_Array, _Array]:
    # For t_4, the Normal precision multiplier is Gamma(2, rate=2).
    # The Gamma density in log precision changes fastest near its mode.
    edges = [v for v in (-32, -24, -18, -14, -11, -8, -6) if v > lower]
    x, w = _rule(np.array([lower, *edges, *range(-4, 5)], dtype=float), order)
    return np.exp(-0.5 * x), 4 * w * np.exp(2 * (x - np.exp(x)))


@cache
def _observation_rule(order: int) -> tuple[_Array, _Array]:
    z, weights = roots_hermitenorm(order)
    # The t_4 density constant is 3/8; Hermite weights include sqrt(2*pi).
    return z, weights * 0.375


def _panels(
    values: _Array, scales: _Array, *, positive: bool = False, split: float | None = None
) -> _Array:
    inner = np.array([0.25, 0.5, 1, 2, 4, 8, 12, 20, _BOUND])
    edges = sorted([0.0, *inner] if positive else [0.0, *inner, *-inner])
    left = 0.0 if positive else -_BOUND
    if split is not None and left < split < _BOUND:
        edges.insert(bisect_left(edges, split), split)
    candidates = []
    for center, scale in zip(values, scales, strict=True):
        if abs(center) >= _BOUND or scale >= 0.25:
            continue
        center = float(center)
        step = max(float(scale), 8 * ulp(float(center)))
        candidates.append((step, center))
        while step < 0.25:
            candidates.append((step, center + step))
            if not positive:
                candidates.append((step, center - step))
            step *= 4
    # Keep the sharpest anchors first. Overlapping neighborhoods share knots;
    # adding all estimates separately would create a grid that grows with N.
    for scale, knot in sorted(candidates):
        if not left < knot < _BOUND:
            continue
        at = bisect_left(edges, knot)
        nearby = min(knot - edges[at - 1], edges[at] - knot)
        if nearby > max(scale * 0.5, 4 * ulp(knot)):
            edges.insert(at, knot)
    # An explicit split can coincide with, or round into, a preexisting edge.
    distinct = [edges[0]]
    for edge in edges[1:]:
        if edge - distinct[-1] > 4 * ulp(edge):
            distinct.append(edge)
    return np.array(distinct)


def _location_batches(size: int, components: int) -> Iterator[slice]:
    width = min(size, _WORKSPACE_ELEMENTS // components)
    for start in range(0, size, width):
        yield slice(start, start + width)


@dataclass(frozen=True, slots=True)
class _Distribution:
    log_mass: float
    center: _Array
    spread: _Array
    weights: _Array
    updated: bool
    omitted: float = 0.0

    def tail(self, threshold: float, *, upper: bool) -> float:
        with np.errstate(divide="ignore", over="ignore", under="ignore"):
            z = (self.center - threshold if upper else threshold - self.center) / self.spread
            values = ndtr(z) if self.updated else stdtr(4, z)
            return float(np.dot(self.weights, values))


def _components(
    mu: _Array, theta_sd: _Array, observation: float, se: float
) -> tuple[_Array, _Array, _Array]:
    observed_sd = np.hypot(theta_sd, se)
    a, b = theta_sd / observed_sd, se / observed_sd
    with np.errstate(over="ignore", under="ignore"):
        likelihood = b * np.exp(-0.5 * ((observation - mu) / observed_sd) ** 2)
    return likelihood, a**2 * observation + b**2 * mu, a * se


@dataclass(frozen=True, slots=True)
class _History:
    y: _Array
    se: _Array
    baseline: float
    counts: _Array

    def omitted_log_mass(self, target: tuple[float, float] | None) -> float:
        y, se, counts = self.y, self.se, self.counts
        if target is not None:
            y, se, counts = np.append(y, target[0]), np.append(se, target[1]), np.append(counts, 1)
        log_se = np.log(se)

        def location_bound(distance: _Array) -> float:
            # At distance d, the largest Gaussian likelihood over all SDs is
            # at SD=d. Each likelihood here is relative to its peak at SD=se.
            with np.errstate(divide="ignore", over="ignore"):
                envelope = np.minimum(0.0, log_se - 0.5 - np.log(np.maximum(distance, 0)))
            return _HYPERPRIOR_LOG_TAIL + float(counts @ envelope)

        # For tau>B, SD >= tau/sqrt(lambda), and E[sqrt(lambda)] <= 1.
        spread = (
            _HYPERPRIOR_LOG_TAIL + log(2) + float(counts @ np.minimum(0.0, log_se - log(_BOUND)))
        )
        return float(logsumexp((spread, location_bound(_BOUND - y), location_bound(_BOUND + y))))

    def grid(
        self,
        *,
        coarse: bool,
        target: tuple[float, float] | None,
        subdivisions: int,
        split: float | None = None,
    ) -> _Distribution:
        if subdivisions == 1:
            order = 8 if coarse else 16
            precision_order = 6 if coarse else 10
        else:
            order = 16 if coarse else 24
            precision_order = 8 if coarse else 10
        p = _precision_rule(precision_order, -26.0 if coarse else -40.0)
        values, scales = self.y, self.se
        if target is not None:
            values, scales = np.append(values, target[0]), np.append(scales, target[1])
        min_scale = float(scales.min())
        if split is not None:
            values, scales = np.append(values, split), np.append(scales, min_scale / 16)
        mu, mu_w = _rule(_panels(values, scales, split=split), order, subdivisions=subdivisions)
        tau, tau_w = _rule(
            _panels(np.zeros(1), np.array([min_scale]), positive=True),
            order,
            subdivisions=subdivisions,
        )
        if (mu_w <= 0).any() or (tau_w <= 0).any() or (tau <= 0).any():
            raise ArithmeticError("Student-t quadrature nodes or weights are not representable")
        # The Normal and half-Normal hyperprior constants, but not sampling constants.
        log_hyper = np.log(mu_w) - 0.5 * mu**2 - log(np.pi)
        log_mass = np.empty((len(tau), len(mu)))
        batches = tuple(_location_batches(len(mu), len(p[0])))
        workspace = np.empty((len(mu[batches[0]]), len(p[0])))
        scratch = np.empty_like(workspace)
        normal_nodes, normal_weights = _observation_rule(12 if coarse else 24)
        with np.errstate(divide="ignore", over="ignore", under="ignore"):
            for i, (t, w) in enumerate(zip(tau, tau_w, strict=True)):
                theta_sd = t * p[0]
                row = log_mass[i]
                row[:] = log_hyper + (log(w) - 0.5 * t**2)
                previous_se = 0.0
                for observed, se, count in zip(self.y, self.se, self.counts, strict=True):
                    if se != previous_se:
                        # When the sampling error is narrower, integrate the
                        # same convolution directly against the Normal error.
                        integrate_error = se <= t / 3
                        if integrate_error:
                            shifts = (se / (2 * t)) * normal_nodes
                            strength = (se / t) * normal_weights
                        else:
                            sd = np.hypot(theta_sd, se)
                            strength = (se / sd) * p[1]
                        previous_se = se
                    for batch in batches:
                        locations = mu[batch]
                        likelihood = workspace[: len(locations), : len(strength)]
                        np.subtract(observed, locations[:, None], out=likelihood)
                        if integrate_error:
                            likelihood /= 2 * t
                            likelihood -= shifts
                            np.square(likelihood, out=likelihood)
                            likelihood += 1
                            np.reciprocal(likelihood, out=likelihood)
                            root = scratch[: len(locations), : len(strength)]
                            np.sqrt(likelihood, out=root)
                            np.square(likelihood, out=likelihood)
                            likelihood *= root
                        else:
                            likelihood /= sd
                            np.square(likelihood, out=likelihood)
                            likelihood *= -0.5
                            np.exp(likelihood, out=likelihood)
                        row[batch] += count * np.log(np.einsum("ij,j->i", likelihood, strength))
        if target is None:
            return _predictive(mu, tau, log_mass)
        return _posterior(mu, tau, log_mass, p, target)


def _predictive(mu: _Array, tau: _Array, log_mass: _Array) -> _Distribution:
    normalizer = float(logsumexp(log_mass))
    if not np.isfinite(normalizer):
        raise ArithmeticError("Cannot resolve Student-t historical mass")
    center, spread = np.meshgrid(mu, tau)
    return _Distribution(
        normalizer, center.ravel(), spread.ravel(), np.exp(log_mass.ravel() - normalizer), False
    )


def _posterior(
    mu: _Array,
    tau: _Array,
    log_mass: _Array,
    precision: tuple[_Array, _Array],
    target: tuple[float, float],
) -> _Distribution:
    # The target's likelihood reweights both hyperparameters and its own scale.
    anchor = float(log_mass.max())
    if not np.isfinite(anchor):
        raise ArithmeticError("Cannot resolve Student-t historical mass")
    component_weights, means, spreads = [], [], []
    omitted = 0.0
    cutoff = 1e-28 / (log_mass.size * len(precision[0]))
    with np.errstate(under="ignore"):
        batches = tuple(_location_batches(len(mu), len(precision[0])))
        for t, row in zip(tau, log_mass, strict=True):
            theta_sd = t * precision[0]
            for batch in batches:
                likelihood, center, sd = _components(mu[batch, None], theta_sd, *target)
                mass = np.exp(row[batch, None] - anchor) * precision[1] * likelihood
                keep = mass > cutoff
                omitted += float(np.sum(mass, where=~keep))
                component_weights.append(mass[keep])
                means.append(center[keep])
                spreads.append(np.broadcast_to(sd, mass.shape)[keep])
    weights = np.concatenate(component_weights)
    total = float(weights.sum()) + omitted
    if not total > 0:
        raise ArithmeticError("Cannot resolve Student-t update mass")
    weights /= total
    return _Distribution(
        anchor + log(total),
        np.concatenate(means),
        np.concatenate(spreads),
        weights,
        True,
        omitted / total,
    )


@dataclass(frozen=True, slots=True)
class _StudentPrediction:
    history: _History
    coarse: _Distribution
    fine: _Distribution
    target: tuple[float, float] | None
    subdivisions: int
    omitted_log_mass: float

    @classmethod
    def fit(
        cls, history: _History, target: tuple[float, float] | None = None
    ) -> _StudentPrediction:
        omitted = history.omitted_log_mass(target)
        for subdivisions in (1, 2, 4):
            coarse = history.grid(coarse=True, target=target, subdivisions=subdivisions)
            fine = history.grid(coarse=False, target=target, subdivisions=subdivisions)
            if (
                np.isfinite(fine.log_mass)
                and abs(fine.log_mass - coarse.log_mass) <= _TOLERANCE
                and omitted - fine.log_mass <= log(_TOLERANCE / 4)
            ):
                return cls(history, coarse, fine, target, subdivisions, omitted)
        raise ArithmeticError("Cannot resolve Student-t historical mass")

    def _checked_tail(self, x: float, *, upper: bool) -> tuple[float, _Distribution]:
        coarse, fine = self.coarse, self.fine
        # Near tau=0, splitting at mu=x resolves the sharp change in tail mass.
        for split in (None, x):
            if split is not None:
                coarse = self.history.grid(
                    coarse=True, target=self.target, subdivisions=self.subdivisions, split=split
                )
                fine = self.history.grid(
                    coarse=False, target=self.target, subdivisions=self.subdivisions, split=split
                )
                if abs(fine.log_mass - self.fine.log_mass) > _TOLERANCE:
                    break
            tail = fine.tail(x, upper=upper)
            truncation = exp(self.omitted_log_mass - fine.log_mass) + fine.omitted
            delta = abs(tail - coarse.tail(x, upper=upper))
            if tail > 0 and delta + truncation <= _TOLERANCE * tail:
                return tail, fine
        raise ArithmeticError("Cannot resolve Student-t historical tail")

    def tail(self, threshold: float) -> float:
        x = _scaled(threshold, self.history.baseline, field="threshold")
        tail, _ = self._checked_tail(x, upper=True)
        return min(1.0, tail)

    def quantile(self, *, tail_probability: float, upper: bool) -> float:
        grid = self.fine

        def log_tail(x: float, _level: float) -> float:
            tail = grid.tail(x, upper=upper)
            return log(tail) if tail > 0 else -inf

        width = max(1.0, float(np.abs(self.history.y).max()))
        min_scale = min(float(self.history.se.min()), 1.0)
        if self.target is not None:
            width = max(width, abs(self.target[0]))
            min_scale = min(min_scale, self.target[1])
        # Invert a fixed grid so partition changes cannot move the objective
        # during the solve. Refine only where the reported endpoint lands.
        for _ in range(2):
            result = _invert_tail(
                log_tail,
                tail_probability=tail_probability,
                width=width * 2,
                scale=self.history.baseline,
                tolerance=max(ulp(0.0), min_scale * 1e-10),
            )
            probability, grid = self._checked_tail(result / self.history.baseline, upper=upper)
            if abs(probability - tail_probability) <= _TOLERANCE * tail_probability:
                return result
        raise ArithmeticError("Cannot resolve Student-t historical quantile")

    def true_effect_tail(self, threshold: float) -> float:
        return self.tail(threshold)

    def true_effect_quantile(self, *, tail_probability: float, upper: bool) -> float:
        return self.quantile(tail_probability=tail_probability, upper=upper)

    def update(self, effect: float, *, standard_error: float) -> _StudentPrediction:
        scale = self.history.baseline
        y = _scaled(effect, scale, field="effect")
        se = _positive_scale_in_baseline_units(standard_error, scale, field="standard_error")
        return self.fit(self.history, (y, se))


def fit_student_effects(
    effects: _Array, standard_errors: _Array, *, baseline_sd: float
) -> _StudentPrediction:
    y = np.array([_scaled(float(v), baseline_sd, field="effects") for v in effects])
    se = np.array(
        [
            _positive_scale_in_baseline_units(float(v), baseline_sd, field="standard_errors")
            for v in standard_errors
        ]
    )
    # Identical rows still count separately, but their likelihood is evaluated once.
    groups, counts = np.unique(np.column_stack((se, y)), axis=0, return_counts=True)
    return _StudentPrediction.fit(
        _History(groups[:, 1], groups[:, 0], baseline_sd, counts.astype(float))
    )
