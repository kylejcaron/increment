"""Continuous historical Normal effects and predictive updates, without source access."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import ceil, exp, expm1, hypot, inf, isfinite, log, log1p, pi, sqrt, ulp

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq
from scipy.special import log_ndtr, logsumexp, roots_legendre

from increment.errors import InvalidRequestError, RefusalSpec, refuse

_Array = NDArray[np.float64]
_LogWeight = Callable[[_Array, _Array, _Array], _Array]
_LOG_2PI = log(2 * pi)
_RELATIVE_ERROR = 2e-9
_ROSTER_BATCH = 1024
_NODES, _WEIGHTS = roots_legendre(24)
_LOG_WEIGHTS = np.log(_WEIGHTS * 0.5)

_INVALID_INPUT = RefusalSpec(
    "estimation.historical_effects.invalid_input",
    InvalidRequestError,
    template="Invalid historical effect input ({field}): {reason}.",
)


@dataclass(frozen=True, slots=True)
class _Mass:
    log_mass: float
    grid: _Array


@dataclass(frozen=True, slots=True)
class _Kernel:
    y: _Array
    log_se: _Array

    def __post_init__(self) -> None:
        self.y.setflags(write=False)
        self.log_se.setflags(write=False)

    def states(self, x: _Array) -> tuple[_Array, _Array, _Array, _Array]:
        # All quantities use baseline units. Include the prior as one zero-mean row.
        logs = np.logaddexp(2 * x[:, None], 2 * self.log_se[None, :])
        precision = np.column_stack((np.zeros(len(x)), -logs))
        peak = precision.argmax(axis=1)
        row = np.arange(len(x))
        high = precision[row, peak]
        shifted = precision - high[:, None]
        log_total = logsumexp(shifted, axis=1)
        centered_y = self.y - self.y[peak, None]
        center = (np.exp(shifted - log_total[:, None]) * centered_y).sum(axis=1)
        mean = self.y[peak] + center
        # Center before squaring, and cancel the largest precision in the determinant.
        with np.errstate(divide="ignore", over="ignore", under="ignore"):
            log_deviation = 2 * np.log(np.abs(centered_y - center[:, None]))
            quadratic = np.exp(log_deviation + precision).sum(axis=1)
        precision[row, peak] = 0
        determinant = (log_total - precision.sum(axis=1)) * 0.5
        return mean, -(log_total + high), determinant, quadratic

    def state(self, x: float) -> tuple[float, float, float, float]:
        mean, log_variance, determinant, quadratic = self.states(np.array([x]))
        return float(mean[0]), float(log_variance[0]), float(determinant[0]), float(quadratic[0])

    def log_kernel(self, x: _Array, weight: _LogWeight | None) -> _Array:
        mean, log_variance, determinant, quadratic = self.states(x)
        value = x - 0.5 * np.exp(2 * x) - determinant - 0.5 * quadratic
        if weight is not None:
            with np.errstate(over="ignore", divide="ignore"):
                value += weight(x, mean, log_variance)
        return value

    def panel_ceiling(self, grid: _Array) -> _Array:
        ceilings = np.empty(len(grid) - 1)
        batch = max(1, 65_536 // len(self.y) - 1)
        for start in range(0, len(ceilings), batch):
            end = min(len(ceilings), start + batch)
            knots = grid[start : end + 1]
            _, _, determinant, quadratic = self.states(knots)
            # The determinant increases and the profiled quadratic decreases with tau.
            ceilings[start:end] = (
                knots[1:] - 0.5 * np.exp(2 * knots[:-1]) - determinant[:-1] - 0.5 * quadratic[1:]
            )
        return ceilings

    def log_integral(
        self, weight: _LogWeight | None = None, *, upper: float = inf, mass_floor: float = -inf
    ) -> _Mass:
        left = min(-12.0, float(self.log_se.min()) - 10, upper - 10)
        magnitude = float(np.abs(self.y).max())
        right = min(340.0, max(4.0, 0.5 * log1p(magnitude) + 3))
        zero_determinant = self.state(-inf)[2]
        width = 0.7
        for _ in range(8):
            if right >= 350 or left < -740:
                break
            end = min(right, upper)
            left_bound = left - zero_determinant - 0.5 * self.state(left)[3]
            right_bound = (
                -inf
                if upper <= right
                else -self.state(right)[2] + 0.5 * _LOG_2PI + float(log_ndtr(-exp(right)))
            )
            coarse = self._panels(left, end, weight, width=width)
            fine = self._panels(left, end, weight, width=width * 0.5)
            if coarse is not None and fine is not None:
                reference = max(fine.log_mass, mass_floor)
                lo = min(coarse.log_mass, fine.log_mass)
                hi = max(coarse.log_mass, fine.log_mass)
                disagreement = -expm1(lo - hi) * exp(hi - max(hi, reference))
                if np.logaddexp(left_bound, right_bound) - reference <= log(_RELATIVE_ERROR / 4):
                    if disagreement <= _RELATIVE_ERROR / 2:
                        fine.grid.setflags(write=False)
                        return fine
                    width *= 0.5
                    continue
            if fine is None:
                left -= 8
                right += 1
                continue
            budget = max(fine.log_mass, mass_floor) + log(_RELATIVE_ERROR / 8)
            if left_bound > budget:
                # Near zero the envelope decays at least linearly in log tau.
                left = min(left - 8, left - (left_bound - budget) - 1)
            if right_bound > budget:
                right += 1
        raise ArithmeticError("Cannot resolve posterior mass within the numerical tolerance")

    def _panels(
        self, left: float, right: float, weight: _LogWeight | None, *, width: float
    ) -> _Mass | None:
        grid = np.array(
            sorted(
                {
                    *np.linspace(left, right, ceil((right - left) / width) + 1),
                    *(x for x in (*self.log_se, 0.0) if left < x < right),
                }
            )
        )
        widths = np.diff(grid)
        midpoints = grid[:-1] + widths * 0.5
        pieces = self._panel_integrals(widths, midpoints, weight)
        for _ in range(14):
            mass = float(logsumexp(pieces))
            if not isfinite(mass):
                return None
            if weight is not None:
                return _Mass(mass, grid)
            ceilings = self.panel_ceiling(grid) + np.log(widths)
            # An apparently negligible panel can hide mass if its bound is material.
            unresolved = (ceilings - pieces > log(128)) & (
                ceilings - mass > log(_RELATIVE_ERROR / (4 * len(widths)))
            )
            if not unresolved.any():
                return _Mass(mass, grid)
            # Only recompute the bisected panels; all other quadrature is unchanged.
            indices = np.flatnonzero(unresolved)
            grid = np.insert(grid, indices + 1, midpoints[indices])
            widths = np.diff(grid)
            midpoints = grid[:-1] + widths * 0.5
            pieces = np.repeat(pieces, 1 + unresolved)
            children = np.repeat(unresolved, 1 + unresolved)
            pieces[children] = self._panel_integrals(widths[children], midpoints[children], weight)
        return None

    def _panel_integrals(
        self, widths: _Array, midpoints: _Array, weight: _LogWeight | None
    ) -> _Array:
        pieces = np.empty(len(widths))
        batch = max(1, 65_536 // (len(self.y) * len(_NODES)))
        for start in range(0, len(widths), batch):
            rows = slice(start, start + batch)
            nodes = midpoints[rows, None] + widths[rows, None] * (0.5 * _NODES)
            values = self.log_kernel(nodes.ravel(), weight).reshape(nodes.shape)
            pieces[rows] = np.log(widths[rows]) + logsumexp(values + _LOG_WEIGHTS, axis=1)
        return pieces

    def augmented(self, effect: float, error: float) -> _Kernel:
        return _Kernel(np.append(self.y, effect), np.append(self.log_se, log(error)))


@dataclass(frozen=True, slots=True)
class WinCounts:
    """Posterior probability of each historical win count, starting at zero wins."""

    probabilities: tuple[float, ...]
    max_mc_standard_error: float


def _scaled(value: float, baseline: float, *, field: str) -> float:
    scaled = value / baseline
    if not isfinite(scaled):
        refuse(
            _INVALID_INPUT,
            field=field,
            reason="use a finite value in baseline units",
            value=value,
            baseline_sd=baseline,
        )
    return scaled


def _positive_scale_in_baseline_units(value: float, baseline: float, *, field: str) -> float:
    scale = _scaled(value, baseline, field=field)
    if scale <= 0:
        refuse(
            _INVALID_INPUT,
            field=field,
            reason="use a strictly positive value in baseline units",
            value=value,
            baseline_sd=baseline,
        )
    return scale


def _tail_mass(
    kernel: _Kernel, mass: _Mass, weight: _LogWeight, *, log_level: float = -inf
) -> float:
    log_probability = (
        kernel.log_integral(weight, mass_floor=mass.log_mass + log_level).log_mass - mass.log_mass
    )
    if log_probability > _RELATIVE_ERROR:
        raise ArithmeticError("Posterior probability exceeds one within numerical tolerance")
    return min(0.0, log_probability)


def _invert_tail(
    log_tail: Callable[[float, float], float],
    *,
    tail_probability: float,
    width: float,
    scale: float,
    tolerance: float,
) -> float:
    if not 0 < tail_probability < 1:
        refuse(
            _INVALID_INPUT,
            field="tail_probability",
            reason="use a probability strictly between zero and one",
            tail_probability=tail_probability,
        )
    level = log(tail_probability)

    def difference(x: float) -> float:
        return log_tail(x, level) - level

    for _ in range(20):
        at_lower, at_upper = difference(-width), difference(width)
        if min(at_lower, at_upper) <= 0 <= max(at_lower, at_upper):
            root = brentq(difference, -width, width, xtol=tolerance, maxiter=1200)
            quantile = root * scale
            if isfinite(quantile) and abs(difference(quantile / scale)) <= 8 * _RELATIVE_ERROR:
                return quantile
            break
        width *= 2
    raise ArithmeticError("Cannot resolve requested quantile in effect units")


@dataclass(frozen=True, slots=True)
class _UpdatedEffect:
    _kernel: _Kernel
    _mass: _Mass
    _baseline: float
    _observation: float
    _error: float

    def _log_tail(self, delta: float, *, upper: bool = True, log_level: float = -inf) -> float:

        def weight(x: _Array, mean: _Array, log_variance: _Array) -> _Array:
            tau = np.exp(x)
            denom = np.hypot(tau, self._error)
            a = tau / denom
            c = (self._error / denom) ** 2
            effect = a * a * self._observation + c * mean
            sd = np.hypot(a * self._error, c * np.exp(0.5 * log_variance))
            return log_ndtr((effect - delta if upper else delta - effect) / sd)

        return _tail_mass(self._kernel, self._mass, weight, log_level=log_level)

    def tail(self, threshold: float) -> float:
        delta = _scaled(threshold, self._baseline, field="threshold")
        return exp(self._log_tail(delta))

    def quantile(self, *, tail_probability: float, upper: bool) -> float:
        _, log_variance_at_zero, _, _ = self._kernel.state(-inf)
        return _invert_tail(
            lambda x, level: self._log_tail(x, upper=upper, log_level=level),
            tail_probability=tail_probability,
            width=max(1.0, float(np.abs(self._kernel.y).max())),
            scale=self._baseline,
            tolerance=max(ulp(0.0), min(exp(0.5 * log_variance_at_zero), self._error) * 1e-12),
        )


@dataclass(frozen=True, slots=True)
class FittedEffects:
    _kernel: _Kernel
    _mass: _Mass
    _baseline: float

    def _log_tail(
        self, threshold: float, error: float, *, upper: bool = True, log_level: float = -inf
    ) -> float:
        def weight(x: _Array, mean: _Array, log_variance: _Array) -> _Array:
            sd = np.hypot(np.hypot(np.exp(x), np.exp(0.5 * log_variance)), error)
            return log_ndtr((mean - threshold if upper else threshold - mean) / sd)

        return _tail_mass(self._kernel, self._mass, weight, log_level=log_level)

    def true_effect_tail(self, threshold: float) -> float:
        return exp(self._log_tail(_scaled(threshold, self._baseline, field="threshold"), 0.0))

    def readout_tail(self, threshold: float, *, standard_error: float) -> float:
        return exp(
            self._log_tail(
                _scaled(threshold, self._baseline, field="threshold"),
                _positive_scale_in_baseline_units(
                    standard_error, self._baseline, field="standard_error"
                ),
            )
        )

    def true_effect_quantile(self, *, tail_probability: float, upper: bool = True) -> float:
        return self._quantile(tail_probability, 0.0, upper=upper)

    def readout_quantile(
        self, *, tail_probability: float, standard_error: float, upper: bool = True
    ) -> float:
        return self._quantile(
            tail_probability,
            _positive_scale_in_baseline_units(
                standard_error, self._baseline, field="standard_error"
            ),
            upper=upper,
        )

    def _quantile(self, tail_probability: float, error: float, *, upper: bool) -> float:
        _, log_variance_at_zero, _, _ = self._kernel.state(-inf)
        min_sd = hypot(exp(0.5 * log_variance_at_zero), error)
        return _invert_tail(
            lambda x, level: self._log_tail(x, error, upper=upper, log_level=level),
            tail_probability=tail_probability,
            width=max(1.0, error, float(np.abs(self._kernel.y).max())),
            scale=self._baseline,
            tolerance=max(ulp(0.0), min_sd * 1e-12),
        )

    def heterogeneity_below(self, value: float) -> float:
        threshold = _positive_scale_in_baseline_units(
            value, self._baseline, field="heterogeneity_threshold"
        )
        log_probability = (
            self._kernel.log_integral(upper=log(threshold)).log_mass - self._mass.log_mass
        )
        if log_probability > _RELATIVE_ERROR:
            raise ArithmeticError("Posterior probability exceeds one within numerical tolerance")
        return exp(min(0.0, log_probability))

    def log_readout_density(self, effect: float, *, standard_error: float) -> float:
        updated = self.update(effect, standard_error=standard_error)
        return updated._mass.log_mass - self._mass.log_mass - 0.5 * _LOG_2PI - log(self._baseline)

    def update(self, effect: float, *, standard_error: float) -> _UpdatedEffect:
        y = _scaled(effect, self._baseline, field="effect")
        se = _positive_scale_in_baseline_units(
            standard_error, self._baseline, field="standard_error"
        )
        kernel = self._kernel.augmented(y, se)
        return _UpdatedEffect(kernel, kernel.log_integral(), self._baseline, y, se)

    def roster_win_counts(self, *, threshold: float, draws: int, seed: int) -> WinCounts:
        if draws < 1:
            refuse(_INVALID_INPUT, field="draws", reason="use at least one draw", draws=draws)
        delta = _scaled(threshold, self._baseline, field="threshold")
        grid = self._mass.grid
        ceilings = self._kernel.panel_ceiling(grid)
        log_proposal = ceilings + np.log(np.diff(grid))
        norm = float(logsumexp(log_proposal))
        if norm - self._mass.log_mass > log(32):
            raise ArithmeticError("Cannot sample the heterogeneity posterior efficiently")
        p = np.exp(log_proposal - norm)
        p /= p.sum()
        rng = np.random.Generator(np.random.PCG64(seed))
        y = self._kernel.y[1:]
        s = np.exp(self._kernel.log_se)
        count = np.zeros(len(y) + 1, dtype=np.int64)
        remaining = draws
        attempts = 0
        while remaining:
            batch = min(_ROSTER_BATCH, remaining * 4)
            attempts += batch
            if attempts > 128 * draws:
                raise ArithmeticError("Posterior rejection sampler exhausted its budget")
            panel = rng.choice(len(ceilings), size=batch, p=p)
            x = rng.uniform(grid[panel], grid[panel + 1])
            mean, log_variance, det, quad_term = self._kernel.states(x)
            log_accept = x - 0.5 * np.exp(2 * x) - det - 0.5 * quad_term - ceilings[panel]
            if np.any(log_accept > _RELATIVE_ERROR):
                raise ArithmeticError("Posterior exceeds its proposal envelope")
            keep = np.flatnonzero(rng.random(batch) < np.exp(log_accept))[:remaining]
            if not len(keep):
                continue
            mu = mean[keep] + rng.standard_normal(len(keep)) * np.exp(0.5 * log_variance[keep])
            tau = np.exp(x[keep, None])
            den = np.hypot(tau, s)
            a = tau / den
            c = (s / den) ** 2
            effects = a**2 * y + c * mu[:, None] + a * s * rng.standard_normal(den.shape)
            count += np.bincount(np.count_nonzero(effects > delta, axis=1), minlength=len(count))
            remaining -= len(keep)
        return WinCounts(tuple(int(k) / draws for k in count), 0.5 / sqrt(draws))


def fit_effects(effects: _Array, standard_errors: _Array, *, baseline_sd: float) -> FittedEffects:
    """Fit a Normal/half-Normal historical model on finite raw likelihood pairs."""
    if not isfinite(baseline_sd) or baseline_sd <= 0:
        refuse(
            _INVALID_INPUT,
            field="baseline_sd",
            reason="use a finite positive baseline scale",
            baseline_sd=baseline_sd,
        )
    if effects.ndim != 1 or not effects.size or standard_errors.shape != effects.shape:
        refuse(
            _INVALID_INPUT,
            field="likelihood_pairs",
            reason="supply aligned, nonempty, one-dimensional effects and sampling errors",
            effects_shape=effects.shape,
            standard_errors_shape=standard_errors.shape,
        )
    y = np.array([0.0, *(_scaled(float(v), baseline_sd, field="effects") for v in effects)])
    log_se = np.array(
        [
            log(_positive_scale_in_baseline_units(float(s), baseline_sd, field="standard_errors"))
            for s in standard_errors
        ]
    )
    kernel = _Kernel(y, log_se)
    return FittedEffects(kernel, kernel.log_integral(), baseline_sd)
