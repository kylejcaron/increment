"""Independent references and workloads for learned relative-lift posteriors.

Units are scaled by the prior scale ``a``: ``mu ~ N(0, 1)`` and ``tau ~ HalfNormal(1)``.
Normal effects use a dense Cholesky marginal likelihood integrated over spread.
Student-t effects integrate each latent true effect against the t_4 density and its
Normal sampling error, then integrate over location and spread. The new experiment's
measurement enters once. Computing the references (``check``) calls no production
estimator, quadrature or posterior; ``compare`` and ``benchmark`` measure the private
production posterior against them.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from itertools import pairwise
from multiprocessing import get_context
from pathlib import Path
from typing import Literal, cast

import flint
import numpy as np
from flint import acb, arb
from scipy.special import logsumexp, ndtr

_PROTOCOL = Path(__file__).with_name("protocols") / "learned_relative_priors.md"
_REPORT = Path(__file__).with_name("reports") / "learned_relative_priors_v1.json"
_LOG_TAU_MAX = math.log(12.0)
_QUANTILES = (0.01, 0.05, 0.5, 0.95)
_ISF = (0.01,)
_TAIL_TARGET = 1e-10
_LATTICE = (
    0.0,
    0.25,
    0.5,
    0.75,
    1,
    1.25,
    1.5,
    1.75,
    2,
    2.5,
    3,
    3.5,
    4,
    5,
    6,
    7,
    8,
    10,
    12,
    16,
    24,
    32,
    48,
    64,
    96,
    128,
)


# ---------------------------------------------------------------- fixtures


@dataclass(frozen=True)
class History:
    name: str
    prior_scale: float
    rows: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class Fixture:
    name: str
    history: str
    x: float
    s: float
    threshold: float


HISTORIES = {
    h.name: h
    for h in (
        History("baseline", 0.12, ((-0.03, 0.018), (0.04, 0.035), (0.105, 0.08))),
        History("strong", 1.0, ((-0.45, 0.30), (0.33, 0.35), (1.70, 0.40))),
        History("outlier", 0.12, ((0.01, 0.02), (0.02, 0.025), (0.015, 0.03), (0.40, 0.03))),
        History(
            "near_zero_spread",
            0.12,
            ((0.03, 0.01), (0.031, 0.012), (0.029, 0.011), (0.030, 0.010)),
        ),
        History("symmetric", 0.12, ((-0.05, 0.02), (0.05, 0.02))),
    )
}

FIXTURES = (
    Fixture("narrow", "baseline", 0.07, 0.025, 0.025),
    Fixture("second", "baseline", -0.12, 0.035, 0.025),
    Fixture("surprising", "baseline", 1.92, 0.025, 0.025),
    Fixture("noisy", "baseline", 0.07, 1.2, 0.025),
    Fixture("strong", "strong", 0.65, 0.37, 0.25),
    Fixture("outlier", "outlier", 0.02, 0.03, 0.025),
    Fixture("near_zero_spread", "near_zero_spread", 0.03, 0.01, 0.025),
    Fixture("symmetric", "symmetric", 0.0, 0.03, 0.0),
)


# ---------------------------------------------------------------- configurations


@dataclass(frozen=True)
class Config:
    name: str
    bits: int  # ball-arithmetic precision of the Normal-effects (Cholesky) reference
    gl: int  # Gauss-Legendre order on every panel
    lam_step: float  # panel width in log precision above -8
    mu_step: float  # uniform outer panel width in mu
    tau_step: float  # uniform outer panel width in log tau above -12
    log_tau_min: float
    mu_bound: float
    log_lam_min: float


CONFIG_A = Config("A", 200, 12, 0.5, 0.5, 0.5, -60.0, 12.0, -40.0)
CONFIG_B = Config("B", 200, 14, 0.4, 0.4, 0.4, -64.0, 13.0, -44.0)
_LOG_LAM_MAX = 4.5
_PRUNE = 80.0  # components below exp(-80) of a spread node's largest are dropped and bounded


# ---------------------------------------------------------------- quadrature rules

_RULES: dict[tuple[str, int, int], tuple[tuple[arb, arb], ...]] = {}


def _legendre(n: int, x: arb) -> tuple[arb, arb]:
    p0, p1 = arb(1), x
    for k in range(2, n + 1):
        p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
    return p1, n * (x * p1 - p0) / (x * x - 1)


def _newton(seed: float, step) -> arb:
    x = arb(seed)
    for _ in range(80):
        delta = step(x)
        x = (x - delta).mid()
        if abs(float(delta.mid())) <= 2.0 ** (8 - flint.ctx.prec) * max(1.0, abs(float(x.mid()))):
            return x
    raise ArithmeticError("quadrature node did not converge")


def gl_rule(n: int) -> tuple[tuple[arb, arb], ...]:
    """Gauss-Legendre nodes and weights on [-1, 1] at the working precision."""
    key = ("gl", n, flint.ctx.prec)
    if key not in _RULES:
        seeds, _ = np.polynomial.legendre.leggauss(n)
        rule = []
        for seed in seeds:
            x = _newton(float(seed), lambda v: (lambda p: p[0] / p[1])(_legendre(n, v)))
            _, derivative = _legendre(n, x)
            rule.append((x, 2 / ((1 - x * x) * derivative * derivative)))
        _RULES[key] = tuple(rule)
    return _RULES[key]


# ---------------------------------------------------------------- densities


def _phi(z: arb) -> arb:
    return (-(z * z) / 2).exp() / (2 * arb.pi()).sqrt()


def _ncdf(z: arb) -> arb:
    return (-z / arb(2).sqrt()).erfc() / 2


# ---------------------------------------------------------------- t4 as a Normal scale mixture

# t4(u) = E[N(u; 0, 1/lambda)] with lambda ~ Gamma(shape 2, rate 2), density 4 lambda exp(-2 lambda).
# Given (mu, tau, lambda), an experiment's true effect is N(mu, tau^2/lambda). The identity is
# checked against direct latent-effect integration in ``_inner_spot_checks``.

_LOG_SQRT_2PI = 0.5 * math.log(2 * math.pi)


def _panel_nodes(edges: Sequence[float], order: int) -> tuple[np.ndarray, np.ndarray]:
    """Composite Gauss-Legendre nodes and log weights on consecutive panels."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    lo, hi = np.asarray(edges[:-1]), np.asarray(edges[1:])
    half = (hi - lo) / 2
    x = ((lo + hi) / 2)[:, None] + half[:, None] * nodes
    return x.ravel(), np.log(half[:, None] * weights).ravel()


def _lambda_nodes(cfg: Config, effect: str) -> tuple[np.ndarray, np.ndarray]:
    """Precision nodes and log weights; Normal effects use the single precision one."""
    if effect == "normal":
        return np.ones(1), np.zeros(1)
    # Uniform panels throughout: when tau is far below a sampling SE, the mixture's features sit
    # at log precision near 2 log(tau / SE), arbitrarily far below zero.
    count = math.ceil((_LOG_LAM_MAX - cfg.log_lam_min) / cfg.lam_step)
    edges = np.linspace(cfg.log_lam_min, _LOG_LAM_MAX, count + 1).tolist()
    v, log_weight = _panel_nodes(edges, cfg.gl)
    return np.exp(v), log_weight + math.log(4) + 2 * v - 2 * np.exp(v)


def _log_normal(difference: np.ndarray, variance: np.ndarray) -> np.ndarray:
    return -0.5 * difference * difference / variance - 0.5 * np.log(variance) - _LOG_SQRT_2PI


def mixture_row_likelihood(y: float, se: float, mu: float, tau: float, cfg: Config) -> float:
    """One experiment's likelihood given (mu, tau), integrating its latent t4 effect."""
    lam, log_g = _lambda_nodes(cfg, "student_t")
    return float(
        np.exp(logsumexp(log_g + _log_normal(np.array(y - mu), se * se + tau * tau / lam)))
    )


def mixture_target_segment(
    x: float, s: float, mu: float, tau: float, lower: float, upper: float, cfg: Config
) -> float:
    """Integral over r in [lower, upper] of t4((r - mu)/tau)/tau phi((x - r)/s)/s."""
    lam, log_g = _lambda_nodes(cfg, "student_t")
    prior_variance = tau * tau / lam
    variance = s * s + prior_variance
    mean = (prior_variance * x + s * s * mu) / variance
    sd = np.sqrt(s * s * prior_variance / variance)
    mass = ndtr((upper - mean) / sd) - ndtr((lower - mean) / sd)
    return float(np.sum(np.exp(log_g + _log_normal(np.array(x - mu), variance)) * mass))


def rigorous_t4_row_likelihood(y: arb, se: arb, mu: arb, tau: arb) -> arb:
    """The same integral by a rigorous interval integrator; the tails are bounded analytically."""
    c, w = (y - mu) / tau, se / tau
    radius = abs(float(c)) + 40 * float(w) + 40

    def integrand(u: acb, analytic: bool) -> acb:  # noqa: FBT001 - acb.integral's callback signature
        base = 1 + u * u / 4
        root = base.rsqrt(analytic=analytic)
        z = (u - acb(c)) / acb(w)
        return acb(3) / 8 * root**5 * (-(z * z) / 2).exp() / (acb(w) * (2 * acb.pi()).sqrt())

    tolerance = arb(2) ** -(flint.ctx.prec - 20)
    value = acb.integral(integrand, -radius, radius, abs_tol=tolerance, deg_limit=400).real
    # Beyond |u| > R, |u - c| >= 40 w, so phi((u - c)/w)/w <= phi(40)/w; the t4 mass there is below one.
    tail = _phi(arb(40)) / w
    return (value + arb(0, float(tail.upper()))) / tau


# ---------------------------------------------------------------- outer grids


def _tau_points(cfg: Config, scales: Sequence[float]) -> list[float]:
    """Panel edges in log tau: wide below -12, uniform above, split at every sampling SE."""
    points = {cfg.log_tau_min + 4 * k for k in range(math.floor((-12 - cfg.log_tau_min) / 4) + 1)}
    k = 0
    while -12 + k * cfg.tau_step < _LOG_TAU_MAX:
        points.add(-12 + k * cfg.tau_step)
        k += 1
    points |= {-12.0, _LOG_TAU_MAX}
    points |= {math.log(s) for s in scales if cfg.log_tau_min < math.log(s) < _LOG_TAU_MAX}
    return sorted(points)


def _tau_nodes(cfg: Config, scales: Sequence[float]) -> list[tuple[arb, arb]]:
    """Spread nodes and weights: HalfNormal(1) density times d tau = tau d(log tau)."""
    nodes = []
    for lo, hi in pairwise(_tau_points(cfg, scales)):
        middle, half = arb((lo + hi) / 2), arb((hi - lo) / 2)
        for x, weight in gl_rule(cfg.gl):
            tau = (middle + half * x).exp()
            nodes.append((tau, half * weight * 2 * _phi(tau) * tau))
    return nodes


def _mu_bounds(cfg: Config, history: Sequence[tuple[float, float]]) -> tuple[float, float]:
    lo, hi = -cfg.mu_bound, cfg.mu_bound
    for y, _ in history:
        lo, hi = min(lo, y - cfg.mu_bound), max(hi, y + cfg.mu_bound)
    return lo, hi


def _mu_points(
    cfg: Config, tau: float, history: Sequence[tuple[float, float]], extra: Sequence[float]
) -> list[float]:
    """Panel edges in mu: uniform, refined around each estimate and the conditional center."""
    lo, hi = _mu_bounds(cfg, history)
    n = math.ceil((hi - lo) / cfg.mu_step)
    points = {lo + k * cfg.mu_step for k in range(n + 1)} | {hi}
    precision, weighted = 1.0, 0.0
    for y, se in history:
        width = math.hypot(se, tau)
        precision += width**-2
        weighted += y * width**-2
        points |= {y + width * k for k in (-8, -4, -2, -1, -0.5, 0, 0.5, 1, 2, 4, 8)}
    center, sd = weighted / precision, precision**-0.5
    points |= {
        center + sd * k
        for k in (-12, -8, -6, -4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12)
    }
    points |= set(extra)
    edges = [lo]
    for p in sorted(p for p in points if lo < p <= hi):
        if p - edges[-1] > 1e-12 * max(1.0, abs(p)):
            edges.append(p)
    return edges


# ---------------------------------------------------------------- sweeps

# A sweep returns, for each target: masses and first moments of r on the segments
# between its sorted cuts, and the unnormalized posterior density at each cut.
type Sweep = tuple[list[arb], list[arb], list[arb]]
type _Part = tuple[float, np.ndarray, np.ndarray, np.ndarray]


def _empty(cuts: Sequence[float]) -> Sweep:
    return [arb(0)] * (len(cuts) + 1), [arb(0)] * (len(cuts) + 1), [arb(0)] * len(cuts)


def _tau_nodes64(cfg: Config, scales: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    v, log_weight = _panel_nodes(_tau_points(cfg, scales), cfg.gl)
    tau = np.exp(v)
    return tau, log_weight + math.log(2) - _LOG_SQRT_2PI - tau * tau / 2 + v


def _mu_nodes64(
    cfg: Config, tau: float, history: Sequence[tuple[float, float]], extra: Sequence[float]
) -> tuple[np.ndarray, np.ndarray]:
    mu, log_weight = _panel_nodes(_mu_points(cfg, tau, history, extra), cfg.gl)
    return mu, log_weight - mu * mu / 2 - _LOG_SQRT_2PI


def _segments64(
    weights: np.ndarray, mean: np.ndarray, sd: np.ndarray, cuts: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted Normal masses and first moments between cuts, without tail cancellation."""
    z = (cuts[None, :] - mean[:, None]) / sd[:, None]
    below, above = ndtr(z), ndtr(-z)
    density = np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    left, right = z[:, :-1], z[:, 1:]
    middle = np.where(
        left >= 0,
        above[:, :-1] - above[:, 1:],
        np.where(right <= 0, below[:, 1:] - below[:, :-1], 1 - below[:, :-1] - above[:, 1:]),
    )
    segments = np.concatenate([below[:, :1], middle, above[:, -1:]], axis=1)
    zeros = np.zeros((len(mean), 1))
    edge_density = np.concatenate([zeros, density, zeros], axis=1)
    gaps = edge_density[:, :-1] - edge_density[:, 1:]
    firsts = mean[:, None] * segments + sd[:, None] * gaps
    return weights @ segments, weights @ firsts


_CUT_OFFSETS = (1 / 16, 1 / 4, 1, 4, 16)


def _cut_points(cfg: Config, tau: float, cuts: Sequence[float]) -> list[float]:
    """Location breakpoints at each threshold, where P(r > t | mu) changes over a scale of tau."""
    points = list(cuts)
    for offset in _CUT_OFFSETS:
        if tau * offset <= cfg.mu_step:
            points += [c + sign * tau * offset for c in cuts for sign in (-1, 1)]
    return points


def _tau_part(job: tuple) -> list[list[_Part]]:
    """Per-target contributions of a chunk of spread nodes, each with its own log scale."""
    cfg, effect, history, targets, taus, log_tau_weights, refine = job
    lam, log_g = _lambda_nodes(cfg, effect)
    parts: list[list[_Part]] = [[] for _ in targets]
    for tau, log_tau_weight in zip(taus, log_tau_weights, strict=True):
        prior_variance = tau * tau / lam
        for parts_for, (x, s, cuts) in zip(parts, targets, strict=True):
            extra = [x, *(_cut_points(cfg, tau, cuts) if refine else ())]
            mu, log_mu_weight = _mu_nodes64(cfg, tau, history, extra)
            base = log_tau_weight + log_mu_weight
            for y, se in history:
                base = base + logsumexp(
                    log_g + _log_normal(y - mu[:, None], se * se + prior_variance), axis=1
                )
            variance = s * s + prior_variance
            joint = base[:, None] + log_g + _log_normal(x - mu[:, None], variance)
            shift = float(joint.max())
            rows, cols = np.nonzero(joint > shift - _PRUNE)
            weights = np.exp(joint[rows, cols] - shift)
            mean = (prior_variance[cols] * x + s * s * mu[rows]) / variance[cols]
            sd = np.sqrt(s * s * prior_variance[cols] / variance[cols])
            cut_array = np.asarray(cuts)
            mass = np.zeros(len(cuts) + 1)
            first = np.zeros(len(cuts) + 1)
            for start in range(0, len(weights), 20_000):
                part = slice(start, start + 20_000)
                m, f = _segments64(weights[part], mean[part], sd[part], cut_array)
                mass += m
                first += f
            # Density of r at each cut: rows-only weight, the target's prior at r, and its likelihood.
            u = (cut_array[None, :] - mu[:, None]) / tau
            if effect == "student_t":
                log_prior = math.log(3 / 8) - 2.5 * np.log1p(u * u / 4) - math.log(tau)
            else:
                log_prior = -0.5 * u * u - _LOG_SQRT_2PI - math.log(tau)
            log_likelihood = -0.5 * ((x - cut_array) / s) ** 2 - _LOG_SQRT_2PI - math.log(s)
            # At tiny spread the target's prior is a spike of height 1/tau: sum in logs.
            log_density = logsumexp(base[:, None] + log_prior + log_likelihood[None, :], axis=0)
            density = log_density - shift
            parts_for.append((shift, mass, first, density))
    return parts


def grid_sweep(
    cfg: Config,
    effect: str,
    history: Sequence[tuple[float, float]],
    targets: Sequence[tuple[float, float, tuple[float, ...]]],
    *,
    processes: int,
    refine: bool = True,
) -> list[Sweep]:
    """Outer (mu, log tau) quadrature with each latent effect integrated over its precision.

    Without *refine*, location panels ignore the thresholds; answers then only seed a search.
    """
    taus, log_weights = _tau_nodes64(cfg, [se for _, se in history] + [s for _, s, _ in targets])
    chunks = np.array_split(np.arange(len(taus)), processes * 3)
    jobs = [
        (cfg, effect, tuple(history), tuple(targets), taus[chunk], log_weights[chunk], refine)
        for chunk in chunks
        if len(chunk)
    ]
    collected: list[list[_Part]] = [[] for _ in targets]
    with get_context("spawn").Pool(processes) as pool:
        for result in pool.imap_unordered(_tau_part, jobs):
            for bucket, parts in zip(collected, result, strict=True):
                bucket.extend(parts)
    sweeps = []
    flint.ctx.prec = cfg.bits
    for parts in collected:
        top = max(shift for shift, _, _, _ in parts)
        scales = [math.exp(shift - top) for shift, _, _, _ in parts]
        combined = []
        for index in (1, 2):
            width = len(parts[0][index])
            combined.append(
                [
                    arb(
                        math.fsum(
                            scale * part[index][k]
                            for scale, part in zip(scales, parts, strict=True)
                        )
                    )
                    for k in range(width)
                ]
            )
        # Densities arrive as logs relative to each part's scale; they may exceed float range.
        logs = np.array([part[0] + part[3] for part in parts])
        log_density = logsumexp(logs, axis=0) - top
        combined.append([arb(float(v)).exp() for v in log_density])
        sweeps.append((combined[0], combined[1], combined[2]))
    return sweeps


def _cholesky(matrix: list[list[arb]]) -> list[list[arb]]:
    n = len(matrix)
    lower = [[arb(0)] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            total = matrix[i][j] - sum((lower[i][k] * lower[j][k] for k in range(j)), arb(0))
            lower[i][j] = total.sqrt() if i == j else total / lower[j][j]
    return lower


def _forward(lower: list[list[arb]], vector: Sequence[arb]) -> list[arb]:
    out: list[arb] = []
    for i, row in enumerate(lower):
        out.append((vector[i] - sum((row[k] * out[k] for k in range(i)), arb(0))) / row[i])
    return out


def _normal_parts(
    history: Sequence[tuple[float, float]], x: float, s: float, tau: arb
) -> tuple[arb, arb, arb, arb]:
    """Quadratic form, log determinant, and the conditional mean and SD of r given all estimates."""
    ys = [arb(y) for y, _ in history] + [arb(x)]
    ses = [arb(se) for _, se in history] + [arb(s)]
    n = len(ys)
    t2 = tau * tau
    covariance = [
        [arb(1) + ((t2 + ses[i] ** 2) if i == j else 0) for j in range(n)] for i in range(n)
    ]
    lower = _cholesky(covariance)
    z = _forward(lower, ys)
    log_det = 2 * sum((lower[i][i].log() for i in range(n)), arb(0))
    quadratic = sum((v * v for v in z), arb(0))
    k = _forward(lower, [arb(1)] * (n - 1) + [1 + t2])
    mean = sum((a * b for a, b in zip(k, z, strict=True)), arb(0))
    variance = 1 + t2 - sum((v * v for v in k), arb(0))
    return quadratic, log_det, mean, variance.sqrt()


def _normal_state(
    history: Sequence[tuple[float, float]], x: float, s: float, tau: arb
) -> tuple[arb, arb, arb]:
    """Log marginal likelihood of all estimates and the conditional mean and SD of r."""
    quadratic, log_det, mean, sd = _normal_parts(history, x, s, tau)
    n = len(history) + 1
    return -quadratic / 2 - log_det / 2 - n * (2 * arb.pi()).log() / 2, mean, sd


def cholesky_sweep(
    cfg: Config,
    history: Sequence[tuple[float, float]],
    targets: Sequence[tuple[float, float, tuple[float, ...]]],
) -> list[Sweep]:
    """Normal effects: integrate the conditional Normal answers over spread only."""
    flint.ctx.prec = cfg.bits
    scales = [se for _, se in history] + [s for _, s, _ in targets]
    results = []
    for x, s, cuts in targets:
        mass, first, density = _empty(cuts)
        for tau, weight in _tau_nodes(cfg, scales):
            log_likelihood, mean, sd = _normal_state(history, x, s, tau)
            factor = weight * log_likelihood.exp()
            edges = [None, *cuts, None]
            for k, (a, b) in enumerate(pairwise(edges)):
                za = None if a is None else (arb(a) - mean) / sd
                zb = None if b is None else (arb(b) - mean) / sd
                upper = arb(1) if zb is None else _ncdf(zb)
                lower = arb(0) if za is None else _ncdf(za)
                gap = (arb(0) if za is None else _phi(za)) - (arb(0) if zb is None else _phi(zb))
                mass[k] += factor * (upper - lower)
                first[k] += factor * (mean * (upper - lower) + sd * gap)
            for k, t in enumerate(cuts):
                density[k] += factor * _phi((arb(t) - mean) / sd) / sd
        results.append((mass, first, density))
    return results


# ---------------------------------------------------------------- truncation bounds


def omitted_mass_bound(
    cfg: Config, effect: str, history: Sequence[tuple[float, float]], x: float, s: float, total: arb
) -> float:
    """Analytic bound, relative to the normalizer, on mass outside the integration ranges."""
    flint.ctx.prec = cfg.bits
    n = len(history) + 1
    log_2pi = (2 * arb.pi()).log()
    tau_min, tau_max = arb(cfg.log_tau_min).exp(), arb(_LOG_TAU_MAX).exp()
    if effect == "normal":
        # Covariances increase with tau. For tau <= tau_min the density is at most
        # det(C(0))^(-1/2) exp(-q(tau_min)/2); for tau >= tau_max, at most det(C(tau_max))^(-1/2).
        q_low, _, _, _ = _normal_parts(history, x, s, tau_min)
        _, det_zero, _, _ = _normal_parts(history, x, s, arb(0))
        _, det_high, _, _ = _normal_parts(history, x, s, tau_max)
        low = (
            tau_min * 2 / log_2pi.exp().sqrt() * (-q_low / 2 - det_zero / 2 - n * log_2pi / 2).exp()
        )
        high = 2 * _ncdf(-tau_max) * (-det_high / 2 - n * log_2pi / 2).exp()
        return float(((low + high) / total).upper())
    sup = arb(1) / (arb(s) * log_2pi.exp().sqrt())
    for _, se in history:
        sup /= arb(se) * log_2pi.exp().sqrt()
    lo, hi = _mu_bounds(cfg, history)
    location = _ncdf(arb(lo)) + _ncdf(-arb(hi))
    spread = tau_min * 2 / log_2pi.exp().sqrt() + 2 * _ncdf(-tau_max)
    # Precision outside [lambda_min, lambda_max] has Gamma(2, 2) mass below 2 lambda_min^2 and
    # (1 + 2 lambda_max) exp(-2 lambda_max); each Normal factor stays below its peak.
    lam_min, lam_max = arb(cfg.log_lam_min).exp(), arb(_LOG_LAM_MAX).exp()
    precision = n * (2 * lam_min**2 + (1 + 2 * lam_max) * (-2 * lam_max).exp())
    # Pruned components are below exp(-80) of a spread node's largest, itself below the total;
    # fewer than 1e9 components are formed.
    pruned = arb(10) ** 9 * arb(-_PRUNE).exp()
    return float(((location + spread + precision) * sup / total + pruned).upper())


# ---------------------------------------------------------------- queries


@dataclass(frozen=True)
class Answers:
    values: dict[str, float]
    totals: dict[str, arb]


def _assemble(
    cuts: Sequence[float], sweep: Sweep, scale: float
) -> tuple[arb, dict[float, tuple[arb, arb]], dict]:
    mass, first, density = sweep
    total = sum(mass, arb(0))
    below = {}
    running = arb(0)
    for k, t in enumerate(cuts):
        running += mass[k]
        below[t] = (running, sum(mass[k + 1 :], arb(0)))
    zero = cuts.index(0.0)
    positive = sum(first[zero + 1 :], arb(0)) / total * scale
    negative = -sum(first[: zero + 1], arb(0)) / total * scale
    densities = {t: density[k] / total / scale for k, t in enumerate(cuts)}
    return total, below, {"positive": positive, "negative": negative, "density": densities}


def _between(cuts: Sequence[float], sweep: Sweep, lower: float, upper: float) -> arb:
    mass = sweep[0]
    i, j = cuts.index(lower), cuts.index(upper)
    return sum(mass[i + 1 : j + 1], arb(0))


def _inverse_cdf(
    points: Sequence[float], cdf: Sequence[float], density: Sequence[float], probability: float
) -> float:
    """Invert the cubic Hermite interpolant of the lattice CDF; only a Newton start."""
    for k, ((a, fa), (b, fb)) in enumerate(pairwise(zip(points, cdf, strict=True))):
        if fa <= probability <= fb and fb > fa:
            h, da, db = b - a, density[k], density[k + 1]
            # Cubic Hermite basis coefficients of the CDF on this panel, in t in [0, 1].
            c0, c1, c2, c3 = (
                fa,
                h * da,
                3 * (fb - fa) - h * (2 * da + db),
                2 * (fa - fb) + h * (da + db),
            )

            def value(t: float, c0=c0, c1=c1, c2=c2, c3=c3) -> float:
                return c0 + t * (c1 + t * (c2 + t * c3))

            lo, hi = 0.0, 1.0
            for _ in range(200):
                middle = (lo + hi) / 2
                lo, hi = (middle, hi) if value(middle) < probability else (lo, middle)
            return a + h * (lo + hi) / 2
    raise ArithmeticError("probability outside the lattice")


def _tail_point(points: Sequence[float], tails: Sequence[float]) -> float:
    """A lattice-interpolated point whose tail mass is near the target, rounded to six digits."""
    logs = [math.log(max(t, 1e-300)) for t in tails]
    goal = math.log(_TAIL_TARGET)
    for (a, la), (b, lb) in pairwise(zip(points, logs, strict=True)):
        if min(la, lb) <= goal <= max(la, lb) and la != lb:
            return float(f"{a + (b - a) * (goal - la) / (lb - la):.6g}")
    raise ArithmeticError("tail target outside the lattice")


def _round(value: float, digits: int) -> float:
    return float(f"{value:.{digits}g}")


# ---------------------------------------------------------------- campaign


def _scaled_history(history: History) -> list[tuple[float, float]]:
    return [(y / history.prior_scale, se / history.prior_scale) for y, se in history.rows]


def _sweep(
    cfg: Config,
    family: str,
    history: History,
    targets: list[tuple[float, float, tuple[float, ...]]],
    processes: int,
    *,
    refine: bool = True,
) -> list[Sweep]:
    scaled = _scaled_history(history)
    if family == "normal":
        return cholesky_sweep(cfg, scaled, targets)
    return grid_sweep(cfg, family, scaled, targets, processes=processes, refine=refine)


def _fixed_cuts(fixture: Fixture) -> set[float]:
    return {0.0, fixture.threshold, -0.01, 0.01}


def _scaled_cuts(cuts: set[float], a: float) -> tuple[float, ...]:
    return tuple(sorted(c / a for c in cuts))


def _lattice(center: float, spread: float) -> list[float]:
    return sorted({center + spread * k for k in _LATTICE} | {center - spread * k for k in _LATTICE})


def run_family(family: str, *, processes: int, log=print) -> dict:
    """Three rounds per history: lattice, frozen queries with Newton steps, verification."""
    out: dict[str, dict] = {}
    by_history: dict[str, list[Fixture]] = {}
    for fixture in FIXTURES:
        by_history.setdefault(fixture.history, []).append(fixture)
    for name, fixtures in by_history.items():
        history = HISTORIES[name]
        a = history.prior_scale
        started = time.time()
        # Round 1: CDF lattice around a Normal-effects guide.
        guides = {}
        targets = []
        for fixture in fixtures:
            guide = _guide(history, fixture)
            guides[fixture.name] = guide
            cuts = _fixed_cuts(fixture) | set(guide)
            targets.append((fixture.x / a, fixture.s / a, _scaled_cuts(cuts, a)))
        first = _sweep(CONFIG_A, family, history, targets, processes, refine=False)
        frozen: dict[str, _Frozen] = {}
        for fixture, (_, _, cuts), sweep in zip(fixtures, targets, first, strict=True):
            total, below, extra = _assemble(cuts, sweep, a)
            points = [c * a for c in cuts]
            cdf = [float(below[c][0] / total) for c in cuts]
            survival = [float(below[c][1] / total) for c in cuts]
            density = [float(extra["density"][c]) for c in cuts]
            probabilities = (*_QUANTILES, *(1 - p for p in _ISF))
            starts = {p: _inverse_cdf(points, cdf, density, p) for p in probabilities}
            median = _round(starts[0.5], 12)
            frozen[fixture.name] = _Frozen(
                median,
                median + 1e-6,
                _tail_point(points, cdf),
                _tail_point(points[::-1], survival[::-1]),
                starts,
            )
        # Round 2: every frozen query in three configurations, and a Newton step at each start.
        targets = [
            (
                fixture.x / a,
                fixture.s / a,
                _scaled_cuts(_round2_cuts(fixture, frozen[fixture.name]), a),
            )
            for fixture in fixtures
        ]
        second = {
            cfg.name: _sweep(cfg, family, history, targets, processes)
            for cfg in (CONFIG_A, CONFIG_B)
        }
        if family == "normal":
            # Only the ball-arithmetic Cholesky path depends on precision.
            second["A300"] = _sweep(
                replace(CONFIG_A, name="A300", bits=300), family, history, targets, processes
            )
        steps: dict[str, dict[float, tuple[float, float, float]]] = {}
        for index, fixture in enumerate(fixtures):
            total, below, extra = _assemble(targets[index][2], second["A"][index], a)
            steps[fixture.name] = {}
            for p, start in frozen[fixture.name].starts.items():
                density = float(extra["density"][start / a])
                if not math.isfinite(density) or density <= 0:
                    raise ArithmeticError(
                        f"density at {start} is {density}; cannot take a Newton step"
                    )
                q = start - float(below[start / a][0] / total - p) / density
                steps[fixture.name][p] = (start, density, q)
        # Round 3: residual and density at each first step, in two configurations.
        targets3 = [
            (
                fixture.x / a,
                fixture.s / a,
                _scaled_cuts({0.0} | {q for _, _, q in steps[fixture.name].values()}, a),
            )
            for fixture in fixtures
        ]
        third = {
            cfg.name: _sweep(cfg, family, history, targets3, processes)
            for cfg in (CONFIG_A, CONFIG_B)
        }
        if family == "normal":
            third["A300"] = _sweep(
                replace(CONFIG_A, name="A300", bits=300), family, history, targets3, processes
            )
        for index, fixture in enumerate(fixtures):
            out[fixture.name] = _record(
                family,
                history,
                fixture,
                frozen[fixture.name],
                steps[fixture.name],
                (targets[index][2], second),
                (targets3[index][2], third),
                index,
            )
        log(f"{family} {name}: {time.time() - started:.0f} s")
    return out


@dataclass(frozen=True)
class _Frozen:
    median_point: float
    narrow_upper: float
    t_lo: float
    t_hi: float
    starts: dict[float, float]


def _guide(history: History, fixture: Fixture) -> list[float]:
    """A lattice around the Normal-effects posterior; only a starting grid, never an answer."""
    a = history.prior_scale
    flint.ctx.prec = 120
    [(mass, first, _)] = cholesky_sweep(
        replace(CONFIG_A, bits=120, gl=8),
        _scaled_history(history),
        [(fixture.x / a, fixture.s / a, (0.0,))],
    )
    total = sum(mass, arb(0))
    mean = float(sum(first, arb(0)) / total)
    spread = 4 * min(fixture.s / a, 1 + max(abs(y) for y, _ in _scaled_history(history)))
    return [round(v * a, 14) for v in _lattice(mean, spread / 4)]


def _round2_cuts(fixture: Fixture, frozen: _Frozen) -> set[float]:
    return (
        _fixed_cuts(fixture)
        | {frozen.median_point, frozen.narrow_upper, frozen.t_lo, frozen.t_hi}
        | set(frozen.starts.values())
    )


def _record(
    family: str,
    history: History,
    fixture: Fixture,
    frozen: _Frozen,
    steps: dict[float, tuple[float, float, float]],
    round2: tuple[tuple[float, ...], dict[str, list[Sweep]]],
    round3: tuple[tuple[float, ...], dict[str, list[Sweep]]],
    index: int,
) -> dict:
    a = history.prior_scale
    cuts, second = round2
    cuts3, third = round3

    def answers(sweep: Sweep) -> dict[str, float]:
        total, below, extra = _assemble(cuts, sweep, a)
        return {
            "cdf_0": float(below[0.0][0] / total),
            "survival_0": float(below[0.0][1] / total),
            "survival_threshold": float(below[fixture.threshold / a][1] / total),
            "between_minus_0.01_0.01": float(_between(cuts, sweep, -0.01 / a, 0.01 / a) / total),
            "between_median_narrow": float(
                _between(cuts, sweep, frozen.median_point / a, frozen.narrow_upper / a) / total
            ),
            "cdf_t_lo": float(below[frozen.t_lo / a][0] / total),
            "survival_t_hi": float(below[frozen.t_hi / a][1] / total),
            "expected_positive_part": float(extra["positive"]),
            "expected_negative_part": float(extra["negative"]),
        }

    values = {name: answers(sweeps[index]) for name, sweeps in second.items()}
    reference = values["A"]
    errors = {
        key: max(abs(values[other][key] - reference[key]) for other in values if other != "A")
        for key in reference
    }
    total_a = sum(second["A"][index][0], arb(0))
    omitted = omitted_mass_bound(
        CONFIG_A, family, _scaled_history(history), fixture.x / a, fixture.s / a, total_a
    )
    assembled = {name: _assemble(cuts3, sweeps[index], a) for name, sweeps in third.items()}
    quantiles = {}
    for p, (start, start_density, first_step) in steps.items():
        cdf = {
            name: float(below[first_step / a][0] / total)
            for name, (total, below, _) in assembled.items()
        }
        density = float(assembled["A"][2]["density"][first_step / a])
        residual = cdf["A"] - p
        value = first_step - residual / density
        # Newton's error after one more step is about |f'| / (2 f) times the squared step.
        curvature = (
            abs(density - start_density) / max(abs(first_step - start), 1e-300) / (2 * density)
        )
        newton = curvature * (residual / density) ** 2
        probability_uncertainty = max(abs(cdf[name] - cdf["A"]) for name in cdf) + omitted
        quantiles[str(p)] = {
            "value": value,
            "density": density,
            "effect_uncertainty": newton + probability_uncertainty / density,
            "probability_uncertainty": probability_uncertainty + density * newton,
        }
    return {
        "family": family,
        "history": history.name,
        "prior_scale": a,
        "past_experiments": [list(r) for r in history.rows],
        "target": [fixture.x, fixture.s],
        "threshold": fixture.threshold,
        "points": {
            "median_point": frozen.median_point,
            "narrow_upper": frozen.narrow_upper,
            "t_lo": frozen.t_lo,
            "t_hi": frozen.t_hi,
        },
        "values": reference,
        "configuration_differences": errors,
        "omitted_mass_bound": omitted,
        "quantiles": quantiles,
    }


# ---------------------------------------------------------------- checks


def budget(kind: str, value: float) -> float:
    if kind == "loss":
        return 1e-10 + 1e-6 * abs(value)
    if 0 < value <= 1e-4:
        return min(1e-10, 1e-6 * value)
    return 1e-10


def _kind(key: str) -> str:
    return "loss" if key.startswith("expected") else "probability"


def qualify(record: dict) -> list[str]:
    """Failures where reference uncertainty exceeds one tenth of the query budget."""
    failures = []
    for key, value in record["values"].items():
        allowed = budget(_kind(key), value) / 10
        uncertainty = record["configuration_differences"][key] + record["omitted_mass_bound"]
        if uncertainty > allowed:
            failures.append(f"{key}: uncertainty {uncertainty:.3g} > {allowed:.3g}")
    for p, quantile in record["quantiles"].items():
        allowed = (1e-9 + 1e-6 * abs(quantile["value"])) / 10
        if quantile["effect_uncertainty"] > allowed:
            failures.append(
                f"quantile {p}: effect uncertainty {quantile['effect_uncertainty']:.3g} > {allowed:.3g}"
            )
    return failures


def _self_checks(normal: dict, student: dict, processes: int) -> dict:
    """The outer grid with Normal inner likelihoods, symmetry, wrong family and double counting."""
    checks = {}
    history = HISTORIES["baseline"]
    fixture = FIXTURES[0]
    a = history.prior_scale
    cuts = _scaled_cuts(_fixed_cuts(fixture), a)
    target = [(fixture.x / a, fixture.s / a, cuts)]
    [grid] = grid_sweep(CONFIG_A, "normal", _scaled_history(history), target, processes=processes)
    total, below, _ = _assemble(cuts, grid, a)
    grid_value = float(below[fixture.threshold / a][1] / total)
    reference = normal["narrow"]["values"]["survival_threshold"]
    checks["outer_grid_matches_cholesky"] = {
        "difference": abs(grid_value - reference),
        "passed": abs(grid_value - reference) <= 1e-11,
    }
    for family, records in (("normal", normal), ("student_t", student)):
        values = records["symmetric"]["values"]
        checks[f"{family}_symmetry"] = {
            "survival_0_minus_half": values["survival_0"] - 0.5,
            "loss_difference": values["expected_positive_part"] - values["expected_negative_part"],
            "passed": abs(values["survival_0"] - 0.5) <= 1e-11
            and abs(values["expected_positive_part"] - values["expected_negative_part"]) <= 1e-11,
        }
    wrong = abs(
        normal["narrow"]["values"]["survival_threshold"]
        - student["narrow"]["values"]["survival_threshold"]
    )
    checks["wrong_family_detected"] = {"difference": wrong, "passed": wrong > 100 * 1e-10}
    doubled = []
    for family in ("normal", "student_t"):
        [sweep] = _sweep(
            CONFIG_A,
            family,
            history,
            [(fixture.x / a, fixture.s / a / math.sqrt(2), cuts)],
            processes,
        )
        total, below, _ = _assemble(cuts, sweep, a)
        value = float(below[fixture.threshold / a][1] / total)
        reference = (normal if family == "normal" else student)["narrow"]["values"][
            "survival_threshold"
        ]
        doubled.append(abs(value - reference))
    checks["double_count_detected"] = {"differences": doubled, "passed": min(doubled) > 100 * 1e-10}
    return checks


def rigorous_t4_target_segment(
    x: arb, s: arb, mu: arb, tau: arb, lower: float, upper: float
) -> arb:
    """Integral over r in [lower, upper] of t4((r - mu)/tau)/tau phi((x - r)/s)/s, rigorously."""

    def integrand(r: acb, analytic: bool) -> acb:  # noqa: FBT001 - acb.integral's callback signature
        u = (r - acb(mu)) / acb(tau)
        root = (1 + u * u / 4).rsqrt(analytic=analytic)
        z = (acb(x) - r) / acb(s)
        density = acb(3) / 8 * root**5 / acb(tau)
        return density * (-(z * z) / 2).exp() / (acb(s) * (2 * acb.pi()).sqrt())

    tolerance = arb(2) ** -(flint.ctx.prec - 20)
    return acb.integral(integrand, lower, upper, abs_tol=tolerance, deg_limit=400).real


def _inner_spot_checks(samples: int = 64) -> dict:
    """Compare the scale-mixture rule with direct latent-effect integration at sampled nodes."""
    rng = np.random.default_rng(20261124)
    worst_row = worst_segment = 0.0
    flint.ctx.prec = CONFIG_A.bits
    for _ in range(samples):
        y, mu = float(rng.normal(0, 2)), float(rng.normal(0, 2))
        se, tau = float(np.exp(rng.uniform(-3, 1))), float(np.exp(rng.uniform(-8, 2)))
        exact = rigorous_t4_row_likelihood(arb(y), arb(se), arb(mu), arb(tau))
        fast = mixture_row_likelihood(y, se, mu, tau, CONFIG_A)
        if exact > 0:
            worst_row = max(worst_row, float((abs(arb(fast) - exact) / exact).upper()))
        lower = y + se * float(rng.uniform(-3, 0))
        upper = lower + se * float(np.exp(rng.uniform(-6, 1)))
        exact = rigorous_t4_target_segment(arb(y), arb(se), arb(mu), arb(tau), lower, upper)
        fast = mixture_target_segment(y, se, mu, tau, lower, upper, CONFIG_A)
        if exact > 0:
            worst_segment = max(worst_segment, float((abs(arb(fast) - exact) / exact).upper()))
    return {
        "samples": samples,
        "max_row_relative_error": worst_row,
        "max_segment_relative_error": worst_segment,
        "passed": max(worst_row, worst_segment) <= 1e-12,
    }


def _digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def check(processes: int, output: Path) -> int:
    started = time.time()
    normal = run_family("normal", processes=processes)
    student = run_family("student_t", processes=processes)
    failures = {
        f"{family}/{name}": qualify(record)
        for family, records in (("normal", normal), ("student_t", student))
        for name, record in records.items()
    }
    checks = _self_checks(normal, student, processes)
    checks["inner_rule"] = _inner_spot_checks()
    report = {
        "qualification_version": "learned_relative_priors_v1",
        "protocol_sha256": _digest(_PROTOCOL),
        "campaign_sha256": _digest(Path(__file__)),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "python_flint": flint.__version__,
        },
        "configurations": [asdict(c) for c in (CONFIG_A, CONFIG_B)],
        "precision_bits": [200, 300],
        "references": {"normal": normal, "student_t": student},
        "self_checks": checks,
        "unqualified": {k: v for k, v in failures.items() if v},
        "elapsed_seconds": round(time.time() - started, 1),
    }
    output.write_text(json.dumps(report, allow_nan=False, sort_keys=True, indent=1) + "\n")
    passed = not report["unqualified"] and all(c["passed"] for c in checks.values())
    for name, items in failures.items():
        print(
            f"{'PASS' if not items else 'FAIL'} reference {name}"
            + ("" if not items else f": {'; '.join(items)}")
        )
    for name, item in checks.items():
        print(f"{'PASS' if item['passed'] else 'FAIL'} self-check {name}")
    return 0 if passed else 1


# ---------------------------------------------------------------- production comparison

_COMPARED_QUERIES = (
    "cdf_0",
    "survival_0",
    "survival_threshold",
    "between_minus_0.01_0.01",
    "between_median_narrow",
    "cdf_t_lo",
    "survival_t_hi",
    "expected_positive_part",
    "expected_negative_part",
)
Family = Literal["normal", "student_t"]
_CEILINGS: dict[Family, dict[int, float]] = {
    "normal": {3: 5.0, 30: 10.0, 150: 25.0},
    "student_t": {3: 20.0, 30: 40.0, 150: 120.0},
}
_THREADS = ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS")


def _production(record: dict, family: Family):
    from increment.estimation._historical_relative import historical_relative_posterior

    effects, errors = zip(*record["past_experiments"], strict=True)
    point, se = record["target"]
    return historical_relative_posterior(
        effects,
        errors,
        prior_scale=record["prior_scale"],
        effect_distribution=family,
        point=point,
        se=se,
    )


def _answer(posterior, record: dict, key: str) -> float:
    points, threshold = record["points"], record["threshold"]
    calls = {
        "cdf_0": lambda: posterior.cdf(0.0),
        "survival_0": lambda: posterior.survival(0.0),
        "survival_threshold": lambda: posterior.survival(threshold),
        "between_minus_0.01_0.01": lambda: posterior.probability_between(-0.01, 0.01),
        "between_median_narrow": lambda: posterior.probability_between(
            points["median_point"], points["narrow_upper"]
        ),
        "cdf_t_lo": lambda: posterior.cdf(points["t_lo"]),
        "survival_t_hi": lambda: posterior.survival(points["t_hi"]),
        "expected_positive_part": lambda: posterior.expected_positive_part(scale="linear"),
        "expected_negative_part": lambda: posterior.expected_negative_part(scale="linear"),
    }
    return calls[key]()


def compare_record(record: dict, family: Family) -> tuple[float, list[str]]:
    """Worst share of any budget used, and failures, for one fixture.

    Each value's error plus the reference's bound must fit its budget. A quantile
    must meet the effect budget, and the reference density turns the same value error
    into a tail residual that must meet the probability budget.
    """
    from increment.errors import CodedError

    posterior = _production(record, family)
    worst, failures = 0.0, []
    for key in _COMPARED_QUERIES:
        reference = record["values"][key]
        try:
            answer = _answer(posterior, record, key)
        except CodedError as error:
            failures.append(f"{key} unavailable ({error.context.get('reason')})")
            continue
        bound = record["configuration_differences"][key] + record["omitted_mass_bound"]
        share = (abs(answer - reference) + bound) / budget(_kind(key), reference)
        worst = max(worst, share)
        if share > 1:
            failures.append(f"{key} {answer!r} vs {reference!r} uses {share:.3g} of its budget")
    for probability, expected in record["quantiles"].items():
        alpha = float(probability)
        try:
            if probability in _ISF_KEYS:
                answer = posterior.isf(_ISF_KEYS[probability])
            else:
                answer = posterior.quantile(alpha)
        except CodedError as error:
            failures.append(f"quantile {probability} unavailable ({error.context.get('reason')})")
            continue
        error = abs(answer - expected["value"]) + expected["effect_uncertainty"]
        effect = error / (1e-9 + 1e-6 * abs(expected["value"]))
        tail = min(alpha, 1 - alpha)
        residual = expected["density"] * error / min(_TAIL_TARGET, 1e-6 * tail)
        worst = max(worst, effect, residual)
        if max(effect, residual) > 1:
            failures.append(
                f"quantile {probability} {answer!r} vs {expected['value']!r} uses "
                f"{effect:.3g} of its value budget and {residual:.3g} of its residual budget"
            )
    return worst, failures


# Report keys of upper-tail quantiles, asked as isf of their tail probability.
_ISF_KEYS = {f"{1 - p:g}": p for p in _ISF}


def compare(family: Family, report: Path) -> int:
    data = json.loads(report.read_text())
    if data["protocol_sha256"] != _digest(_PROTOCOL):
        print(f"FAIL compare: {report} was not computed under the current protocol")
        return 1
    passed = True
    for name, record in sorted(data["references"][family].items()):
        worst, failures = compare_record(record, family)
        passed = passed and not failures
        detail = "; ".join(failures) if failures else f"worst {worst:.3g} of a budget"
        print(f"{'FAIL' if failures else 'PASS'} compare {family}/{name}: {detail}", flush=True)
    return 0 if passed else 1


def workload(n: int) -> tuple[list[float], list[float]]:
    """Past estimates and SEs of the timing workload."""
    estimates = [0.04 * math.sin(i + 1) + 0.0001 * i for i in range(n)]
    errors = [0.02 + 0.003 * (i % 7) for i in range(n)]
    return estimates, errors


def _peak_mib() -> float:
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports the resident peak in bytes, Linux in kibibytes.
    return peak / (2**20 if sys.platform == "darwin" else 2**10)


def _timed_batch(family: Family, n: int) -> tuple[float, float]:
    """Seconds to build and query both targets, timed after imports, and peak MiB."""
    from increment.estimation._historical_relative import historical_relative_posterior

    estimates, errors = workload(n)
    started = time.perf_counter()
    for _, point, se in _TARGETS:
        posterior = historical_relative_posterior(
            estimates, errors, prior_scale=0.12, effect_distribution=family, point=point, se=se
        )
        posterior.quantile(0.5)
        posterior.quantile(0.05)
        posterior.quantile(0.95)
        posterior.cdf(0.0)
        posterior.survival(0.0)
        posterior.quantile(0.01)
        posterior.isf(0.01)
        posterior.probability_between(-0.01, 0.01)
        posterior.expected_positive_part(scale="linear")
        posterior.expected_negative_part(scale="linear")
    return time.perf_counter() - started, _peak_mib()


# ---------------------------------------------------------------- live report workload

# The two timing targets: experiment ID, fractional lift and its sampling SE.
_TARGETS = (("timing-narrow", 0.07, 0.025), ("timing-second", -0.12, 0.035))
_ARM_UNITS = 200
_LEVEL = 0.90
_WARM_CEILINGS = {3: 2.0, 30: 3.0, 150: 5.0}
# The protocol's live batch, every query asked of the row's posterior.
_LIVE_QUERIES = (
    lambda posterior: posterior.quantile(0.5),
    lambda posterior: posterior.quantile((1 - _LEVEL) / 2),
    lambda posterior: posterior.isf((1 - _LEVEL) / 2),
    lambda posterior: posterior.cdf(0.0),
    lambda posterior: posterior.survival(0.0),
    lambda posterior: posterior.quantile(0.01),
    lambda posterior: posterior.isf(0.01),
    lambda posterior: posterior.probability_between(-0.01, 0.01),
    lambda posterior: posterior.expected_positive_part(scale="linear"),
    lambda posterior: posterior.expected_negative_part(scale="linear"),
)


def _workload_fit(family: Family, n: int):
    """The fitted history of the timing workload, under unique past-experiment IDs."""
    from increment.historical_prior import ExperimentEffect, fit_treatment_effect_prior

    estimates, errors = workload(n)
    history = [
        ExperimentEffect(f"past-{i:03d}", estimate, error)
        for i, (estimate, error) in enumerate(zip(estimates, errors, strict=True))
    ]
    return fit_treatment_effect_prior(history, prior_scale=0.12, effect_distribution=family)


def live_frame(point: float, se: float):
    """Units of one target: 200 per arm alternating ``+d, -d`` about means 10 and
    ``10 * (1 + point)``, so the arm-mean ratio has fractional likelihood ``(point, se)``."""
    import polars as pl

    d = 10 * se * math.sqrt((_ARM_UNITS - 1) / (1 + (1 + point) ** 2))
    return pl.DataFrame(
        [
            {"unit": f"{arm}-{i:03d}", "arm": arm, "value": mean + (d if i % 2 == 0 else -d)}
            for arm, mean in (("control", 10.0), ("treatment", 10.0 * (1 + point)))
            for i in range(_ARM_UNITS)
        ]
    )


def _live_row(frame, experiment_id: str, prior):
    """The decision row ``run`` reports for one target at the 90% level."""
    import warnings

    from increment import AnalysisPlan, from_frame, run
    from increment.frame import MetricSpec
    from increment.semantics.design import Randomized

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        experiment, reader = from_frame(
            frame,
            shape="summary",
            unit="unit",
            group="arm",
            experiment_id=experiment_id,
            design=Randomized(
                control_group="control", allocation={"control": 0.5, "treatment": 0.5}
            ),
            plan=AnalysisPlan(alpha=1 - _LEVEL, primary="value"),
            metrics=[MetricSpec(name="value", prior=prior)],
        )
        with reader:
            (row,) = run(experiment, reader).readout()
    return row


def _likelihood(row) -> tuple[float, float]:
    """The fractional likelihood ``(expm1(L), exp(L) * s)`` of a row's log-ratio estimate."""
    lift = row.lift
    return math.expm1(lift.log_mean), math.exp(lift.log_mean) * lift.log_se


def _live_queries(row) -> tuple[float, ...]:
    posterior = row._posterior()
    return tuple(query(posterior) for query in _LIVE_QUERIES)


def _timed_live(declarations: Sequence[dict]) -> dict:
    """Cold and warm seconds for both targets through ``run``, timed after imports.

    Cold loads each frozen declaration, builds its report and asks the batch once; warm
    repeats the batch on the same rows: one untimed repetition, then the median of three.
    """
    # Every name the timed path imports is loaded before the clock starts.
    from increment import AnalysisPlan, from_frame, run  # noqa: F401
    from increment.estimation.priors import RelativeLiftPrior
    from increment.frame import MetricSpec  # noqa: F401
    from increment.semantics.design import Randomized  # noqa: F401

    frames = [live_frame(point, se) for _, point, se in _TARGETS]
    started = time.perf_counter()
    rows = [
        _live_row(frame, experiment_id, RelativeLiftPrior.model_validate(declaration))
        for (experiment_id, _, _), frame, declaration in zip(
            _TARGETS, frames, declarations, strict=True
        )
    ]
    for row in rows:
        if row.posterior_model != "historical_relative" or not math.isclose(
            row.posterior_level, _LEVEL
        ):
            raise RuntimeError(f"{row.posterior_reason_code}: no learned 90% posterior")
    answers = [_live_queries(row) for row in rows]
    cold = time.perf_counter() - started
    warm = []
    for _ in range(4):
        started = time.perf_counter()
        repeated = [_live_queries(row) for row in rows]
        warm.append(time.perf_counter() - started)
        if repeated != answers:
            raise RuntimeError("a repeated query on a live row changed its answer")
    states = [row.posterior_historical_state for row in rows]
    return {
        "cold": cold,
        "warm": statistics.median(warm[1:]),
        "likelihoods": [(state.likelihood_point, state.likelihood_se) for state in states],
        "peak": _peak_mib(),
    }


def _timed_standalone(family: Family, n: int) -> tuple[float, float]:
    """Seconds for ``HistoricalPrior.update`` on both targets at the same level, timed
    after fitting the history, and peak MiB."""
    from increment.historical_prior import ExperimentEffect

    fit = _workload_fit(family, n)
    started = time.perf_counter()
    for experiment_id, point, se in _TARGETS:
        fit.update(ExperimentEffect(experiment_id, point, se), level=_LEVEL)
    return time.perf_counter() - started, _peak_mib()


def _verified_likelihoods() -> list[tuple[float, float]] | None:
    """Each target frame's fractional likelihood, from a run without a prior, if it is the
    one the workload specifies."""
    likelihoods = []
    for experiment_id, point, se in _TARGETS:
        observed = _likelihood(_live_row(live_frame(point, se), experiment_id, None))
        matches = all(
            math.isclose(a, b, rel_tol=1e-9) for a, b in zip(observed, (point, se), strict=True)
        )
        print(
            f"{'PASS' if matches else 'FAIL'} benchmark live fixture {experiment_id}: "
            f"likelihood {observed[0]!r}, {observed[1]!r} for ({point}, {se})",
            flush=True,
        )
        if not matches:
            return None
        likelihoods.append(observed)
    return likelihoods


def _fresh(context, function, *args):
    with context.Pool(1) as pool:
        return pool.apply(function, args)


def _seconds(values: Sequence[float]) -> str:
    return ", ".join(f"{value:.2f}" for value in values)


def _benchmark_private(context, family: Family, n: int, ceiling: float) -> bool:
    runs = [_fresh(context, _timed_batch, family, n) for _ in range(4)]
    timings = [seconds for seconds, _ in runs]
    median = statistics.median(timings[1:])
    print(
        f"{'PASS' if median <= ceiling else 'FAIL'} benchmark private {family} n={n}: "
        f"median {median:.2f}s of runs {_seconds(timings[1:])} "
        f"after a {timings[0]:.2f}s warmup; ceiling {ceiling:.0f}s; "
        f"peak memory {max(peak for _, peak in runs):.0f} MiB",
        flush=True,
    )
    return median <= ceiling


def _benchmark_live(
    context, family: Family, n: int, ceiling: float, likelihoods: list[tuple[float, float]]
) -> bool:
    fit = _workload_fit(family, n)
    declarations = [
        fit.as_relative_lift_prior(
            experiment_id=experiment_id, metric="value", treatment="treatment", control="control"
        ).model_dump(mode="json")
        for experiment_id, _, _ in _TARGETS
    ]
    runs = [_fresh(context, _timed_live, declarations) for _ in range(4)]
    # For comparison only, and minutes long for Student-t: one fresh process.
    standalone, standalone_peak = _fresh(context, _timed_standalone, family, n)
    cold = statistics.median(run["cold"] for run in runs[1:])
    warm = statistics.median(run["warm"] for run in runs[1:])
    measured = all(run["likelihoods"] == likelihoods for run in runs)
    passed = measured and cold <= ceiling and warm <= _WARM_CEILINGS[n]
    print(
        f"{'PASS' if passed else 'FAIL'} benchmark live {family} n={n}: "
        f"cold median {cold:.2f}s of runs {_seconds([run['cold'] for run in runs[1:]])} "
        f"after a {runs[0]['cold']:.2f}s warmup, ceiling {ceiling:.0f}s; "
        f"warm median {warm:.2f}s of runs {_seconds([run['warm'] for run in runs[1:]])}, "
        f"ceiling {_WARM_CEILINGS[n]:.0f}s; "
        f"{'' if measured else 'a row used another likelihood; '}"
        f"peak memory {max(run['peak'] for run in runs):.0f} MiB; "
        f"standalone update {standalone:.2f}s, peak memory {standalone_peak:.0f} MiB",
        flush=True,
    )
    return passed


def _environment() -> str:
    import scipy

    threads = ", ".join(f"{name}={os.environ[name]}" for name in _THREADS)
    return (
        f"{platform.platform()} {platform.processor() or platform.machine()}; "
        f"python {platform.python_version()}, numpy {np.__version__}, scipy {scipy.__version__}; "
        f"{threads}"
    )


def benchmark(scope: str) -> int:
    # Fresh processes keep each run cold; children inherit one numerical thread.
    for variable in _THREADS:
        os.environ[variable] = "1"
    context = get_context("spawn")
    print(f"environment: {_environment()}", flush=True)
    likelihoods = _verified_likelihoods() if scope == "live" else []
    if likelihoods is None:
        return 1
    passed = True
    for family, ceilings in _CEILINGS.items():
        for n, ceiling in ceilings.items():
            if scope == "private":
                passed = _benchmark_private(context, family, n, ceiling) and passed
            else:
                passed = _benchmark_live(context, family, n, ceiling, likelihoods) and passed
    return 0 if passed else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("check", help="compute and qualify the frozen references")
    run.add_argument("--output", type=Path, default=_REPORT)
    run.add_argument("--processes", type=int, default=4)
    against = commands.add_parser(
        "compare", help="compare the private posterior with the references"
    )
    against.add_argument("--family", choices=("normal", "student_t"), required=True)
    against.add_argument("--report", type=Path, default=_REPORT)
    timing = commands.add_parser("benchmark", help="time the performance workload")
    timing.add_argument("--scope", choices=("private", "live"), required=True)
    args = parser.parse_args(argv)
    if args.command == "check":
        return check(args.processes, args.output)
    if args.command == "compare":
        return compare(cast(Family, args.family), args.report)
    return benchmark(args.scope)


if __name__ == "__main__":
    sys.exit(main())
