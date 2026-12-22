"""Two-group model of a program's experiment effects: most ideas do little, a few do a lot.

    y_i ~ N(theta_i, se_i^2)
    theta_i ~ (1 - p) N(mu, s^2) + p N(mu, b^2),  b > s
    mu ~ N(0, a^2);  s, b ~ HalfNormal(a);  p ~ Uniform(0, 1/2);  a = 3 median(se)

The prior scale comes from the experiments' precision, so nothing is set by hand.
Everything is computed in units of ``median(se)``, with rows in a canonical order.

The hyperparameters are integrated by the trapezoid rule on a nested lattice. Outer
nodes lie on a lattice in ``(log s, log(b - s), logit 2p)``, whitened at the posterior
mode; each outer node carries a line of ``mu`` nodes scaled to the conditional spread
of ``mu`` there, so steep and flat parts of the posterior are both resolved. The
lattice grows from the mode until every unvisited neighbour is negligible, which keeps
the nodes on the posterior as it narrows with more experiments.

Given the hyperparameters each true effect is a two-part Normal mixture. A part
narrower than the spacing of its ``mu`` line would turn a sum over nodes into a
staircase, so such parts are read from their characteristic function instead, with
each line's contribution stopped at its sampling frequency (Gil-Pelaez inversion at
midpoint frequencies). The mean true effect of the fitted rows mixes every row's two
parts exactly for the rows that shape it most and by their moments for the rest.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import ceil, log, pi, sqrt
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.special import expit, log_expit, ndtr

from increment.estimation._tail_inversion import invert_tail
from increment.estimation.replication import IncludedAverage, _validate

_Array = NDArray[np.float64]
_Index = NDArray[np.int64]
_Spectrum = Callable[[_Array, _Index], NDArray[np.complex128]]
_A = 3.0  # prior scale, in units of median(se)
# Lattice: outer step in posterior standard deviations, at most _WIDEST log units;
# mu step in conditional standard deviations; growth stops _DROP log units below
# the peak; offsets beyond _STRETCH outer units grow like sinh.
_OUTER_STEP = 0.8
_WIDEST = 0.7
_LINE_STEP = 0.8
_LINE_REACH = 4
_DROP = 12.0
_STRETCH = 4.0
_NEGLIGIBLE = 25.0
# Inversion: the period and reach of the frequency grid in standard deviations of
# the mixture, the mass below which nodes and spectra are dropped, and the most
# frequencies before tapering.
_PERIOD = 24.0
_REACH = 10.0
_FLOOR = 1e-11
_FREQUENCIES = 384
_TAPER = 6.0
# A part is summed directly when its spread is this many mu steps or more.
_SMOOTH = 1.5
_EXACT_ROWS = 16
_EXACT_SHARE = 0.002
_ELEMENTS = 1 << 20
_NEIGHBOURS = np.vstack([np.eye(3, dtype=np.int64), -np.eye(3, dtype=np.int64)])
_LOG_HALF = log(0.5)


class _Tail(Protocol):
    def __call__(self, x: float, /, *, upper: bool) -> float: ...


@dataclass(frozen=True, slots=True)
class NextEffect:
    probability_increase: float
    lower: float
    upper: float


def _group_logs(q: _Array) -> tuple[_Array, _Array]:
    """``log p`` and ``log(1 - p)`` for ``p = expit(q) / 2``."""
    return log_expit(q) + _LOG_HALF, np.log1p(expit(-q)) + _LOG_HALF


def _outer_prior(u: _Array, w: _Array, q: _Array) -> _Array:
    s = np.exp(u)
    b = s + np.exp(w)
    return -0.5 * (s * s + b * b) / _A**2 + u + w + log_expit(q) + log_expit(-q)


def _mixture_rows(
    r: _Array, iv0: _Array, iv1: _Array, l0: _Array, l1: _Array
) -> tuple[_Array, _Array]:
    """Per row: log of the two-group density and the log share of the wide group."""
    a0 = l0 - 0.5 * r * r * iv0
    a1 = l1 - 0.5 * r * r * iv1
    total = np.logaddexp(a0, a1)
    return total, a1 - total


def _group_terms(
    se2: _Array, s: _Array, b: _Array, q: _Array
) -> tuple[_Array, _Array, _Array, _Array]:
    """Per column and row: both groups' precisions and log weights."""
    iv0 = 1 / (se2 + s[:, None] ** 2)
    iv1 = 1 / (se2 + b[:, None] ** 2)
    lp, lq = _group_logs(q)
    return iv0, iv1, lq[:, None] + 0.5 * np.log(iv0), lp[:, None] + 0.5 * np.log(iv1)


class _Posterior:
    """Unnormalised log posterior at ``x = (mu, log s, log(b - s), logit 2p)``."""

    def __init__(self, y: _Array, se2: _Array) -> None:
        self.y = y
        self.se2 = se2

    def _rows(self, x: _Array) -> tuple[_Array, _Array, _Array, _Array, _Array, _Array]:
        s = np.exp(x[1:2])
        b = s + np.exp(x[2:3])
        iv0, iv1, l0, l1 = _group_terms(self.se2, s, b, x[3:4])
        r = self.y - x[0]
        total, g1 = _mixture_rows(r, iv0[0], iv1[0], l0[0], l1[0])
        return total, np.exp(g1), r, iv0[0], iv1[0], np.array([s[0], b[0]])

    def value(self, x: _Array) -> float:
        total, *_ = self._rows(x)
        prior = _outer_prior(x[1:2], x[2:3], x[3:4])[0]
        return float(total.sum() - 0.5 * x[0] ** 2 / _A**2 + prior)

    def gradient(self, x: _Array) -> _Array:
        _, r1, r, iv0, iv1, (s, b) = self._rows(x)
        r0 = 1 - r1
        d0, d1 = r * iv0, r * iv1
        g0 = 0.5 * (r0 * (d0 * d0 - iv0)).sum()
        g1 = 0.5 * (r1 * (d1 * d1 - iv1)).sum()
        e = b - s
        sq = expit(x[3])
        return np.array(
            [
                (r0 * d0 + r1 * d1).sum() - x[0] / _A**2,
                2 * s * (g0 * s + g1 * b) - s * (s + b) / _A**2 + 1,
                2 * b * e * g1 - b * e / _A**2 + 1,
                ((1 - sq) * r1 - sq * (1 - sq) / (2 - sq) * r0).sum() + 1 - 2 * sq,
            ]
        )

    def hessian(self, x: _Array) -> _Array:
        """Negative Hessian, by central differences of the gradient."""
        step = 1e-4 * np.maximum(1.0, np.abs(x))
        rows = []
        for k in range(4):
            e = np.zeros(4)
            e[k] = step[k]
            rows.append((self.gradient(x - e) - self.gradient(x + e)) / (2 * step[k]))
        h = np.array(rows)
        return 0.5 * (h + h.T)


def _modes(post: _Posterior) -> list[tuple[float, _Array]]:
    """Local modes from a few starts, best first."""
    y = post.y
    center = float(np.median(y))
    deviation = float(np.median(np.abs(y - center)))
    spread = sqrt(max(2.2 * deviation * deviation - float(np.median(post.se2)), 0.01))
    far = max(float(np.abs(y - center).max()), 1.0)
    rare = min(2 / len(y), 0.8)
    starts = [
        (center, log(spread), log(spread), log(0.4 / 0.6)),
        (center, log(0.1 * spread), log(far), log(rare / (1 - rare))),
        (center, log(0.5 * spread), log(3 * spread), log(0.2 / 0.8)),
    ]
    # Keep the search where every term stays finite.
    reach = 10 * (_A + float(np.abs(y).max()))
    bounds = np.array([(-reach, reach), (-20.0, log(reach)), (-20.0, log(reach)), (-40.0, 40.0)])
    found = []
    for start in starts:
        result = minimize(
            lambda x: -post.value(x),
            np.clip(start, bounds[:, 0], bounds[:, 1]),
            jac=lambda x: -post.gradient(x),
            method="L-BFGS-B",
            bounds=bounds,
            options={"gtol": 1e-9, "ftol": 1e-15, "maxiter": 500},
        )
        found.append((-float(result.fun), result.x))
    return sorted(found, key=lambda item: -item[0])


@dataclass(frozen=True, slots=True)
class _Lattice:
    origin: _Array
    basis: _Array
    mu_origin: float
    mu_regression: _Array
    mu_spread: float

    @classmethod
    def at(cls, post: _Posterior, mode: _Array) -> _Lattice:
        values, vectors = np.linalg.eigh(post.hessian(mode))
        covariance = (vectors / np.maximum(values, 1e-6)) @ vectors.T
        outer = covariance[1:, 1:]
        values, vectors = np.linalg.eigh(outer)
        clipped = np.minimum(values, (_WIDEST / _OUTER_STEP) ** 2)
        regression = covariance[0, 1:] @ np.linalg.inv(outer)
        return cls(
            origin=mode[1:],
            basis=_OUTER_STEP * np.linalg.cholesky((vectors * clipped) @ vectors.T),
            mu_origin=float(mode[0]),
            mu_regression=regression,
            mu_spread=sqrt(covariance[0, 0] - regression @ covariance[1:, 0]),
        )

    def outer(self, points: _Index) -> tuple[_Array, _Array]:
        """Outer coordinates at lattice ``points`` and the log Jacobian there.

        Offsets grow like ``sinh``, so a tail where the prior alone sets the decay is
        crossed in a few steps while the mode keeps the whitened spacing.
        """
        offset = points @ self.basis.T / _STRETCH
        return (
            self.origin + _STRETCH * np.sinh(offset),
            np.log(np.cosh(offset)).sum(axis=1),
        )

    def index(self, x: _Array) -> tuple[int, ...]:
        offset = _STRETCH * np.arcsinh((x - self.origin) / _STRETCH)
        return tuple(int(v) for v in np.rint(np.linalg.solve(self.basis, offset)))


def _center_mu(
    post: _Posterior, s: _Array, b: _Array, q: _Array, guess: _Array, spread: float
) -> tuple[_Array, _Array]:
    """Conditional mode and spread of ``mu`` on each column, by damped Newton steps."""
    iv0, iv1, l0, l1 = _group_terms(post.se2, s, b, q)
    mu = guess.copy()
    tau = np.full(len(mu), spread)
    for _ in range(2):
        r = post.y - mu[:, None]
        _, g1 = _mixture_rows(r, iv0, iv1, l0, l1)
        r1 = np.exp(g1)
        d0, d1 = r * iv0, r * iv1
        mean = d0 + r1 * (d1 - d0)
        first = mean.sum(axis=1) - mu / _A**2
        second = (d0 * d0 - iv0 + r1 * (d1 * d1 - iv1 - d0 * d0 + iv0) - mean * mean).sum(
            axis=1
        ) - 1 / _A**2
        concave = second < 0
        curvature = np.where(concave, -second, 1.0)
        tau = np.where(concave, 1 / np.sqrt(curvature), tau)
        move = np.where(concave, first / curvature, np.sign(first) * tau)
        mu = mu + np.clip(move, -3 * tau, 3 * tau)
    return mu, tau


def _line_density(post: _Posterior, s: _Array, b: _Array, q: _Array, mu: _Array) -> _Array:
    """Log likelihood plus the ``mu`` prior at ``mu[c, j]`` on column ``c``."""
    out = np.empty(mu.shape)
    per = max(1, _ELEMENTS // (mu.shape[1] * len(post.y)))
    for start in range(0, len(s), per):
        sl = slice(start, start + per)
        iv0, iv1, l0, l1 = _group_terms(post.se2, s[sl], b[sl], q[sl])
        r = post.y - mu[sl, :, None]
        total, _ = _mixture_rows(
            r, iv0[:, None, :], iv1[:, None, :], l0[:, None, :], l1[:, None, :]
        )
        out[sl] = total.sum(axis=2) - 0.5 * mu[sl] ** 2 / _A**2
    return out


def _lines(
    post: _Posterior, lattice: _Lattice, points: _Index, peak: float
) -> tuple[_Array, _Array, _Array]:
    """``mu`` nodes and their log densities on the columns at ``points``, and each
    line's spread; nodes outside a line's reach are ``-inf``."""
    x, stretch = lattice.outer(points)
    u, w, q = x.T
    s = np.exp(u)
    b = s + np.exp(w)
    prior = (_outer_prior(u, w, q) + stretch)[:, None]
    guess = lattice.mu_origin + (np.stack([u, w, q], axis=1) - lattice.origin) @ (
        lattice.mu_regression
    )
    center, tau = _center_mu(post, s, b, q, guess, lattice.mu_spread)
    extra = np.arange(1, _LINE_REACH + 1) * _LINE_STEP
    mu = center[:, None] + tau[:, None] * np.concatenate([-extra[::-1], [0.0], extra])
    density = np.full(mu.shape, -np.inf)
    density[:, _LINE_REACH] = _line_density(post, s, b, q, center[:, None])[:, 0] + prior[:, 0]
    # A line is spread out only where its conditional mode is not negligible.
    live = np.flatnonzero(density[:, _LINE_REACH] > peak - _DROP)
    density[live] = _line_density(post, s[live], b[live], q[live], mu[live]) + prior[live]
    # Extend each line while its end is still above the cutoff.
    while True:
        low = np.flatnonzero(density[:, 0] > peak - _DROP)
        high = np.flatnonzero(density[:, -1] > peak - _DROP)
        if not (len(low) or len(high)):
            return mu, density, tau
        left = mu[:, :1] - tau[:, None] * extra[::-1]
        right = mu[:, -1:] + tau[:, None] * extra
        left_density = np.full(left.shape, -np.inf)
        right_density = np.full(right.shape, -np.inf)
        left_density[low] = _line_density(post, s[low], b[low], q[low], left[low]) + prior[low]
        right_density[high] = (
            _line_density(post, s[high], b[high], q[high], right[high]) + prior[high]
        )
        density = np.hstack([left_density, density, right_density])
        mu = np.hstack([left, mu, right])


@dataclass(frozen=True, slots=True)
class ProgramEffects:
    """Posterior of the two-group model over the fitted experiments."""

    _scale: float
    _y: _Array
    _se2: _Array
    _s: _Array
    _b: _Array
    _q: _Array
    _tau: _Array
    _column: _Index
    _mu: _Array
    _weight: _Array

    def next_effect(self) -> NextEffect:
        """Chance that the next similar experiment's true effect is an increase, and the
        central 95% range of that effect."""
        c = self._column
        p = expit(self._q[c]) / 2
        # Parts narrower than their line's spacing come from the spectrum.
        width = self._tau[c] * _LINE_STEP * _SMOOTH
        parts: list[_Tail] = []
        for sd, share in ((self._s[c], 1 - p), (self._b[c], p)):
            narrow = sd < width
            parts.append(_direct_normals(self._mu, sd, self._weight * share * ~narrow))
            parts.append(
                self._spectral(
                    lambda u, nodes, sd=sd: np.exp(
                        1j * u * self._mu[nodes, None] - 0.5 * (u * sd[nodes, None]) ** 2
                    ),
                    weight=self._weight * share * narrow,
                    mean=self._mu,
                    variance=sd * sd,
                    floor=sd * sd,
                    slope=np.ones(len(self._s)),
                )
            )

        def tail(x: float, *, upper: bool) -> float:
            return sum(part(x, upper=upper) for part in parts)

        reach = float(np.abs(self._mu).max() + 2 * self._b.max())
        return NextEffect(
            probability_increase=tail(0.0, upper=True),
            lower=self._quantile(tail, upper=False, width=reach),
            upper=self._quantile(tail, upper=True, width=reach),
        )

    def average_effect(self) -> IncludedAverage:
        """Posterior mean and central 95% range of the mean true effect of the fitted
        experiments."""
        k = len(self._y)
        total = np.empty(len(self._mu))
        spread = np.empty(len(self._mu))
        floor = np.empty(len(self._mu))
        score = np.zeros(k)
        per = max(1, _ELEMENTS // k)
        for start in range(0, len(self._mu), per):
            nodes = np.arange(start, min(start + per, len(self._mu)))
            r1, m0, jump, v0, dv = self._rows(nodes, slice(None))
            total[nodes] = (m0 + r1 * jump).sum(axis=1)
            spread[nodes] = (v0 + r1 * dv + r1 * (1 - r1) * jump * jump).sum(axis=1)
            floor[nodes] = v0.sum(axis=1)
            score += self._weight[nodes] @ (r1 * (1 - r1) * (jump * jump + dv))
        # Mix exactly the rows whose two parts shape the average most; the rest
        # enter through their means and variances.
        ranked = np.argsort(-score, kind="stable")[:_EXACT_ROWS]
        exact = np.sort(ranked[score[ranked] >= _EXACT_SHARE * score.sum()])

        def spectrum(u: _Array, nodes: _Index) -> NDArray[np.complex128]:
            t = u / k
            centre, width = total[nodes], spread[nodes]
            if not len(exact):
                return np.exp(1j * t * centre[:, None] - 0.5 * t * t * width[:, None])
            # Exact rows enter as their narrow part times a factor for the wide one.
            r1, _, jump, _, dv = self._rows(nodes, exact)
            centre = centre - (r1 * jump).sum(axis=1)
            width = width - (r1 * dv + r1 * (1 - r1) * jump * jump).sum(axis=1)
            parts = np.prod(1 + r1[:, :, None] * (_normal_spectrum(t, jump, dv) - 1), axis=1)
            return np.exp(1j * t * centre[:, None] - 0.5 * t * t * width[:, None]) * parts

        mean, variance = total / k, spread / k**2

        tail = self._spectral(
            spectrum,
            weight=self._weight,
            mean=mean,
            variance=variance,
            floor=floor / k**2,
            slope=(self._se2 / (self._se2 + self._s[:, None] ** 2)).mean(axis=1),
        )
        estimate = float(self._weight @ mean)
        sd = sqrt(float(self._weight @ (variance + (mean - estimate) ** 2)))
        reach = abs(estimate) + 8 * sd
        return IncludedAverage(
            estimate=estimate * self._scale,
            se=sd * self._scale,
            df=None,
            lower=self._quantile(tail, upper=False, width=reach),
            upper=self._quantile(tail, upper=True, width=reach),
        )

    def _rows(
        self, nodes: _Index, rows: _Index | slice
    ) -> tuple[_Array, _Array, _Array, _Array, _Array]:
        """Per node and row: share of the wide group; the narrow group's posterior mean
        and variance of the true effect; and how far the wide group's differ (the
        variances are per column)."""
        columns, at = np.unique(self._column[nodes], return_inverse=True)
        se2 = self._se2[rows]
        iv0, iv1, l0, l1 = _group_terms(se2, self._s[columns], self._b[columns], self._q[columns])
        c0 = self._s[columns, None] ** 2 * iv0
        gap = self._b[columns, None] ** 2 * iv1 - c0
        mu = self._mu[nodes, None]
        r = self._y[rows] - mu
        r1 = expit((l1 - l0)[at] - 0.5 * r * r * (iv1 - iv0)[at])
        return r1, mu + c0[at] * r, gap[at] * r, (c0 * se2)[at], (gap * se2)[at]

    def _spectral(
        self,
        spectrum: _Spectrum,
        *,
        weight: _Array,
        mean: _Array,
        variance: _Array,
        floor: _Array,
        slope: _Array,
    ) -> _Tail:
        """Tail probabilities of the weighted mixture whose node characteristic
        functions ``spectrum`` gives, each column cut at its line's sampling frequency.

        ``mean`` and ``variance`` are each node's moments, ``floor`` the variance of its
        narrowest part and ``slope`` how fast a column's values move with ``mu``.

        Parts far narrower than the whole mixture would need more frequencies than
        ``_FREQUENCIES``; the spectrum is then tapered, which widens every part by a
        Normal with 6% of the mixture's standard deviation.
        """
        mass = float(weight.sum())
        order = np.argsort(weight, kind="stable")
        live = np.sort(order[np.cumsum(weight[order]) > _FLOOR * mass])
        if not len(live):
            return _no_mass
        w = weight[live] / mass
        centre = float(w @ mean[live])
        sd = sqrt(float(w @ (variance[live] + (mean[live] - centre) ** 2)))
        cutoff = pi / (_LINE_STEP * (slope * self._tau)[self._column[live]])
        du = 2 * pi / (_PERIOD * sd)
        top = _top_frequency(w, floor[live], cutoff)
        needed = max(ceil(top / du), 1)
        freq = (np.arange(min(needed, _FREQUENCIES), dtype=np.float64) + 0.5) * du
        taper = np.exp(-0.5 * (_TAPER * freq / freq[-1]) ** 2) if needed > len(freq) else 1.0
        phi = np.zeros(len(freq), dtype=np.complex128)
        per = max(1, _ELEMENTS // (len(freq) * (min(len(self._y), _EXACT_ROWS) + 1)))
        for start in range(0, len(live), per):
            nodes = live[start : start + per]
            values = spectrum(freq, nodes) * (cutoff[start : start + per, None] > freq)
            phi += weight[nodes] @ (values * np.exp(-1j * freq * centre))
        phi *= taper

        def tail(x: float, *, upper: bool) -> float:
            # Beyond the reach the periodic inversion would wrap around.
            offset = min(max(x - centre, -_REACH * sd), _REACH * sd)
            body = (du / pi) * float(np.sum((np.exp(-1j * freq * offset) * phi).imag / freq))
            return 0.5 * mass + body if upper else 0.5 * mass - body

        return tail

    def _quantile(self, tail: _Tail, *, upper: bool, width: float) -> float:
        def log_tail(x: float, _level: float) -> float:
            return log(max(tail(x, upper=upper), 1e-300))

        return invert_tail(
            log_tail,
            tail_probability=0.025,
            width=width,
            scale=self._scale,
            tolerance=1e-15 * max(width, 1.0),
        )


def _top_frequency(weight: _Array, floor: _Array, cutoff: _Array) -> float:
    """Smallest frequency beyond which the nodes' characteristic functions, bounded
    by their narrowest part and cut at their lines' sampling frequency, sum below the
    floor."""
    low, high = 0.0, float(cutoff.max())

    def bound(u: float) -> float:
        return float(weight @ (np.exp(-0.5 * u * u * floor) * (cutoff > u)))

    for _ in range(60):
        mid = 0.5 * (low + high)
        low, high = (mid, high) if bound(mid) > _FLOOR else (low, mid)
    return high


def _normal_spectrum(t: _Array, mean: _Array, variance: _Array) -> NDArray[np.complex128]:
    """``exp(i t mean - t^2 variance / 2)`` on the evenly spaced ``t``, along a new last
    axis; the phase advances by repeated multiplication."""
    turn = np.exp(1j * (t[1] - t[0]) * mean if len(t) > 1 else 0j)[..., None]
    steps = np.concatenate(
        [np.exp(1j * t[0] * mean)[..., None], np.broadcast_to(turn, (*mean.shape, len(t) - 1))],
        axis=-1,
    )
    return np.cumprod(steps, axis=-1) * np.exp(-0.5 * t * t * variance[..., None])


def _no_mass(_x: float, *, upper: bool) -> float:
    return 0.0


def _direct_normals(mu: _Array, sd: _Array, weight: _Array) -> _Tail:
    """Tail probabilities of a weighted sum of Normals."""
    live = np.flatnonzero(weight > 0)
    mu, sd, weight = mu[live], sd[live], weight[live]

    def tail(x: float, *, upper: bool) -> float:
        z = (mu - x) / sd
        return float(weight @ ndtr(z if upper else -z))

    return tail


def fit_program_effects(y: Sequence[float], se: Sequence[float]) -> ProgramEffects:
    """Fit the two-group model to experiments' estimates and standard errors."""
    _validate(y, se)
    scale = float(np.median(se))
    order = np.lexsort((np.asarray(y, dtype=float), np.asarray(se, dtype=float)))
    post = _Posterior(
        np.asarray(y, dtype=float)[order] / scale,
        (np.asarray(se, dtype=float)[order] / scale) ** 2,
    )
    modes = _modes(post)
    peak, best = modes[0]
    lattice = _Lattice.at(post, best)
    seeds = {(0, 0, 0)} | {lattice.index(x[1:]) for value, x in modes[1:] if value > peak - _DROP}
    visited = set(seeds)
    frontier = np.array(sorted(seeds), dtype=np.int64)
    points, taus, mus, logs = [], [], [], []
    while len(frontier):
        mu, density, tau = _lines(post, lattice, frontier, peak)
        top = density.max(axis=1)
        peak = max(peak, float(top.max()))
        points.append(frontier)
        taus.append(tau)
        mus.append(mu)
        logs.append(density + np.log(tau)[:, None])
        fresh = []
        alive = frontier[top > peak - _DROP]
        for point in np.unique((alive[:, None, :] + _NEIGHBOURS).reshape(-1, 3), axis=0):
            key = tuple(point.tolist())
            if key not in visited:
                visited.add(key)
                fresh.append(key)
        frontier = np.array(fresh, dtype=np.int64).reshape(-1, 3)

    u, w, q = lattice.outer(np.concatenate(points))[0].T
    tau = np.concatenate(taus)
    node_mu, node_log, node_column = [], [], []
    column = 0
    for mu, log_density in zip(mus, logs, strict=True):
        for line_mu, line_log in zip(mu, log_density, strict=True):
            finite = np.isfinite(line_log)
            node_mu.append(line_mu[finite])
            node_log.append(line_log[finite])
            node_column.append(np.full(int(finite.sum()), column))
            column += 1
    log_weight = np.concatenate(node_log)
    keep = log_weight > log_weight.max() - _NEGLIGIBLE
    weight = np.exp(log_weight[keep] - log_weight.max())
    return ProgramEffects(
        _scale=scale,
        _y=post.y,
        _se2=post.se2,
        _s=np.exp(u),
        _b=np.exp(u) + np.exp(w),
        _q=q,
        _tau=tau,
        _column=np.concatenate(node_column)[keep],
        _mu=np.concatenate(node_mu)[keep],
        _weight=weight / weight.sum(),
    )
