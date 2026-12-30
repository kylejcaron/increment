"""Posterior of a programme's experiments: most ideas do little, a few do a lot.

The prior's scale comes from the experiments' precision, so no hyperparameter is set by hand.
Hyperparameters are integrated on a nested lattice; each true effect is then a two-part Normal
mixture, read from its characteristic function where a part is narrower than the lattice.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import ceil, inf, isfinite, log, pi, sqrt
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq, minimize
from scipy.special import expit, log_expit, ndtr

from increment.errors import check_number, refuse
from increment.numerics import interval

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
# An ordinary programme's widest line is under 150 nodes; past this the cost of laying lines
# out grows with the square of their length, so the fit is refused instead.
_LINE_NODES = 2049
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
_RESIDUAL = 1.6e-8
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
    chance_above_zero: float
    lower: float
    upper: float


@dataclass(frozen=True, slots=True)
class _Average:
    """Posterior mean, standard deviation and central 95% range under the fitted model."""

    estimate: float
    sd: float
    lower: float
    upper: float


@dataclass(frozen=True, slots=True)
class WeightedTotal:
    """Posterior mean and central 95% range of a weighted sum of true effects, and each
    fitted experiment's posterior mean true effect."""

    total: float
    lower: float
    upper: float
    effects: tuple[float, ...]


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


@dataclass(frozen=True, slots=True)
class _ColumnParts:
    """Per column, the narrow group's summed log weight; per column and row, its precision,
    the wide group's log odds at ``r = 0`` and its precision less the narrow group's."""

    base: _Array
    iv0: _Array
    lift: _Array
    diff: _Array

    @classmethod
    def at(cls, se2: _Array, s: _Array, b: _Array, q: _Array) -> _ColumnParts:
        iv0, iv1, l0, l1 = _group_terms(se2, s, b, q)
        return cls(l0.sum(axis=1), iv0, l1 - l0, iv1 - iv0)

    def __getitem__(self, index: _Index | slice) -> _ColumnParts:
        return _ColumnParts(self.base[index], self.iv0[index], self.lift[index], self.diff[index])


class _Joint:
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


def _modes(post: _Joint) -> list[tuple[float, _Array]]:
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
    def at(cls, post: _Joint, mode: _Array) -> _Lattice:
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
        """Outer coordinates at lattice ``points`` and the log Jacobian there."""
        offset = points @ self.basis.T / _STRETCH
        return (
            self.origin + _STRETCH * np.sinh(offset),
            np.log(np.cosh(offset)).sum(axis=1),
        )

    def index(self, x: _Array) -> tuple[int, ...]:
        offset = _STRETCH * np.arcsinh((x - self.origin) / _STRETCH)
        return tuple(int(v) for v in np.rint(np.linalg.solve(self.basis, offset)))


def _center_mu(
    post: _Joint, cols: _ColumnParts, guess: _Array, spread: float
) -> tuple[_Array, _Array]:
    """Conditional mode and spread of ``mu`` on each column, by damped Newton steps."""
    iv0, lift, diff = cols.iv0, cols.lift, cols.diff
    mu = guess.copy()
    tau = np.full(len(mu), spread)
    for _ in range(2):
        r = post.y - mu[:, None]
        r1 = _expit(lift - 0.5 * diff * r * r)
        # Per row the score is r times the groups' mixed precision; its curvature
        # subtracts that precision and adds the score's variance across groups.
        precision = iv0 + r1 * diff
        first = np.einsum("ck,ck->c", r, precision) - mu / _A**2
        spread_across = r1 * (1 - r1) * r * r
        second = (
            np.einsum("ck,ck->c", spread_across, diff * diff) - precision.sum(axis=1) - 1 / _A**2
        )
        concave = second < 0
        curvature = np.where(concave, -second, 1.0)
        tau = np.where(concave, 1 / np.sqrt(curvature), tau)
        move = np.where(concave, first / curvature, np.sign(first) * tau)
        mu = mu + np.clip(move, -3 * tau, 3 * tau)
    return mu, tau


def _line_density(post: _Joint, cols: _ColumnParts, mu: _Array) -> _Array:
    """Log likelihood plus the ``mu`` prior at ``mu[c, j]`` on column ``c``."""
    out = np.empty(mu.shape)
    per = max(1, _ELEMENTS // (mu.shape[1] * len(post.y)))
    for start in range(0, len(mu), per):
        sl = slice(start, start + per)
        c = cols[sl]
        r2 = np.square(post.y - mu[sl, :, None])
        # A row's log density is its narrow group's plus softplus of the wide group's
        # log odds.
        odds = r2 * (-0.5 * c.diff)[:, None, :]
        odds += c.lift[:, None, :]
        out[sl] = (
            c.base[:, None]
            - 0.5 * np.einsum("cnk,ck->cn", r2, c.iv0)
            + _softplus_sum(odds)
            - 0.5 * mu[sl] ** 2 / _A**2
        )
    return out


def _softplus_sum(x: _Array) -> _Array:
    """``sum(log(1 + exp(x)))`` over the last axis, overwriting ``x``."""
    positive = np.maximum(x, 0.0).sum(axis=-1)
    np.abs(x, out=x)
    np.negative(x, out=x)
    np.exp(x, out=x)
    return positive + np.log1p(x, out=x).sum(axis=-1)


def _expit(x: _Array) -> _Array:
    """``1 / (1 + exp(-x))`` in place, through ``tanh``, which is cheaper than ``exp``."""
    x *= 0.5
    np.tanh(x, out=x)
    x *= 0.5
    x += 0.5
    return x


def _lines(
    post: _Joint, lattice: _Lattice, points: _Index, peak: float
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
    cols = _ColumnParts.at(post.se2, s, b, q)
    center, tau = _center_mu(post, cols, guess, lattice.mu_spread)
    extra = np.arange(1, _LINE_REACH + 1) * _LINE_STEP
    mu = center[:, None] + tau[:, None] * np.concatenate([-extra[::-1], [0.0], extra])
    density = np.full(mu.shape, -np.inf)
    density[:, _LINE_REACH] = _line_density(post, cols, center[:, None])[:, 0] + prior[:, 0]
    # A line is spread out only where its conditional mode is not negligible.
    live = np.flatnonzero(density[:, _LINE_REACH] > peak - _DROP)
    sides = np.ix_(live, np.r_[:_LINE_REACH, _LINE_REACH + 1 : 2 * _LINE_REACH + 1])
    density[sides] = _line_density(post, cols[live], mu[sides]) + prior[live]
    # Extend each line while its end is still above the cutoff.
    while True:
        low = np.flatnonzero(density[:, 0] > peak - _DROP)
        high = np.flatnonzero(density[:, -1] > peak - _DROP)
        if not (len(low) or len(high)):
            return mu, density, tau
        if mu.shape[1] + 2 * _LINE_REACH > _LINE_NODES:
            raise ArithmeticError(
                "The experiments' errors differ too much for the model to be laid out."
            )
        left = mu[:, :1] - tau[:, None] * extra[::-1]
        right = mu[:, -1:] + tau[:, None] * extra
        left_density = np.full(left.shape, -np.inf)
        right_density = np.full(right.shape, -np.inf)
        left_density[low] = _line_density(post, cols[low], left[low]) + prior[low]
        right_density[high] = _line_density(post, cols[high], right[high]) + prior[high]
        density = np.hstack([left_density, density, right_density])
        mu = np.hstack([left, mu, right])


@dataclass(frozen=True, slots=True)
class ProgramEffects:
    """Posterior of the two-group model over the fitted experiments."""

    _scale: float
    _order: _Index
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
        """Chance that the next similar experiment's true effect is an increase, and its
        central 95% range."""
        c = self._column
        p = expit(self._q) / 2
        # Parts narrower than their line's spacing come from the spectrum.
        width = self._tau * _LINE_STEP * _SMOOTH
        parts: list[_Tail] = []
        for sd, share in ((self._s, 1 - p), (self._b, p)):
            narrow = (sd < width)[c]
            weight = self._weight * share[c]
            parts.append(_direct_normals(self._mu, sd[c], weight * ~narrow))
            parts.append(
                self._spectral(
                    lambda u, nodes, sd=sd: np.exp(
                        1j * u * self._mu[nodes, None] - 0.5 * (u * sd[c[nodes], None]) ** 2
                    ),
                    weight=weight * narrow,
                    mean=self._mu,
                    variance=(sd * sd)[c],
                    floor=sd * sd,
                    slope=np.ones(len(self._s)),
                )
            )

        def tail(x: float, *, upper: bool) -> float:
            return sum(part(x, upper=upper) for part in parts)

        reach = float(np.abs(self._mu).max() + 2 * self._b.max())
        return NextEffect(
            chance_above_zero=tail(0.0, upper=True),
            lower=self._quantile(tail, upper=False, width=reach),
            upper=self._quantile(tail, upper=True, width=reach),
        )

    def average_with_monitored(
        self, monitored: Sequence[bool]
    ) -> tuple[float, float, float, float]:
        """Mean true effect as ``(estimate, se, lower, upper)``, where each monitored
        experiment is taken from the posterior and the others from their estimates.

        The two parts' variances add, and the range is the estimate +/- 1.96 standard
        errors. Only the monitored experiments are corrected: the model's average of the
        whole set is unreliable when effects are skewed and sizes differ.
        """
        k = len(self._y)
        flags = np.asarray(monitored, dtype=bool)
        if flags.shape != (k,):
            refuse(
                "invalid_option",
                field="monitored",
                value=monitored,
                allowed=f"{k} flags, one per fitted experiment",
                route="monitored=[...] with one true or false per experiment",
            )
        measured = ~flags[self._order]
        point = float(self._y[measured].sum()) * self._scale / k
        variance = float(self._se2[measured].sum()) * (self._scale / k) ** 2
        if flags.any():
            part = self._weighted_average(flags / k)
            point += part.estimate
            variance += part.sd**2
        se = sqrt(variance)
        lower, upper = interval(point, se, None, 0.025)
        return point, se, lower, upper

    def weighted_total(self, weights: Sequence[float]) -> WeightedTotal:
        """Posterior of ``sum_i weights[i] theta_i``, with one weight per fitted experiment
        in the order given."""
        k = len(self._y)
        if len(weights) != k:
            refuse(
                "invalid_option",
                field="weights",
                value=weights,
                allowed=f"{k} numbers, one per fitted experiment",
                route="weights=[...] with one weight per experiment",
            )
        w = _numbers(
            "weights", weights, route="weights=[...] with one finite weight per experiment"
        )
        if (w < 0).any() or not w.any():
            refuse(
                "out_of_range",
                field="weights",
                value=weights,
                allowed="nonnegative weights, at least one above zero",
                route="weights=[...] with nonnegative weights, not all zero",
            )
        # Solved for weights summing to one, so the result scales exactly with them.
        mass = float(w.sum())
        part = self._weighted_average(w / mass)
        return WeightedTotal(
            mass * part.estimate, mass * part.lower, mass * part.upper, self._effects()
        )

    def _effects(self) -> tuple[float, ...]:
        """Each fitted experiment's posterior mean true effect, in the order given."""
        k = len(self._y)
        # Narrow group: mu + c0 (y - mu), c0 = s^2 / (se2 + s^2), summed by column.
        s2 = self._s[:, None] ** 2
        c0 = s2 / (self._se2 + s2)
        columns = len(self._s)
        mass = np.bincount(self._column, self._weight, minlength=columns)
        moment = np.bincount(self._column, self._weight * self._mu, minlength=columns)
        mean = moment @ (1 - c0) + self._y * (mass @ c0)
        rows, ones = np.arange(k), np.ones(k)
        per = max(1, _ELEMENTS // k)
        for start in range(0, len(self._mu), per):
            nodes = slice(start, start + per)
            r1, jump, _, _ = self._rows(nodes, rows, ones)
            mean += self._weight[nodes] @ (r1 * jump)
        out = np.empty(k)
        out[self._order] = mean * self._scale
        return tuple(out.tolist())

    def _weighted_average(self, weights: _Array) -> _Average:
        """Posterior mean and central 95% range of ``sum_i weights[i] theta_i``, for
        nonnegative ``weights`` in the order the experiments were given."""
        w = weights[self._order]
        rows = np.flatnonzero(w > 0)
        w = w[rows]
        se2 = self._se2[rows]
        # The narrow group's posterior mean of theta_i is mu + c0 (y_i - mu) with
        # c0 = s^2 / (se2 + s^2); summed, a node's is mu * slope + base before the
        # wide group's shifts, and floor is the narrow group's variance.
        s2 = self._s**2
        iv0 = 1 / (se2 + s2[:, None])
        slope = iv0 @ (w * se2)
        base = s2 * (iv0 @ (w * self._y[rows]))
        floor = s2 * (iv0 @ (w * w * se2))
        del iv0
        n = len(self._mu)
        total, spread = np.empty(n), np.empty(n)
        score = np.zeros(len(rows))
        per = max(1, _ELEMENTS // len(rows))
        for start in range(0, n, per):
            nodes = slice(start, start + per)
            r1, jump, dv, at = self._rows(nodes, rows, w)
            dv = dv[at]
            mix = r1 * (1 - r1)
            jump2 = jump * jump
            total[nodes] = np.einsum("nk,nk->n", r1, jump)
            spread[nodes] = np.einsum("nk,nk->n", r1, dv) + np.einsum("nk,nk->n", mix, jump2)
            jump2 += dv
            jump2 *= mix
            score += self._weight[nodes] @ jump2
        total += self._mu * slope[self._column] + base[self._column]
        spread += floor[self._column]
        # Mix exactly the rows whose two parts shape the sum most; the rest enter
        # through their means and variances.
        ranked = np.argsort(-score, kind="stable")[:_EXACT_ROWS]
        exact = np.sort(ranked[score[ranked] >= _EXACT_SHARE * score.sum()])
        exact_rows, exact_w = rows[exact], w[exact]

        def spectrum(u: _Array, nodes: _Index) -> NDArray[np.complex128]:
            centre, width = total[nodes], spread[nodes]
            if not len(exact):
                return np.exp(1j * u * centre[:, None] - 0.5 * u * u * width[:, None])
            # Exact rows enter as their narrow part times a factor for the wide one.
            r1, jump, dv, at = self._rows(nodes, exact_rows, exact_w)
            centre = centre - np.einsum("nk,nk->n", r1, jump)
            width = (
                width
                - np.einsum("nk,nk->n", r1, dv[at])
                - np.einsum("nk,nk->n", r1 * (1 - r1), jump * jump)
            )
            wide = _phases(u, jump)
            wide *= np.exp(-0.5 * u * u * dv[..., None])[at]
            wide -= 1
            wide *= r1[..., None]
            wide += 1
            return np.exp(1j * u * centre[:, None] - 0.5 * u * u * width[:, None]) * np.prod(
                wide, axis=1
            )

        tail = self._spectral(
            spectrum,
            weight=self._weight,
            mean=total,
            variance=spread,
            floor=floor,
            slope=slope,
        )
        estimate = float(self._weight @ total)
        sd = sqrt(float(self._weight @ (spread + (total - estimate) ** 2)))
        reach = abs(estimate) + 8 * sd
        return _Average(
            estimate=estimate * self._scale,
            sd=sd * self._scale,
            lower=self._quantile(tail, upper=False, width=reach),
            upper=self._quantile(tail, upper=True, width=reach),
        )

    def _rows(
        self, nodes: _Index | slice, rows: _Index, w: _Array
    ) -> tuple[_Array, _Array, _Array, _Index]:
        """For ``rows`` weighted by ``w``: per node and row, the share of the wide group
        and how far its posterior mean of ``w_i theta_i`` lies from the narrow group's;
        per column and row, how far its variance does; and each node's column there."""
        columns, at = np.unique(self._column[nodes], return_inverse=True)
        se2 = self._se2[rows]
        s, b = self._s[columns, None], self._b[columns, None]
        iv0, iv1, l0, l1 = _group_terms(se2, s[:, 0], b[:, 0], self._q[columns])
        gap = w * (b * b * iv1 - s * s * iv0)
        r = self._y[rows] - self._mu[nodes, None]
        odds = (0.5 * (iv0 - iv1))[at]
        odds *= r * r
        odds += (l1 - l0)[at]
        return _expit(odds), gap[at] * r, w * gap * se2, at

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
        """Tail probabilities of the weighted mixture whose node characteristic functions
        ``spectrum`` gives, each column cut at its line's sampling frequency.

        Parts far narrower than the mixture would need more frequencies than
        ``_FREQUENCIES``; the spectrum is then tapered, which widens every part by a Normal
        with 6% of the mixture's standard deviation.
        """
        mass = float(weight.sum())
        order = np.argsort(weight, kind="stable")
        live = np.sort(order[np.cumsum(weight[order]) > _FLOOR * mass])
        if not len(live):
            return _no_mass
        w = weight[live] / mass
        centre = float(w @ mean[live])
        sd = sqrt(float(w @ (variance[live] + (mean[live] - centre) ** 2)))
        column = self._column[live]
        column_cutoff = pi / (_LINE_STEP * slope * self._tau)
        cutoff = column_cutoff[column]
        du = 2 * pi / (_PERIOD * sd)
        column_weight = np.bincount(column, w, minlength=len(self._tau))
        present = np.flatnonzero(column_weight)
        top = _top_frequency(column_weight[present], floor[present], column_cutoff[present])
        needed = max(ceil(top / du), 1)
        freq = (np.arange(min(needed, _FREQUENCIES), dtype=np.float64) + 0.5) * du
        taper = np.exp(-0.5 * (_TAPER * freq / freq[-1]) ** 2) if needed > len(freq) else 1.0
        phi = np.zeros(len(freq), dtype=np.complex128)
        per = max(1, _ELEMENTS // (len(freq) * (min(len(self._y), _EXACT_ROWS) + 1)))
        # Highest cutoffs first, so each chunk stops at the last frequency it reaches.
        by_cutoff = np.argsort(-cutoff, kind="stable")
        live, cutoff = live[by_cutoff], cutoff[by_cutoff]
        for start in range(0, len(live), per):
            used = int(np.searchsorted(freq, cutoff[start]))
            if not used:
                break
            nodes, reached = live[start : start + per], freq[:used]
            values = spectrum(reached, nodes) * (cutoff[start : start + per, None] > reached)
            phi[:used] += weight[nodes] @ (values * np.exp(-1j * reached * centre))
        phi *= taper

        def tail(x: float, *, upper: bool) -> float:
            # Beyond the reach the periodic inversion would wrap around.
            offset = min(max(x - centre, -_REACH * sd), _REACH * sd)
            body = (du / pi) * float(np.sum((np.exp(-1j * freq * offset) * phi).imag / freq))
            return 0.5 * mass + body if upper else 0.5 * mass - body

        return tail

    def _quantile(self, tail: _Tail, *, upper: bool, width: float) -> float:
        def log_tail(x: float) -> float:
            return log(max(tail(x, upper=upper), 1e-300))

        return _invert_tail(
            log_tail,
            width=width,
            scale=self._scale,
            tolerance=1e-15 * max(width, 1.0),
        )


def _top_frequency(weight: _Array, floor: _Array, cutoff: _Array) -> float:
    """Smallest frequency beyond which the columns' characteristic functions, bounded
    by their narrowest part and cut at their lines' sampling frequency, sum below the
    floor."""
    low, high = 0.0, float(cutoff.max())

    def bound(u: float) -> float:
        return float(weight @ (np.exp(-0.5 * u * u * floor) * (cutoff > u)))

    for _ in range(60):
        mid = 0.5 * (low + high)
        low, high = (mid, high) if bound(mid) > _FLOOR else (low, mid)
    return high


def _phases(t: _Array, mean: _Array) -> NDArray[np.complex128]:
    """``exp(i t mean)`` on the evenly spaced ``t``, along a new last axis, advanced by
    repeated multiplication."""
    out = np.empty((*mean.shape, len(t)), dtype=np.complex128)
    out[..., 0] = np.exp(1j * t[0] * mean)
    if len(t) > 1:
        out[..., 1:] = np.exp(1j * (t[1] - t[0]) * mean)[..., None]
    return np.cumprod(out, axis=-1, out=out)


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


def _invert_tail(
    log_tail: Callable[[float], float], *, width: float, scale: float, tolerance: float
) -> float:
    """``scale * x`` where ``log_tail(x)`` equals ``log(0.025)``, the 2.5% tail.

    ``log_tail`` is monotone in ``x``, in units of ``scale``; the bracket ``[-width, width]``
    doubles until it holds the root.
    """
    level = log(0.025)

    def difference(x: float) -> float:
        return log_tail(x) - level

    for _ in range(20):
        at_lower, at_upper = difference(-width), difference(width)
        if min(at_lower, at_upper) <= 0 <= max(at_lower, at_upper):
            root = brentq(difference, -width, width, xtol=tolerance, maxiter=1200)
            quantile = root * scale
            if isfinite(quantile) and abs(difference(root)) <= _RESIDUAL:
                return quantile
            break
        width *= 2
    raise ArithmeticError("Cannot resolve requested quantile in effect units")


def _numbers(field: str, values: Sequence[float], *, route: str, above: float = -inf) -> _Array:
    """The values as an array, each a finite number above ``above``."""
    return np.array([check_number(field, v, above=above, route=route) for v in values])


def _estimates(y: Sequence[float], se: Sequence[float]) -> tuple[_Array, _Array]:
    """The estimates and standard errors as arrays; refuses unpaired or fewer than two,
    non-finite values, and standard errors not above zero."""
    if len(y) != len(se) or len(y) < 2:
        refuse(
            "invalid_option",
            field="y",
            value=y,
            allowed="at least two estimates, each with a standard error",
            route="y=[...] and se=[...] with two or more paired values",
        )
    estimates = _numbers("y", y, route="y=[...] with one finite estimate per experiment")
    errors = _numbers(
        "se", se, above=0.0, route="se=[...] with one standard error above 0 per experiment"
    )
    return estimates, errors


def fit(y: Sequence[float], se: Sequence[float]) -> ProgramEffects:
    """Fit the programme model to the experiments' estimates and standard errors.

    Raises ArithmeticError where the experiments' errors differ too much for the model to be
    laid out.
    """
    estimates, errors = _estimates(y, se)
    scale = float(np.median(errors))
    order = np.lexsort((estimates, errors))
    post = _Joint(estimates[order] / scale, (errors[order] / scale) ** 2)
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
        _order=order,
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
