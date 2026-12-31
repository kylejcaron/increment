"""The programme's model of its effects, fitted on a plain grid.

Each true effect is Normal around a common mean `mu`, drawn from a narrow group with spread `s` or
a wide group with spread `b > s`; the wide group's share `p` is at most a half. The priors and
the reasons are in the method note, section 5.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import optimize, special

DROP = 12.0  # log density below its top at which a part of the grid is dropped
PASSES = 10  # narrowings of the box; five suffice unless an estimate is millions of errors off
COARSE, FINE = (13, 9, 9, 9), (24, 12, 12, 12)  # nodes for mu, s, b - s, p
CHUNK = 20_000  # nodes handled at a time


@dataclass(frozen=True, slots=True)
class ProgramEffects:
    """The next effect's chance above zero and ends, each effect's mean, and a weighted total."""

    chance_above_zero: float
    next_lower: float
    next_upper: float
    effects: tuple[float, ...]  # each experiment's effect, in the order given
    total: float | None = None  # with weights: the sum of weights times effects
    total_lower: float | None = None
    total_upper: float | None = None


def fit(
    y: Sequence[float], se: Sequence[float], weights: Sequence[float] | None = None
) -> ProgramEffects:
    """The model fitted to estimates `y` with standard errors `se`, and to their weighted total."""
    y, se = np.asarray(y, dtype=float), np.asarray(se, dtype=float)
    v = se * se
    use = np.zeros(len(y)) if weights is None else np.asarray(weights, dtype=float)
    a = 3.0 * float(np.median(se))
    reach = 6.0 * a + 2.0 * math.sqrt(a * float(np.ptp(y)))
    fine = float(se.min())
    box = [(min(y.min(), 0.0) - a, max(y.max(), 0.0) + a), (0.0, reach), (0.0, reach), (0.0, 0.5)]
    mu_map = (float((y / v).sum() / (1.0 / v).sum()), 1.0 / math.sqrt((1.0 / v).sum()))
    maps = [mu_map, (0.0, fine), (0.0, fine), None]
    box, maps, top = _narrow(y, v, a, box, maps)
    _, nodes, weight = _grid(box, FINE, maps)
    share, effects, totals, variances = _integrate(y, v, a, nodes, weight, top, use)
    mass = share.sum()
    if not 0.0 < mass < math.inf:
        raise ArithmeticError("the model's density is not a number anywhere on its grid")
    effects = effects / mass
    share = (share / mass).reshape(FINE[0], -1)
    mu, s, more, p = (one.reshape(FINE[0], -1) for one in nodes)
    outer = share.sum(axis=0)
    kept = outer > 1e-12 * outer.max()
    share, outer, mu = share[:, kept], outer[kept], mu[:, kept]
    s, b, p = s[0, kept], (s + more)[0, kept], p[0, kept]

    centre, loose = _over_mu(share, outer, mu, 0.0)
    parts = (
        np.concatenate([outer * (1.0 - p), outer * p]),
        np.tile(centre, 2),
        np.sqrt(np.concatenate([loose + s * s, loose + b * b])),
    )
    chance = float(parts[0] @ special.ndtr(parts[1] / parts[2]))
    lower, upper = _ends(*parts)
    if not (math.isfinite(lower) and math.isfinite(upper)):
        raise ArithmeticError("an end of the next effect is not a number")

    total = total_lower = total_upper = None
    if weights is not None:
        mean, spread = _over_mu(
            share,
            outer,
            totals.reshape(FINE[0], -1)[:, kept],
            variances.reshape(FINE[0], -1)[:, kept],
        )
        point = float(effects @ use)
        ends = _ends(outer, mean, np.sqrt(np.maximum(spread, 0.0)))
        if math.isfinite(point) and all(math.isfinite(end) for end in ends):
            total, (total_lower, total_upper) = point, ends

    return ProgramEffects(
        chance_above_zero=chance,
        next_lower=lower,
        next_upper=upper,
        effects=tuple(float(e) for e in effects),
        total=total,
        total_lower=total_lower,
        total_upper=total_upper,
    )


def _grid(box, sizes, maps):
    """The nodes of a box, flattened, with their weights.

    Gauss and Legendre's rule in t; an axis with a centre and a scale is centre + scale sinh(t),
    fine near its centre and wide far off.
    """
    axes, weights = [], []
    for (low, high), size, about in zip(box, sizes, maps, strict=True):
        centre, scale = about or (0.0, 1.0)
        ends = (low - centre) / scale, (high - centre) / scale
        ends = np.arcsinh(ends) if about else np.array(ends)
        at, weight = np.polynomial.legendre.leggauss(size)
        t = ends[0] + (ends[1] - ends[0]) * (at + 1.0) / 2.0
        axes.append(centre + scale * (np.sinh(t) if about else t))
        weights.append(weight * (np.cosh(t) if about else 1.0))
    nodes = [one.ravel() for one in np.meshgrid(*axes, indexing="ij")]
    return axes, nodes, np.prod(np.meshgrid(*weights, indexing="ij"), axis=0).ravel()


def _given(y, v, a, mu, s, more, p):
    """Each node's log density, and each effect's mean and variance there."""
    b = s + more
    away = y - mu[:, None]
    logs, keeps = [], []
    with np.errstate(divide="ignore", invalid="ignore"):
        for spread, share in ((s, 1.0 - p), (b, p)):
            total = v + (spread * spread)[:, None]
            logs.append(np.log(share)[:, None] - 0.5 * (away * away / total + np.log(total)))
            keeps.append((spread * spread)[:, None] / total)
        both = np.logaddexp(*logs)
        density = both.sum(axis=1) - 0.5 * (mu * mu + s * s + b * b) / (a * a)
        wide = np.exp(logs[1] - both)  # the chance that each effect is of the wide group
        narrow_mean, wide_mean = (mu[:, None] + keep * away for keep in keeps)
        mean = (1.0 - wide) * narrow_mean + wide * wide_mean
        square = (1.0 - wide) * (keeps[0] * v + narrow_mean**2) + wide * (
            keeps[1] * v + wide_mean**2
        )
    return density, mean, square - mean * mean


def _narrow(y, v, a, box, maps):
    """The box, narrowed around the density's top, with the map of `mu` and that top."""
    for _ in range(PASSES):
        axes, nodes, _ = _grid(box, COARSE, maps)
        density = np.concatenate(
            [
                _given(y, v, a, *(one[i : i + CHUNK] for one in nodes))[0]
                for i in range(0, len(nodes[0]), CHUNK)
            ]
        ).reshape(COARSE)
        top, old, box = density.max(), box, []
        maps = [(float(nodes[0][density.argmax()]), maps[0][1]), *maps[1:]]
        for axis, values in enumerate(axes):
            above = density.max(axis=tuple(ax for ax in range(4) if ax != axis)) >= top - DROP
            kept = np.flatnonzero(above)
            if kept.size == 0:
                raise ArithmeticError("the model's density is not a number anywhere on its grid")
            ends = [old[axis][0], *values, old[axis][1]]
            box.append((ends[kept[0]], ends[kept[-1] + 2]))
    return box, maps, top


def _integrate(y, v, a, nodes, weight, top, use):
    """Each node's share of the posterior, the effects' sums, and the total's mean and variance."""
    shares, totals, variances = [], [], []
    effects = np.zeros(len(y))
    for i in range(0, len(weight), CHUNK):
        density, mean, variance = _given(y, v, a, *(one[i : i + CHUNK] for one in nodes))
        share = weight[i : i + CHUNK] * np.exp(density - top)
        effects += share @ mean
        shares.append(share)
        totals.append(mean @ use)
        variances.append(np.maximum(variance @ (use * use), 0.0))
    return (
        np.concatenate(shares),
        effects,
        np.concatenate(totals),
        np.concatenate(variances),
    )


def _over_mu(share, outer, mean, variance):
    """The mean and variance over `mu`, at each node of the other three."""
    centre = (share * mean).sum(axis=0) / outer
    return centre, (share * (variance + mean * mean)).sum(axis=0) / outer - centre * centre


def _ends(weight, mean, sd, alpha=0.05) -> tuple[float, float]:
    """The two ends of a mixture of Normals; NaN where an end cannot be bracketed."""
    kept = weight > 1e-12 * weight.max()
    weight, mean = weight[kept] / weight[kept].sum(), mean[kept]
    sd = np.maximum(sd[kept], 1e-300)
    low, high = float((mean - 9.0 * sd).min()), float((mean + 9.0 * sd).max())

    def beyond(x, level):
        return float(weight @ special.ndtr((x - mean) / sd)) - level

    try:
        lower = optimize.brentq(beyond, low, high, args=(alpha / 2,))
        upper = optimize.brentq(beyond, low, high, args=(1 - alpha / 2,))
    except ValueError:
        return math.nan, math.nan
    return float(lower), float(upper)
