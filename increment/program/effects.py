"""The programme's model of its effects, fitted on a plain grid.

Each true effect is Normal around a common mean `mu`, from a narrow group (spread `s`) or a wide
group (spread `b > s`); the wide share `p` is at most a half. The method note, section 4, has why.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import optimize, special

from increment import pool

DROP = 12.0  # log density below its top at which the grid is cut
PASSES = 10  # narrowings of the box; five suffice unless an estimate is millions of errors off
COARSE, FINE = (13, 9, 9, 9), (24, 12, 12, 12)  # nodes for mu, s, b - s, p
ELEMENTS = 1 << 20  # nodes times experiments handled at a time
NOT_A_NUMBER = "the model's density is not a number anywhere on its grid"

Seq = Sequence[float]
Box = list[tuple[float, float]]
Maps = list[tuple[float, float] | None]  # per axis: a centre and a scale, or none


@dataclass(frozen=True, slots=True)
class ProgramEffects:
    """The next effect's chance above zero and ends, each effect's mean, and a weighted total."""

    chance_above_zero: float
    next_lower: float
    next_upper: float
    effects: tuple[float, ...]  # in the order given
    total: float | None = None  # with weights: the sum of weights times effects
    total_lower: float | None = None
    total_upper: float | None = None


@np.errstate(divide="ignore", invalid="ignore")  # the log of a zero share is -inf
def fit(y: Seq, se: Seq, weights: Seq | None = None) -> ProgramEffects:
    """The model fitted to estimates `y` with standard errors `se`, and their weighted total."""
    y, se = np.asarray(y, dtype=float), np.asarray(se, dtype=float)
    v = se * se
    use = np.zeros(len(y)) if weights is None else np.asarray(weights, dtype=float)
    a = 3.0 * math.sqrt(float(np.median(se)) ** 2 + pool.spread_of(y, v, 0.05).tau2)
    reach = 6.0 * a + 2.0 * math.sqrt(a * float(np.ptp(y)))
    fine = float(se.min())
    box = [(min(y.min(), 0.0) - a, max(y.max(), 0.0) + a), (0.0, reach), (0.0, reach), (0.0, 0.5)]
    mu_map = (float((y / v).sum() / (1.0 / v).sum()), 1.0 / math.sqrt((1.0 / v).sum()))
    box, maps, top = _narrow(y, v, a, box, [mu_map, (0.0, fine), (0.0, fine), None])
    _, nodes, weight = _grid(box, FINE, maps)
    per = max(1, ELEMENTS // len(y))
    share, totals, variances = (np.empty(len(weight)) for _ in range(3))
    effects = np.zeros(len(y))
    for i in range(0, len(weight), per):
        at = slice(i, i + per)
        density, mean, variance = _given(y, v, a, nodes[:, at], moments=True)
        share[at] = weight[at] * np.exp(density - top)
        effects += share[at] @ mean
        totals[at] = mean @ use
        variances[at] = variance @ (use * use)
    mass = share.sum()
    if not 0.0 < mass < math.inf:
        raise ArithmeticError(NOT_A_NUMBER)
    effects = effects / mass
    every = np.stack([share / mass, *nodes, totals, variances]).reshape(7, FINE[0], -1)
    outer = every[0].sum(axis=0)
    kept = outer > 1e-12 * outer.max()
    outer = outer[kept]
    share, mu, (s, *_), (more, *_), (p, *_), totals, variances = every[:, :, kept]
    b = s + more

    centre, loose = _over_mu(share, outer, mu, 0.0)
    weight = np.concatenate([outer * (1.0 - p), outer * p])
    where = np.tile(centre, 2)
    sd = np.sqrt(np.concatenate([loose + s * s, loose + b * b]))
    chance = float(weight @ special.ndtr(where / sd))
    lower, upper = _ends(weight, where, sd)
    if not (math.isfinite(lower) and math.isfinite(upper)):
        raise ArithmeticError("an end of the next effect is not a number")

    total = total_lower = total_upper = None
    if weights is not None:
        mean, spread = _over_mu(share, outer, totals, variances)
        point = float(effects @ use)
        ends = _ends(outer, mean, np.sqrt(np.maximum(spread, 0.0)))
        if math.isfinite(point) and all(math.isfinite(end) for end in ends):
            total, (total_lower, total_upper) = point, ends

    return ProgramEffects(
        chance, lower, upper, tuple(map(float, effects)), total, total_lower, total_upper
    )


def _grid(box: Box, sizes: Seq, maps: Maps) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """The axes, nodes (rows mu, s, b - s, p) and weights of a box. Gauss-Legendre in t; an axis
    with a centre and a scale is centre + scale sinh(t), fine near its centre and wide far off."""
    axes, weights = [], []
    for (low, high), size, about in zip(box, sizes, maps, strict=True):
        centre, scale = about or (0.0, 1.0)
        ends = (low - centre) / scale, (high - centre) / scale
        ends = np.arcsinh(ends) if about else np.array(ends)
        at, weight = np.polynomial.legendre.leggauss(size)
        t = ends[0] + (ends[1] - ends[0]) * (at + 1.0) / 2.0
        axes.append(centre + scale * (np.sinh(t) if about else t))
        weights.append(weight * (np.cosh(t) if about else 1.0))
    nodes = np.stack(np.meshgrid(*axes, indexing="ij")).reshape(len(axes), -1)
    return axes, nodes, np.prod(np.meshgrid(*weights, indexing="ij"), axis=0).ravel()


def _given(
    y: np.ndarray, v: np.ndarray, a: float, nodes: np.ndarray, *, moments: bool
) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each node's log density; with `moments`, also each effect's mean and variance there."""
    mu, s, more, p = nodes
    b = s + more
    away = y - mu[:, None]
    totals = [v + (spread * spread)[:, None] for spread in (s, b)]
    logs = [
        np.log(share)[:, None] - 0.5 * (away * away / total + np.log(total))
        for share, total in zip((1.0 - p, p), totals, strict=True)
    ]
    both = np.logaddexp(*logs)
    density = both.sum(axis=1) - 0.5 * (mu * mu + s * s + b * b) / (a * a)
    if not moments:
        return density
    keeps = [
        (spread * spread)[:, None] / total for spread, total in zip((s, b), totals, strict=True)
    ]
    wide = np.exp(logs[1] - both)  # the chance that each effect is of the wide group
    narrow_mean, wide_mean = (mu[:, None] + keep * away for keep in keeps)
    mean = (1.0 - wide) * narrow_mean + wide * wide_mean
    square = (1.0 - wide) * (keeps[0] * v + narrow_mean**2) + wide * (keeps[1] * v + wide_mean**2)
    return density, mean, square - mean * mean


def _narrow(
    y: np.ndarray, v: np.ndarray, a: float, box: Box, maps: Maps
) -> tuple[Box, Maps, float]:
    """The box, narrowed around the density's top, with the map of `mu` and that top."""
    per = max(1, ELEMENTS // len(y))
    for _ in range(PASSES):
        axes, nodes, _ = _grid(box, COARSE, maps)
        blocks = [nodes[:, i : i + per] for i in range(0, nodes.shape[1], per)]
        density = np.concatenate([_given(y, v, a, one, moments=False) for one in blocks])
        density = density.reshape(COARSE)
        top = density.max()
        if not math.isfinite(top):
            raise ArithmeticError(NOT_A_NUMBER)
        old, box = box, []
        maps[0] = (float(nodes[0][density.argmax()]), maps[0][1])
        for axis, values in enumerate(axes):
            kept = np.flatnonzero(density.max(axis=tuple(set(range(4)) - {axis})) >= top - DROP)
            ends = [old[axis][0], *values, old[axis][1]]
            box.append((ends[kept[0]], ends[kept[-1] + 2]))
    return box, maps, float(top)


def _over_mu(
    share: np.ndarray, outer: np.ndarray, mean: np.ndarray, variance: np.ndarray | float
) -> tuple[np.ndarray, np.ndarray]:
    """The mean and variance over `mu`, at each node of the other three."""
    centre = (share * mean).sum(axis=0) / outer
    return centre, (share * (variance + mean * mean)).sum(axis=0) / outer - centre * centre


def _ends(weight: np.ndarray, mean: np.ndarray, sd: np.ndarray) -> tuple[float, float]:
    """The ends of 95% of a mixture of Normals; NaN where an end cannot be bracketed."""
    weight = weight / weight.sum()
    sd = np.maximum(sd, 1e-300)
    low, high = float((mean - 9.0 * sd).min()), float((mean + 9.0 * sd).max())

    def beyond(x, level):
        return float(weight @ special.ndtr((x - mean) / sd)) - level

    try:
        return tuple(
            float(optimize.brentq(beyond, low, high, args=(level,), xtol=1e-12 * (high - low)))
            for level in (0.025, 0.975)
        )
    except ValueError:
        return math.nan, math.nan
