"""The programme's model of its effects, fitted on a plain grid.

Each true effect is Normal around a common mean `mu`, from a narrow group (spread `s`) or a wide
group (spread `b > s`); the wide share `p` is at most a half. The method note, section 5, has why.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import optimize, special

DROP = 12.0  # log density below its top at which the grid is cut
PASSES = 10  # narrowings of the box; five suffice unless an estimate is millions of errors off
COARSE, FINE = (13, 9, 9, 9), (24, 12, 12, 12)  # nodes for mu, s, b - s, p
ELEMENTS = 1 << 20  # nodes times experiments handled at a time
NOT_A_NUMBER = "the model's density is not a number anywhere on its grid"

Seq = Sequence[float]
Box = list[tuple[float, float]]
Maps = list[tuple[float, float] | None]  # per axis: a centre and a scale, or none
Nodes = list[np.ndarray]  # mu, s, b - s, p at each node
Trio = tuple[np.ndarray, np.ndarray, np.ndarray]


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


def fit(y: Seq, se: Seq, weights: Seq | None = None) -> ProgramEffects:
    """The model fitted to estimates `y` with standard errors `se`, and their weighted total."""
    with np.errstate(divide="ignore", invalid="ignore"):  # the log of a zero share is -inf
        return _fit(np.asarray(y, dtype=float), np.asarray(se, dtype=float), weights)


def _fit(y: np.ndarray, se: np.ndarray, weights: Seq | None) -> ProgramEffects:
    v = se * se
    use = np.zeros(len(y)) if weights is None else np.asarray(weights, dtype=float)
    a = 3.0 * float(np.median(se))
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
        density, mean, variance = _given(y, v, a, [one[at] for one in nodes])
        share[at] = weight[at] * np.exp(density - top)
        effects += share[at] @ mean
        totals[at] = mean @ use
        variances[at] = variance @ (use * use)
    mass = share.sum()
    if not 0.0 < mass < math.inf:
        raise ArithmeticError(NOT_A_NUMBER)
    effects = effects / mass
    shape = (FINE[0], -1)
    share = (share / mass).reshape(shape)
    mu, s, more, p, totals, variances = (one.reshape(shape) for one in (*nodes, totals, variances))
    outer = share.sum(axis=0)
    kept = outer > 1e-12 * outer.max()
    share, mu, totals, variances = (one[:, kept] for one in (share, mu, totals, variances))
    s, more, p = (one[0, kept] for one in (s, more, p))
    outer, b = outer[kept], s + more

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
        chance_above_zero=chance,
        next_lower=lower,
        next_upper=upper,
        effects=tuple(float(e) for e in effects),
        total=total,
        total_lower=total_lower,
        total_upper=total_upper,
    )


def _grid(box: Box, sizes: Seq, maps: Maps) -> tuple[list[np.ndarray], Nodes, np.ndarray]:
    """The nodes and weights of a box. Gauss-Legendre in t; an axis with a centre and a scale
    is centre + scale sinh(t), fine near its centre and wide far off."""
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


def _given(y: np.ndarray, v: np.ndarray, a: float, nodes: Nodes) -> Trio:
    """Each node's log density, and each effect's mean and variance there."""
    mu, s, more, p = nodes
    b = s + more
    away = y - mu[:, None]
    keeps, logs = [], []
    for spread, share in ((s, 1.0 - p), (b, p)):
        total = v + (spread * spread)[:, None]
        logs.append(np.log(share)[:, None] - 0.5 * (away * away / total + np.log(total)))
        keeps.append((spread * spread)[:, None] / total)
    both = np.logaddexp(*logs)
    density = both.sum(axis=1) - 0.5 * (mu * mu + s * s + b * b) / (a * a)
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
        blocks = [[one[i : i + per] for one in nodes] for i in range(0, len(nodes[0]), per)]
        density = np.concatenate([_given(y, v, a, block)[0] for block in blocks]).reshape(COARSE)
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


def _ends(
    weight: np.ndarray, mean: np.ndarray, sd: np.ndarray, alpha: float = 0.05
) -> tuple[float, float]:
    """The two ends of a mixture of Normals; NaN where an end cannot be bracketed."""
    weight = weight / weight.sum()
    sd = np.maximum(sd, 1e-300)
    low, high = float((mean - 9.0 * sd).min()), float((mean + 9.0 * sd).max())

    def beyond(x, level):
        return float(weight @ special.ndtr((x - mean) / sd)) - level

    try:
        return tuple(
            float(optimize.brentq(beyond, low, high, args=(level,), xtol=1e-12 * (high - low)))
            for level in (alpha / 2, 1 - alpha / 2)
        )
    except ValueError:
        return math.nan, math.nan
