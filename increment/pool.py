"""Estimates of one effect in several groups, such as segments, taken together: arrays in, numbers
out.

Every function takes the groups' estimates and their variances. Section numbers are those of
docs/development/methods/heterogeneity.md.
"""

import math
import sys
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from scipy import special

from increment.numerics import critical, narrowest_df

if TYPE_CHECKING:
    from increment.result import ResultRow

FEWEST = 3  # groups from which a pooled effect has an interval worth showing (§3)
ENOUGH = 5  # segments below which the point of I2 is mostly noise (§2)
ALIKE = 1e-8  # share of the plain variance below which the segments are equal to rounding (§3)
UNEVEN = 0.45  # a smaller arm's share of all units below which rows are weighted by units (§3)
DROP = 45.0  # log density below its top at which the spread's posterior is cut off
MOST_STEPS = 8192
ERRORS = {"lift": "log_lift_se", "diff": "diff_se"}  # the error a row keeps on each scale


class Spread(NamedTuple):
    """How far the segments' estimates lie apart."""

    q: float  # Cochran's statistic
    p_value: float
    tau2: float  # the variance of the true effects between segments
    i2: float | None  # the share of `q` that chance does not explain
    i2_lower: float | None
    i2_upper: float | None


def spread_of(y: np.ndarray, v: np.ndarray, alpha: float) -> Spread:
    """Cochran's test of equal effects, and how much they vary (§2)."""
    w, df = 1.0 / v, len(y) - 1
    total = w.sum()
    q = float((w * (y - (w * y).sum() / total) ** 2).sum())
    # 1 less the sum of squared shares, by products of pairs: no overflow and no cancellation.
    shares = np.sort(w) / total
    spare = 2.0 * float(shares[1:] @ np.cumsum(shares)[:-1])
    tau2 = max(0.0, float((q - df) / total / spare))
    i2 = max(0.0, (q - df) / q) if q else 0.0
    ends = _i2_ends(q, len(y), critical(alpha / 2.0, None))
    return Spread(q, float(special.chdtrc(df, q)), tau2, i2 if len(y) >= ENOUGH else None, *ends)


def _i2_ends(q: float, k: int, z: float) -> tuple[float | None, float | None]:
    """The ends of I2 by Higgins and Thompson (2002), from a Normal interval of ln H."""
    df = k - 1
    if k == 2:
        return None, None
    if q > k:
        error = 0.5 * (math.log(q) - math.log(df)) / (math.sqrt(2 * q) - math.sqrt(2 * df - 1))
    else:
        error = math.sqrt((1.0 - 1.0 / (3 * (k - 2) ** 2)) / (2 * (k - 2)))
    log_h = max(0.0, 0.5 * math.log(q / df)) if q else 0.0
    # 1 - 1 / H^2, with H at least 1.
    lower, upper = (-math.expm1(-2.0 * max(0.0, log_h + side * z * error)) for side in (-1, 1))
    return lower, upper


def estimate(row: "ResultRow", scale: str, se: float | None = None) -> tuple[float, float] | None:
    """A row's estimate and its variance on a scale; a lift's are those of the log ratio.

    `se` is the error to use where the caller has one, else the row's own. A row the exact test
    decided has no error, so its estimate comes from the counts.
    """
    if scale == "diff":
        point = row.diff
    elif row.log_lift_se is None and row.method == "exact":
        return _from_counts(row)
    else:
        point = None if row.lift is None or row.lift <= -1.0 else math.log1p(row.lift)
    if se is None:
        se = getattr(row, ERRORS[scale])
    if point is None or se is None or not sys.float_info.min <= se * se < math.inf:
        return None
    return point, se * se


def _from_counts(row: "ResultRow") -> tuple[float, float] | None:
    """The exact test gives no error, so that of large counts stands in for it here."""
    x_c, n_c, x_t, n_t = (
        *(row.successes_control, row.n_control),
        *(row.successes_treatment, row.n_treatment),
    )
    if not (x_c and n_c and x_t and n_t):
        return None
    log = math.fsum((math.log(x_t), -math.log(n_t), -math.log(x_c), math.log(n_c)))
    variance = math.fsum((1.0 / x_t, -1.0 / n_t, 1.0 / x_c, -1.0 / n_c))
    return (log, variance) if variance > 0.0 else None


def unit_weights(rows: Sequence[Any]) -> tuple[np.ndarray | None, bool]:
    """The rows' weights by their units, None where the arms are even, and whether every row has
    both counts; without them there are no weights (§3).
    """
    counts = [(row.n_control, row.n_treatment) for row in rows]
    if not all(n and n > 0 for pair in counts for n in pair):
        return None, False
    control, treated = np.array(counts, dtype=float).T
    sums = control.sum(), treated.sum()
    if min(sums) >= UNEVEN * sum(sums):
        return None, True
    return control * (treated / (control + treated)), True


def pooled_mean(
    y: np.ndarray,
    v: np.ndarray,
    tau2: float,
    alpha: float,
    shared: np.ndarray | None = None,
    shared_df: float | None = None,
    weights: np.ndarray | None = None,
) -> tuple[float, float, float, bool]:
    """The mean effect with its interval, and whether that had an error (§3): by Hartung and Knapp,
    or with `weights` fixed by the rows' units.

    `shared` is the error that each group has in common with the others and `v` leaves out. It is
    not estimated from the groups, so it has its own `shared_df`, or is Normal.
    """
    df, tail = len(y) - 1, alpha / 2.0
    if weights is not None:
        part = weights / weights.sum()
        mean = float(part @ y)
        se = math.sqrt(float((part * part) @ (v + tau2)))
        varies = True
    else:
        w = 1.0 / (v + tau2)
        total = w.sum()
        mean = float((w * y).sum() / total)
        part = w / total
        variance = float((w * (y - mean) ** 2).sum() / (df * total))
        varies = variance >= ALIKE / total
        se = math.sqrt(variance if varies else 1.0 / total)
    share = 0.0 if shared is None else float(part @ shared)
    more_df = math.inf if shared_df is None else shared_df
    # The groups' part keeps the t of its own few degrees of freedom, which one joint reference for
    # both would trust too much; then the two are joined as if it were Normal.
    own = critical(tail, df if varies else None) * se / critical(tail, None)
    joint = narrowest_df(own, math.inf, share, more_df, tail)
    half = critical(tail, joint) * math.hypot(own, share)
    return mean, mean - half, mean + half, varies


class Shrunk(NamedTuple):
    """The segments' effects after each has learned from the others."""

    means: np.ndarray
    variances: np.ndarray  # with the square of the shared error that each effect carries
    weights: np.ndarray  # how much of its own estimate each segment keeps
    centre: float  # the mean of the effects
    density: np.ndarray  # of another estimate of each segment, at `at`
    chance: np.ndarray  # that the segment's effect lies above `at`


def shrink(
    y: np.ndarray, v: np.ndarray, shared: np.ndarray, prior: float, at: float = 0.0
) -> Shrunk | None:
    """Morris's posterior averaged over the spread, or None where rounding spoils it (§4).

    The spread's prior is a half-Normal of scale `prior`. Its posterior is summed by the trapezoid
    rule over t, spread = c sinh(t): the density is even in t and dies at both ends, for which
    that rule is exact to rounding after few steps. `shared` is each segment's shared error; an
    effect takes the part of it that the others share.
    """
    unit = math.sqrt(v.min())
    precision = v.min() / v
    origin = y[v.argmin()]
    origin = float(origin + precision @ (y - origin) / precision.sum())
    shared = shared / unit
    y, log_v = (y - origin) / unit, np.log(v) - 2.0 * math.log(unit)
    span = float(y.max() - y.min())
    if not (span < 1e150 and log_v.max() < 690.0):
        return None  # squares of these are no floats
    log_prior = math.log(prior) - math.log(unit)
    log_scale = min(log_prior, 0.0)
    at = min(max((at - origin) / unit, -1e152), 1e152)

    def given(t: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        """The log density at each t, and the posterior's pieces for that spread."""
        with np.errstate(divide="ignore", over="ignore"):
            log_tau2 = 2.0 * (log_scale + t - math.log(2.0) + np.log(-np.expm1(-2.0 * t)))
            past_prior = np.exp(log_tau2 - 2.0 * log_prior)
        log_total = np.logaddexp(log_v, log_tau2[:, None])
        least = log_total.min(axis=1, keepdims=True)
        w = np.exp(least - log_total)
        sums = w.sum(axis=1, keepdims=True)
        w /= sums
        centre = (w @ y)[:, None]
        away = y - centre
        misfit = (w * away * away).sum(axis=1) * (sums * np.exp(-least))[:, 0]
        log_density = np.logaddexp(t, -t) - 0.5 * (
            log_total.sum(axis=1) + (np.log(sums) - least)[:, 0] + misfit + past_prior
        )
        weights = np.exp(log_tau2[:, None] - log_total)
        means = centre + weights * away
        share = weights * shared + (1.0 - weights) * (w @ shared)[:, None]
        variances = np.exp(log_tau2[:, None] - log_total + log_v) + share * share
        variances += np.exp(2.0 * (log_v - log_total) + least) / sums
        apart = np.exp(log_v) + shared * shared + variances
        density = np.exp(-0.5 * (at - means) ** 2 / apart) / np.sqrt(2.0 * math.pi * apart)
        chance = special.ndtr((means - at) / np.sqrt(variances))
        return log_density, [means, variances, weights, centre, density, chance]

    top = np.logaddexp(log_prior, math.log(span)) if span else log_prior
    low, high = _where_it_is(given, math.log(80.0) + float(top) - log_scale)
    floors = [
        1e-9 + 1e-13 * np.abs(y).max(),
        0.0,
        1e-15,
        1e-9 + 1e-13 * np.abs(y).max(),
        1e-15,
        1e-9,
    ]
    steps, last = 64, None
    while steps <= MOST_STEPS:
        log_density, parts = given(np.linspace(low, high, steps + 1))
        weight = np.exp(log_density - log_density.max())
        weight[[0, -1]] /= 2.0
        weight /= weight.sum()
        found = [weight @ part for part in parts]
        found[1] += weight @ (parts[0] - found[0]) ** 2
        if last and all(
            np.all(np.abs(new - old) <= 1e-9 * np.abs(new) + floor)
            for new, old, floor in zip(found, last, floors, strict=True)
        ):
            means, variances, weights, centre, density, chance = found
            centre = origin + unit * float(centre[0])
            means, variances = origin + unit * means, unit * unit * variances
            return Shrunk(means, variances, weights, centre, density / unit, chance)
        steps, last = 2 * steps, found
    return None


def _where_it_is(given: Callable[[np.ndarray], tuple], high: float) -> tuple[float, float]:
    """The stretch of t, from 0 to at most `high`, where the density is not negligible."""
    low = 0.0
    while True:
        t = np.linspace(low, high, 513)
        log_density = given(t)[0]
        kept = np.flatnonzero(log_density >= log_density.max() - DROP)
        ends = float(t[max(kept[0] - 1, 0)]), float(t[min(kept[-1] + 1, 512)])
        if len(kept) > 256 or ends == (low, high):
            return ends
        low, high = ends
