"""The sums an estimate is made of: one arm's count and centred sums of one metric's columns.

Section numbers are those of docs/development/methods/plain.md.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from increment.errors import InternalError
from increment.numerics import ALIKE, leftover


def exact_sum(values: Sequence[float]) -> float:
    """The correctly rounded sum in any order; an infinity stays one, both signs give NaN."""
    try:
        return math.fsum(values)
    except ValueError:  # infinities of both signs
        return math.nan
    except OverflowError:  # a partial sum, perhaps not the sum itself
        past = [value for value in values if not math.isfinite(value)]
    if past:
        return sum(past)
    total = sum(map(Fraction, values), Fraction(0))
    try:
        return float(total)
    except OverflowError:
        return math.inf if total > 0 else -math.inf


@dataclass(frozen=True, slots=True)
class Moments:
    """One arm's count and centred sums of one metric's columns; two disjoint groups add up.

    Each sum is correctly rounded from float residuals about `ref`, so row order never shows.
    """

    # The outcome, a ratio's denominator (over clusters any metric has one: SIZE, unless it is a
    # ratio), covariates, then what a unit asked for. Each column once: look one up by its name.
    names: tuple[str, ...]
    n: int  # units, or clusters when `units` is given; a cluster's value is its units' sum
    ref: tuple[float, ...]  # the value each column is centred on, within rounding its mean
    c1: tuple[float, ...]  # sum of x - ref, by column: what rounding left, near 0
    c2: tuple[tuple[float, ...], ...]  # sums of (x - ref)(y - ref), column by column, symmetric
    c3: float | None = None  # sum of (w - ref)^3 of the second column, a denominator; else None
    successes: int | None = None  # ones in the first column, exact; None unless declared as 0/1
    units: int | None = None  # units inside the n clusters, exact; None when n counts units
    clipped: tuple[int, int] | None = None  # units raised to `floor`, cut to `cap`; None: no limit

    def __add__(self, other: "Moments") -> "Moments":
        """The moments of both groups together, centred on their joint mean."""
        if self.names != other.names:
            raise InternalError(f"cannot add moments of {self.names} and {other.names}")
        if not self.n or not other.n:
            return self if self.n else other
        n, parts, columns = self.n + other.n, (self, other), range(len(self.names))
        ref = []
        for j in columns:
            low = min(self.ref[j], other.ref[j])
            ref.append(low + exact_sum([p.n * (p.ref[j] - low) + p.c1[j] for p in parts]) / n)
        # Each part with how far its centre lies from the joint one, by column.
        moved = [(p, [p.ref[j] - ref[j] for j in columns]) for p in parts]
        c1 = [exact_sum([x for p, d in moved for x in (p.c1[j], p.n * d[j])]) for j in columns]
        c2 = [[0.0] * len(ref) for _ in ref]
        for i in columns:
            for j in range(i + 1):
                terms = [
                    x
                    for p, d in moved
                    for x in (p.c2[i][j], d[i] * p.c1[j], d[j] * p.c1[i], p.n * (d[i] * d[j]))
                ]
                c2[i][j] = c2[j][i] = exact_sum(terms)
        c3 = None
        if self.c3 is not None and other.c3 is not None:
            terms = [
                x
                for p, (_, d, *_) in moved
                for x in (p.c3, 3 * d * p.c2[1][1], 3 * d * d * p.c1[1], p.n * d * d * d)
            ]
            c3 = exact_sum(terms)
            c3 = None if math.isnan(c3) else c3  # cubes past the floats, of both signs
        clipped = None
        if self.clipped is not None and other.clipped is not None:
            clipped = self.clipped[0] + other.clipped[0], self.clipped[1] + other.clipped[1]
        return Moments(
            self.names,
            n,
            tuple(ref),
            tuple(c1),
            tuple(map(tuple, c2)),
            c3,
            _total(self.successes, other.successes),
            _total(self.units, other.units),
            clipped,
        )


def _total(one: int | None, other: int | None) -> int | None:
    """The sum of two counts, unknown when either is."""
    return None if one is None or other is None else one + other


@np.errstate(over="ignore", invalid="ignore")
def centred(
    columns: Mapping[str, np.ndarray],
    *,
    third: bool = False,
    successes: int | None = None,
    units: int | None = None,
    clipped: tuple[int, int] | None = None,
) -> Moments:
    """The moments of one group's columns, in order; `third` adds the second column's c3."""
    values = [np.asarray(column, dtype=float) for column in columns.values()]
    n = len(values[0]) if values else 0
    if any(len(column) != n for column in values):
        raise InternalError("the columns of one group differ in length")
    ref = tuple(exact_sum(column.tolist()) / n if n else 0.0 for column in values)
    residuals = [column - at for column, at in zip(values, ref, strict=True)]
    c2 = [[0.0] * len(ref) for _ in ref]
    for i, one in enumerate(residuals):
        for j in range(i + 1):
            c2[i][j] = c2[j][i] = exact_sum((one * residuals[j]).tolist())
    c3 = exact_sum((residuals[1] * residuals[1] * residuals[1]).tolist()) if third else None
    return Moments(
        tuple(columns),
        n,
        ref,
        tuple(exact_sum(column.tolist()) for column in residuals),
        tuple(map(tuple, c2)),
        None if c3 is None or math.isnan(c3) else c3,
        successes,
        units,
        clipped,
    )


def weighted(
    moments: Moments,
    name: str,
    weights: Sequence[tuple[int, float]],
    constant: float = 0.0,
    keep: Sequence[int] = (),
) -> Moments:
    """The sums of `constant + sum(weight * column)`, under `name`, and after it the columns at
    `keep`. `weights` pairs a column's place with its weight. The new column's centre and how far
    it lies from the columns' own are rounded; each sum is then exact from those held, and rounded
    once. Where `spread` leaves no variance, as where the columns cancel, the new column has none.
    """
    places, by = [j for j, _ in weights], [w for _, w in weights]
    level = [(constant,), *((w, moments.ref[j]) for j, w in weights)]
    ref = _rounded(level)
    off = _rounded([*level, (-ref,)])  # how far the constant and the refs lie from `ref`
    c1 = [(w, moments.c1[j]) for j, w in weights]
    own = [
        (a, b, moments.c2[i][j])
        for i, a in zip(places, by, strict=True)
        for j, b in zip(places, by, strict=True)
    ]
    own += [(2.0, off, *term) for term in c1] + [(float(moments.n), off, off)]
    cross = [
        _rounded([*((w, moments.c2[j][k]) for j, w in weights), (off, moments.c1[k])]) for k in keep
    ]
    total = _rounded(own)
    about = _rounded([(float(moments.n), off), *c1])
    exact = [(j, Fraction(w)) for j, w in weights]
    if moments.n > 1 and math.isfinite(total) and not spread(moments, exact):
        size = math.sqrt(moments.n)  # as `covariance` takes the means out, so that 0 is left
        total = (about / size) ** 2
        cross = [(about / size) * (moments.c1[k] / size) for k in keep]
    kept = [(cross[at], *(moments.c2[k][other] for other in keep)) for at, k in enumerate(keep)]
    return Moments(
        (name, *(moments.names[k] for k in keep)),
        moments.n,
        (ref, *(moments.ref[k] for k in keep)),
        (about, *(moments.c1[k] for k in keep)),
        ((total, *cross), *kept),
    )


def _rounded(terms: Sequence[tuple[float, ...]]) -> float:
    """The sum of the products, rounded once; past the floats, or of a NaN, as floats give it."""
    try:
        return float(sum(math.prod(map(Fraction, term)) for term in terms))
    except (ValueError, OverflowError):
        return exact_sum([math.prod(term) for term in terms])


def bernoulli(name: str, n: int, successes: int) -> Moments:
    """The moments of n zeros and ones from their exact counts (§3.3)."""
    ref = successes / n
    c1 = float(successes - n * Fraction(ref))
    c2 = float(Fraction(successes * (n - successes), n)) + (c1 / math.sqrt(n)) ** 2
    return Moments((name,), n, (ref,), (c1,), ((c2,),), successes=successes)


def mean(moments: Moments, column: int = 0) -> float:
    """A column's mean, as a float."""
    return moments.ref[column] + moments.c1[column] / moments.n


def exact_mean(moments: Moments, column: int = 0) -> Fraction:
    """A column's mean, exact in the sums held: use it wherever two means are subtracted."""
    return Fraction(moments.ref[column]) + Fraction(moments.c1[column]) / moments.n


def covariance(moments: Moments, one: int = 0, other: int = 0) -> float:
    """The sample covariance (n - 1) of two columns, or one column's variance: never negative, and
    0 where the values differ by no more than their own rounding.
    """
    size = math.sqrt(moments.n)
    left = moments.c2[one][other] - (moments.c1[one] / size) * (moments.c1[other] / size)
    left /= moments.n - 1
    if one == other and (left <= 0.0 or math.sqrt(left) <= ALIKE * abs(mean(moments, one))):
        return 0.0
    return left


def spread(moments: Moments, weights: Sequence[tuple[int, Fraction]]) -> Fraction:
    """The variance of a weighted sum of columns, exact in their covariances; 0 where all that is
    left of them is rounding (§11). `weights` pairs a column's place with its weight.
    """
    each = {j: Fraction(math.sqrt(covariance(moments, j, j))) for j, by in weights if by}
    varying = [(j, by) for j, by in weights if by and each[j]]
    total = sum(a * b * Fraction(covariance(moments, i, j)) for i, a in varying for j, b in varying)
    size = sum(abs(by) * each[j] for j, by in varying)
    level = sum(abs(by * exact_mean(moments, j)) for j, by in weights if by)
    return total if total > leftover(size, level) else Fraction(0)
