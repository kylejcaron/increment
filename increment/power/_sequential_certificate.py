"""Interval power certificates over achievable sequential schedules.

A box encloses per-look inverse arm counts, the variance-coefficient ratio
``R = A_T / A_C`` and the standardized final drift ``d = delta / sqrt(V_K)``.
Each candidate in the box runs the Gaussian information clock
``t_j = V_K / V_j`` against the mixture family's score boundary
``b(t) = sqrt((t + 1/r*)(log(1 + r* t) - 2 log alpha_b))``. Dividing each
score by its boundary makes first exit a fixed event at ``+-1`` whatever the
candidate, so every candidate's power differs from one reference law's by a
transport allowance:

* clock, at the reference drift: the Gaussian chain-rule KL divergence of
  the normalized paths, O(K) with no determinant, through Pinsker's
  inequality; or, when an increment cannot be bounded above zero, a
  common-normal coupling bounding a changed classification at any look;
* drift, at the candidate clock: the drift score is ``S_K - d ~ N(0, 1)``,
  so ``|dP/dd| <= phi(0)`` for every event and, for a symmetric either-side
  exit, ``P'(0) = 0`` with ``|P''| <= 2 phi(1)``.

The reference is a representable clock, boundary and drift whose power
comes from the certified quadrature walk; transporting from it also covers
parameter rounding at singleton candidates. Box arithmetic is exact rational
rounded outward to a precision tier after every operation, with Decimal
logarithms and exponentials widened past their correctly rounded results.
Tail inequalities bound saturated drifts without the walk. Exhausted work
ceilings or arithmetic tiers return ``_NumericalResolution``, which never
claims unattainability.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import (
    MAX_EMAX,
    MIN_EMIN,
    ROUND_CEILING,
    ROUND_FLOOR,
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    DivisionByZero,
    InvalidOperation,
    Overflow,
)
from fractions import Fraction
from itertools import pairwise
from typing import Literal

from scipy.special import ndtri as _ndtri

from increment.estimation._certified import Interval, log_interval
from increment.estimation.asymptotic_mean import mixture_r_star
from increment.power.sequential import (
    MAX_EVALUATIONS,
    MAX_WALK_LOOKS,
    NODES_MAX,
    ExitSide,
    _always_valid_z_bound,
    _certified_crossing,
    _CountSchedule,
    _CrossingEnclosure,
    _nodes_floor,
    _resolve_counts,
)

MAX_INTERVAL_BOXES = 65536
PRECISION_TIERS = (60, 120, 240)
# Bisection steps enclosing the mixture tuning root, per precision tier.
_ROOT_STEPS = 1024
# Coupling deviations z * sigma for z = 1..16.
_COUPLING_STEPS = 16
# Working digits of exponentials inside probability bounds; outward anyway.
_BOUND_DIGITS = 20
# exp(x) for x below this is bounded by its value here.
_EXP_FLOOR = Fraction(-(10**6))
_UNIT = Fraction(1, 2**53)
_PI_LOW = Fraction("3.141592653589793238462643383279502884")
_PI_HIGH = Fraction("3.141592653589793238462643383279502885")
_ONE = Interval.exact(1)
Method = Literal["kl", "coupling", "tail"]


class _PrecisionShortfall(Exception):
    """Outward rounding lost a sign that the box's exact inputs establish."""


# -- outward rational arithmetic -------------------------------------------


def _floor_bits(x: Fraction, bits: int) -> Fraction:
    """Largest dyadic rational with ``bits`` significant bits at most ``x``."""
    n, d = x.numerator, x.denominator
    if n == 0:
        return x
    shift = bits - (abs(n).bit_length() - d.bit_length())
    if shift >= 0:
        return Fraction((n << shift) // d, 1 << shift)
    return Fraction((n // (d << -shift)) << -shift)


def _ceil_bits(x: Fraction, bits: int) -> Fraction:
    return -_floor_bits(-x, bits)


def _sqrt_bound(x: Fraction, bits: int, *, upward: bool) -> Fraction:
    """Directed ``sqrt(x)`` for ``x >= 0`` from an integer square root."""
    if x <= 0:
        return Fraction(0)
    n, d = x.numerator, x.denominator
    scale = max(0, bits + 2 - (n * d).bit_length() // 2)
    radicand = (n * d) << (2 * scale)
    root = math.isqrt(radicand)
    if upward and root * root < radicand:
        root += 1
    return Fraction(root, d << scale)


@functools.lru_cache(maxsize=4096)
def _exp_bound(value: Fraction, digits: int, *, upward: bool) -> Fraction:
    """Directed ``exp(value)``: Decimal's exp is correctly rounded, so one
    neighbour beyond it is a bound; the argument conversion is directed."""
    if value < _EXP_FLOOR:
        return _exp_bound(_EXP_FLOOR, digits, upward=True) if upward else Fraction(0)
    context = Context(
        prec=digits + 5,
        rounding=ROUND_CEILING if upward else ROUND_FLOOR,
        Emin=MIN_EMIN,
        Emax=MAX_EMAX,
        traps=[InvalidOperation, DivisionByZero, Overflow],
    )
    argument = context.divide(Decimal(value.numerator), Decimal(value.denominator))
    context.rounding = ROUND_HALF_EVEN
    result = context.exp(argument)
    result = context.next_plus(result) if upward else context.next_minus(result)
    return max(Fraction(0), Fraction(result))


@dataclass(frozen=True, slots=True)
class _Ops:
    """Interval operations rounded outward to ``bits`` significant bits."""

    digits: int
    bits: int

    @staticmethod
    @functools.cache
    def at(digits: int) -> _Ops:
        return _Ops(digits, math.ceil(digits * math.log2(10.0)) + 8)

    def out(self, value: Interval) -> Interval:
        return Interval(_floor_bits(value.lo, self.bits), _ceil_bits(value.hi, self.bits))

    def add(self, x: Interval, y: Interval | Fraction | int) -> Interval:
        return self.out(x + y)

    def sub(self, x: Interval | Fraction | int, y: Interval | Fraction | int) -> Interval:
        return self.out((x if isinstance(x, Interval) else Interval.exact(x)) - y)

    def mul(self, x: Interval, y: Interval | Fraction | int) -> Interval:
        return self.out(x * y)

    def div(self, x: Interval | Fraction | int, y: Interval | Fraction | int) -> Interval:
        divisor = y if isinstance(y, Interval) else Interval.exact(y)
        if divisor.lo <= 0 <= divisor.hi:
            raise _PrecisionShortfall
        dividend = x if isinstance(x, Interval) else Interval.exact(x)
        return self.out(dividend / divisor)

    def sq(self, x: Interval) -> Interval:
        ends = (x.lo * x.lo, x.hi * x.hi)
        low = Fraction(0) if x.lo <= 0 <= x.hi else min(ends)
        return self.out(Interval(low, max(ends)))

    def sqrt(self, x: Interval | Fraction) -> Interval:
        value = x if isinstance(x, Interval) else Interval.exact(x)
        if value.lo < 0:
            raise _PrecisionShortfall
        return Interval(
            _sqrt_bound(value.lo, self.bits, upward=False),
            _sqrt_bound(value.hi, self.bits, upward=True),
        )

    def log(self, x: Interval) -> Interval:
        if x.lo <= 0:
            raise _PrecisionShortfall
        return self.out(log_interval(x, precision=self.digits))

    def exp(self, x: Interval) -> Interval:
        return self.out(
            Interval(
                _exp_bound(x.lo, self.digits, upward=False),
                _exp_bound(x.hi, self.digits, upward=True),
            )
        )

    def up(self, x: Fraction) -> Fraction:
        return _ceil_bits(x, self.bits)


def _magnitude(x: Interval) -> Fraction:
    return max(-x.lo, x.hi)


def _float_down(x: Fraction) -> float:
    value = float(x)
    return value if Fraction(value) <= x else math.nextafter(value, -math.inf)


def _float_up(x: Fraction) -> float:
    value = float(x)
    return value if Fraction(value) >= x else math.nextafter(value, math.inf)


@functools.cache
def _phi_caps() -> tuple[Fraction, Fraction]:
    """Upper bounds of ``phi(0) = 1/sqrt(2 pi)`` and ``2 phi(1)``."""
    root = _sqrt_bound(1 / (2 * _PI_LOW), 128, upward=True)
    return root, 2 * _exp_bound(Fraction(-1, 2), _BOUND_DIGITS, upward=True) * root


def _density_cap(x: Fraction) -> Fraction:
    """Upper bound of the standard normal density at any ``|z| >= x >= 0``."""
    return _exp_bound(_ceil_bits(-x * x / 2, 64), _BOUND_DIGITS, upward=True) * _phi_caps()[0]


def _tail_cap(x: Fraction) -> Fraction:
    """Upper bound of ``P(Z > x)``: one for ``x <= 0``, else the smaller of
    ``exp(-x^2/2) / 2`` and Mills' ``phi(x) / x``."""
    if x <= 0:
        return Fraction(1)
    gauss = _exp_bound(_ceil_bits(-x * x / 2, 64), _BOUND_DIGITS, upward=True)
    return min(Fraction(1), gauss / 2, gauss * _phi_caps()[0] / x)


@functools.cache
def _phi_floor() -> Fraction:
    """Lower bound of ``phi(0) = 1/sqrt(2 pi)``."""
    return _sqrt_bound(1 / (2 * _PI_HIGH), 128, upward=False)


def _tail_floor(x: Fraction) -> Fraction:
    """Lower bound of ``P(Z > x)`` for ``x >= 0``: the larger of ``1/2 - x
    phi(0)`` and Mills' ``phi(x) x / (1 + x^2)``."""
    gauss = _exp_bound(_floor_bits(-x * x / 2, 64), _BOUND_DIGITS, upward=False)
    return max(Fraction(1, 2) - x * _phi_caps()[0], gauss * _phi_floor() * x / (1 + x * x))


def _slope_cap(lower: Fraction, upper: Fraction) -> Fraction:
    """Upper bound of ``|dP/dd|`` over exit events whose probability lies in
    ``[lower, upper]``. The drift score is ``Z = S_K - d ~ N(0, 1)``, so
    ``dP/dd = E[1_A Z]``, and over events of probability ``p`` a half-space
    maximizes it: ``phi(Phi^-1(p))``, largest at one half. The quantile is
    taken from below, checked against a certified tail lower bound."""
    half = Fraction(1, 2)
    p = half if lower <= half <= upper else (upper if upper < half else lower)
    q = min(p, 1 - p)
    if q <= 0:
        return Fraction(0)
    z = Fraction(max(0.0, -float(_ndtri(max(float(q), 5e-324)))))
    for _ in range(_COUPLING_STEPS):
        if z == 0 or _tail_floor(z) >= q:
            return _density_cap(z)
        z = _floor_bits(z * Fraction(31, 32), 64)
    return _phi_caps()[0]


@functools.cache
def _coupling_tail(z: int) -> Fraction:
    """``2 exp(-z^2 / 2)``, bounding ``P(|Z| > z)``."""
    return 2 * _exp_bound(Fraction(-z * z, 2), _BOUND_DIGITS, upward=True)


# -- the boundary family -----------------------------------------------------


@dataclass(frozen=True, slots=True)
class _BoundaryFamily:
    """The mixture boundary of one decision: its raw ``alpha``, exit side and
    family-member rule, as ``_always_valid_z_bound`` builds it."""

    alpha: float
    exit_side: ExitSide
    e_value_dual: bool = False

    @property
    def boundary_alpha(self) -> float:
        return self.alpha if self.exit_side == "both" or self.e_value_dual else 2.0 * self.alpha

    def z_bound(self, t: float) -> float:
        return _always_valid_z_bound(t, self.alpha, self.exit_side, e_value_dual=self.e_value_dual)


@functools.lru_cache(maxsize=64)
def _r_star(alpha: float, digits: int) -> Interval:
    """Enclose the root of ``r - log(1 + r) = -2 log(alpha)`` by bracketed
    bisection, hulled with the binary64 tuning the walk's boundaries use."""
    ops = _Ops.at(digits)
    target = ops.mul(ops.log(Interval.exact(Fraction(alpha))), -2)

    def excess(r: Fraction) -> Interval:
        return ops.sub(ops.sub(Interval.exact(r), ops.log(Interval.exact(1 + r))), target)

    lo, hi = Fraction(0), ops.up(2 * target.hi + 2)
    while excess(hi).lo <= 0:
        hi *= 2
    for _ in range(_ROOT_STEPS):
        mid = _floor_bits((lo + hi) / 2, ops.bits)
        if not lo < mid < hi:
            break
        value = excess(mid)
        if value.hi < 0:
            lo = mid
        elif value.lo > 0:
            hi = mid
        else:
            break
    deployed = Fraction(float(mixture_r_star(Fraction(alpha))))
    return Interval(min(lo, deployed), max(hi, deployed))


def _score_bound(ops: _Ops, t: Fraction, r: Interval, log_alpha: Interval) -> Interval:
    """``b(t)`` over the tuning enclosure ``r``; ``log_alpha`` encloses
    ``log(alpha_b)``."""
    growth = ops.log(ops.add(ops.mul(r, t), 1))
    level = ops.sub(growth, ops.mul(log_alpha, 2))
    return ops.sqrt(ops.mul(ops.add(ops.div(1, r), t), level))


# -- boxes -------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _LookBox:
    """Enclosures of the resolved count schedules of one candidate set, all
    with the same number of looks.

    ``inv_t[j]`` and ``inv_c[j]`` enclose ``s / n_T,j`` and ``s / n_C,j`` for
    one positive scale ``s`` per schedule; ``gain_t[j]`` and ``gain_c[j]``
    enclose ``s (1 / n_j - 1 / n_{j+1})`` between consecutive looks.
    ``final_t`` and ``final_c`` enclose the unscaled final counts; ``costs``
    are a single schedule's enrollments.
    """

    inv_t: tuple[Interval, ...]
    inv_c: tuple[Interval, ...]
    gain_t: tuple[Interval, ...]
    gain_c: tuple[Interval, ...]
    final_t: Interval
    final_c: Interval
    costs: tuple[int, ...] | None

    @classmethod
    def _from_inverses(
        cls,
        inv_t: tuple[Interval, ...],
        inv_c: tuple[Interval, ...],
        final_t: Interval,
        final_c: Interval,
        costs: tuple[int, ...] | None,
    ) -> _LookBox:
        def gains(inverse: tuple[Interval, ...]) -> tuple[Interval, ...]:
            # Nested counts never decrease, so a gain is never negative.
            return tuple(
                Interval(max(Fraction(0), previous.lo - current.hi), previous.hi - current.lo)
                for previous, current in pairwise(inverse)
            )

        return cls(inv_t, inv_c, gains(inv_t), gains(inv_c), final_t, final_c, costs)

    @classmethod
    def from_schedule(cls, schedule: _CountSchedule) -> _LookBox:
        """One schedule's exact counts."""
        n_t, n_c = schedule.pairs[-1]
        return cls._from_inverses(
            tuple(Interval.exact(Fraction(1, pair[0])) for pair in schedule.pairs),
            tuple(Interval.exact(Fraction(1, pair[1])) for pair in schedule.pairs),
            Interval.exact(n_t),
            Interval.exact(n_c),
            schedule.costs,
        )

    @classmethod
    def from_sizes(
        cls,
        looks: int,
        first: int,
        last: int,
        arms: Callable[[int], tuple[int, int]],
        *,
        allocation: float,
        minimum: int,
    ) -> _LookBox:
        """Every schedule with final treatment size ``M`` in ``[first, last]``.

        Counts are scaled by ``M``: treatment look ``j`` has
        ``n_T,j / M in [j/K, j/K + 1/first]`` and the final one exactly one.
        ``arms`` rounds controls as ``max(minimum, ceil(fl(fl(m fl(1 - lambda))
        / lambda)))``, so with ``rho = fl(1 - lambda) / lambda`` and three
        binary64 roundings ``n_C,j / M`` lies in
        ``[max(minimum/last, rho_- j/K), max(minimum/first, rho_+ (j/K +
        1/first) + 1/first)]``. Counts never decrease in ``M``, so the
        endpoint schedules bound them too. Below ``2 K`` (or below the
        minimum at the first look) looks can coincide and each size is its
        own schedule.
        """
        if first == last:
            return cls.from_schedule(_resolve_counts(looks, first, arms))
        assert 2 * looks <= first < last and -(-first // looks) >= minimum
        low = _resolve_counts(looks, first, arms).pairs
        high = _resolve_counts(looks, last, arms).pairs
        assert len(low) == len(high) == looks
        rho = Fraction(1.0 - allocation) / Fraction(allocation)
        rho_lo, rho_hi = rho * (1 - _UNIT) ** 3, rho * (1 + _UNIT) ** 3
        step = Fraction(1, first)
        inv_t: list[Interval] = []
        inv_c: list[Interval] = []
        for j, ((t_low, c_low), (t_high, c_high)) in enumerate(zip(low, high, strict=True), 1):
            share = Fraction(j, looks)
            if j == looks:
                treated = Interval.exact(1)
                reach = share
            else:
                treated = Interval(
                    max(share, Fraction(t_low, last)), min(share + step, Fraction(t_high, first))
                )
                reach = share + step
            controls = Interval(
                max(Fraction(minimum, last), rho_lo * share, Fraction(c_low, last)),
                min(
                    max(Fraction(minimum, first), rho_hi * reach + step),
                    Fraction(c_high, first),
                ),
            )
            inv_t.append(1 / treated)
            inv_c.append(1 / controls)
        return cls._from_inverses(
            tuple(inv_t),
            tuple(inv_c),
            Interval(first, last),
            Interval(low[-1][1], high[-1][1]),
            None,
        )


@dataclass(frozen=True, slots=True)
class _CoefficientModel:
    """The planning model's per-unit log-ratio variance coefficients:
    control ``A_C = v / m0^2`` and treatment ``A_C exp(-2 theta)``, or for
    a bounded rate ``A_C (exp(-theta) - m0) / (1 - m0)``, zero at rate one.
    Arms are analyzed at ``trigger`` times their assigned counts."""

    effective_var: float
    mean: float
    bounded: bool
    trigger: float = 1.0

    @property
    def control(self) -> Fraction:
        return Fraction(self.effective_var) / Fraction(self.mean) ** 2

    def ratio(self, ops: _Ops, theta: Interval) -> Interval:
        """Enclose ``A_T / A_C`` by evaluating it on the whole interval,
        without assuming monotonicity in ``theta``."""
        if not self.bounded:
            return ops.exp(ops.mul(theta, -2))
        mean = Fraction(self.mean)
        shifted = ops.div(ops.sub(ops.exp(ops.mul(theta, -1)), mean), 1 - mean)
        return Interval(max(Fraction(0), shifted.lo), max(Fraction(0), shifted.hi))


@dataclass(frozen=True, slots=True)
class _CertificateBox:
    """Candidates whose counts lie in ``looks``, whose coefficient ratio
    ``A_T / A_C`` lies in ``ratio`` and whose standardized final drift lies
    in ``drift``; the three are enclosed independently."""

    looks: _LookBox
    ratio: Interval
    drift: Interval

    @classmethod
    def at_effects(
        cls,
        looks: _LookBox,
        model: _CoefficientModel,
        *,
        theta: tuple[float, float],
        delta: tuple[float, float],
    ) -> _CertificateBox:
        """Candidates with absolute log ratio in ``theta`` and drift
        numerator in ``delta``: ``d = delta / sqrt(V_K)`` with
        ``V_K = A_C (R / n_T,K + 1 / n_C,K) / trigger``, a rectangle."""
        ops = _Ops.at(PRECISION_TIERS[0])
        ratio = model.ratio(ops, Interval(Fraction(theta[0]), Fraction(theta[1])))
        final = ops.mul(
            ops.add(ops.div(ratio, looks.final_t), ops.div(1, looks.final_c)),
            model.control / Fraction(model.trigger),
        )
        drift = ops.div(Interval(Fraction(delta[0]), Fraction(delta[1])), ops.sqrt(final))
        return cls(looks, ratio, drift)


# -- outcomes ----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _PowerCertificate:
    """Outward binary64 bounds on the power of every candidate in a box.

    ``clock`` and ``drift`` are the transport allowances added to the
    reference enclosure (both one for ``method == "tail"``, which uses tail
    inequalities alone); ``looks`` counts the distinct statistics after
    exact merging. ``expected`` bounds the expected fraction of final
    enrollment for a single schedule. ``resolution_reason`` is the
    reference walk's, when it could not resolve; the bounds stay rigorous.
    """

    lower: float
    upper: float
    clock: float
    drift: float
    method: Method
    looks: int
    reference: _CrossingEnclosure | None
    expected: tuple[float, float] | None
    resolution_reason: str | None = None

    @property
    def transport(self) -> float:
        return min(1.0, self.clock + self.drift)


@dataclass(frozen=True, slots=True)
class _NumericalResolution:
    """No certificate within the work ceilings or arithmetic tiers: the box
    is numerically unresolved, never shown unattainable."""

    reason: str


@dataclass(slots=True)
class _CertificateWork:
    """Work ledger shared by one search. Every certified box counts; a
    reference walk is paid once and reused while its law recurs."""

    max_boxes: int = field(default_factory=lambda: MAX_INTERVAL_BOXES)
    max_evaluations: int = MAX_EVALUATIONS
    boxes: int = 0
    evaluations: int = 0
    references: dict[tuple[object, ...], _CrossingEnclosure] = field(default_factory=dict)


# -- the certificate -----------------------------------------------------------


def _kept_looks(box: _CertificateBox) -> tuple[int, ...]:
    """Looks whose information gain is not identically zero over the box.
    A dropped look repeats its predecessor's statistic and boundary, so it
    can neither stop a path nor charge a cost of its own."""
    looks = box.looks
    return (0,) + tuple(
        j
        for j, (gain_t, gain_c) in enumerate(zip(looks.gain_t, looks.gain_c, strict=True), 1)
        if gain_c.hi > 0 or (box.ratio.hi > 0 and gain_t.hi > 0)
    )


@dataclass(frozen=True, slots=True)
class _Geometry:
    """Interval clock, information gains and score boundaries at the kept
    looks; ``positive`` when every gain is bounded above zero."""

    times: tuple[Interval, ...]
    gains: tuple[Interval, ...]
    bounds: tuple[Interval, ...]
    positive: bool


def _geometry(
    ops: _Ops, box: _CertificateBox, family: _BoundaryFamily, kept: tuple[int, ...]
) -> _Geometry:
    looks, ratio = box.looks, box.ratio
    final = len(looks.inv_t) - 1

    def information(j: int) -> Interval:
        return ops.add(ops.mul(ratio, looks.inv_t[j]), looks.inv_c[j])

    def time_at(j: int, r: Fraction) -> Interval:
        numerator = ops.add(ops.mul(looks.inv_t[final], r), looks.inv_c[final])
        return ops.div(numerator, ops.add(ops.mul(looks.inv_t[j], r), looks.inv_c[j]))

    times: list[Interval] = []
    for j in kept[:-1]:
        # At fixed counts t_j is linear-fractional in R, so its values at
        # the ratio's endpoints bound it.
        low, high = time_at(j, ratio.lo), time_at(j, ratio.hi)
        times.append(
            Interval(max(Fraction(0), min(low.lo, high.lo)), min(Fraction(1), max(low.hi, high.hi)))
        )
    # Every look after the last kept one adds no information, so it is at one.
    times.append(_ONE)
    final_information = information(final)
    gains = [times[0]]
    positive = True
    for position, j in enumerate(kept[1:], 1):
        gain_t, gain_c = looks.gain_t[j - 1], looks.gain_c[j - 1]
        positive = positive and ratio.lo * gain_t.lo + gain_c.lo > 0
        factor = ops.add(ops.mul(ratio, gain_t), gain_c)
        direct = ops.mul(
            ops.div(final_information, ops.mul(information(j - 1), information(j))), factor
        )
        difference = ops.sub(times[position], times[position - 1])
        gains.append(
            Interval(max(direct.lo, difference.lo, Fraction(0)), min(direct.hi, difference.hi))
        )
    r = _r_star(family.alpha, ops.digits)
    log_alpha = ops.log(Interval.exact(Fraction(family.boundary_alpha)))
    bounds = tuple(
        Interval(_score_bound(ops, t.lo, r, log_alpha).lo, _score_bound(ops, t.hi, r, log_alpha).hi)
        for t in times
    )
    return _Geometry(tuple(times), tuple(gains), bounds, positive)


@dataclass(frozen=True, slots=True)
class _Reference:
    """A representable law: information times, z boundaries and drift."""

    times: tuple[float, ...]
    bounds: tuple[float, ...]
    drift: float


def _tie(times: list[float], position: int) -> None:
    """Give the looks sharing ``times[position - 1]`` the next look's time."""
    previous, later = times[position - 1], times[position]
    while position > 0 and times[position - 1] == previous:
        position -= 1
        times[position] = later


def _reference(geometry: _Geometry, drift: Interval, family: _BoundaryFamily) -> _Reference | None:
    """The law at the box's interval midpoints, or ``None`` when no finite
    representable law exists (an overflowing drift or boundary).

    A look whose gain can vanish, or whose gap is too small for the walk's
    node ceiling, shares the next look's time in the reference only; the
    coupling transport pays for that coalescence.
    """
    times: list[float] = []
    previous = 0.0
    for t in geometry.times[:-1]:
        previous = max(previous, min(1.0, float(t.midpoint)))
        times.append(previous)
    times.append(1.0)
    for position in range(len(times) - 1, 0, -1):
        if geometry.gains[position].lo <= 0:
            _tie(times, position)
    if times[0] <= 0.0:
        return None
    while True:
        bounds = [family.z_bound(t) for t in times]
        if not all(math.isfinite(c) for c in bounds):
            return None
        gaps = [(b - a, p) for p, (a, b) in enumerate(pairwise(times), 1) if b > a]
        if not gaps or _nodes_floor(bounds, times) <= NODES_MAX:
            break
        _tie(times, min(gaps)[1])
    try:
        center = float(drift.midpoint)
    except OverflowError:
        return None
    if not math.isfinite(center):
        return None
    return _Reference(tuple(times), tuple(bounds), center)


def _kl_clock(
    ops: _Ops,
    geometry: _Geometry,
    times0: tuple[Fraction, ...],
    bounds0: tuple[Interval, ...],
    drift0: Fraction,
) -> Fraction:
    """``sqrt(D / 2)`` for an upper bound ``D`` of the KL divergence of the
    reference normalized path from the candidate's at the reference drift.

    With ``W_j = a_j W_{j-1} + u_j + sqrt(q_j) Z_j``, ``a_j = b_{j-1} / b_j``,
    ``u_j = d0 dt_j / b_j`` and ``q_j = dt_j / b_j^2``, the chain rule gives
    ``2 D = sum_j h(q0_j / q_j) + [((a0_j - a_j) m0 + u0_j - u_j)^2 +
    (a0_j - a_j)^2 s0^2] / q_j`` with ``m0, s0^2`` the reference mean and
    variance of ``W_{j-1}``, and ``h(x) = x - 1 - log x <= (x - 1)^2 /
    (2 min(1, x))``.
    """
    total = Fraction(0)
    previous_t0 = Fraction(0)
    for i, (gain, b, t0, b0) in enumerate(
        zip(geometry.gains, geometry.bounds, times0, bounds0, strict=True)
    ):
        gain0 = t0 - previous_t0
        q = ops.div(gain, ops.sq(b))
        q0 = ops.div(gain0, ops.sq(b0))
        ratio = ops.div(q0, q)
        shape = ops.sq(ops.sub(ratio, 1)).hi / (2 * min(Fraction(1), ratio.lo))
        offset = ops.sub(ops.mul(ops.div(gain0, b0), drift0), ops.mul(ops.div(gain, b), drift0))
        if i == 0:
            conditional = ops.sq(offset)
        else:
            b_prev, b0_prev = geometry.bounds[i - 1], bounds0[i - 1]
            spread = ops.sub(ops.div(b0_prev, b0), ops.div(b_prev, b))
            mean0 = ops.mul(ops.div(previous_t0, b0_prev), drift0)
            var0 = ops.div(previous_t0, ops.sq(b0_prev))
            conditional = ops.add(
                ops.sq(ops.add(ops.mul(spread, mean0), offset)), ops.mul(ops.sq(spread), var0)
            )
        total = ops.up(total + shape + ops.div(conditional, q).hi)
        previous_t0 = t0
    # D <= total / 2 and Pinsker gives sqrt(D / 2).
    return min(Fraction(1), _sqrt_bound(total / 4, ops.bits, upward=True))


def _coupling_clock(
    ops: _Ops,
    geometry: _Geometry,
    times0: tuple[Fraction, ...],
    bounds0: tuple[Interval, ...],
    drift0: Fraction,
) -> Fraction:
    """Common-normal coupling ``W_j = mu_j + sum_{l<=j} sqrt(dt_l) Z_l / b_j``
    of the candidate and reference at the reference drift. Their difference
    at look ``j`` has mean at most ``e_j`` and standard deviation at most
    ``sigma_j``; a classification against ``+-1`` changes only when the
    reference lies within ``e_j + z sigma_j`` of a boundary or the deviation
    exceeds ``z`` standard deviations. Valid at zero increments."""
    total = Fraction(0)
    spread = Fraction(0)
    previous_t0 = Fraction(0)
    for t, gain, b, t0, b0 in zip(
        geometry.times, geometry.gains, geometry.bounds, times0, bounds0, strict=True
    ):
        root_gap = ops.sub(ops.sqrt(gain), ops.sqrt(t0 - previous_t0))
        spread = ops.up(spread + _magnitude(ops.sq(root_gap)))
        inverse_gap = ops.sub(ops.div(1, b), ops.div(1, b0))
        root0 = ops.sqrt(t0)
        sigma = ops.up(
            _sqrt_bound(spread, ops.bits, upward=True) / b.lo + root0.hi * _magnitude(inverse_gap)
        )
        mean = ops.mul(ops.div(t, b), drift0)
        mean0 = ops.mul(ops.div(t0, b0), drift0)
        offset = _magnitude(ops.sub(mean, mean0))
        sd0 = ops.div(root0, b0)
        best = Fraction(1)
        for z in range(1, _COUPLING_STEPS + 1):
            reach = offset + z * sigma
            band = Fraction(0)
            for edge in (Fraction(1), Fraction(-1)):
                gap = max(Fraction(0), edge - mean0.hi, mean0.lo - edge) - reach
                density = _density_cap(max(Fraction(0), gap) / sd0.hi)
                band += min(Fraction(1), 2 * reach * density / sd0.lo)
            best = min(best, ops.up(band + (_coupling_tail(z) if sigma > 0 else 0)))
            if sigma == 0:
                break
        total = ops.up(total + best)
        previous_t0 = t0
    return min(Fraction(1), total)


def _tail_bounds(
    ops: _Ops, geometry: _Geometry, drift: Interval, exit_side: ExitSide
) -> tuple[Fraction, Fraction]:
    """Bounds from marginal exceedances alone. ``P(W_j >= 1) = Q((b_j - d
    t_j) / sqrt(t_j))``; the union over looks bounds power above, and an
    exit at the first look (at any look, either side) bounds it below."""
    lower, upper = Fraction(0), Fraction(0)
    for i, (t, b) in enumerate(zip(geometry.times, geometry.bounds, strict=True)):
        root = ops.sqrt(t)
        shift = ops.mul(drift, t)
        rise = ops.div(ops.sub(b, shift), root)
        fall = ops.div(ops.add(b, shift), root)
        upper += _tail_cap(rise.lo)
        if exit_side == "both":
            upper += _tail_cap(fall.lo)
            lower = max(lower, 1 - _tail_cap(-rise.hi), 1 - _tail_cap(-fall.hi))
        elif i == 0:
            lower = 1 - _tail_cap(-rise.hi)
        upper = ops.up(upper)
    return lower, min(Fraction(1), upper)


def _certify_power(
    box: _CertificateBox,
    family: _BoundaryFamily,
    work: _CertificateWork,
    *,
    nodes: int | None = None,
    tight: bool = False,
    target: float | None = None,
) -> _PowerCertificate | _NumericalResolution:
    """Certify the power of every candidate in ``box``.

    The reference walk starts at ``nodes`` and refines only when ``tight``,
    as ``_certified_crossing`` does. When the tail bounds alone put the box
    below ``target``, they are returned without paying for the walk.
    Arithmetic moves to the next precision tier only when outward rounding,
    not the box, loses a needed sign.
    """
    if work.boxes >= work.max_boxes:
        return _NumericalResolution(f"interval-box budget of {work.max_boxes} exhausted")
    work.boxes += 1
    kept = _kept_looks(box)
    if len(kept) > MAX_WALK_LOOKS:
        return _NumericalResolution(
            f"planned-look limit of {MAX_WALK_LOOKS} reached; use fewer or grouped looks"
        )
    for digits in PRECISION_TIERS:
        try:
            return _certify_at(
                _Ops.at(digits), box, family, work, kept, nodes=nodes, tight=tight, target=target
            )
        except _PrecisionShortfall:
            continue
    return _NumericalResolution(
        f"outward arithmetic unresolved at {PRECISION_TIERS[-1]} decimal digits"
    )


def _certify_at(
    ops: _Ops,
    box: _CertificateBox,
    family: _BoundaryFamily,
    work: _CertificateWork,
    kept: tuple[int, ...],
    *,
    nodes: int | None,
    tight: bool,
    target: float | None = None,
) -> _PowerCertificate | _NumericalResolution:
    geometry = _geometry(ops, box, family, kept)
    tail_lower, tail_upper = _tail_bounds(ops, geometry, box.drift, family.exit_side)
    below = target is not None and _float_up(tail_upper) < target
    reference = None if below else _reference(geometry, box.drift, family)
    if reference is None:
        return _PowerCertificate(
            lower=_float_down(tail_lower),
            upper=_float_up(tail_upper),
            clock=1.0,
            drift=1.0,
            method="tail",
            looks=len(kept),
            reference=None,
            expected=None,
        )
    costs = box.looks.costs
    charged = None if costs is None else tuple(costs[j] / costs[-1] for j in kept)
    key = (reference, family.exit_side, nodes, tight, charged)
    enclosure = work.references.get(key)
    if enclosure is None:
        if work.evaluations >= work.max_evaluations:
            return _NumericalResolution(
                f"reference evaluation budget of {work.max_evaluations} exhausted"
            )
        work.evaluations += 1
        enclosure = _certified_crossing(
            reference.bounds,
            reference.times,
            reference.drift,
            family.exit_side,
            nodes,
            tight=tight,
            charged=charged,
        )
        work.references[key] = enclosure

    times0 = tuple(Fraction(t) for t in reference.times)
    bounds0 = tuple(
        ops.mul(ops.sqrt(t0), Fraction(c0)) for t0, c0 in zip(times0, reference.bounds, strict=True)
    )
    drift0 = Fraction(reference.drift)
    reference_positive = all(b > a for a, b in pairwise((Fraction(0), *times0)))
    if geometry.positive and reference_positive:
        method: Method = "kl"
        clock = _kl_clock(ops, geometry, times0, bounds0, drift0)
    else:
        method = "coupling"
        clock = _coupling_clock(ops, geometry, times0, bounds0, drift0)

    phi0, two_phi1 = _phi_caps()
    reach = max(box.drift.hi - drift0, drift0 - box.drift.lo, Fraction(0))
    size = max(_magnitude(box.drift), abs(drift0))
    universal = ops.up(reach * phi0)
    even = min(universal, ops.up(two_phi1 * reach * size))
    drift_power = even if family.exit_side == "both" else universal

    rigorous = enclosure.resolved or enclosure.cheap

    def enclose(allowance: Fraction) -> tuple[Fraction, Fraction]:
        transport = min(Fraction(1), clock + allowance)
        low = Fraction(enclosure.lower) - transport if rigorous else Fraction(0)
        high = Fraction(enclosure.upper) + transport if rigorous else Fraction(1)
        return max(Fraction(0), low, tail_lower), min(Fraction(1), high, tail_upper)

    lower, upper = enclose(drift_power)
    # Between the reference drift and a candidate's, at the candidate's clock,
    # every drift is in the box (or past its edge by ``outside``), so its power
    # lies in the box's range, which caps the slope (``_slope_cap``): contract.
    outside = max(drift0 - box.drift.hi, box.drift.lo - drift0, Fraction(0)) * phi0
    for _ in range(4):
        if lower > upper:
            break
        contracted = ops.up(reach * _slope_cap(lower - outside, upper + outside))
        if contracted >= drift_power:
            break
        drift_power = contracted
        tighter = enclose(drift_power)
        lower, upper = max(lower, tighter[0]), min(upper, tighter[1])
    if lower > upper:
        return _NumericalResolution("reference enclosure contradicts the certified tail bounds")

    expected = None
    if (
        costs is not None
        and rigorous
        and enclosure.expected_fraction is not None
        and enclosure.expected_half is not None
    ):
        # A first-exit cost lies in [C_1, C_K], so its expectation moves by
        # at most (1 - C_1 / C_K) times the transport; the drift part uses
        # the either-side exit time, which is even in drift.
        first = Fraction(costs[0], costs[-1])
        allowance = (1 - first) * min(Fraction(1), clock + even)
        center = Fraction(enclosure.expected_fraction)
        half = Fraction(enclosure.expected_half) + allowance
        expected = (
            _float_down(max(first, center - half)),
            _float_up(min(Fraction(1), center + half)),
        )
    return _PowerCertificate(
        lower=_float_down(lower),
        upper=_float_up(upper),
        clock=_float_up(clock),
        drift=_float_up(drift_power),
        method=method,
        looks=len(kept),
        reference=enclosure,
        expected=expected,
        resolution_reason=enclosure.resolution_reason,
    )
