"""Left-first sequential inverses over interval power certificates.

Both inverses return the first candidate, in search order, whose own point
enclosure reaches the target, and only once every earlier candidate is
classified: certified below the target by an interval power certificate over
a box of candidates (``_sequential_certificate``) or, for effects, inside a
recorded resolution gap. Every candidate has its own information clock, so
power need not be monotone in the size or the effect, and no candidate is
passed over on a monotonicity argument. A work ceiling or an undecidable
candidate stops the search as numerically unresolved, never as unattainable.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Protocol

from increment.power import sequential as _sequential
from increment.power._search import (
    _MDE_NUMERICAL_RESOLUTION,
    _MdeRefusal,
    _noncentrality,
    _se_from_log,
    float_from_ordinal,
    float_ordinal,
)
from increment.power._sequential_certificate import (
    _BoundaryFamily,
    _CertificateBox,
    _CertificateWork,
    _certify_power,
    _CoefficientModel,
    _LookBox,
    _NumericalResolution,
    _PowerCertificate,
)
from increment.power.sequential import (
    _FALLS_BELOW,
    _NODE_CEILING,
    _NODE_FLOOR,
    _REFUSALS,
    _SEQUENTIAL_MDE_COMPLIANCE_UNREPRESENTABLE,
    _SEQUENTIAL_MDE_DECREASE_UNREPRESENTABLE,
    _SEQUENTIAL_MDE_UNREPRESENTABLE,
    RESOLUTION_MULTIPLE,
    ExitSide,
    SequentialPlanningSpec,
    _certified_crossing,
    _cheap_enclosure,
    _CountSchedule,
    _CrossingEnclosure,
    _information_times,
    _PlannedLooks,
    _resolved_bounds,
    _resolved_enclosure,
)

if TYPE_CHECKING:
    from increment.power.core import _MdeSearch

# Units in the last place allowed for a candidate mapping step that is
# monotone only up to a faithfully rounded ``log1p``.
_MAPPING_ULPS = 4.0
# Candidate intervals spanning at most this many floats take the exact hull
# of their candidates' effects instead of a rounding allowance.
_ENUMERATED = 1024
# Effective log ratios below this have no normal float exponential.
_LOG_SMALLEST_NORMAL = math.log(sys.float_info.min)


# -- sample size -----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _SizeProblem:
    """One sequential sample-size inversion. ``looks`` nominal looks resolve
    through ``arms``, the allocation helper at ``allocation`` with at least
    ``minimum`` per arm; ``theta`` and ``delta`` are the supplied effect's
    log ratio and drift numerator. ``point`` encloses one final treatment
    size's power, refined to its declared tolerance. Sizes above ``cap`` are
    not searched."""

    looks: int
    arms: Callable[[int], tuple[int, int]]
    allocation: float
    minimum: int
    model: _CoefficientModel
    family: _BoundaryFamily
    theta: float
    delta: float
    target: float
    cap: int
    point: Callable[[int], _CrossingEnclosure]


@dataclass(frozen=True, slots=True)
class _SizeUnresolved:
    """The search stopped at ``size``, the first size it could not classify.
    ``enclosure`` is that size's resolved point enclosure when the target
    lies inside it; otherwise ``reason`` names the numerical stop."""

    size: int
    reason: str
    enclosure: tuple[float, float] | None = None


@dataclass(frozen=True, slots=True)
class _SizeBeyondCap:
    """Every size up to ``cap`` is certified below the target."""

    cap: int


@dataclass(slots=True)
class _SizeSearch:
    """Upward traversal of final treatment sizes from two.

    Sizes below ``2 K`` (where looks can coincide) are classified one by one.
    Above, an interval of sizes is excluded when one certificate over every
    schedule in it lies below the target; an interval that does not settle
    is halved, down to single sizes near the target, where the clock of a
    size interval cannot settle a close call. A settled interval doubles the
    next. A single size is the answer when its point enclosure reaches the
    target, all smaller sizes being excluded; one that is neither excluded
    nor detected stops the search, since a later size cannot be returned
    past it.
    """

    problem: _SizeProblem
    work: _CertificateWork = field(default_factory=_CertificateWork)

    def boxable(self, size: int) -> bool:
        looks = self.problem.looks
        return size >= 2 * looks and -(-size // looks) >= self.problem.minimum

    def exhausted(self) -> bool:
        """Whether a shared work ceiling, not the box, stopped a certificate."""
        work = self.work
        return work.boxes >= work.max_boxes or work.evaluations >= work.max_evaluations

    def certify(
        self, first: int, last: int, *, tight: bool = False
    ) -> _PowerCertificate | _NumericalResolution:
        problem = self.problem
        looks = _LookBox.from_sizes(
            problem.looks,
            first,
            last,
            problem.arms,
            allocation=problem.allocation,
            minimum=problem.minimum,
        )
        box = _CertificateBox.at_effects(
            looks,
            problem.model,
            theta=(problem.theta, problem.theta),
            delta=(problem.delta, problem.delta),
        )
        return _certify_power(box, problem.family, self.work, tight=tight, target=problem.target)

    def single(self, size: int) -> float | None | _SizeUnresolved:
        """``None`` when ``size`` is detected, else its margin below the
        target: from its singleton certificate, or from its own point
        enclosure, which the certificate's reference only rounds."""
        target = self.problem.target
        work = self.work
        enclosure: _CrossingEnclosure | None = None
        for tight in (False, True):
            certificate = self.certify(size, size, tight=tight)
            if isinstance(certificate, _NumericalResolution):
                return _SizeUnresolved(size, certificate.reason)
            if certificate.upper < target:
                return target - certificate.upper
            if enclosure is None:
                if work.evaluations >= work.max_evaluations:
                    return _SizeUnresolved(
                        size, f"reference evaluation budget of {work.max_evaluations} exhausted"
                    )
                work.evaluations += 1
                enclosure = self.problem.point(size)
                if enclosure.lower >= target and (enclosure.cheap or enclosure.resolved):
                    return None
                if enclosure.upper < target and (enclosure.cheap or enclosure.resolved):
                    return target - enclosure.upper
        assert enclosure is not None
        if not (enclosure.resolved and enclosure.converged and enclosure.expected_converged):
            return _SizeUnresolved(size, enclosure.resolution_reason or _NODE_CEILING)
        return _SizeUnresolved(
            size, "size enclosure straddles target", (enclosure.lower, enclosure.upper)
        )

    def solve(self) -> int | _SizeUnresolved | _SizeBeyondCap:
        problem = self.problem
        target, cap = problem.target, problem.cap
        size, width = 2, 1
        # What the last unsettled interval lacked: a single size certified
        # below the target by less than this starts no interval.
        held = 0.0
        while size <= cap:
            if width > 1 and self.boxable(size):
                last = min(size + width - 1, cap)
                certificate = self.certify(size, last)
                if isinstance(certificate, _NumericalResolution):
                    if self.exhausted():
                        return _SizeUnresolved(size, certificate.reason)
                    width //= 2
                    continue
                if certificate.upper < target:
                    size, width = last + 1, 2 * width
                else:
                    width //= 2
                    held = certificate.transport if certificate.method != "tail" else 0.0
                continue
            margin = self.single(size)
            if isinstance(margin, _SizeUnresolved):
                return margin
            if margin is None:
                return size
            size += 1
            width = 2 if margin > held else 1
        return _SizeBeyondCap(cap)


def _resolved_point(
    spec: SequentialPlanningSpec,
    schedule: _CountSchedule,
    log_vars: Sequence[float],
    *,
    model: _CoefficientModel,
    family: _BoundaryFamily,
    theta: float,
    delta: float,
) -> _CrossingEnclosure:
    """The resolved enclosure of one schedule's power and expected enrollment.

    Looks closer in information than the walk's node ceiling resolves are
    merged only while that stays within the declared point tolerance: the
    singleton certificate walks a reference law that ties them and pays the
    coupling transport back to the schedule's own law, and that allowance
    counts against the walk's convergence tests. When it exceeds them, the
    unresolved walk is returned and its point estimate refuses."""
    enclosure = _resolved_enclosure(
        spec,
        schedule,
        log_vars,
        delta,
        family.alpha,
        family.exit_side,
        e_value_dual=family.e_value_dual,
    )
    if not (enclosure.cheap and enclosure.resolution_reason == _NODE_FLOOR):
        return enclosure
    box = _CertificateBox.at_effects(
        _LookBox.from_schedule(schedule), model, theta=(theta, theta), delta=(delta, delta)
    )
    certificate = _certify_power(box, family, _CertificateWork(), tight=True)
    if not isinstance(certificate, _PowerCertificate):
        return enclosure
    reference = certificate.reference
    if (
        reference is None
        or not reference.resolved
        or certificate.expected is None
        or reference.expected_fraction is None
    ):
        return enclosure
    low, high = certificate.expected
    fraction = min(max(reference.expected_fraction, low), high)
    quadrature = reference.quadrature + certificate.transport
    expected_half = max(fraction - low, high - fraction)
    budget = _sequential.C_FP * certificate.looks * (reference.nodes + 8.0) * _sequential._EPS
    converged = quadrature <= reference.rounding + reference.sf_rel
    expected_converged = expected_half <= budget + _sequential.SF_REL
    if not (converged and expected_converged):
        return enclosure
    return replace(
        reference,
        estimate=min(max(reference.estimate, certificate.lower), certificate.upper),
        lower=certificate.lower,
        upper=certificate.upper,
        quadrature=quadrature,
        expected_fraction=fraction,
        expected_half=expected_half,
    )


# -- minimum detectable effect -------------------------------------------------------


class _Candidates(Protocol):
    """A totally ordered float candidate set searched in distance order."""

    def effect(self, x: float) -> tuple[float, float] | None:
        """``(delta, theta)``: drift numerator toward the tested side and
        absolute effective log ratio."""
        ...

    def ordinal(self, x: float) -> int: ...

    def value(self, ordinal: int) -> float: ...

    def public(self, x: float) -> float:
        """The complier-scale relative effect a refusal reports."""
        ...

    def effects(self, first: float, last: float) -> tuple[tuple[float, float], tuple[float, float]]:
        """``(theta, delta)`` ranges holding every candidate from ``first``
        to ``last``, as the candidate mapping computes them in float."""
        ...


@dataclass(frozen=True, slots=True)
class _PublicEffects:
    """Public candidates ``m``, scored at ``search``'s replayed effects."""

    search: _MdeSearch

    def effect(self, x: float) -> tuple[float, float] | None:
        point = self.search.candidate(x)
        return None if point is None else (self.search.sigma * point[0], point[1])

    def ordinal(self, x: float) -> int:
        return int(self.search.sigma) * float_ordinal(x)

    def value(self, ordinal: int) -> float:
        return float_from_ordinal(int(self.search.sigma) * ordinal)

    def public(self, x: float) -> float:
        return x

    def effects(self, first: float, last: float) -> tuple[tuple[float, float], tuple[float, float]]:
        """Every step of the candidate mapping is monotone in ``m``: binary64
        sums, products and quotients by a positive operand exactly so, and
        ``log1p`` up to one unit in the last place of its faithful result.
        The clamps send a replayed lift past the null onto the null, which
        is first in distance order, and a rate past one onto the rate-one
        boundary, which is last. So the endpoints' effects, widened by a few
        units in their last place, hold every interior candidate's. A short
        interval takes the exact hull of its candidates instead."""
        low, high = sorted((self.ordinal(first), self.ordinal(last)))
        deltas: list[float] = []
        thetas: list[float] = []
        ordinals = range(low, high + 1) if high - low <= _ENUMERATED else (low, high)
        for ordinal in ordinals:
            effect = self.effect(self.value(ordinal))
            assert effect is not None
            deltas.append(effect[0])
            thetas.append(effect[1])
        if high - low <= _ENUMERATED:
            return (min(thetas), max(thetas)), (min(deltas), max(deltas))
        rounding = _MAPPING_ULPS * math.ulp(max(map(abs, (*thetas, *deltas))))
        spread = _MAPPING_ULPS * math.ulp(max(map(abs, deltas)))
        return (
            (min(thetas) - rounding, max(thetas) + rounding),
            (min(deltas) - spread, max(deltas) + spread),
        )


@dataclass(frozen=True, slots=True)
class _FloorDistances:
    """Distances ``d`` of physical decreases past the public ``-100%``
    floor, at log ratio ``theta0 - d``; reported as ``expm1(-d) /
    compliance``."""

    theta0: float
    compliance: float

    def effect(self, x: float) -> tuple[float, float]:
        return x, self.theta0 - x

    def ordinal(self, x: float) -> int:
        return float_ordinal(x)

    def value(self, ordinal: int) -> float:
        return float_from_ordinal(ordinal)

    def public(self, x: float) -> float:
        return math.expm1(-x) / self.compliance

    def effects(self, first: float, last: float) -> tuple[tuple[float, float], tuple[float, float]]:
        slack = 2.0 * math.ulp(max(abs(self.theta0), last, abs(self.theta0 - last)))
        return (self.theta0 - last - slack, self.theta0 - first + slack), (first, last)


@dataclass(frozen=True, slots=True)
class _StraddleGap:
    """An interval of candidates whose certified power range straddles the
    target and spans at most ``RESOLUTION_MULTIPLE`` times ``half``, the
    resolved reference enclosure's half-width; none is certified detected."""

    start: float
    end: float
    lower: float
    upper: float
    half: float


@dataclass(frozen=True, slots=True)
class _SequentialMde:
    """A certified sequential minimum detectable effect.

    ``mde_relative`` is the first candidate in distance order that the
    search did not certify below the target, and its own resolved point
    enclosure reaches the target. Every candidate up to ``bracket[0]`` is
    certified below the target; every one between ``bracket[0]`` and the
    answer is too, except inside the recorded ``straddle_gaps``. ``power``
    is the enclosure's estimate; ``distance``/``theta`` locate the
    alternative.
    """

    mde_relative: float
    power: float
    enclosure: _CrossingEnclosure
    bracket: tuple[float, float]
    straddle_gaps: tuple[_StraddleGap, ...]
    distance: float
    theta: float


@dataclass(frozen=True, slots=True)
class _Scanned:
    """A scan that classified every candidate without detecting one."""

    prefix: float
    max_upper: float
    gaps: tuple[_StraddleGap, ...]


@dataclass(slots=True)
class _SequentialMdeSearch:
    """Left-first search for the first candidate whose sequential power is
    certified to reach the target, over one fixed resolved count schedule.

    Candidates are ``_MdeSearch``'s public floats, subdivided at value-space
    midpoints in distance order. Each candidate's drift, information clock
    and boundary use the alternative's own variances. An interval is
    excluded only when an interval power certificate over the effects of
    every candidate in it lies below the target. A candidate is detected
    only when the lower bound of its own resolved point enclosure reaches
    the target, and it is returned only when every earlier candidate is
    excluded or inside a resolution gap: a detected endpoint further right
    only brackets the search. An interval whose certificate straddles the
    target is subdivided while its transport dominates and refined by node
    doubling while the reference quadrature does; when neither separates
    it, it is recorded as a gap only if its whole range lies within
    ``RESOLUTION_MULTIPLE`` reference half-widths, and the search refuses
    rather than return a later root if power then falls below the gap. Work
    and node ceilings refuse as unresolved, never as unattainable.
    """

    search: _MdeSearch
    inference: SequentialPlanningSpec
    alpha_seq: float
    exit_side: ExitSide
    e_value_dual: bool
    schedule: _CountSchedule
    charged: tuple[float, ...]
    require_expected: bool
    family: _BoundaryFamily
    model: _CoefficientModel
    looks: _LookBox
    domain: _Candidates
    work: _CertificateWork = field(default_factory=_CertificateWork)
    # Node level at which this boundary family's quadrature term last had to
    # be halved below the rounding budget; later evaluations start there.
    nodes: int | None = None
    cache: dict[tuple[float, int | None], _CrossingEnclosure] = field(default_factory=dict)
    clocks: dict[float, tuple[tuple[float, ...], tuple[float, ...]]] = field(default_factory=dict)

    @classmethod
    def build(
        cls,
        looks: _PlannedLooks,
        schedule: _CountSchedule,
        search: _MdeSearch,
        *,
        alpha_seq: float,
        exit_side: ExitSide,
        e_value_dual: bool = False,
        require_expected: bool = True,
    ) -> _SequentialMdeSearch:
        baseline = search.plan.baseline
        return cls(
            search=search,
            inference=looks.spec,
            alpha_seq=alpha_seq,
            exit_side=exit_side,
            e_value_dual=e_value_dual,
            schedule=schedule,
            charged=schedule.charged,
            require_expected=require_expected,
            family=_BoundaryFamily(alpha_seq, exit_side, e_value_dual),
            model=_CoefficientModel(
                effective_var=baseline.effective_var,
                mean=baseline.mean,
                bounded=search.plan.bounded,
                trigger=baseline._analyzed_share,
            ),
            looks=_LookBox.from_schedule(schedule),
            domain=_PublicEffects(search),
        )

    # -- candidate geometry -------------------------------------------------

    @property
    def target(self) -> float:
        return self.search.target

    @property
    def evaluations(self) -> int:
        """Paid quadrature evaluations: candidate points and certificate
        references share one ceiling."""
        return self.work.evaluations

    def log_se_sq(self, theta: float) -> float:
        return self.search.plan.log_se_sq(theta)

    def se_full(self, theta: float) -> float:
        return _se_from_log(self.log_se_sq(theta))

    def clock(self, theta: float) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """``(times, boundaries)`` of the resolved counts under the
        alternative ``theta``: its arm variances set the information clock."""
        cached = self.clocks.get(theta)
        if cached is None:
            times = _information_times(self.search.plan.look_log_se_sq(self.schedule, theta))
            bounds = _resolved_bounds(
                self.inference,
                times,
                self.alpha_seq,
                self.exit_side,
                e_value_dual=self.e_value_dual,
            )
            cached = self.clocks[theta] = (times, bounds)
        return cached

    def split_ordinal(self, a: float, b: float, a_ordinal: int, b_ordinal: int) -> int:
        """Choose a value-space midpoint, falling back to ordinal space only
        when rounding leaves no interior float. Raw ordinal bisection spends
        thousands of evaluations traversing the exponent range near zero."""
        midpoint = a + 0.5 * (b - a)
        candidate = self.domain.ordinal(midpoint)
        if a_ordinal < candidate < b_ordinal:
            return candidate
        return a_ordinal + (b_ordinal - a_ordinal) // 2

    # -- certified enclosures -------------------------------------------------

    def point(self, m: float, nodes: int | None = None) -> _CrossingEnclosure:
        """Enclosure of candidate ``m``'s power. Without ``nodes`` the cheap
        bounds are tried first and returned when they already decide the
        candidate against the target; a quadrature enclosure starts at the
        node level the solve has already needed."""
        key = (m, nodes)
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        effect = self.domain.effect(m)
        assert effect is not None
        delta, theta = effect
        times, bounds = self.clock(theta)
        drift = _noncentrality(delta, self.log_se_sq(theta))
        if nodes is None:
            cheap = _cheap_enclosure(bounds, times, drift, self.exit_side)
            if cheap.upper < self.target or cheap.lower >= self.target:
                self.cache[key] = cheap
                return cheap
        self.work.evaluations += 1
        level = max(nodes or 0, self.nodes or 0) or None
        enclosure = _certified_crossing(
            bounds,
            times,
            drift,
            self.exit_side,
            level,
            tight=False,
            charged=self.charged,
        )
        self.cache[key] = enclosure
        return enclosure

    def certify_box(
        self, first: float, last: float, nodes: int | None
    ) -> _PowerCertificate | _NumericalResolution:
        """Interval power certificate over the candidates ``first..last``."""
        theta, delta = self.domain.effects(first, last)
        box = _CertificateBox.at_effects(self.looks, self.model, theta=theta, delta=delta)
        return _certify_power(box, self.family, self.work, nodes=nodes, target=self.target)

    def can_refine(self, enclosure: _CrossingEnclosure, looks: int | None = None) -> bool:
        next_nodes = 2 * enclosure.nodes
        count = len(self.charged) if looks is None else looks
        return (
            next_nodes <= _sequential.NODES_MAX
            and count * next_nodes * next_nodes <= _sequential.MAX_WALK_WORK
            and enclosure.resolution_reason is None
        )

    def quadrature_dominates(self, enclosure: _CrossingEnclosure, looks: int | None = None) -> bool:
        return self.can_refine(enclosure, looks) and (
            enclosure.quadrature > enclosure.rounding + enclosure.sf_rel
        )

    def doubled(self, enclosure: _CrossingEnclosure) -> int:
        """Remember the next feasible node level for this boundary family."""
        next_nodes = 2 * enclosure.nodes
        self.nodes = max(self.nodes or 0, next_nodes)
        return self.nodes

    def refine_point(self, m: float, enclosure: _CrossingEnclosure) -> _CrossingEnclosure:
        """Upgrade cheap bounds and refine uncertainty that straddles or lies
        within the declared answer-resolution band around the target."""
        if enclosure.cheap:
            enclosure = self.point(m, 4 * _sequential.NODES_MIN)
            if enclosure.cheap:
                return enclosure
        while self.quadrature_dominates(enclosure) and (
            enclosure.lower < self.target <= enclosure.upper
            or abs(enclosure.estimate - self.target) <= RESOLUTION_MULTIPLE * enclosure.half_width
        ):
            enclosure = self.point(m, self.doubled(enclosure))
        return enclosure

    def certify(
        self, m: float, enclosure: _CrossingEnclosure, interval: tuple[float, float]
    ) -> _CrossingEnclosure | _MdeRefusal:
        """Return a point after its power enclosure meets its tolerance.
        Cheap and quadrature lower bounds may be intersected because both are
        rigorous."""
        cheap_lower = enclosure.lower if enclosure.cheap else None
        refined = self.refine_point(m, enclosure)
        while refined.resolved and not refined.converged and self.can_refine(refined):
            refined = self.point(m, self.doubled(refined))
        if not refined.resolved or not refined.converged:
            return self.unresolved(
                interval,
                (refined.lower, refined.upper),
                refined.resolution_reason or _NODE_CEILING,
            )
        if cheap_lower is not None and cheap_lower > refined.lower:
            refined = replace(refined, lower=cheap_lower)
        return refined

    def certify_expected(
        self, m: float, enclosure: _CrossingEnclosure, interval: tuple[float, float]
    ) -> _CrossingEnclosure | _MdeRefusal:
        """Refine expected enrollment only for a returned direct-MDE answer.

        Every power enclosure is rigorous, so intersect successive bounds
        instead of discarding a stronger bound established at fewer nodes.
        """
        refined = enclosure
        while refined.resolved and not refined.expected_converged and self.can_refine(refined):
            next_enclosure = self.point(m, self.doubled(refined))
            lower = max(refined.lower, next_enclosure.lower)
            upper = min(refined.upper, next_enclosure.upper)
            # The finer estimate may fall outside the older, tighter bound;
            # the reported power must stay inside the enclosure it certifies.
            refined = replace(
                next_enclosure,
                lower=lower,
                upper=upper,
                estimate=min(max(next_enclosure.estimate, lower), upper),
            )
        if not refined.resolved or not refined.converged or not refined.expected_converged:
            return self.unresolved(
                interval,
                (refined.lower, refined.upper),
                refined.resolution_reason or _NODE_CEILING,
            )
        return refined

    @staticmethod
    def certified_lower(enclosure: _CrossingEnclosure, target: float) -> bool:
        """A lower bound counts only from cheap bounds or a resolved enclosure."""
        return enclosure.lower >= target and (enclosure.cheap or enclosure.resolved)

    # -- refusals -------------------------------------------------------------

    def unresolved(
        self,
        interval: tuple[float, float],
        enclosure: tuple[float, float] | None,
        stopping_reason: str,
    ) -> _MdeRefusal:
        public = self.domain.public
        return _MdeRefusal(
            "numerical_resolution",
            _MDE_NUMERICAL_RESOLUTION,
            {
                "target_power": self.target,
                "direction": self.search.direction,
                "unresolved_interval": (public(interval[0]), public(interval[1])),
                "power_enclosure": enclosure,
                "stopping_reason": stopping_reason,
            },
        )

    def beyond_float64(self, m_max: float) -> _MdeRefusal:
        """Every representable increase is certified below the target while
        the drift grows without bound beyond float64, so the answer exists
        but has no representation: named after the ceiling that ended the
        admissible candidates -- the compliance division when compliance
        dilutes the lift, float64 itself otherwise."""
        top = self.search.candidate(m_max)
        assert top is not None
        theta = top[1]
        compliance = self.search.compliance
        if compliance < 1.0:
            return _MdeRefusal(
                "unrepresentable",
                _SEQUENTIAL_MDE_COMPLIANCE_UNREPRESENTABLE,
                {
                    "target_power": self.target,
                    "mde_relative": math.expm1(theta),
                    "compliance": compliance,
                },
            )
        return _MdeRefusal(
            "unrepresentable",
            _SEQUENTIAL_MDE_UNREPRESENTABLE,
            {"target_power": self.target, "se": self.se_full(theta), "mde_theta": theta},
        )

    # -- the search -----------------------------------------------------------

    def finish(
        self,
        a_excl: float,
        b: float,
        enclosure: _CrossingEnclosure,
        gaps: list[_StraddleGap],
    ) -> _SequentialMde:
        effect = self.domain.effect(b)
        assert effect is not None
        delta, theta = effect
        return _SequentialMde(
            mde_relative=b,
            power=enclosure.estimate,
            enclosure=enclosure,
            bracket=(a_excl, b),
            straddle_gaps=tuple(gaps),
            distance=self.search.sigma * delta,
            theta=theta,
        )

    def resolve_lower_endpoint(
        self,
    ) -> tuple[float, _CrossingEnclosure] | _SequentialMde | _MdeRefusal:
        """Classify the first admissible candidate before interval search."""
        target = self.target
        m_min = self.search.lower_endpoint()
        if isinstance(m_min, _MdeRefusal):
            return m_min
        low = self.point(m_min)
        if low.cheap and low.upper < target:
            return m_min, low
        certified = self.certify(m_min, low, (m_min, m_min))
        if isinstance(certified, _MdeRefusal):
            return certified
        if certified.lower >= target:
            if m_min == 0.0:
                return _MdeRefusal(
                    "at_or_below_null_power",
                    _REFUSALS["power.sequential_mde.design_search_minimum"],
                    {"estimate": certified.estimate, "target": target},
                )
            if self.require_expected:
                expected = self.certify_expected(m_min, certified, (m_min, m_min))
                if isinstance(expected, _MdeRefusal):
                    return expected
                assert expected.lower >= target, (
                    "unreachable: certify_expected intersects bounds, so the lower bound cannot fall"
                )
                certified = expected
            return self.finish(m_min, m_min, certified, [])
        if certified.upper >= target:
            return self.unresolved(
                (m_min, m_min),
                (certified.lower, certified.upper),
                "lower endpoint enclosure straddles target",
            )
        return m_min, certified

    def assess_candidate(
        self,
        *,
        a_excl: float,
        b: float,
        enclosure: _CrossingEnclosure,
        adjacent: bool,
        gaps: list[_StraddleGap],
    ) -> bool | _SequentialMde | _MdeRefusal:
        """Return False when undetected, True when detected but some earlier
        candidate is still unclassified, or the terminal answer/refusal.
        ``adjacent`` means every candidate before ``b`` is classified."""
        if not self.certified_lower(enclosure, self.target):
            return False
        if not adjacent:
            return True
        certified = self.certify(b, enclosure, (a_excl, b))
        if isinstance(certified, _MdeRefusal):
            return certified
        if certified.lower < self.target:
            # Refining can widen the power allowance: no longer a certified
            # detection, so classify it like any other candidate.
            return False
        if self.require_expected:
            expected = self.certify_expected(b, certified, (a_excl, b))
            if isinstance(expected, _MdeRefusal):
                return expected
            if expected.lower < self.target:
                return False
            certified = expected
        return self.finish(a_excl, b, certified, gaps)

    def near_target(self, enclosure: _CrossingEnclosure) -> bool:
        return (
            enclosure.resolved
            and enclosure.estimate - self.target <= RESOLUTION_MULTIPLE * enclosure.half_width
        )

    def classify(
        self, first: float, last: float, interval: tuple[float, float], *, adjacent: bool
    ) -> _PowerCertificate | None | _MdeRefusal:
        """Certify the candidates ``first..last``: a certificate below the
        target, or one straddling it within the resolution band (a gap);
        ``None`` asks for subdivision. ``adjacent`` means a single candidate
        that cannot be subdivided, so an undecided one refuses."""
        target = self.target
        nodes = self.nodes
        while True:
            certificate = self.certify_box(first, last, nodes)
            if isinstance(certificate, _NumericalResolution):
                if (
                    adjacent
                    or self.work.boxes >= self.work.max_boxes
                    or (self.work.evaluations >= self.work.max_evaluations)
                ):
                    return self.unresolved(interval, None, certificate.reason)
                return None
            if certificate.upper < target:
                return certificate
            reference = certificate.reference
            span = (certificate.lower, certificate.upper)
            if reference is None or not reference.resolved:
                if not adjacent:
                    return None
                reason = certificate.resolution_reason or _NODE_CEILING
                return self.unresolved(interval, span, reason)
            half = reference.half_width
            if not adjacent and certificate.transport > half:
                return None
            if self.quadrature_dominates(reference, certificate.looks):
                nodes = self.doubled(reference)
                continue
            if (
                certificate.lower <= target
                and certificate.upper - certificate.lower <= RESOLUTION_MULTIPLE * half
            ):
                return certificate
            if not adjacent:
                return None
            reason = reference.resolution_reason or "power enclosure straddles target"
            return self.unresolved(interval, span, reason)

    def settle(
        self, frontier: _Frontier, certificate: _PowerCertificate, first: float, last: float
    ) -> _MdeRefusal | None:
        """Record ``first..last`` as excluded or, straddling, as a gap."""
        gaps = frontier.gaps
        if certificate.upper < self.target:
            if gaps and certificate.upper < gaps[-1].lower:
                return self.unresolved(
                    (frontier.prefix, last), (gaps[-1].lower, gaps[-1].upper), _FALLS_BELOW
                )
            if not gaps:
                frontier.prefix = last
            frontier.max_upper = max(frontier.max_upper, certificate.upper)
            return None
        assert certificate.reference is not None
        gaps.append(
            _StraddleGap(
                first,
                last,
                certificate.lower,
                certificate.upper,
                certificate.reference.half_width,
            )
        )
        return None

    def scan(
        self, start: int, end: int, prefix: float, max_upper: float
    ) -> _SequentialMde | _Scanned | _MdeRefusal:
        """Classify the candidates with ordinals in ``(start, end]`` left
        first; every candidate up to ``prefix`` is already excluded and
        ``max_upper`` is the largest certified upper bound so far."""
        target, domain = self.target, self.domain
        frontier = _Frontier(prefix, max_upper)
        stack = [(start, end)]
        while stack:
            a_ord, b_ord = stack.pop()
            b = domain.value(b_ord)
            interval = (frontier.prefix, b)
            if self.work.evaluations >= self.work.max_evaluations:
                return self.unresolved(interval, None, "evaluation budget exhausted")
            adjacent = b_ord - a_ord <= 1
            first = domain.value(a_ord + 1)
            point = self.point(b)
            # ``certify`` keeps a cheap lower bound that already reaches the
            # target; only an undecided point is refined here.
            if adjacent and not (point.upper < target or self.certified_lower(point, target)):
                point = self.refine_point(b, point)
            outcome = self.assess_candidate(
                a_excl=frontier.prefix,
                b=b,
                enclosure=point,
                adjacent=adjacent,
                gaps=frontier.gaps,
            )
            if outcome is True and self.near_target(point):
                # The crossing is likely at ``b``: try to classify everything
                # before it at once instead of bisecting toward it.
                last = domain.value(b_ord - 1)
                before = self.classify(first, last, interval, adjacent=False)
                if isinstance(before, _MdeRefusal):
                    return before
                if before is not None:
                    refusal = self.settle(frontier, before, first, last)
                    if refusal is not None:
                        return refusal
                    stack.append((b_ord - 1, b_ord))
                    continue
            verdict: _PowerCertificate | None | _MdeRefusal = None
            if outcome is False:
                verdict = self.classify(first, b, interval, adjacent=adjacent)
            elif outcome is not True:
                return outcome
            if isinstance(verdict, _MdeRefusal):
                return verdict
            if verdict is None:
                mid = self.split_ordinal(domain.value(a_ord), b, a_ord, b_ord)
                stack.append((mid, b_ord))
                stack.append((a_ord, mid))
                continue
            refusal = self.settle(frontier, verdict, first, b)
            if refusal is not None:
                return refusal
        return _Scanned(frontier.prefix, frontier.max_upper, tuple(frontier.gaps))

    def decrease_floor_refusal(self) -> _MdeRefusal | None:
        """Return the decrease code only after certifying a crossing past the
        public ``-100%`` floor.

        Physical decreases continue past the floor of public candidates. The
        same left-first search classifies their distances up to the last
        effective log ratio with a normal float exponential; a detection
        there means the answer exists without a public representation, and
        none means the target is genuinely unattainable.
        """
        search = self.search
        if search.sigma > 0.0 or search.compliance == 1.0:
            return None
        d_floor = min(-search.theta_floor, search.theta0 - search.theta_floor)
        d_far = search.theta0 - _LOG_SMALLEST_NORMAL
        if not d_floor < d_far:
            return None
        domain = _FloorDistances(search.theta0, search.compliance)
        beyond = replace(self, domain=domain, require_expected=False, cache={})
        scanned = beyond.scan(domain.ordinal(d_floor) - 1, domain.ordinal(d_far), d_floor, 0.0)
        if isinstance(scanned, _MdeRefusal):
            return scanned
        if isinstance(scanned, _Scanned):
            if scanned.gaps:
                return beyond.unresolved(
                    (scanned.prefix, scanned.gaps[-1].end),
                    (scanned.gaps[0].lower, scanned.gaps[0].upper),
                    "power past the public floor reaches target only within numerical accuracy",
                )
            return None
        mde_relative = domain.public(scanned.mde_relative)
        if not math.isfinite(mde_relative) or mde_relative >= -1.0:
            return None
        return _MdeRefusal(
            "unattainable",
            _SEQUENTIAL_MDE_DECREASE_UNREPRESENTABLE,
            {
                "target_power": self.target,
                "mde_relative": mde_relative,
                "compliance": search.compliance,
            },
        )

    def no_answer(
        self,
        *,
        m_max: float,
        scanned: _Scanned,
    ) -> _MdeRefusal:
        """Classify a fully searched domain with no certified candidate."""
        gaps = scanned.gaps
        if gaps:
            return self.unresolved(
                (scanned.prefix, gaps[-1].end),
                (gaps[0].lower, gaps[0].upper),
                "power reaches target only within numerical accuracy; no candidate is certified "
                "detected",
            )
        if self.search.sigma > 0.0 and not self.search.plan.bounded:
            return self.beyond_float64(m_max)
        decrease_floor = self.decrease_floor_refusal()
        if decrease_floor is not None:
            return decrease_floor
        return self.search.unattainable(scanned.max_upper, "sequential_exclusion")

    def solve(self) -> _SequentialMde | _MdeRefusal:
        lower = self.resolve_lower_endpoint()
        if not isinstance(lower, tuple):
            return lower
        m_min, low = lower
        m_max = self.search.upper_endpoint(m_min)
        # The first interval holds ``m_min`` itself, so its point
        # classification is confirmed by a certificate like every other.
        start = self.domain.ordinal(m_min) - 1
        scanned = self.scan(start, self.domain.ordinal(m_max), m_min, low.upper)
        if isinstance(scanned, _Scanned):
            return self.no_answer(m_max=m_max, scanned=scanned)
        return scanned


@dataclass(slots=True)
class _Frontier:
    """The classified prefix of a scan: candidates up to ``prefix`` are
    excluded; later ones, up to the scan's position, are excluded or inside
    ``gaps``. ``max_upper`` is the largest certified upper bound seen."""

    prefix: float
    max_upper: float
    gaps: list[_StraddleGap] = field(default_factory=list)
