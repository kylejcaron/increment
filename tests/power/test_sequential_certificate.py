"""Interval power certificates over achievable sequential schedules.

A certificate encloses the power of every candidate in a box of resolved
counts, variance-coefficient ratios and drifts. It is checked against an
independent outward two-look interval, the conditional-normal integral, and
the certified forward walk at points sampled inside each box.
"""

from __future__ import annotations

import math
import random
from fractions import Fraction
from itertools import pairwise

import pytest

from increment.estimation._certified import Interval
from increment.estimation.sequential import GaussianScoreMixture
from increment.power import PowerDesign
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
from increment.power._shared import compute_arms
from increment.power.sequential import _CountSchedule, _resolve_counts, _resolved_enclosure

from ._references import mixture_boundary, quad_two_look

SPEC = GaussianScoreMixture()


def _arms(allocation: float):
    design = PowerDesign(allocation=allocation)
    return lambda m: compute_arms(m, design)


def _log_vars(model: _CoefficientModel, pairs, theta: float) -> list[float]:
    """Log contrast variances of the planning model at ``theta``."""
    control = model.effective_var / model.mean**2
    if model.bounded:
        treatment = control * max(0.0, (math.exp(-theta) - model.mean) / (1.0 - model.mean))
    else:
        treatment = control * math.exp(-2.0 * theta)
    return [math.log((treatment / n_t + control / n_c) / model.trigger) for n_t, n_c in pairs]


def _certify(box: _CertificateBox, family: _BoundaryFamily) -> _PowerCertificate:
    certificate = _certify_power(box, family, _CertificateWork())
    assert isinstance(certificate, _PowerCertificate)
    assert 0.0 <= certificate.lower <= certificate.upper <= 1.0
    return certificate


def _walk(schedule: _CountSchedule, log_vars, delta: float, family: _BoundaryFamily):
    return _resolved_enclosure(SPEC, schedule, log_vars, delta, family.alpha, family.exit_side)


def _assert_encloses(certificate: _PowerCertificate, enclosure) -> None:
    """Two rigorous enclosures of one power must intersect."""
    assert certificate.lower <= enclosure.upper, (certificate, enclosure.lower, enclosure.upper)
    assert enclosure.lower <= certificate.upper, (certificate, enclosure.lower, enclosure.upper)


# Independent outward two-look interval (Decimal arithmetic, bounded normal-CDF
# series, composite Simpson with an explicit fourth-derivative remainder):
# counts (75,113) -> (150,225), baseline mean and variance 1/2, either-side
# alpha .05, log-ratio effect theta with a zero null.
_ORACLE_PAIRS = ((75, 113), (150, 225))
_ORACLE_MODEL = _CoefficientModel(effective_var=0.5, mean=0.5, bounded=False)
_ORACLE_POINT = (0.2645614762049169, 0.2645616477830343)
_ORACLE_BOX = (0.2288100182155821, 0.3003131057723691)
_BOTH = _BoundaryFamily(alpha=0.05, exit_side="both")


def _oracle_box(lo: float, hi: float) -> _CertificateBox:
    looks = _LookBox.from_schedule(_CountSchedule(_ORACLE_PAIRS))
    return _CertificateBox.at_effects(looks, _ORACLE_MODEL, theta=(lo, hi), delta=(lo, hi))


def _quad_power(theta: float) -> tuple[float, float]:
    """``(power, integration error)`` from the conditional-normal integral."""
    log_vars = _log_vars(_ORACLE_MODEL, _ORACLE_PAIRS, theta)
    times = [math.exp(log_vars[1] - log_vars[0]), 1.0]
    bounds = [mixture_boundary(t, 0.05) for t in times]
    _, both, _, error = quad_two_look(bounds, times, theta / math.sqrt(math.exp(log_vars[1])))
    return both, error + 1e-12


class TestTwoLookOracle:
    def test_point_certificate_meets_the_outward_oracle(self):
        certificate = _certify(_oracle_box(0.3, 0.3), _BOTH)
        assert certificate.lower <= _ORACLE_POINT[1]
        assert _ORACLE_POINT[0] <= certificate.upper
        power, error = _quad_power(0.3)
        assert certificate.lower - error <= power <= certificate.upper + error
        # A singleton box transports only reference rounding.
        assert certificate.upper - certificate.lower < 1e-9

    def test_interval_certificate_covers_every_effect_and_excludes_target(self):
        certificate = _certify(_oracle_box(0.29, 0.31), _BOTH)
        assert certificate.lower <= _ORACLE_BOX[1]
        assert _ORACLE_BOX[0] <= certificate.upper
        for k in range(9):
            theta = 0.29 + 0.0025 * k
            power, error = _quad_power(theta)
            assert certificate.lower - error <= power <= certificate.upper + error, theta
        # One box excludes target .31 for the whole effect interval.
        assert certificate.upper < 0.31

    def test_point_enclosures_at_the_box_ends_are_not_an_interval_certificate(self):
        # Negative control: the hull of endpoint powers misses interior
        # transport; the certificate must be wider than that hull.
        certificate = _certify(_oracle_box(0.29, 0.31), _BOTH)
        low, _ = _quad_power(0.29)
        high, _ = _quad_power(0.31)
        assert certificate.lower < low and high < certificate.upper


class TestOrdinaryClockAllowances:
    """Clock-only allowances of asymmetric ordinary schedules agree with the
    independent outward probe's same KL bound, within 25% for the choice of
    reference law."""

    @pytest.mark.parametrize(
        ("final", "allocation", "looks", "model", "center", "half", "probe"),
        [
            (12576, 0.37, 14, (0.5, 0.5, False), math.log(1.07), 0.002, 6.020e-7),
            (12576, 0.37, 14, (0.5, 0.5, False), math.log(1.07), 2e-8, 6.019e-12),
            (2000, 0.73, 14, (0.09, 0.9, True), math.log(1.035), 0.001, 6.202e-5),
            (13, 0.73, 5, (0.5, 0.5, False), 0.70, 0.01, 0.009754),
        ],
    )
    def test_clock_allowance_matches_the_probe(
        self, final, allocation, looks, model, center, half, probe
    ):
        schedule = _resolve_counts(looks, final, _arms(allocation))
        effect = (center - half, center + half)
        box = _CertificateBox.at_effects(
            _LookBox.from_schedule(schedule),
            _CoefficientModel(*model),
            theta=effect,
            delta=effect,
        )
        certificate = _certify(box, _BOTH)
        assert certificate.method == "kl"
        assert 0.8 * probe <= certificate.clock <= 1.25 * probe


# Control counts stall at looks 3 and 5, so at a zero treatment coefficient
# the information times are .4, .6, .6, 1, 1.
_STALLED = _CountSchedule(((2, 4), (3, 6), (4, 6), (5, 10), (6, 10)))


def _ratio_box(ratio: tuple[Fraction, Fraction], drift: float) -> _CertificateBox:
    return _CertificateBox(
        _LookBox.from_schedule(_STALLED), Interval(*ratio), Interval.exact(Fraction(drift))
    )


def _ratio_walk(ratio: float, drift: float, family: _BoundaryFamily):
    log_vars = [math.log(ratio / n_t + 1.0 / n_c) for n_t, n_c in _STALLED.pairs]
    delta = drift * math.sqrt(math.exp(log_vars[-1]))
    return _walk(_STALLED, log_vars, delta, family)


class TestSingularClocks:
    def test_identical_information_looks_merge_exactly(self):
        certificate = _certify(_ratio_box((Fraction(0), Fraction(0)), 2.0), _BOTH)
        assert certificate.method == "kl"
        assert certificate.looks == 3
        assert certificate.transport < 1e-12
        _assert_encloses(certificate, _ratio_walk(0.0, 2.0, _BOTH))
        assert certificate.expected is not None
        walk = _ratio_walk(0.0, 2.0, _BOTH)
        assert walk.expected_fraction is not None
        assert certificate.expected[0] <= walk.expected_fraction <= certificate.expected[1]

    @pytest.mark.slow
    def test_uncertain_increments_couple_without_a_fake_increment(self):
        coalesced = _certify(_ratio_box((Fraction(0), Fraction(0)), 2.0), _BOTH)
        allowances = []
        for exponent in (3, 6, 9):
            width = Fraction(1, 10**exponent)
            certificate = _certify(_ratio_box((Fraction(0), width), 2.0), _BOTH)
            assert certificate.method == "coupling"
            assert certificate.looks == 5
            for share in (0.0, 1.0 / 3.0, 1.0):
                _assert_encloses(certificate, _ratio_walk(share * float(width), 2.0, _BOTH))
            allowances.append(certificate.clock)
        assert allowances[0] > allowances[1] > allowances[2]
        assert allowances[2] < 1e-3
        # The narrowest box converges onto the exactly coalesced law.
        assert (
            coalesced.lower - 1e-3 < certificate.lower <= certificate.upper < coalesced.upper + 1e-3
        )

    def test_positive_increments_approaching_coalescence_stay_enclosed(self):
        widths = []
        for exponent in (2, 5, 8):
            ratio = Fraction(1, 10**exponent)
            certificate = _certify(
                _ratio_box((ratio, ratio * (1 + Fraction(1, 10**6))), 1.5), _BOTH
            )
            _assert_encloses(certificate, _ratio_walk(float(ratio), 1.5, _BOTH))
            widths.append(certificate.upper - certificate.lower)
        # Gaps too fine for the walk coalesce in the reference only, and the
        # coupling allowance vanishes with them.
        assert widths[2] < widths[1] and widths[2] < 1e-3


def _random_case(rng: random.Random):
    looks = rng.randint(1, 5)
    final = rng.randint(3, 40)
    allocation = rng.choice((0.25, 0.4, 0.5, 0.6, 0.73))
    schedule = _resolve_counts(looks, final, _arms(allocation))
    bounded = rng.random() < 0.4
    mean = rng.uniform(0.1, 0.6) if bounded else rng.uniform(0.2, 3.0)
    var = mean * (1.0 - mean) if bounded else rng.uniform(0.2, 3.0)
    model = _CoefficientModel(effective_var=var, mean=mean, bounded=bounded)
    exit_side = rng.choice(("both", "upper"))
    alpha = rng.choice((0.05, 0.01, 1e-6))
    center = rng.uniform(-0.6, 0.6)
    half = rng.choice((0.0, 1e-6, 1e-3, 0.02))
    if bounded:
        cap = -math.log(mean) - 0.05
        center = min(center, cap - half)
    return schedule, model, _BoundaryFamily(alpha=alpha, exit_side=exit_side), center, half


class TestForwardWalkContainment:
    """Pointwise Phase A walks at effects sampled inside a box lie within
    the box's certificate, for random small schedules and boxes."""

    @pytest.mark.parametrize("seed", range(6))
    def test_sampled_walks_inside_random_boxes(self, seed):
        rng = random.Random(seed)
        for _ in range(4):
            schedule, model, family, center, half = _random_case(rng)
            effect = (center - half, center + half)
            box = _CertificateBox.at_effects(
                _LookBox.from_schedule(schedule), model, theta=effect, delta=effect
            )
            certificate = _certify(box, family)
            for share in (0.0, rng.random(), 1.0):
                theta = effect[0] + share * (effect[1] - effect[0])
                walk = _walk(schedule, _log_vars(model, schedule.pairs, theta), theta, family)
                _assert_encloses(certificate, walk)
                if certificate.expected is not None and walk.expected_fraction is not None:
                    low, high = certificate.expected
                    assert low - walk.expected_half <= walk.expected_fraction
                    assert walk.expected_fraction <= high + walk.expected_half

    @pytest.mark.parametrize(
        ("alpha", "exit_side", "center"),
        [
            (0.05, "upper", 0.25),
            (0.05, "upper", -0.25),
            (1e-9, "both", 0.6),
            (1e-9, "upper", 0.6),
        ],
    )
    def test_directional_exits_and_tiny_alpha(self, alpha, exit_side, center):
        schedule = _resolve_counts(6, 120, _arms(0.4))
        model = _CoefficientModel(effective_var=1.0, mean=1.0, bounded=False)
        family = _BoundaryFamily(alpha=alpha, exit_side=exit_side)
        effect = (center - 0.005, center + 0.005)
        box = _CertificateBox.at_effects(
            _LookBox.from_schedule(schedule), model, theta=effect, delta=effect
        )
        certificate = _certify(box, family)
        assert certificate.upper - certificate.lower < 0.1
        for share in (0.0, 0.5, 1.0):
            theta = effect[0] + share * (effect[1] - effect[0])
            walk = _walk(schedule, _log_vars(model, schedule.pairs, theta), theta, family)
            _assert_encloses(certificate, walk)

    def test_directional_power_moves_at_the_null(self):
        # Directional power is not even in drift: near the null its slope is
        # about phi(c), far above the either-side curvature bound 2 phi(1) |d|.
        schedule = _resolve_counts(6, 120, _arms(0.4))
        model = _CoefficientModel(effective_var=1.0, mean=1.0, bounded=False)
        family = _BoundaryFamily(alpha=0.05, exit_side="upper")
        effect = (-0.001, 0.001)
        box = _CertificateBox.at_effects(
            _LookBox.from_schedule(schedule), model, theta=effect, delta=effect
        )
        certificate = _certify(box, family)
        for theta in (effect[0], 0.0, effect[1]):
            walk = _walk(schedule, _log_vars(model, schedule.pairs, theta), theta, family)
            _assert_encloses(certificate, walk)

    def test_low_power_drift_allowance_contracts_with_the_power_range(self):
        # Path powers lie in the box's enclosure, and an event of probability p
        # has drift slope at most phi(Phi^-1(p)), a fraction of phi(0) near .02;
        # without that, the union of marginal exceedances (.037) binds here.
        schedule = _resolve_counts(6, 120, _arms(0.4))
        model = _CoefficientModel(effective_var=1.0, mean=1.0, bounded=False)
        family = _BoundaryFamily(alpha=0.05, exit_side="upper")
        effect = (0.0, 0.04)
        box = _CertificateBox.at_effects(
            _LookBox.from_schedule(schedule), model, theta=effect, delta=effect
        )
        certificate = _certify(box, family)
        walks = [
            _walk(schedule, _log_vars(model, schedule.pairs, theta), theta, family)
            for theta in (0.0, 0.02, 0.04)
        ]
        for walk in walks:
            _assert_encloses(certificate, walk)
        universal = 0.5 * float(box.drift.hi - box.drift.lo) / math.sqrt(2.0 * math.pi)
        assert certificate.upper < max(walk.upper for walk in walks) + 0.1 * universal

    def test_bounded_rate_box_across_the_treatment_variance_peak(self):
        # Baseline rate .3: treatment rate 1/2 sits at theta = log(5/3),
        # where the raw treatment variance m1 (1 - m1) peaks.
        schedule = _resolve_counts(4, 60, _arms(0.5))
        model = _CoefficientModel(effective_var=0.21, mean=0.3, bounded=True)
        peak = math.log(0.5 / 0.3)
        effect = (peak - 0.05, peak + 0.05)
        box = _CertificateBox.at_effects(
            _LookBox.from_schedule(schedule), model, theta=effect, delta=effect
        )
        certificate = _certify(box, _BOTH)
        for share in (0.0, 0.25, 0.5, 0.75, 1.0):
            theta = effect[0] + share * (effect[1] - effect[0])
            walk = _walk(schedule, _log_vars(model, schedule.pairs, theta), theta, _BOTH)
            _assert_encloses(certificate, walk)

    def test_every_size_in_an_integer_interval(self):
        looks, allocation = 3, 0.37
        model = _CoefficientModel(effective_var=0.5, mean=0.5, bounded=False)
        theta = 0.4
        box = _CertificateBox.at_effects(
            _LookBox.from_sizes(looks, 40, 52, _arms(allocation), allocation=allocation, minimum=2),
            model,
            theta=(theta, theta),
            delta=(theta, theta),
        )
        certificate = _certify(box, _BOTH)
        assert certificate.method == "kl"
        for final in range(40, 53):
            schedule = _resolve_counts(looks, final, _arms(allocation))
            walk = _walk(schedule, _log_vars(model, schedule.pairs, theta), theta, _BOTH)
            _assert_encloses(certificate, walk)

    @pytest.mark.parametrize("looks", [3, 4])
    def test_every_size_at_a_common_drift(self, looks):
        # A fixed drift leaves only the clock to vary across sizes.
        allocation, drift = 0.37, 2.5
        box = _CertificateBox(
            _LookBox.from_sizes(looks, 40, 52, _arms(allocation), allocation=allocation, minimum=2),
            Interval.exact(1),
            Interval.exact(Fraction(drift)),
        )
        certificate = _certify(box, _BOTH)
        assert certificate.method == "kl"
        for final in range(40, 53):
            schedule = _resolve_counts(looks, final, _arms(allocation))
            log_vars = [math.log(1.0 / n_t + 1.0 / n_c) for n_t, n_c in schedule.pairs]
            delta = drift * math.sqrt(math.exp(log_vars[-1]))
            _assert_encloses(certificate, _walk(schedule, log_vars, delta, _BOTH))

    def test_size_interval_clock_is_order_one_over_its_start_not_its_length(self):
        allocation = 0.37
        model = _CoefficientModel(effective_var=0.5, mean=0.5, bounded=False)

        def clock(first: int, last: int) -> float:
            # Effects shrinking like 1/sqrt(first) keep the drift near 2.8.
            theta = math.log(1.05) * math.sqrt(10_000 / first)
            looks = _LookBox.from_sizes(
                14, first, last, _arms(allocation), allocation=allocation, minimum=2
            )
            box = _CertificateBox.at_effects(
                looks, model, theta=(theta, theta), delta=(theta, theta)
            )
            certificate = _certify(box, _BOTH)
            assert certificate.method == "kl"
            return certificate.clock

        narrow, wide = clock(10_000, 10_100), clock(10_000, 20_000)
        assert wide < 1.5 * narrow < 0.01
        assert clock(100_000, 101_000) < 0.15 * narrow


class TestSizeBoxes:
    """A size box encloses the scaled counts and gains of every schedule
    whose final treatment size lies in its integer interval."""

    @pytest.mark.parametrize(
        ("looks", "first", "last", "allocation"),
        [
            (3, 40, 52, 0.37),
            # At allocation .3 and size 369 binary64 rounding puts the final
            # control count above rho M + 1 for the exact ratio rho.
            (4, 369, 400, 0.3),
        ],
    )
    def test_every_size_lies_inside_its_size_box(self, looks, first, last, allocation):
        box = _LookBox.from_sizes(
            looks, first, last, _arms(allocation), allocation=allocation, minimum=2
        )

        def inside(value: Fraction, interval: Interval) -> bool:
            return interval.lo <= value <= interval.hi

        for final in range(first, last + 1):
            pairs = _resolve_counts(looks, final, _arms(allocation)).pairs
            assert len(pairs) == looks
            for j, (n_t, n_c) in enumerate(pairs):
                assert inside(Fraction(final, n_t), box.inv_t[j]), (final, j)
                assert inside(Fraction(final, n_c), box.inv_c[j]), (final, j)
            for j, ((t_0, c_0), (t_1, c_1)) in enumerate(pairwise(pairs)):
                assert inside(final * (Fraction(1, t_0) - Fraction(1, t_1)), box.gain_t[j])
                assert inside(final * (Fraction(1, c_0) - Fraction(1, c_1)), box.gain_c[j])
            assert inside(Fraction(final), box.final_t)
            assert inside(Fraction(pairs[-1][1]), box.final_c)


class TestWorkCeilings:
    def test_a_box_whose_tails_miss_the_target_pays_no_reference_walk(self):
        # The oracle box's union of marginal exceedances is far below .9, so
        # the tail bounds alone exclude it against that target.
        work = _CertificateWork(max_evaluations=0)
        outcome = _certify_power(_oracle_box(0.29, 0.31), _BOTH, work, target=0.9)
        assert isinstance(outcome, _PowerCertificate)
        assert outcome.upper < 0.9
        assert outcome.lower <= _ORACLE_BOX[0] and _ORACLE_BOX[1] <= outcome.upper

    def test_exhausted_paid_evaluations_are_numerical_resolution(self):
        work = _CertificateWork(max_evaluations=0)
        outcome = _certify_power(_oracle_box(0.29, 0.31), _BOTH, work)
        assert isinstance(outcome, _NumericalResolution)
        assert work.evaluations == 0

    def test_exhausted_interval_boxes_are_numerical_resolution(self):
        work = _CertificateWork(max_boxes=1)
        assert isinstance(_certify_power(_oracle_box(0.29, 0.30), _BOTH, work), _PowerCertificate)
        assert isinstance(
            _certify_power(_oracle_box(0.30, 0.31), _BOTH, work), _NumericalResolution
        )

    def test_a_repeated_reference_is_not_paid_twice(self):
        work = _CertificateWork(max_evaluations=1)
        first = _certify_power(_oracle_box(0.29, 0.31), _BOTH, work)
        again = _certify_power(_oracle_box(0.29, 0.31), _BOTH, work)
        assert isinstance(first, _PowerCertificate) and again == first
        assert work.evaluations == 1 and work.boxes == 2

    def test_more_looks_than_the_walk_admits_is_numerical_resolution(self):
        schedule = _resolve_counts(257, 2570, _arms(0.5))
        assert len(schedule.pairs) == 257
        box = _CertificateBox.at_effects(
            _LookBox.from_schedule(schedule), _ORACLE_MODEL, theta=(0.1, 0.1), delta=(0.1, 0.1)
        )
        assert isinstance(_certify_power(box, _BOTH, _CertificateWork()), _NumericalResolution)

    @pytest.mark.slow
    def test_saturated_drift_is_certified_by_tails_not_overflow(self):
        drift = Interval(Fraction(10) ** 400, Fraction(10) ** 401)
        box = _CertificateBox(_LookBox.from_schedule(_STALLED), Interval.exact(1), drift)
        certificate = _certify(box, _BOTH)
        assert certificate.method == "tail"
        assert certificate.lower > 1.0 - 1e-12
