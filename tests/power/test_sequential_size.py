"""The sequential required sample size is the first size certified to reach the target.

Sizes are traversed upward from two per arm. A size is returned only when its own
power enclosure reaches the target and every smaller size is certified below it, so
the answer never rests on power growing with the size: on rounded, imbalanced look
schedules it need not.
"""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from increment.errors import CapabilityError, InvalidRequestError
from increment.estimation.sequential import GaussianScoreMixture
from increment.power import Baseline, PowerDesign, achieved_power, required_sample_size
from increment.power import _sequential_certificate as certificate_module
from increment.power._sequential_certificate import (
    _BoundaryFamily,
    _CoefficientModel,
    _PowerCertificate,
)
from increment.power._sequential_inverse import _SizeProblem, _SizeSearch
from increment.power._shared import compute_arms
from increment.power.sequential import _resolve_counts, _resolved_enclosure

from ._procedures import make_procedure

# Allocation .1, two looks, unit mean and variance at effective lift -.9
# (A_T = 100, A_C = 1), effect .05 from this null: independent two-look
# powers (handoff-P14) first reach .0041 at M = 4, fall at M = 5, rise at 6.
WITNESS_NULL = -0.9048770575499286
WITNESS_POWERS = {
    3: 0.004015574099388,
    4: 0.004106769168647,
    5: 0.004087571669671,
    6: 0.004107538392902,
}
WITNESS_DESIGN = PowerDesign(power=0.0041, allocation=0.1)
UNIT = Baseline(mean=1.0, var=1.0)
HALF = Baseline(mean=0.5, var=0.5)


def _witness_procedure():
    return make_procedure(
        inference=GaussianScoreMixture(), null_lift=WITNESS_NULL, population="assigned"
    )


def _forward_enclosure(size, *, allocation, looks, lift, null, baseline, exit_side):
    """Resolved forward enclosure at final treatment size ``size``, from
    variance coefficients formed here: ``A_C = var / mean^2`` and ``A_T = A_C
    exp(-2 theta)`` at the effective log ratio ``theta``, whose distance from
    the null is the drift numerator."""
    design = PowerDesign(allocation=allocation)
    schedule = _resolve_counts(looks, size, lambda m: compute_arms(m, design))
    theta = math.log1p(lift)
    control = baseline.var / baseline.mean**2
    treatment = control * math.exp(-2.0 * theta)
    log_vars = [math.log(treatment / n_t + control / n_c) for n_t, n_c in schedule.pairs]
    delta = theta - math.log1p(null)
    return _resolved_enclosure(GaussianScoreMixture(), schedule, log_vars, delta, 0.05, exit_side)


def _forward_power(size, **case) -> float:
    return _forward_enclosure(size, **case).estimate


class TestNonmonotoneWitness:
    def test_the_first_size_reaching_the_target_is_returned(self):
        for size, power in WITNESS_POWERS.items():
            forward = _forward_power(
                size,
                allocation=0.1,
                looks=2,
                lift=-0.9,
                null=WITNESS_NULL,
                baseline=UNIT,
                exit_side="both",
            )
            assert forward == pytest.approx(power, abs=1e-14)
        sized = required_sample_size(
            -0.9, UNIT, _witness_procedure(), WITNESS_DESIGN, planned_looks=2
        )
        assert sized.n_per_arm == 4
        assert sized.power == pytest.approx(WITNESS_POWERS[4], abs=1e-14)


class TestAsymmetricFirstCrossing:
    """The first size against an exhaustive forward enumeration of every size."""

    @pytest.mark.parametrize(
        ("allocation", "looks", "alternative", "lift"),
        [
            pytest.param(0.3, 3, "two-sided", 0.5, id="allocation-.3-k3"),
            pytest.param(0.73, 4, "greater", 0.6, id="allocation-.73-k4-greater"),
        ],
    )
    def test_matches_the_enumerated_first_crossing(self, allocation, looks, alternative, lift):
        procedure = make_procedure(
            inference=GaussianScoreMixture(), alternative=alternative, population="assigned"
        )
        design = PowerDesign(power=0.8, allocation=allocation)
        sized = required_sample_size(lift, HALF, procedure, design, planned_looks=looks)
        exit_side = "both" if alternative == "two-sided" else "upper"
        first = next(
            size
            for size in range(2, sized.n_per_arm + 1)
            if _forward_power(
                size,
                allocation=allocation,
                looks=looks,
                lift=lift,
                null=0.0,
                baseline=HALF,
                exit_side=exit_side,
            )
            >= 0.8
        )
        assert sized.n_per_arm == first


class TestSingleSizeClassification:
    def test_a_size_whose_own_enclosure_misses_the_target_is_excluded(self):
        # A single size's certificate adds its reference's rounding to the
        # walk, so it can reach a target that the size's own resolved
        # enclosure lies below: that size is excluded, not refused.
        design = PowerDesign(allocation=0.1)
        theta = math.log1p(-0.9)

        def search(target, point):
            return _SizeSearch(
                _SizeProblem(
                    looks=2,
                    arms=lambda m: compute_arms(m, design),
                    allocation=0.1,
                    minimum=2,
                    model=_CoefficientModel(effective_var=1.0, mean=1.0, bounded=False),
                    family=_BoundaryFamily(alpha=0.05, exit_side="both"),
                    theta=theta,
                    delta=theta - math.log1p(WITNESS_NULL),
                    target=target,
                    cap=64,
                    point=point,
                )
            )

        enclosure = _forward_enclosure(
            3,
            allocation=0.1,
            looks=2,
            lift=-0.9,
            null=WITNESS_NULL,
            baseline=UNIT,
            exit_side="both",
        )
        probe = search(0.0, lambda size: enclosure)
        certificates = [probe.certify(3, 3, tight=tight) for tight in (False, True)]
        assert all(isinstance(c, _PowerCertificate) for c in certificates)
        target = min(c.upper for c in certificates if isinstance(c, _PowerCertificate))
        below = replace(enclosure, upper=math.nextafter(target, 0.0))
        assert below.lower < below.upper < target
        assert search(target, lambda size: below).single(3) == target - below.upper


class TestTriggeredDesigns:
    @pytest.mark.parametrize("population", ["assigned", "triggered"])
    def test_a_triggered_baseline_is_refused_before_sizing(self, population):
        # Assigned and analyzed final sizes coincide only untriggered: a
        # triggered sequential design is refused, not sized.
        procedure = make_procedure(inference=GaussianScoreMixture(), population=population)
        with pytest.raises(CapabilityError) as refusal:
            required_sample_size(
                0.05, Baseline(mean=1.0, var=1.0, trigger_rate=0.5), procedure, planned_looks=5
            )
        assert refusal.value.code == "sequential.route.unsupported"


class TestWorkCeilings:
    def test_an_inadequate_box_budget_is_a_numerical_refusal(self, monkeypatch):
        monkeypatch.setattr(certificate_module, "MAX_INTERVAL_BOXES", 4)
        procedure = make_procedure(inference=GaussianScoreMixture(), population="assigned")
        with pytest.raises(InvalidRequestError) as refusal:
            required_sample_size(
                0.05, HALF, procedure, PowerDesign(allocation=0.37), planned_looks=14
            )
        assert refusal.value.code == "power.sequential_sample_size"
        assert set(refusal.value.context) == {"n_per_arm", "reason"}


@pytest.mark.slow
class TestOrdinaryImbalancedSchedules:
    """Formerly supported imbalanced fourteen-look schedules stay resolvable
    inside the existing work ceilings: their answer reaches the target and its
    predecessor does not."""

    @pytest.mark.parametrize(
        ("allocation", "baseline", "lift"),
        [
            pytest.param(0.37, HALF, 0.05, id="allocation-.37"),
            pytest.param(0.73, Baseline(mean=0.9, var=0.09), 0.02, id="bounded-allocation-.73"),
        ],
    )
    def test_size_is_resolved(self, allocation, baseline, lift):
        metric = "conversion" if baseline.mean == 0.9 else "mean"
        procedure = make_procedure(
            inference=GaussianScoreMixture(), metric_type=metric, population="assigned"
        )
        design = PowerDesign(allocation=allocation)
        sized = required_sample_size(lift, baseline, procedure, design, planned_looks=14)
        assert sized.power >= 0.8
        below = achieved_power(
            sized.n_per_arm - 1, lift, baseline, procedure, design, planned_looks=14
        )
        assert below.power < 0.8
