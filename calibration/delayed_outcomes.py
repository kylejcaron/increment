"""Qualify candidate delayed-outcome intervals with frozen synthetic trials.

Run ``python -m calibration.delayed_outcomes``. Results are profile-specific:
``qualified`` requires both availability and conditional coverage to pass.
The informative-censoring witness is not a qualification profile.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from math import exp, expm1, fsum
from typing import TypedDict

import numpy as np
from scipy.stats import beta

from increment.errors import CodedError
from increment.estimation.delayed_outcomes import EventTimeUnit, estimate_delayed_outcome

_SEED = 91052
_TRIALS = 4096
_BIAS_TRIALS = 512
_HORIZON = 4.0
_INTERVAL_ALPHA = 0.05
_FAMILY_ALPHA = 0.05
_MIN_LOWER_BOUND = 0.92
_ADMINISTRATIVE_FOLLOWUP = (1.0, 5.0)
_LATENT_SELECTION_TIME = 1.0


@dataclass(frozen=True, slots=True)
class _Profile:
    name: str
    n_per_arm: int
    control_rate: float
    treatment_rate: float


_PROFILES = (
    _Profile("administrative", 400, 0.12, 0.22),
    _Profile("sparse_administrative", 64, 0.02, 0.05),
)
# Bonferroni over availability and coverage in each profile, with two tails each.
_TAIL_ALPHA = _FAMILY_ALPHA / (4 * len(_PROFILES))


def exponential_rmst(rate: float, horizon: float) -> float:
    """Integral of exponential survival for a positive rate and nonnegative horizon."""
    return -expm1(-rate * horizon) / rate


def administrative_event_probability(rate: float) -> float:
    """Probability of observing an event strictly before the frozen horizon."""
    start, stop = _ADMINISTRATIVE_FOLLOWUP
    # Average P(T > min(C, tau)) over the uniform follow-up C.
    integral = exp(-rate * start) * exponential_rmst(rate, _HORIZON - start)
    tail = (stop - _HORIZON) * exp(-rate * _HORIZON)
    return 1 - (integral + tail) / (stop - start)


def binomial_enclosure(successes: int, attempts: int) -> tuple[float, float] | None:
    """Exact Clopper–Pearson bounds at the prespecified per-tail error allocation."""
    if attempts == 0:
        return None
    lower = (
        0.0 if successes == 0 else float(beta.ppf(_TAIL_ALPHA, successes, attempts - successes + 1))
    )
    upper = (
        1.0
        if successes == attempts
        else float(beta.isf(_TAIL_ALPHA, successes + 1, attempts - successes))
    )
    return lower, upper


class _BinomialMeasure(TypedDict):
    successes: int
    denominator: int
    fraction: float | None
    enclosure: tuple[float, float] | None


class _QualificationSummary(TypedDict):
    availability: _BinomialMeasure
    coverage_among_emitted: _BinomialMeasure
    failed_gates: list[str]
    qualified: bool


def qualification_summary(*, covered: int, emitted: int, attempts: int) -> _QualificationSummary:
    """Report the two denominators and require both lower bounds to clear the gate."""
    measures: dict[str, _BinomialMeasure] = {}
    failed_gates = []
    for name, successes, denominator in (
        ("availability", emitted, attempts),
        ("coverage_among_emitted", covered, emitted),
    ):
        bounds = binomial_enclosure(successes, denominator)
        measures[name] = {
            "successes": successes,
            "denominator": denominator,
            "fraction": successes / denominator if denominator else None,
            "enclosure": bounds,
        }
        if bounds is None or bounds[0] < _MIN_LOWER_BOUND:
            failed_gates.append(name)
    return {
        "availability": measures["availability"],
        "coverage_among_emitted": measures["coverage_among_emitted"],
        "failed_gates": failed_gates,
        "qualified": not failed_gates,
    }


def _contrast(profile: _Profile, horizon: float) -> float:
    return exponential_rmst(profile.treatment_rate, horizon) - exponential_rmst(
        profile.control_rate, horizon
    )


def _rows(profile: _Profile, rng: np.random.Generator, *, informative: bool) -> list[EventTimeUnit]:
    rows = []
    for arm, rate in (("C", profile.control_rate), ("T", profile.treatment_rate)):
        event = rng.exponential(1 / rate, size=profile.n_per_arm)
        if informative:
            followup = np.where(event < _LATENT_SELECTION_TIME, 0.0, _HORIZON)
        else:
            followup = rng.uniform(*_ADMINISTRATIVE_FOLLOWUP, size=profile.n_per_arm)
        durations = np.minimum(event, followup)
        for i, (duration, event_observed) in enumerate(
            zip(durations, event <= followup, strict=True)
        ):
            rows.append(
                EventTimeUnit(
                    unit_id=f"{arm}/{i}",
                    arm=arm,
                    duration=float(duration),
                    event_observed=bool(event_observed),
                )
            )
    return rows


def _administrative(profile: _Profile, rng: np.random.Generator) -> dict[str, object]:
    truth = _contrast(profile, _HORIZON)
    unavailable: Counter[str] = Counter()
    estimates = []
    emitted = covered = 0
    for _ in range(_TRIALS):
        rows = _rows(profile, rng, informative=False)
        try:
            result = estimate_delayed_outcome(
                rows, control="C", treatment="T", horizon=_HORIZON, alpha=_INTERVAL_ALPHA
            )
        except CodedError as exc:
            if exc.code != "estimation.delayed_outcomes.insufficient_followup":
                raise
            unavailable[exc.code] += 1
            continue
        estimates.append(result.effect)
        if result.interval is None:
            reason = result.interval_unavailable_reason
            if reason is None:
                raise RuntimeError("Missing reason for an unavailable interval.")
            unavailable[reason] += 1
        else:
            emitted += 1
            covered += result.interval[0] <= truth <= result.interval[1]

    mean = fsum(estimates) / len(estimates) if estimates else None
    return {
        **asdict(profile),
        "true_contrast": truth,
        "expected_pre_horizon_events": {
            "control": profile.n_per_arm * administrative_event_probability(profile.control_rate),
            "treatment": profile.n_per_arm
            * administrative_event_probability(profile.treatment_rate),
        },
        "point_estimates_available": len(estimates),
        "mean_contrast_among_available_points": mean,
        "mean_error_among_available_points": None if mean is None else mean - truth,
        "intervals_unavailable_by_reason": dict(unavailable),
        **qualification_summary(covered=covered, emitted=emitted, attempts=_TRIALS),
    }


def _informative_censoring_witness(rng: np.random.Generator) -> dict[str, object]:
    profile = _PROFILES[0]
    truth = _contrast(profile, _HORIZON)
    # Among retained exponential units, memorylessness gives T = 1 + Exp(rate).
    # The common one-unit offset cancels in the restricted mean contrast.
    selected = _contrast(profile, _HORIZON - _LATENT_SELECTION_TIME)
    mean = (
        fsum(
            estimate_delayed_outcome(
                _rows(profile, rng, informative=True), control="C", treatment="T", horizon=_HORIZON
            ).effect
            for _ in range(_BIAS_TRIALS)
        )
        / _BIAS_TRIALS
    )
    return {
        **asdict(profile),
        "eligible_for_qualification": False,
        "reason": "Censoring at time zero is selected on the latent event time.",
        "latent_selection_time": _LATENT_SELECTION_TIME,
        "attempts": _BIAS_TRIALS,
        "true_assigned_contrast": truth,
        "analytical_selected_contrast": selected,
        "mean_estimated_contrast": mean,
        "mean_error_against_assigned_target": mean - truth,
        "bias_demonstrated": abs(mean - selected) < abs(selected - truth) / 2,
    }


def main() -> None:
    """Print both profile decisions and the ineligible informative-censoring witness."""
    seeds = np.random.SeedSequence(_SEED).spawn(len(_PROFILES) + 1)
    rngs = [np.random.Generator(np.random.PCG64(seed)) for seed in seeds]
    profiles = [
        _administrative(profile, rng) for profile, rng in zip(_PROFILES, rngs[:-1], strict=True)
    ]
    witness = _informative_censoring_witness(rngs[-1])
    print(
        json.dumps(
            {
                "seed": _SEED,
                "generator": "PCG64",
                "trials_per_profile": _TRIALS,
                "horizon": _HORIZON,
                "independent_uniform_followup": _ADMINISTRATIVE_FOLLOWUP,
                "interval_alpha": _INTERVAL_ALPHA,
                "enclosure_family_alpha": _FAMILY_ALPHA,
                "enclosure_tail_alpha": _TAIL_ALPHA,
                "qualification_lower_bound": _MIN_LOWER_BOUND,
                "profiles": profiles,
                "informative_censoring_witness": witness,
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )
    if not witness["bias_demonstrated"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
