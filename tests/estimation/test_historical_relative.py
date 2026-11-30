"""Learned-prior relative-lift posteriors against independent references.

Expected numbers come from calibration/reports/learned_relative_priors_v1.json.gz, which
calibration/learned_relative_priors.py computes without production estimators. Each
answer's error plus the reference's own uncertainty must stay within the query budget
of calibration/protocols/learned_relative_priors.md.
"""

from __future__ import annotations

import gzip
import json
from functools import cache
from pathlib import Path
from typing import Literal

import pytest

from increment.errors import InvalidRequestError
from increment.estimation import _historical_relative
from increment.estimation._historical_relative import historical_relative_posterior
from increment.estimation._relative_posterior import _PosteriorNumericalError
from increment.estimation.priors import LiftPosterior
from increment.historical_prior import ExperimentEffect, fit_treatment_effect_prior

_REPORT = (
    Path(__file__).resolve().parents[2]
    / "calibration"
    / "reports"
    / "learned_relative_priors_v1.json.gz"
)
_QUANTILES = ("0.01", "0.5", "0.99")
# The symmetric fixture in units about 1.4e309 times larger, built without overflow.
_ROOT = 3.75e154

Family = Literal["normal", "student_t"]


def _large(value: float) -> float:
    return value * _ROOT * _ROOT


@cache
def _references() -> dict:
    return json.loads(gzip.decompress(_REPORT.read_bytes()))["references"]


def _build(family: Family, fixture: str) -> LiftPosterior:
    record = _references()[family][fixture]
    effects, errors = zip(*record["past_experiments"], strict=True)
    point, se = record["target"]
    return historical_relative_posterior(
        effects,
        errors,
        prior_scale=record["prior_scale"],
        effect_distribution=family,
        point=point,
        se=se,
    )


@cache
def _posterior(family: Family, fixture: str) -> LiftPosterior:
    return _build(family, fixture)


def _budget(key: str, value: float) -> float:
    if key.startswith("expected"):
        return 1e-10 + 1e-6 * abs(value)
    return min(1e-10, 1e-6 * value) if 0 < value <= 1e-4 else 1e-10


def _failures(family: Family, fixture: str, posterior: LiftPosterior | None = None) -> list[str]:
    record = _references()[family][fixture]
    posterior = posterior or _posterior(family, fixture)
    points = record["points"]
    answers = {
        "cdf_0": posterior.cdf(0.0),
        "survival_0": posterior.survival(0.0),
        "survival_threshold": posterior.survival(record["threshold"]),
        "between_minus_0.01_0.01": posterior.probability_between(-0.01, 0.01),
        "between_median_narrow": posterior.probability_between(
            points["median_point"], points["narrow_upper"]
        ),
        "cdf_t_lo": posterior.cdf(points["t_lo"]),
        "survival_t_hi": posterior.survival(points["t_hi"]),
        "expected_positive_part": posterior.expected_positive_part(scale="linear"),
        "expected_negative_part": posterior.expected_negative_part(scale="linear"),
    }
    failures = []
    for key, answer in answers.items():
        reference = record["values"][key]
        uncertainty = record["configuration_differences"][key] + record["omitted_mass_bound"]
        if abs(answer - reference) + uncertainty > _budget(key, reference):
            failures.append(f"{key}: {answer!r} vs {reference!r}")
    for probability in _QUANTILES:
        expected = record["quantiles"][probability]
        alpha = float(probability)
        answer = posterior.isf(1 - alpha) if alpha > 0.5 else posterior.quantile(alpha)
        error = abs(answer - expected["value"]) + expected["effect_uncertainty"]
        # The reference density converts the value error into a tail residual.
        residual = expected["density"] * error
        if error > 1e-9 + 1e-6 * abs(expected["value"]) or residual > min(
            1e-10, 1e-6 * min(alpha, 1 - alpha)
        ):
            failures.append(f"quantile {probability}: {answer!r} vs {expected['value']!r}")
    return failures


@pytest.mark.parametrize("fixture", sorted(_references()["normal"]))
def test_normal_effects_posterior_meets_reference_budgets(fixture: str) -> None:
    assert _failures("normal", fixture) == []


@pytest.mark.slow
@pytest.mark.parametrize("fixture", ["narrow", "noisy", "near_zero_spread", "strong"])
def test_student_t_effects_posterior_meets_reference_budgets(fixture: str) -> None:
    # Planning target, a likelihood wider than the history, near-zero and large spread.
    assert _failures("student_t", fixture) == []


@pytest.mark.slow
def test_student_t_answers_hold_when_the_likelihood_is_evaluated_in_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Long histories split each likelihood evaluation into column blocks to bound
    # memory; a small workspace forces that split on the planning fixture.
    monkeypatch.setattr(_historical_relative, "_WORKSPACE", 1 << 14)
    assert _failures("student_t", "narrow", _build("student_t", "narrow")) == []


@pytest.mark.slow
def test_surprising_target_reweights_its_own_student_t_precision() -> None:
    # A target 16 prior scales out is explained by its own small latent precision,
    # which the Normal-effects law cannot do; the references differ by far more than
    # the budget, so matching the Student-t one rules out a Normal-effects update.
    assert _failures("student_t", "surprising") == []
    normal = _references()["normal"]["surprising"]["quantiles"]["0.5"]["value"]
    student = _references()["student_t"]["surprising"]["quantiles"]["0.5"]["value"]
    assert abs(student - normal) > 1000 * (1e-9 + 1e-6 * abs(student))


@pytest.mark.parametrize("family", ["normal", pytest.param("student_t", marks=pytest.mark.slow)])
def test_overflowing_tail_quantile_is_unavailable_while_other_queries_answer(
    family: Family,
) -> None:
    # Its 1e-12 upper quantile exceeds the largest float; its 1% quantile does not.
    record = _references()[family]["symmetric"]
    posterior = historical_relative_posterior(
        [_large(-0.05), _large(0.05)],
        [_large(0.02), _large(0.02)],
        prior_scale=_large(0.12),
        effect_distribution=family,
        point=0.0,
        se=_large(0.03),
    )

    def answers() -> tuple[float, float, float]:
        return (
            posterior.cdf(0.0),
            posterior.isf(0.01),
            posterior.expected_positive_part(scale="linear"),
        )

    before = answers()
    assert before[0] == pytest.approx(0.5, abs=1e-10)
    assert before[1] == pytest.approx(_large(record["quantiles"]["0.99"]["value"]), rel=1e-6)
    assert before[2] == pytest.approx(_large(record["values"]["expected_positive_part"]), rel=1e-6)
    with pytest.raises(_PosteriorNumericalError) as caught:
        posterior.isf(1e-12)
    assert caught.value.code == "estimation.posterior.numerical_unavailable"
    assert caught.value.context["reason"] == "result_unrepresentable"
    assert answers() == before


@pytest.mark.parametrize("method", ["expected_positive_part", "expected_negative_part"])
def test_log_scale_losses_are_refused(method: str) -> None:
    with pytest.raises(InvalidRequestError) as caught:
        getattr(_posterior("normal", "narrow"), method)(scale="log")
    assert caught.value.code == "estimation.posterior.invalid_request"


@pytest.mark.parametrize("family", ["normal", pytest.param("student_t", marks=pytest.mark.slow)])
def test_standalone_update_meets_the_frozen_references(family: Family) -> None:
    """`HistoricalPrior.update` answers within the report's budgets: probability and
    both 90% endpoints against independent references."""
    record = _references()[family]["narrow"]
    history = [
        ExperimentEffect(f"past-{index}", estimate, error)
        for index, (estimate, error) in enumerate(record["past_experiments"])
    ]
    prior = fit_treatment_effect_prior(
        history, prior_scale=record["prior_scale"], effect_distribution=family
    )
    point, se = record["target"]
    summary = prior.update(
        ExperimentEffect("new", point, se), threshold=record["threshold"], level=0.90
    )
    expected = record["values"]["survival_threshold"]
    allowed = _budget("survival_threshold", expected)
    uncertainty = record["configuration_differences"]["survival_threshold"]
    assert abs(summary.probability_above - expected) + uncertainty <= allowed
    for endpoint, key in zip(summary.interval, ("0.05", "0.95"), strict=True):
        reference = record["quantiles"][key]
        error = abs(endpoint - reference["value"]) + reference["effect_uncertainty"]
        assert error <= 1e-9 + 1e-6 * abs(reference["value"])


@pytest.mark.parametrize("se", [1500.0, 2000.0])
def test_an_uninformative_estimate_leaves_the_normal_prior_prediction(se: float) -> None:
    """An estimate 12,500 or more prior scales wide barely moves the prior: the posterior
    probability stays within 1e-8 of the prior's own prediction for the new effect."""
    history = [
        ExperimentEffect("past-0", -0.03, 0.018),
        ExperimentEffect("past-1", 0.04, 0.035),
        ExperimentEffect("past-2", 0.105, 0.08),
    ]
    prior = fit_treatment_effect_prior(history, prior_scale=0.12)
    updated = prior.update(ExperimentEffect("new", 0.07, se))
    assert abs(updated.probability_above - prior.summarize().probability_above) <= 1e-8
