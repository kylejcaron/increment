"""Compare trial effects without counting sampling noise as signal."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from increment.errors import CapabilityError, InvalidRequestError, RefusalSpec, refuse
from increment.estimation.trial_relationship import _Matrix2, _trial_moments
from increment.portfolio.corpus import EvidenceCorpus, TrialEvidence, _is_paired_cell

_INPUT = RefusalSpec(
    "portfolio.relationship.invalid_input",
    InvalidRequestError,
    template="Cannot estimate a trial-effect relationship: {reason}.",
)
_INELIGIBLE = RefusalSpec(
    "portfolio.relationship.trial_ineligible",
    CapabilityError,
    template="Cannot use experiment {experiment_id!r} to estimate the relationship: {reason}.",
)
_DEPENDENT = RefusalSpec(
    "portfolio.relationship.dependent_trials",
    CapabilityError,
    template="Experiments {experiments!r} share independence group {group!r}; do not count them as independent trials.",
)
_NO_COVARIANCE = RefusalSpec(
    "portfolio.relationship.covariance_missing",
    CapabilityError,
    template="Experiment {experiment_id!r} lacks paired sampling covariance for {metrics!r}. Use paired evidence from the original run.",
)
_RANGE = RefusalSpec(
    "portfolio.relationship.numerical_range",
    CapabilityError,
    template="The trial covariance is outside the numeric range of the metric units.",
)


@dataclass(frozen=True, slots=True)
class TrialRelationship:
    """Observed and sampling-noise-adjusted association in the requested metric order."""

    metrics: tuple[str, str]
    experiment_ids: tuple[str, ...]
    observed_covariance: _Matrix2
    sampling_covariance: _Matrix2
    true_effect_covariance: _Matrix2 | None
    observed_correlation: float | None
    true_effect_correlation: float | None
    unavailable_reason: Literal["unresolved_true_effect_covariance"] | None


def _trial_pair(
    trial: TrialEvidence, metrics: tuple[str, str]
) -> tuple[tuple[float, float], _Matrix2, tuple[str, str]]:
    registration = trial.registration
    eid = registration.experiment_id
    if trial.unavailable_reason is not None:
        refuse(_INELIGIBLE, experiment_id=eid, reason=trial.unavailable_reason)
    if registration.definition_version is None:
        refuse(_INELIGIBLE, experiment_id=eid, reason="historical definition version is unknown")
    matrix, native_metrics = trial.covariance, trial.paired_metrics
    if matrix is None or native_metrics is None or set(metrics) != set(native_metrics):
        refuse(_NO_COVARIANCE, experiment_id=eid, metrics=metrics)
    arm = registration.treatment
    coordinate = 2 * trial.paired_arms.index(arm)
    i, j = (coordinate + native_metrics.index(metric) for metric in metrics)
    effects = {
        effect.identity.key.metric: effect
        for effect in trial.effects
        if effect.identity.key.group_id == arm
        and effect.identity.key.metric in metrics
        and _is_paired_cell(effect.identity)
    }
    first, second = effects.get(metrics[0]), effects.get(metrics[1])
    if (
        first is None
        or second is None
        or first.estimate is None
        or second.estimate is None
        or first.identity.metric_hash is None
        or second.identity.metric_hash is None
    ):
        refuse(
            _INELIGIBLE,
            experiment_id=eid,
            reason="original paired effects or metric definitions are missing",
        )
    return (
        (first.estimate, second.estimate),
        ((matrix[i][i], matrix[i][j]), (matrix[j][i], matrix[j][j])),
        (first.identity.metric_hash, second.identity.metric_hash),
    )


def estimate_trial_relationship(
    corpus: EvidenceCorpus, *, metrics: tuple[str, str]
) -> TrialRelationship:
    """Estimate how two additive effects move together across comparable experiments.

    Use a roster that did not select experiments, comparisons, or terminal
    results based on outcomes. The calculation subtracts the average native
    sampling covariance; it assumes independent trials and mean-zero sampling
    errors. Reports describe association, not surrogate or decision validity.
    """
    if not isinstance(corpus, EvidenceCorpus):
        refuse(_INPUT, reason="supply an EvidenceCorpus")
    if (
        not isinstance(metrics, tuple)
        or len(metrics) != 2
        or any(not isinstance(metric, str) or not metric for metric in metrics)
        or metrics[0] == metrics[1]
    ):
        refuse(_INPUT, reason="choose two distinct metric names")
    if corpus.selection != "outcome_independent":
        refuse(
            _INPUT,
            reason="the experiment, comparison, and readout selection must not depend on outcomes",
        )
    if len(corpus.trials) < 3:
        refuse(_INPUT, reason="at least three independent experiments are required")
    groups: dict[str, str] = {}
    context: tuple[str, str, str, tuple[str, str]] | None = None
    effects = np.empty((len(corpus.trials), 2))
    sampling = np.empty((len(corpus.trials), 2, 2))
    for i, trial in enumerate(corpus.trials):
        registration = trial.registration
        group, eid = registration.independence_group, registration.experiment_id
        if group in groups:
            refuse(_DEPENDENT, experiments=(groups[group], eid), group=group)
        groups[group] = eid
        pair, covariance, metric_hashes = _trial_pair(trial, metrics)
        declared = (
            registration.intervention_class,
            registration.population,
            registration.observation_window,
            metric_hashes,
        )
        if context is not None and declared != context:
            refuse(
                _INELIGIBLE,
                experiment_id=eid,
                reason="intervention, population, window, or metric definitions differ",
            )
        context = declared
        effects[i], sampling[i] = pair, covariance
    try:
        moments = _trial_moments(effects, sampling)
    except ArithmeticError:
        refuse(_RANGE)
    return TrialRelationship(
        metrics,
        tuple(groups.values()),
        moments.observed,
        moments.sampling,
        moments.corrected,
        moments.observed_correlation,
        moments.corrected_correlation,
        "unresolved_true_effect_covariance" if moments.corrected is None else None,
    )
