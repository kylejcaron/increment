"""Compare trial effects without counting sampling noise as signal."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from increment.errors import CapabilityError, InvalidRequestError, RefusalSpec, refuse
from increment.estimation.trial_relationship import _Matrix, _trial_moments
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
    """Observed and sampling-noise-adjusted association in the requested metric order.

    Correlation matrices require positive marginal variances. Scalar
    correlations are available only for two metrics.
    """

    metrics: tuple[str, ...]
    experiment_ids: tuple[str, ...]
    observed_covariance: _Matrix
    sampling_covariance: _Matrix
    true_effect_covariance: _Matrix | None
    observed_correlation: float | None
    true_effect_correlation: float | None
    unavailable_reason: Literal["unresolved_true_effect_covariance"] | None
    observed_correlation_matrix: _Matrix | None = None
    true_effect_correlation_matrix: _Matrix | None = None


def _trial_block(
    trial: TrialEvidence, metrics: tuple[str, ...]
) -> tuple[tuple[float, ...], _Matrix, tuple[str, ...]]:
    registration = trial.registration
    eid = registration.experiment_id
    if trial.unavailable_reason is not None:
        refuse(_INELIGIBLE, experiment_id=eid, reason=trial.unavailable_reason)
    if registration.definition_version is None:
        refuse(_INELIGIBLE, experiment_id=eid, reason="historical definition version is unknown")
    matrix, native_metrics = trial.covariance, trial.paired_metrics
    requested = set(metrics)
    if matrix is None or native_metrics is None or not requested.issubset(native_metrics):
        refuse(_NO_COVARIANCE, experiment_id=eid, metrics=metrics)
    arm = registration.treatment
    start = len(native_metrics) * trial.paired_arms.index(arm)
    indices = tuple(start + native_metrics.index(metric) for metric in metrics)
    effects = {
        effect.identity.key.metric: effect
        for effect in trial.effects
        if effect.identity.key.group_id == arm
        and effect.identity.key.metric in requested
        and _is_paired_cell(effect.identity)
    }
    values: list[float] = []
    hashes: list[str] = []
    for metric in metrics:
        effect = effects.get(metric)
        if effect is None or effect.estimate is None or effect.identity.metric_hash is None:
            refuse(
                _INELIGIBLE,
                experiment_id=eid,
                reason="original paired effects or metric definitions are missing",
            )
        values.append(effect.estimate)
        hashes.append(effect.identity.metric_hash)
    covariance = tuple(tuple(matrix[i][j] for j in indices) for i in indices)
    return tuple(values), covariance, tuple(hashes)


def estimate_trial_relationship(
    corpus: EvidenceCorpus, *, metrics: Sequence[str]
) -> TrialRelationship:
    """Estimate how additive effects move together across comparable experiments.

    Use a roster that did not select experiments, comparisons, or terminal
    results based on outcomes. The calculation subtracts the average native
    sampling covariance; it assumes independent trials and mean-zero sampling
    errors. Reports describe association, not surrogate or decision validity.
    """
    if not isinstance(corpus, EvidenceCorpus):
        refuse(_INPUT, reason="supply an EvidenceCorpus")
    if not isinstance(metrics, Sequence) or isinstance(metrics, str):
        refuse(_INPUT, reason="choose at least two distinct metric names")
    names = tuple(metrics)
    if (
        len(names) < 2
        or any(not isinstance(metric, str) or not metric for metric in names)
        or len(set(names)) != len(names)
    ):
        refuse(_INPUT, reason="choose at least two distinct metric names")
    if corpus.selection != "outcome_independent":
        refuse(
            _INPUT,
            reason="the experiment, comparison, and readout selection must not depend on outcomes",
        )
    if len(corpus.trials) < 3:
        refuse(_INPUT, reason="at least three independent experiments are required")
    groups: dict[str, str] = {}
    context: tuple[str, str, str, tuple[str, ...]] | None = None
    effects: list[tuple[float, ...]] = []
    sampling: list[_Matrix] = []
    for trial in corpus.trials:
        registration = trial.registration
        group, eid = registration.independence_group, registration.experiment_id
        if group in groups:
            refuse(_DEPENDENT, experiments=(groups[group], eid), group=group)
        groups[group] = eid
        values, covariance, metric_hashes = _trial_block(trial, names)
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
        effects.append(values)
        sampling.append(covariance)
    try:
        moments = _trial_moments(effects, sampling)
    except ArithmeticError:
        refuse(_RANGE)
    observed_r = moments.observed_correlation
    corrected_r = moments.corrected_correlation
    pair = len(names) == 2
    return TrialRelationship(
        metrics=names,
        experiment_ids=tuple(groups.values()),
        observed_covariance=moments.observed,
        sampling_covariance=moments.sampling,
        true_effect_covariance=moments.corrected,
        observed_correlation=observed_r[0][1] if pair and observed_r is not None else None,
        true_effect_correlation=corrected_r[0][1] if pair and corrected_r is not None else None,
        unavailable_reason=(
            "unresolved_true_effect_covariance" if moments.corrected is None else None
        ),
        observed_correlation_matrix=observed_r,
        true_effect_correlation_matrix=corrected_r,
    )
