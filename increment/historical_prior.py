"""Learn a treatment-effect prior from independent historical experiments."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from hashlib import sha256
from math import isfinite
from typing import Literal

import numpy as np

from increment import __version__
from increment._canonical import canonical_json_bytes
from increment._replication_evidence import _IDENTITY, _TARGET, _UNSUPPORTED
from increment.errors import CapabilityError, RefusalSpec, refuse
from increment.estimation._historical_relative import historical_relative_posterior
from increment.estimation._historical_student_t import _StudentPrediction, fit_student_effects
from increment.estimation._relative_posterior import _PosteriorNumericalError
from increment.estimation.historical_effects import FittedEffects, WinCounts, fit_effects
from increment.estimation.historical_validation import (
    HoldoutStatistics,
    baseline_log_readout_density,
    holdout_statistics,
)
from increment.estimation.priors import RelativeLiftPrior
from increment.historical_prior_evidence import (
    _CHRONOLOGY,
    _PROFILE,
    Cohort,
    History,
    PinnedRun,
    SamplingBasis,
    _Admission,
    _aware,
    capture_phase,
)
from increment.semantics.models import (
    HISTORICAL_PRIOR_DUPLICATE_EXPERIMENT as _DUPLICATE_EXPERIMENT,
)
from increment.semantics.models import HISTORICAL_PRIOR_INPUT as _INPUT
from increment.semantics.models import (
    HistoricalEffectSpec,
    HistoricalTargetSpec,
    RelativeHistoricalSpec,
    historical_experiment_id,
    historical_number,
)

__all__ = [
    "Baseline",
    "Cohort",
    "EffectSummary",
    "ExperimentEffect",
    "FrozenPrior",
    "HistoricalPrior",
    "History",
    "HoldoutStatistics",
    "PinnedRun",
    "PriorEvaluation",
    "PriorHeader",
    "PriorPrediction",
    "PriorUpdate",
    "SamplingBasis",
    "WinCounts",
    "evaluate_prior",
    "fit_prior",
    "fit_treatment_effect_prior",
    "update_prior",
]

_NUMERICAL = RefusalSpec(
    "historical_prior.numerical_range",
    CapabilityError,
    template="Cannot calculate the historical prior or update at this scale; rescale the effects and standard errors.",
)


@dataclass(frozen=True, slots=True)
class ExperimentEffect:
    """One experiment's raw effect estimate and positive sampling standard error."""

    experiment_id: str
    estimate: float
    standard_error: float

    def __post_init__(self) -> None:
        historical_experiment_id(self.experiment_id)
        estimate = historical_number(self.estimate, "estimate")
        error = historical_number(self.standard_error, "standard_error")
        if error <= 0:
            refuse(_INPUT, field="standard_error", reason="use a positive standard error")
        object.__setattr__(self, "estimate", estimate)
        object.__setattr__(self, "standard_error", error)


@dataclass(frozen=True, slots=True)
class EffectSummary:
    """Model-based interval and probability for a true effect, not its noisy estimate."""

    interval: tuple[float, float]
    level: float
    threshold: float
    probability_above: float


def _summary_inputs(level: float, threshold: float) -> tuple[float, float]:
    level = historical_number(level, "level")
    if not 0 < level < 1:
        refuse(_INPUT, field="level", reason="use a probability strictly between zero and one")
    return level, historical_number(threshold, "threshold")


def _summarize_effect(
    level: float,
    threshold: float,
    tail: Callable[[float], float],
    quantile: Callable[[float, bool], float],
) -> EffectSummary:
    p = (1 - level) / 2
    try:
        return EffectSummary(
            (quantile(p, False), quantile(p, True)), level, threshold, tail(threshold)
        )
    except (ArithmeticError, _PosteriorNumericalError):
        refuse(_NUMERICAL)


@dataclass(frozen=True, slots=True, init=False, eq=False)
class HistoricalPrior:
    """A learned prior for one new comparable experiment. Build with `fit_treatment_effect_prior`."""

    experiment_ids: frozenset[str]
    prior_scale: float
    _fit: FittedEffects | _StudentPrediction = field(repr=False)
    _history: tuple[ExperimentEffect, ...] = field(repr=False)
    _effect_distribution: Literal["normal", "student_t"] = field(repr=False)

    def __init__(self) -> None:
        refuse(_INPUT, field="HistoricalPrior", reason="use fit_treatment_effect_prior")

    @classmethod
    def _from_fit(
        cls,
        fit: FittedEffects | _StudentPrediction,
        history: tuple[ExperimentEffect, ...],
        scale: float,
        effect_distribution: Literal["normal", "student_t"],
    ) -> HistoricalPrior:
        result = object.__new__(cls)
        object.__setattr__(result, "_fit", fit)
        object.__setattr__(result, "_history", history)
        object.__setattr__(result, "_effect_distribution", effect_distribution)
        object.__setattr__(
            result, "experiment_ids", frozenset(row.experiment_id for row in history)
        )
        object.__setattr__(result, "prior_scale", scale)
        return result

    def as_relative_lift_prior(
        self, *, experiment_id: str, metric: str, treatment: str, control: str
    ) -> RelativeLiftPrior:
        """Declare this fitted prior for one metric of a new experiment, before its outcomes.

        Attach the result to that metric's ``prior``. It records the chosen effect
        distribution, the prior scale and the original past estimates in
        experiment-ID order; it neither selects history nor converts units. The
        history must hold fractional treatment/control lifts with their sampling
        standard errors. `treatment` and `control` name the new experiment's arms;
        a run checks the experiment ID, metric and arms before reading outcomes.
        """
        return RelativeLiftPrior(
            distribution=RelativeHistoricalSpec(
                version=1,
                effect_distribution=self._effect_distribution,
                prior_scale=self.prior_scale,
                target=HistoricalTargetSpec(
                    experiment_id=experiment_id,
                    metric=metric,
                    treatment=treatment,
                    control=control,
                ),
                history=tuple(
                    HistoricalEffectSpec(
                        experiment_id=row.experiment_id,
                        estimate=row.estimate,
                        standard_error=row.standard_error,
                    )
                    for row in self._history
                ),
            )
        )

    def summarize(self, *, threshold: float = 0.0, level: float = 0.90) -> EffectSummary:
        """Summarize the prior for the new experiment's true effect."""
        level, threshold = _summary_inputs(level, threshold)
        return _summarize_effect(
            level,
            threshold,
            self._fit.true_effect_tail,
            lambda p, upper: self._fit.true_effect_quantile(tail_probability=p, upper=upper),
        )

    def update(
        self, readout: ExperimentEffect, *, threshold: float = 0.0, level: float = 0.90
    ) -> EffectSummary:
        """Summarize the posterior after one new estimate, leaving this prior unchanged.

        This is the same calculation a report uses for a metric that declares this
        prior, in the history's units.
        """
        if not isinstance(readout, ExperimentEffect):
            refuse(_INPUT, field="readout", reason="supply an ExperimentEffect")
        if readout.experiment_id in self.experiment_ids:
            refuse(_DUPLICATE_EXPERIMENT, experiment_id=readout.experiment_id)
        level, threshold = _summary_inputs(level, threshold)
        try:
            posterior = historical_relative_posterior(
                [row.estimate for row in self._history],
                [row.standard_error for row in self._history],
                prior_scale=self.prior_scale,
                effect_distribution=self._effect_distribution,
                point=readout.estimate,
                se=readout.standard_error,
            )
        except _PosteriorNumericalError:
            refuse(_NUMERICAL)
        return _summarize_effect(
            level,
            threshold,
            posterior.survival,
            lambda p, upper: posterior.isf(p) if upper else posterior.quantile(p),
        )


def fit_treatment_effect_prior(
    history: Sequence[ExperimentEffect],
    *,
    prior_scale: float,
    effect_distribution: Literal["normal", "student_t"] = "normal",
) -> HistoricalPrior:
    """Learn a prior from comparable independent estimates, including wins and losses.

    Use the same metric, effect units and arm direction throughout, with standard
    errors that support a Normal sampling approximation. Choose `prior_scale` in
    those units before reading outcomes: it is the prior standard deviation of
    the average effect and the Half-Normal scale of true effects' spread.
    Set `effect_distribution="student_t"` to model true effects with heavier
    tails (four degrees of freedom). Sampling errors stay Normal in both models.
    One or more experiments suffice to fit; no holdout is needed.
    """
    scale = historical_number(prior_scale, "prior_scale")
    if scale <= 0:
        refuse(_INPUT, field="prior_scale", reason="use a positive scale in effect units")
    if effect_distribution not in ("normal", "student_t"):
        refuse(_INPUT, field="effect_distribution", reason="choose 'normal' or 'student_t'")
    if not isinstance(history, Sequence) or not history:
        refuse(_INPUT, field="history", reason="supply one or more past experiments")
    rows = tuple(history)
    ids: set[str] = set()
    for row in rows:
        if not isinstance(row, ExperimentEffect):
            refuse(_INPUT, field="history", reason="each row must be an ExperimentEffect")
        if row.experiment_id in ids:
            refuse(_DUPLICATE_EXPERIMENT, experiment_id=row.experiment_id)
        ids.add(row.experiment_id)
    solver = fit_student_effects if effect_distribution == "student_t" else fit_effects
    try:
        fit = solver(
            np.fromiter((row.estimate for row in rows), dtype=float, count=len(rows)),
            np.fromiter((row.standard_error for row in rows), dtype=float, count=len(rows)),
            baseline_sd=scale,
        )
    except ArithmeticError:
        refuse(_NUMERICAL)
    return HistoricalPrior._from_fit(fit, rows, scale, effect_distribution)


_ALGORITHM = "historical-normal-half-normal-v1"
_MIN_TRAINING = 5
_MIN_HOLDOUT = 30
_PREDICTIVE_TAIL = 0.05
_COVERAGE_LIMITS = (0.85, 0.95)
_BOOTSTRAP_SEED = 20261120
_ROSTER_SEED = 20261121
_ROSTER_DRAWS = 50_000

_ReceiptPins = tuple[tuple[str, str, datetime], ...]
_TrainingFailure = Literal["training_incomplete", "training_too_small", "training_numeric"]
_HoldoutFailure = Literal[
    "holdout_incomplete", "holdout_too_small", "holdout_numeric", "coverage", "score"
]


@dataclass(frozen=True, slots=True)
class Baseline:
    """Zero-centered Normal benchmark declared before the training experiments begin."""

    sd: float
    rationale: str
    elicited_at: datetime


@dataclass(frozen=True, slots=True)
class PriorHeader:
    """Register the training and validation cohorts, target, benchmark, and win threshold."""

    history: History
    baseline: Baseline
    direction: Literal["increase", "decrease"]
    threshold: float

    def __post_init__(self) -> None:
        history, baseline = self.history, self.baseline
        eid = history.target.experiment_id
        elicited = _aware(baseline.elicited_at, eid)
        if elicited > _aware(history.cutoff, eid) or any(
            elicited > _aware(member.enrollment_start, member.experiment_id)
            for member in history.training.roster.members
        ):
            refuse(_CHRONOLOGY, experiment_id=eid, reason="baseline declared after training began")
        if _aware(history.holdout.registered_at, eid) > _aware(history.frozen_at, eid):
            refuse(_CHRONOLOGY, experiment_id=eid, reason="holdout registered after freeze")
        if not history.holdout.roster.new_setting_independent_draw:
            refuse(
                _TARGET, experiment_id=eid, reason="holdout is not declared as independent draws"
            )
        if not isfinite(baseline.sd) or baseline.sd <= 0 or not baseline.rationale.strip():
            refuse(
                _TARGET,
                experiment_id=eid,
                reason="baseline requires a positive scale and rationale",
            )
        if self.direction not in ("increase", "decrease") or not isfinite(
            self.threshold / baseline.sd
        ):
            refuse(_TARGET, experiment_id=eid, reason="invalid effect direction or threshold")

    def _orient(self, value: float) -> float:
        return -value if self.direction == "decrease" else value

    def _pair(self, row: _Admission) -> tuple[float, float]:
        record = row.record
        assert record is not None and record.y is not None and record.se is not None
        return self._orient(record.y), record.se


@dataclass(frozen=True, slots=True)
class FrozenPrior:
    """A fitted or unavailable candidate bound to its declarations and archive receipts."""

    header: PriorHeader
    identity: str = field(init=False)
    training: tuple[_Admission, ...]
    training_pins: _ReceiptPins
    _fit: FittedEffects | None = field(repr=False, compare=False)
    _failure: _TrainingFailure | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "identity", _freeze_identity(self.header, self.training_pins))

    def historical_win_counts(self) -> WinCounts | None:
        """Estimate how many training experiments truly beat the threshold, without a holdout."""
        if self._fit is None:
            return None
        try:
            return self._historical_win_counts(self._fit)
        except ArithmeticError:
            refuse(_NUMERICAL)

    def _historical_win_counts(self, fit: FittedEffects) -> WinCounts:
        return fit.roster_win_counts(
            threshold=self.header._orient(self.header.threshold),
            draws=_ROSTER_DRAWS,
            seed=_ROSTER_SEED,
        )


@dataclass(frozen=True, slots=True)
class PriorPrediction:
    """Compare the chance a new experiment wins with the count of true historical wins."""

    future_win_probability: float
    roster_win_counts: WinCounts


@dataclass(frozen=True, slots=True)
class PriorEvaluation:
    """Validation result for the unchanged prior on an independent, later cohort."""

    frozen: FrozenPrior
    evaluated_at: datetime
    holdout: tuple[_Admission, ...]
    holdout_pins: _ReceiptPins
    failures: tuple[_TrainingFailure | _HoldoutFailure, ...]
    statistics: HoldoutStatistics | None
    covered_count: int | None
    prediction: PriorPrediction | None

    identity: str = field(init=False)

    def __post_init__(self) -> None:
        identity = _digest(
            {
                "frozen": self.frozen.identity,
                "evaluated_at": self.evaluated_at,
                "holdout_pins": self.holdout_pins,
                "failures": self.failures,
            }
        )
        object.__setattr__(self, "identity", identity)

    @property
    def qualified(self) -> bool:
        """Whether both held-out checks passed."""
        return not self.failures

    @property
    def retained_baseline(self) -> Baseline | None:
        """Benchmark to use instead if the learned prior did not qualify."""
        return None if self.qualified else self.frozen.header.baseline

    def readout_win_probability(self, standard_error: float) -> float | None:
        """Probability a new noisy estimate clears the threshold, if the prior qualified."""
        if not self.qualified:
            return None
        header, fit = self.frozen.header, self.frozen._fit
        assert fit is not None
        return fit.readout_tail(header._orient(header.threshold), standard_error=standard_error)


@dataclass(frozen=True, slots=True)
class PriorUpdate:
    """Threshold probability for the registered target's true effect, or why it is unavailable."""

    qualification_identity: str
    updated_at: datetime
    target: _Admission
    target_pins: _ReceiptPins
    win_probability: float | None
    failure: Literal["target_numeric"] | None = None


def _digest(parts: Mapping[str, object]) -> str:
    return "sha256:" + sha256(canonical_json_bytes(parts)).hexdigest()


def _pins(receipts: Mapping[str, PinnedRun]) -> _ReceiptPins:
    return tuple(
        (eid, receipts[eid].expected_manifest, receipts[eid].available_at)
        for eid in sorted(receipts)
    )


def _freeze_identity(header: PriorHeader, pins: _ReceiptPins) -> str:
    history, baseline = header.history, header.baseline
    sampling = history.sampling_basis
    return _digest(
        {
            "algorithm": _ALGORITHM,
            "package_version": __version__,
            "sampling_profile": _PROFILE,
            "sampling_basis": None
            if sampling is None
            else (sampling.declared_at, sampling.rationale),
            "training": (
                history.training.registered_at,
                history.training.roster.model_dump(mode="json"),
            ),
            "holdout": (
                history.holdout.registered_at,
                history.holdout.roster.model_dump(mode="json"),
            ),
            "target": history.target.model_dump(mode="json"),
            "cutoff": history.cutoff,
            "frozen_at": history.frozen_at,
            "baseline": (baseline.sd, baseline.rationale, baseline.elicited_at),
            "direction": header.direction,
            "threshold": header.threshold,
            "training_pins": pins,
        }
    )


def fit_prior(header: PriorHeader, receipts: Mapping[str, PinnedRun]) -> FrozenPrior:
    """Freeze the original declarations and admitted training receipt pins."""
    receipts = dict(receipts)
    rows = capture_phase(header.history, "training", receipts)
    pins = _pins(receipts)
    if any(row.record is None for row in rows):
        return FrozenPrior(header, rows, pins, None, "training_incomplete")
    if len(rows) < _MIN_TRAINING:
        return FrozenPrior(header, rows, pins, None, "training_too_small")
    data = np.array([header._pair(row) for row in rows])
    try:
        fit = fit_effects(data[:, 0], data[:, 1], baseline_sd=header.baseline.sd)
    except (ArithmeticError, ValueError):
        return FrozenPrior(header, rows, pins, None, "training_numeric")
    return FrozenPrior(header, rows, pins, fit, None)


def _score_holdout(
    fit: FittedEffects, header: PriorHeader, holdout: tuple[_Admission, ...]
) -> tuple[HoldoutStatistics, int]:
    gains = np.empty(len(holdout))
    covered = np.empty(len(holdout), dtype=np.bool_)
    intervals: dict[float, tuple[float, float]] = {}
    for index, row in enumerate(holdout):
        effect, se = header._pair(row)
        if se not in intervals:
            intervals[se] = (
                fit.readout_quantile(
                    tail_probability=_PREDICTIVE_TAIL, standard_error=se, upper=False
                ),
                fit.readout_quantile(tail_probability=_PREDICTIVE_TAIL, standard_error=se),
            )
        low, high = intervals[se]
        covered[index] = low <= effect <= high
        baseline_score = baseline_log_readout_density(
            effect, baseline_sd=header.baseline.sd, standard_error=se
        )
        gains[index] = fit.log_readout_density(effect, standard_error=se) - baseline_score
    return holdout_statistics(gains, covered, seed=_BOOTSTRAP_SEED), int(np.count_nonzero(covered))


def evaluate_prior(
    frozen: FrozenPrior,
    receipts: Mapping[str, PinnedRun],
    *,
    expected_identity: str,
    evaluated_at: datetime,
) -> PriorEvaluation:
    """Check the frozen identity before examining the separate holdout."""
    if not isinstance(frozen, FrozenPrior):
        refuse(
            _UNSUPPORTED, experiment_id="holdout", reason="a frozen historical prior is required"
        )
    header = frozen.header
    if frozen.identity != expected_identity:
        refuse(
            _IDENTITY,
            experiment_id=header.history.target.experiment_id,
            reason="different frozen prior",
        )
    receipts = dict(receipts)
    rows = capture_phase(header.history, "holdout", receipts, qualification_at=evaluated_at)
    failures: list[_TrainingFailure | _HoldoutFailure] = []
    if frozen._failure is not None:
        failures.append(frozen._failure)
    if any(row.record is None for row in rows):
        failures.append("holdout_incomplete")
    elif len(rows) < _MIN_HOLDOUT:
        failures.append("holdout_too_small")
    statistics, covered, prediction = None, None, None
    if not failures:
        fit = frozen._fit
        assert fit is not None
        try:
            statistics, covered = _score_holdout(fit, header, rows)
            lower, upper = statistics.coverage_interval
            if not _COVERAGE_LIMITS[0] <= lower <= upper <= _COVERAGE_LIMITS[1]:
                failures.append("coverage")
            if not statistics.lower_score_gain > 0:
                failures.append("score")
            if not failures:
                threshold = header._orient(header.threshold)
                prediction = PriorPrediction(
                    fit.true_effect_tail(threshold), frozen._historical_win_counts(fit)
                )
        except (ArithmeticError, ValueError):
            failures.append("holdout_numeric")
    return PriorEvaluation(
        frozen,
        evaluated_at,
        rows,
        _pins(receipts),
        tuple(failures),
        statistics,
        covered,
        prediction,
    )


def update_prior(
    evaluation: PriorEvaluation,
    receipts: Mapping[str, PinnedRun],
    *,
    expected_identity: str,
    updated_at: datetime,
) -> PriorUpdate:
    """Condition a qualified frozen model on its original target's native readout."""
    if not isinstance(evaluation, PriorEvaluation):
        refuse(
            _UNSUPPORTED, experiment_id="target", reason="an evaluated historical prior is required"
        )
    identity = evaluation.identity
    header = evaluation.frozen.header
    eid = header.history.target.experiment_id
    if identity != expected_identity:
        refuse(_IDENTITY, experiment_id=eid, reason="different qualification evidence")
    if not evaluation.qualified:
        refuse(_UNSUPPORTED, experiment_id=eid, reason="the historical prior did not qualify")
    receipts = dict(receipts)
    (row,) = capture_phase(
        header.history,
        "target",
        receipts,
        qualification_at=evaluation.evaluated_at,
        update_at=updated_at,
    )
    pins = _pins(receipts)
    if row.record is None:
        return PriorUpdate(identity, updated_at, row, pins, None)
    fit = evaluation.frozen._fit
    assert fit is not None
    effect, se = header._pair(row)
    try:
        probability = fit.update(effect, standard_error=se).tail(header._orient(header.threshold))
    except (ArithmeticError, ValueError):
        return PriorUpdate(identity, updated_at, row, pins, None, "target_numeric")
    return PriorUpdate(identity, updated_at, row, pins, probability)
