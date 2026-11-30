"""Local historical qualification and update with synthetic native terminal runs."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from math import sqrt
from typing import cast
from zoneinfo import ZoneInfo

import polars as pl
import pytest

from increment import from_frame, run
from increment.errors import CapabilityError, InvalidRequestError
from increment.frame import MetricSpec
from increment.historical_prior import (
    Baseline,
    Cohort,
    ExperimentEffect,
    History,
    PinnedRun,
    PriorEvaluation,
    PriorHeader,
    SamplingBasis,
    evaluate_prior,
    fit_prior,
    fit_treatment_effect_prior,
    update_prior,
)
from increment.historical_prior_evidence import capture_phase
from increment.semantics.design import Randomized
from increment.store import Run
from increment.synthesis import Member
from tests.test_replication_evidence import _member, _roster

_REGISTRY = datetime(2025, 1, 1, tzinfo=UTC)
_DAY = timedelta(days=1)
_FREEZE = _REGISTRY + 4 * _DAY
_EVALUATED = _REGISTRY + 9 * _DAY
_UPDATED = _REGISTRY + 15 * _DAY
_TRAIN = (-0.4375, -0.46875, -0.5, -0.53125, -0.5625)


def _slot(name: str, enroll_day: int) -> Member:
    return _member(name).model_copy(
        update={"intervention_class": "checkout", "enrollment_start": _REGISTRY + enroll_day * _DAY}
    )


def _training(registered: int) -> tuple[Member, ...]:
    return tuple(_slot(f"train-{i}", 1) for i in range(registered))


def _header(heldout: int, *, training: int = 5) -> PriorHeader:
    cohort = _roster(*(_slot(f"holdout-{i:03}", 6) for i in range(heldout))).model_copy(
        update={"model": "exchangeable", "new_setting_independent_draw": True}
    )
    return PriorHeader(
        history=History(
            training=Cohort(_roster(*_training(training)), _REGISTRY),
            holdout=Cohort(cohort, _REGISTRY),
            target=_slot("later-target", 12),
            cutoff=_FREEZE - _DAY,
            frozen_at=_FREEZE,
            sampling_basis=SamplingBasis(_REGISTRY, "Equal-variance independent unit errors"),
        ),
        baseline=Baseline(
            sd=0.5, rationale="Plausible signed changes by domain review", elicited_at=_REGISTRY
        ),
        direction="decrease",
        threshold=-0.5625,
    )


def test_holdout_registration_after_freeze_is_rejected_across_the_repeated_hour():
    header = _header(1)
    time = datetime(2025, 11, 2, 1, 45, tzinfo=ZoneInfo("America/New_York"))
    holdout = header.history.holdout
    later = holdout.roster.members[0].model_copy(update={"enrollment_start": time + _DAY})
    history = replace(
        header.history,
        frozen_at=time,
        holdout=replace(
            holdout,
            roster=holdout.roster.model_copy(update={"members": (later,)}),
            registered_at=time.replace(minute=15, fold=1),
        ),
        target=header.history.target.model_copy(update={"enrollment_start": time + 2 * _DAY}),
    )
    with pytest.raises(InvalidRequestError) as error:
        replace(header, history=history)
    assert error.value.code == "portfolio.historical_prior.chronology"


def test_qualification_before_freeze_is_rejected_across_the_repeated_hour():
    history = _header(1).history
    time = datetime(2025, 11, 2, 1, 15, tzinfo=ZoneInfo("America/New_York"), fold=1)
    holdout = history.holdout
    later = holdout.roster.members[0].model_copy(update={"enrollment_start": time + _DAY})
    history = replace(
        history,
        frozen_at=time,
        holdout=replace(holdout, roster=holdout.roster.model_copy(update={"members": (later,)})),
        target=history.target.model_copy(update={"enrollment_start": time + 2 * _DAY}),
    )
    with pytest.raises(InvalidRequestError) as error:
        capture_phase(history, "holdout", {}, qualification_at=time.replace(minute=45, fold=0))
    assert error.value.code == "portfolio.historical_prior.chronology"


def test_missing_history_cutoff_has_a_coded_error():
    import pandas as pd

    with pytest.raises(InvalidRequestError) as error:
        replace(_header(1).history, cutoff=cast("datetime", pd.NaT))
    assert error.value.code == "portfolio.historical_prior.chronology"


def _native_pin(member: Member, effect: float) -> PinnedRun:
    # Balanced realized counts under declared independent assignment. The arm
    # means differ by effect and both sample variances are 200 * .5**2 / 199.
    control = [9.5, 10.5] * 100
    experiment, reader = from_frame(
        pl.DataFrame(
            {
                "unit": range(400),
                "arm": ["control"] * 200 + ["treatment"] * 200,
                "rev": control + [value + effect for value in control],
            }
        ),
        shape="summary",
        unit="unit",
        group="arm",
        experiment_id=member.experiment_id,
        metrics=[MetricSpec(name="rev", type="mean")],
        design=Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme="independent",
        ),
    )
    terminal = run(experiment, reader, run_id=f"{member.experiment_id}-terminal").run
    assert isinstance(terminal, Run)
    assert member.enrollment_start is not None
    synthetic_at = member.enrollment_start + _DAY
    synthetic_run = replace(terminal, captured_at=synthetic_at, committed_at=synthetic_at)
    # The manifest covers the synthetic stored timestamps, not the live clock.
    return PinnedRun(synthetic_run, synthetic_run.manifest_hash, synthetic_at)


def _pins(members: tuple[Member, ...], effects: tuple[float, ...]) -> dict[str, PinnedRun]:
    return {
        member.experiment_id: _native_pin(member, effect)
        for member, effect in zip(members, effects, strict=True)
    }


@pytest.fixture(scope="module")
def training_pins() -> dict[str, PinnedRun]:
    return _pins(_training(5), _TRAIN)


def test_historical_win_counts_are_available_without_qualifying_future_predictions(
    training_pins,
) -> None:
    # The historical roster is fixed; this is not a prediction for a new study.
    candidate = fit_prior(_header(1), training_pins)
    wins = candidate.historical_win_counts()
    assert wins is not None
    assert sum(wins.probabilities) == pytest.approx(1)
    # Independent integration over the historical true effects.
    assert sum(k * p for k, p in enumerate(wins.probabilities)) == pytest.approx(
        0.313058739, abs=0.025
    )


def test_reconstruction_requires_original_declarations_and_training_pins(training_pins):
    header = _header(1)
    frozen = fit_prior(header, training_pins)
    reconstructed = fit_prior(_header(1), dict(reversed(training_pins.items())))
    assert reconstructed.identity == frozen.identity
    holdout = _pins(header.history.holdout.roster.members, (-0.359375,))
    initial = evaluate_prior(
        frozen, holdout, expected_identity=frozen.identity, evaluated_at=_EVALUATED
    )
    repeated = evaluate_prior(
        reconstructed, holdout, expected_identity=frozen.identity, evaluated_at=_EVALUATED
    )
    assert repeated.identity == initial.identity
    assert repeated.failures == ("holdout_too_small",)

    eid = "holdout-000"
    updated_stamp = {eid: replace(holdout[eid], available_at=holdout[eid].available_at + _DAY)}
    reevaluated = evaluate_prior(
        reconstructed, updated_stamp, expected_identity=frozen.identity, evaluated_at=_EVALUATED
    )
    assert reevaluated.failures == repeated.failures
    assert reevaluated.identity != repeated.identity

    member = header.history.training.roster.members[0]
    changed = {**training_pins, member.experiment_id: _native_pin(member, -0.25)}
    substituted_run = fit_prior(header, changed)
    substituted_baseline = fit_prior(
        replace(header, baseline=replace(header.baseline, rationale="Different review")),
        training_pins,
    )
    for substitution in (substituted_run, substituted_baseline):
        assert substitution.identity != frozen.identity
        # These receipts would instead fail on an undeclared holdout slot if opened.
        with pytest.raises(InvalidRequestError) as error:
            evaluate_prior(
                substitution,
                training_pins,
                expected_identity=frozen.identity,
                evaluated_at=_EVALUATED,
            )
        assert error.value.code == "synthesis.identity_conflict"
        assert error.value.context["experiment_id"] == header.history.target.experiment_id


def test_evaluator_preserves_incomplete_roster_and_does_not_fit_a_complete_four(training_pins):
    for size, failure in ((4, "training_too_small"), (5, "training_incomplete")):
        header = _header(1, training=size)
        receipts = {eid: pin for eid, pin in training_pins.items() if eid != "train-4"}
        frozen = fit_prior(header, receipts)
        result = evaluate_prior(
            frozen, {}, expected_identity=frozen.identity, evaluated_at=_EVALUATED
        )
        assert failure in result.failures
        assert result.retained_baseline is header.baseline
        assert result.prediction is None
        assert frozen.historical_win_counts() is None
        assert tuple(row.member.experiment_id for row in frozen.training) == tuple(
            member.experiment_id for member in header.history.training.roster.members
        )
        if size == 5:
            missing = frozen.training[-1]
            assert missing.record is None and missing.reason is not None
            assert missing.reason.code == "synthesis.incomplete_roster"
        holdout_reason = result.holdout[0].reason
        assert holdout_reason is not None and holdout_reason.code == "synthesis.incomplete_roster"


def test_point_coverage_does_not_replace_the_declared_baseline(training_pins):
    header = _header(30)
    frozen = fit_prior(header, training_pins)
    holdout = _pins(header.history.holdout.roster.members, (-0.359375,) * 27 + (-0.65625,) * 3)
    result = evaluate_prior(
        frozen, holdout, expected_identity=frozen.identity, evaluated_at=_EVALUATED
    )

    assert result.failures == ("coverage",)
    assert result.retained_baseline is header.baseline
    assert result.covered_count == 27
    assert result.statistics is not None
    assert result.statistics.coverage_interval == pytest.approx((0.76140214, 0.97218445), abs=5e-7)
    # Independent linear-tau integration gives per-pair gains .37209973 and
    # .55248732 against the noisy baseline. The 5% Binomial(30, .1) quantile is 1.
    assert result.statistics.lower_score_gain == pytest.approx(0.37811265, abs=1e-7)
    with pytest.raises(CapabilityError) as error:
        update_prior(result, {}, expected_identity=result.identity, updated_at=_UPDATED)
    assert error.value.code == "synthesis.unsupported_evidence"

    shorter = fit_prior(_header(29), training_pins)
    below_floor = evaluate_prior(
        shorter,
        {key: value for key, value in holdout.items() if key != "holdout-029"},
        expected_identity=shorter.identity,
        evaluated_at=_EVALUATED,
    )
    assert below_floor.failures == ("holdout_too_small",)
    assert below_floor.statistics is None


@pytest.mark.slow
def test_local_example_qualifies_and_updates_only_the_original_decrease_target(training_pins):
    header = _header(110)
    frozen = fit_prior(header, training_pins)
    members = header.history.holdout.roster.members
    heldout = _pins(members, (-0.359375,) * 100 + (-0.65625,) * 10)
    evaluation = evaluate_prior(
        frozen, heldout, expected_identity=frozen.identity, evaluated_at=_EVALUATED
    )
    assert evaluation.qualified and evaluation.retained_baseline is None
    assert evaluation.covered_count == 100
    assert evaluation.statistics is not None
    lower, upper = evaluation.statistics.coverage_interval
    assert 0.85 <= lower <= upper <= 0.95
    assert evaluation.statistics.lower_score_gain > 0

    # Independent integration over tau: jointly posterior latent, noisy and
    # updated target tails at the original raw threshold (strictly below -.5625).
    assert evaluation.prediction is not None
    assert evaluation.prediction.future_win_probability == pytest.approx(0.117115803, abs=1e-8)
    assert evaluation.readout_win_probability(0.5 * sqrt(2 / 199)) == pytest.approx(
        0.195628075, abs=1e-8
    )
    wins = evaluation.prediction.roster_win_counts.probabilities
    assert sum(wins) == pytest.approx(1)
    assert sum(k * p for k, p in enumerate(wins)) == pytest.approx(0.313058739, abs=0.025)

    target_runs = _pins((header.history.target,), (-0.625,))
    update = update_prior(
        evaluation, target_runs, expected_identity=evaluation.identity, updated_at=_UPDATED
    )
    assert update.win_probability == pytest.approx(0.551723070, abs=1e-8)
    assert update.target.record is not None
    assert update.target.record.y == pytest.approx(-0.625)
    assert update.qualification_identity == evaluation.identity
    with pytest.raises(InvalidRequestError) as error:
        update_prior(
            evaluation, training_pins, expected_identity=evaluation.identity, updated_at=_UPDATED
        )
    assert error.value.code == "synthesis.identity_conflict"
    with pytest.raises(CapabilityError) as error:
        update_prior(
            cast(PriorEvaluation, update),
            target_runs,
            expected_identity=evaluation.identity,
            updated_at=_UPDATED,
        )
    assert error.value.code == "synthesis.unsupported_evidence"

    unfavorable = evaluate_prior(
        frozen,
        {**heldout, **_pins(members[-10:], (0.5,) * 10)},
        expected_identity=frozen.identity,
        evaluated_at=_EVALUATED,
    )
    assert unfavorable.covered_count == 100 and unfavorable.failures == ("score",)
    assert unfavorable.retained_baseline is header.baseline
    with pytest.raises(InvalidRequestError) as error:
        update_prior(
            evaluation, target_runs, expected_identity=unfavorable.identity, updated_at=_UPDATED
        )
    assert error.value.code == "synthesis.identity_conflict"


def test_three_raw_estimates_learn_and_apply_a_prior_without_a_holdout() -> None:
    history = (
        ExperimentEffect("north", -0.03, 0.018),
        ExperimentEffect("south", 0.04, 0.035),
        ExperimentEffect("west", 0.105, 0.08),
    )
    prior = fit_treatment_effect_prior(history, prior_scale=0.12)
    # Independent Cholesky Normal likelihood and linear-tau integration.
    before = prior.summarize(threshold=0.025)
    assert before.interval == pytest.approx((-0.130273961119, 0.170976165574), abs=1e-8)
    assert before.probability_above == pytest.approx(0.389969007191, abs=1e-8)
    posterior = prior.update(ExperimentEffect("east", 0.07, 0.025), threshold=0.025)
    assert posterior.interval == pytest.approx((0.020685449583, 0.102161336124), abs=1e-8)
    assert posterior.probability_above == pytest.approx(0.928890566326, abs=1e-8)
    assert prior.summarize(threshold=0.025) == before


def test_a_training_experiment_cannot_be_counted_twice() -> None:
    row = ExperimentEffect("north", -0.03, 0.018)
    reused_id = replace(row, estimate=0.04)
    with pytest.raises(InvalidRequestError) as error:
        fit_treatment_effect_prior((row, reused_id), prior_scale=0.12)
    assert error.value.code == "historical_prior.duplicate_experiment"
    prior = fit_treatment_effect_prior((row,), prior_scale=0.12)
    with pytest.raises(InvalidRequestError) as error:
        prior.update(reused_id)
    assert error.value.code == "historical_prior.duplicate_experiment"


@pytest.mark.slow
def test_student_t_history_predicts_and_updates_true_effects() -> None:
    history = (
        ExperimentEffect("north", -0.45, 0.30),
        ExperimentEffect("south", 0.33, 0.35),
        ExperimentEffect("west", 1.70, 0.40),
    )
    prior = fit_treatment_effect_prior(history, prior_scale=1.0, effect_distribution="student_t")
    before = prior.summarize(threshold=0.25)
    after = prior.update(ExperimentEffect("east", 0.65, 0.37), threshold=0.25)
    # Generalized Laguerre integration of the Gamma precision, with separate
    # high-order quadrature over the population mean and spread.
    assert before.interval == pytest.approx((-1.98653, 2.57964), abs=1e-4)
    assert before.probability_above == pytest.approx(0.528684, abs=1e-5)
    assert after.interval == pytest.approx((0.042086, 1.160159), abs=1e-5)
    assert after.probability_above == pytest.approx(0.846989, abs=1e-5)


@pytest.mark.slow
def test_student_t_fits_a_large_heterogeneous_history() -> None:
    history = tuple(ExperimentEffect(str(i), (-1.0) ** i, 0.10) for i in range(1000))
    prior = fit_treatment_effect_prior(history, prior_scale=1.0, effect_distribution="student_t")
    summary = prior.summarize()
    assert summary.probability_above == pytest.approx(0.5, abs=1e-7)
    lower, upper = summary.interval
    assert upper == pytest.approx(-lower, abs=1e-7)
    assert 1.5 < upper < 2.5


def test_student_t_refuses_when_quadrature_weights_underflow() -> None:
    with pytest.raises(CapabilityError) as error:
        fit_treatment_effect_prior(
            (ExperimentEffect("old", 0.0, 5e-324),),
            prior_scale=1.0,
            effect_distribution="student_t",
        )
    assert error.value.code == "historical_prior.numerical_range"


_PAST = (
    ExperimentEffect("checkout-3", 0.105, 0.08),
    ExperimentEffect("checkout-1", -0.03, 0.018),
    ExperimentEffect("checkout-2", 0.04, 0.035),
)
_TARGET = {
    "experiment_id": "checkout-7",
    "metric": "conversion",
    "treatment": "treatment",
    "control": "control",
}
# The documented wire shape: original rows in experiment-ID order.
_HISTORY = [
    {"experiment_id": "checkout-1", "estimate": -0.03, "standard_error": 0.018},
    {"experiment_id": "checkout-2", "estimate": 0.04, "standard_error": 0.035},
    {"experiment_id": "checkout-3", "estimate": 0.105, "standard_error": 0.08},
]


def _wire(family="normal", **changes):
    distribution = {
        "type": "historical",
        "version": 1,
        "effect_distribution": family,
        "prior_scale": 0.12,
        "target": _TARGET,
        "history": _HISTORY,
    }
    return {"type": "relative_lift", "distribution": distribution | changes}


def _without(key):
    payload = _wire()
    distribution = {name: value for name, value in payload["distribution"].items() if name != key}
    return {"type": "relative_lift", "distribution": distribution}


def _declared(family="normal", history=_PAST, **target):
    fit = fit_treatment_effect_prior(history, prior_scale=0.12, effect_distribution=family)
    return fit.as_relative_lift_prior(**(_TARGET | target))


_DECLARATION_YAML = """
metric: conversion
prior:
  type: relative_lift
  distribution:
    type: historical
    version: 1
    effect_distribution: {family}
    prior_scale: 0.12
    target: {{experiment_id: checkout-7, metric: conversion, treatment: treatment, control: control}}
    history:
      - {{experiment_id: checkout-3, estimate: 0.105, standard_error: 0.08}}
      - {{experiment_id: checkout-1, estimate: -0.03, standard_error: 0.018}}
      - {{experiment_id: checkout-2, estimate: 0.04, standard_error: 0.035}}
"""


@pytest.mark.parametrize("family", ["normal", "student_t"])
def test_exported_fit_round_trips_through_python_yaml_and_compiled_plan(family) -> None:
    import yaml

    from increment._analysis_config import prior_from_spec
    from increment.decision import RelativeArmDecisionProcedure
    from increment.decision_wire import compiled_plan_from_json, compiled_plan_to_json
    from increment.plan import compile_decision_plan
    from increment.semantics.models import AnalysisPlan, ConversionMetric, ExperimentMetric

    declared = _declared(family)
    assert declared.model_dump(mode="json") == _wire(family)
    assert MetricSpec(name="conversion", type="conversion", prior=_wire(family)).prior == declared
    binding = ExperimentMetric.model_validate(
        yaml.safe_load(_DECLARATION_YAML.format(family=family))
    )
    assert prior_from_spec(binding.prior) == declared
    compiled = compile_decision_plan(
        AnalysisPlan(primary=binding),
        [ConversionMetric(name="conversion", entity="user_id", fact="orders")],
    )
    restored = compiled_plan_from_json(compiled_plan_to_json(compiled)).procedures["conversion"]
    assert isinstance(restored, RelativeArmDecisionProcedure)
    assert restored.prior == declared


def test_declaration_bytes_ignore_history_order_and_keep_numerically_identical_studies() -> None:
    from increment._canonical import canonical_json_bytes

    reordered = _declared(history=_PAST[::-1])
    assert canonical_json_bytes(reordered.model_dump(mode="json")) == canonical_json_bytes(_wire())
    twins = _declared(
        history=(ExperimentEffect("south", 0.02, 0.03), ExperimentEffect("north", 0.02, 0.03))
    )
    assert twins.model_dump(mode="json")["distribution"]["history"] == [
        {"experiment_id": "north", "estimate": 0.02, "standard_error": 0.03},
        {"experiment_id": "south", "estimate": 0.02, "standard_error": 0.03},
    ]


def test_family_or_one_standard_error_changes_the_analysis_hash_but_not_the_metric_hash() -> None:
    from pydantic import TypeAdapter

    from increment.declarations import thaw
    from increment.kernel.contracts import metric_hash
    from increment.semantics.models import Metric

    frame = pl.DataFrame(
        {
            "unit": [f"u{i}" for i in range(8)],
            "arm": ["control", "treatment"] * 4,
            "conversion": [0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0],
        }
    )

    def hashes(prior):
        experiment, reader = from_frame(
            frame,
            shape="summary",
            unit="unit",
            group="arm",
            experiment_id="checkout-7",
            design=Randomized(control_group="control", allocation={"control": 1, "treatment": 1}),
            metrics=[MetricSpec(name="conversion", type="conversion", prior=prior)],
        )
        reader.close()
        metric = TypeAdapter(Metric).validate_python(thaw(experiment.metrics["conversion"]))
        return experiment.analysis_spec_hash, metric_hash(metric)

    analysis, metric = hashes(_declared())
    assert hashes(_declared(history=_PAST[::-1])) == (analysis, metric)
    wider = (replace(_PAST[0], standard_error=0.081), *_PAST[1:])
    for changed in (_declared("student_t"), _declared(history=wider)):
        changed_analysis, changed_metric = hashes(changed)
        assert changed_analysis != analysis
        assert changed_metric == metric


@pytest.mark.parametrize(
    ("payload", "code"),
    [
        (
            _wire(history=[_HISTORY[0] | {"estimate": float("nan")}]),
            "historical_prior.invalid_input",
        ),
        (_wire(history=[_HISTORY[0] | {"standard_error": 0.0}]), "historical_prior.invalid_input"),
        (_wire(prior_scale=0.0), "historical_prior.invalid_input"),
        (_wire(history=[_HISTORY[0] | {"experiment_id": " "}]), "historical_prior.invalid_input"),
        (_wire(history=[_HISTORY[0], _HISTORY[0]]), "historical_prior.duplicate_experiment"),
        (
            _wire(target=_TARGET | {"experiment_id": "checkout-1"}),
            "historical_prior.duplicate_experiment",
        ),
        (_wire(target=_TARGET | {"treatment": "control"}), "historical_prior.invalid_input"),
        (_wire(history=[]), "historical_prior.invalid_input"),
    ],
    ids=[
        "nonfinite-estimate",
        "zero-standard-error",
        "zero-scale",
        "blank-id",
        "repeated-id",
        "target-in-history",
        "identical-arms",
        "empty-history",
    ],
)
def test_malformed_declaration_is_refused_when_loading_yaml(payload, code) -> None:
    import yaml

    from increment.semantics.models import ExperimentMetric

    text = yaml.safe_dump({"metric": "conversion", "prior": payload})
    with pytest.raises(InvalidRequestError) as raised:
        ExperimentMetric.model_validate(yaml.safe_load(text))
    assert raised.value.code == code


def test_export_refuses_the_target_in_its_own_history_and_identical_arms() -> None:
    with pytest.raises(InvalidRequestError) as included:
        _declared(experiment_id="checkout-2")
    assert included.value.code == "historical_prior.duplicate_experiment"
    assert included.value.context == {"experiment_id": "checkout-2"}
    with pytest.raises(InvalidRequestError) as same_arms:
        _declared(treatment="control")
    assert same_arms.value.code == "historical_prior.invalid_input"


@pytest.mark.parametrize(
    ("payload", "code"),
    [
        (_wire(version=2), "model.field.literal"),
        (_wire(version=True), "model.field.literal"),
        (_without("effect_distribution"), "model.field.missing"),
        (_wire("cauchy"), "model.field.literal"),
        (_wire(nu=4), "model.field.unknown"),
        (_wire(type="historical_normal"), "model.field.literal"),
        (_wire()["distribution"], "model.field.literal"),
        (_without("type"), "model.field.literal"),
    ],
    ids=[
        "unknown-version",
        "boolean-version",
        "missing-family",
        "unknown-family",
        "fixed-tuning-field",
        "alias-tag",
        "bare-historical",
        "untagged-historical",
    ],
)
def test_only_the_tagged_version_one_spelling_decodes(payload, code) -> None:
    from increment.errors import CodedError
    from increment.estimation.priors import prior_from_payload

    with pytest.raises(CodedError) as raised:
        prior_from_payload(payload)
    assert raised.value.code == code
