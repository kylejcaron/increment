"""Across-trial associations from original paired native estimates."""

import json
from datetime import UTC, datetime

import ibis
import numpy as np
import pytest

from increment import Randomized, from_definitions, from_frame
from increment.artifacts import SourceSnapshotEvidence
from increment.errors import CodedError
from increment.portfolio import (
    EvidenceCorpus,
    JointProtocol,
    TrialEvidence,
    capture_joint,
    estimate_trial_relationship,
)
from tests._unit_boundary import backend_fixture
from tests.capability_consumers_auxiliary import assert_refusal, assert_support
from tests.portfolio.test_corpus import _experiment, _registration, _trial_frame
from tests.portfolio.test_corpus import four_metric_corpus as four_metric_corpus

_EFFECTS = ((-4, -4), (0, -2), (2, -1), (2, 7))
_METRICS = ("quality", "spend")


@backend_fixture()
def backend():
    connection = ibis.duckdb.connect()
    try:
        yield connection
    finally:
        connection.disconnect()


def _assemble_corpus(captures):
    trials = tuple(
        TrialEvidence.capture(
            _registration(pair.run.experiment_id, pair.run.manifest_hash), pair.run, joint=pair
        )
        for pair in captures
    )
    return EvidenceCorpus.from_json(
        EvidenceCorpus(trials=trials, selection="outcome_independent").to_json()
    )


@pytest.fixture(scope="module")
def restored_corpus():
    captures = []
    for i, effects in enumerate(_EFFECTS):
        exp, reader = _experiment(
            f"trial-{i}", {"C": (0, 0), "A": (3, 4), "B": effects}, varied_arms=True
        )
        try:
            captures.append(
                capture_joint(exp, reader, protocol=JointProtocol(metrics=_METRICS[::-1]))
            )
        finally:
            reader.close()
    return _assemble_corpus(captures)


@pytest.fixture(scope="module")
def two_arm_corpus():
    captures = []
    for i in range(5):
        experiment, reader = _experiment(f"numerical-{i}", {"C": (0, 0), "B": (1, 1)})
        with reader:
            captures.append(
                capture_joint(experiment, reader, protocol=JointProtocol(metrics=_METRICS))
            )
    return _assemble_corpus(captures)


def _estimate_archived_effects(corpus, effects, sampling):
    # Keep native run identities while supplying exact synthetic values at
    # the archive boundary, independent of the per-unit estimators' rounding.
    payload = json.loads(corpus.to_json())
    payload["trials"] = payload["trials"][: len(effects)]
    for trial, point, covariance in zip(payload["trials"], effects, sampling, strict=True):
        trial["covariance"] = covariance.tolist()
        for effect in trial["effects"]:
            metric = effect["identity"]["key"]["metric"]
            j = _METRICS.index(metric)
            effect["estimate"] = float(point[j])
            effect["standard_error"] = float(np.sqrt(covariance[j, j]))
    return estimate_trial_relationship(
        EvidenceCorpus.from_json(json.dumps(payload)), metrics=_METRICS
    )


def test_restored_trial_relationship_corrects_both_variances_and_shared_errors(restored_corpus):
    result = estimate_trial_relationship(restored_corpus, metrics=_METRICS)
    assert_support("estimate_trial_relationship", "from_unit_summary", result)
    # Direct sample scatter divided by 3, then subtract the known B-vs-C block:
    # arm A is noisier, and the protocol stores the requested metrics in reverse order.
    np.testing.assert_allclose(result.observed_covariance, [[8, 28 / 3], [28 / 3, 70 / 3]])
    np.testing.assert_allclose(result.sampling_covariance, [[1, 0.5], [0.5, 2]])
    assert result.true_effect_covariance is not None
    np.testing.assert_allclose(result.true_effect_covariance, [[7, 53 / 6], [53 / 6, 64 / 3]])
    assert result.observed_correlation == pytest.approx(0.6831300510639733)
    assert result.true_effect_correlation == pytest.approx(0.7228467614067249)
    assert result.observed_correlation_matrix is not None
    assert result.true_effect_correlation_matrix is not None
    assert result.observed_correlation_matrix[0][1] == result.observed_correlation
    assert result.true_effect_correlation_matrix[0][1] == result.true_effect_correlation


def test_four_metric_native_round_trip_preserves_reordered_relationships(four_metric_corpus):
    corpus = EvidenceCorpus.from_json(four_metric_corpus.to_json())
    metrics = ("traffic", "spend", "quality", "latency")
    observed = np.array([[32, 0, 0, 12], [0, 8, 2, -6], [0, 2, 2, 0], [12, -6, 0, 18]])
    # Both B and C contribute one copy of the same within-arm sample scatter.
    sampling = (2 / 7) * np.array([[2, 0, 0, 1], [0, 2, 1, -1], [0, 1, 1, 0], [1, -1, 0, 2]])
    for axes in ((0, 1, 2, 3), (3, 0, 1)):
        coordinates = np.ix_(axes, axes)
        requested = [metrics[i] for i in axes]
        result = estimate_trial_relationship(corpus, metrics=requested)
        assert_support("estimate_trial_relationship", "four_metric_summary", result)

        assert result.metrics == tuple(requested)
        assert result.experiment_ids == tuple(f"four-axis-{i}" for i in range(5))
        assert result.unavailable_reason is None
        np.testing.assert_allclose(result.observed_covariance, observed[coordinates], atol=1e-12)
        np.testing.assert_allclose(result.sampling_covariance, sampling[coordinates], atol=1e-12)
        corrected = (observed - sampling)[coordinates]
        assert result.true_effect_covariance is not None
        np.testing.assert_allclose(result.true_effect_covariance, corrected, atol=1e-12)
        for covariance, correlation in (
            (observed[coordinates], result.observed_correlation_matrix),
            (corrected, result.true_effect_correlation_matrix),
        ):
            assert correlation is not None
            standard_deviations = np.sqrt(np.diag(covariance))
            np.testing.assert_allclose(
                correlation,
                covariance / np.outer(standard_deviations, standard_deviations),
                atol=1e-12,
            )
        assert result.observed_correlation is None
        assert result.true_effect_correlation is None


@pytest.mark.parametrize("coupling", [0.0, 0.125], ids=["singular", "indefinite"])
def test_correction_requires_more_than_pairwise_admissibility(four_metric_corpus, coupling):
    metrics = ("quality", "traffic", "spend")
    # All pairs of the corrected matrix are PSD. The first two axes are
    # perfectly correlated, so their covariances with the third must agree.
    corrected = np.array([[0.25, 0.25, 0], [0.25, 0.25, coupling], [0, coupling, 0.25]])
    noise = np.eye(3) - corrected
    points = ([1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1], [0, 0, 0])
    payload = json.loads(four_metric_corpus.to_json())
    for trial, point in zip(payload["trials"], points, strict=True):
        order = trial["paired_metrics"]
        dims = [len(order) + order.index(metric) for metric in metrics]  # arm B
        matrix = np.diag(np.diag(trial["covariance"]))
        matrix[np.ix_(dims, dims)] = noise
        trial["covariance"] = matrix.tolist()
        for effect in trial["effects"]:
            key = effect["identity"]["key"]
            if key["group_id"] == "B" and key["metric"] in metrics:
                i = metrics.index(key["metric"])
                effect["estimate"] = point[i]
                effect["standard_error"] = float(np.sqrt(noise[i, i]))
    corpus = EvidenceCorpus.from_json(json.dumps(payload))

    pair = estimate_trial_relationship(corpus, metrics=metrics[:2])
    assert pair.true_effect_correlation == 1.0
    result = estimate_trial_relationship(corpus, metrics=metrics)
    np.testing.assert_array_equal(result.observed_covariance, np.eye(3))
    np.testing.assert_array_equal(result.observed_correlation_matrix, np.eye(3))
    np.testing.assert_array_equal(result.sampling_covariance, noise)
    if coupling:
        assert result.true_effect_covariance is None
        assert result.true_effect_correlation_matrix is None
        assert result.unavailable_reason == "unresolved_true_effect_covariance"
    else:
        np.testing.assert_array_equal(result.true_effect_covariance, corrected)
        np.testing.assert_array_equal(result.true_effect_correlation_matrix, 4 * corrected)
        assert result.unavailable_reason is None


def test_trial_relationship_never_turns_an_unknown_covariance_into_zero(restored_corpus):
    first, *others = restored_corpus.trials
    # A perfectly usable native scalar archive does not carry paired covariance.
    raw = first.model_dump()
    raw.update(paired_metrics=None, paired_arms=(), paired_counts=(), covariance=None)
    marginals = TrialEvidence.model_validate(raw)
    corpus = EvidenceCorpus(trials=(marginals, *others), selection="outcome_independent")
    with pytest.raises(CodedError) as refused:
        estimate_trial_relationship(corpus, metrics=_METRICS)
    assert_refusal("estimate_trial_relationship", "scalar_archive", refused.value, stage="read")
    assert refused.value.context["experiment_id"] == first.registration.experiment_id


def test_trial_relationship_refuses_shared_experiments_instead_of_counting_them_twice(
    restored_corpus,
):
    first, second, *others = restored_corpus.trials
    registration = second.registration.model_copy(
        update={"independence_group": first.registration.independence_group}
    )
    corpus = EvidenceCorpus(
        trials=(first, second.model_copy(update={"registration": registration}), *others),
        selection="outcome_independent",
    )
    with pytest.raises(CodedError) as refused:
        estimate_trial_relationship(corpus, metrics=_METRICS)
    assert refused.value.code == "portfolio.relationship.dependent_trials"


@pytest.mark.integration
def test_matched_definitions_and_summary_corpora(backend, tmp_path, restored_corpus):
    definitions = tmp_path / "trials.yaml"
    definitions.write_text(
        """\
fact_sources:
  - name: outcomes
    sql: >-
      SELECT *, 'outcome_x' AS event FROM outcome_events
      UNION ALL
      SELECT *, 'outcome_y' AS event FROM outcome_events
    timestamp_column: ts
    entities: [unit_id]
    facts:
      - {name: outcome_x, column: quality}
      - {name: outcome_y, column: spend}
exposures:
  - name: enrollment
    sql: SELECT unit_id, ts, group_id FROM assigned
metrics:
  - {name: quality, type: mean, entity: unit_id, fact: outcome_x, aggregation: sum, window_days: 7}
  - {name: spend, type: mean, entity: unit_id, fact: outcome_y, aggregation: sum, window_days: 7}
experiments:
"""
        + "".join(
            f"""\
  - name: trial-{i}
    exposure: enrollment
    unit: unit_id
    start: 2025-01-01T00:00:00
    end: 2025-01-09T00:00:00
    control_group: C
    allocation_scheme: independent
    allocation: {{C: 1, A: 1, B: 1}}
    plan: {{secondaries: [quality, spend]}}
"""
            for i in range(len(_EFFECTS))
        )
    )
    captures = []
    for i, effects in enumerate(_EFFECTS):
        frame = _trial_frame({"C": (0, 0), "A": (3, 4), "B": effects}, varied_arms=True)
        units = frame.rename(columns={"unit": "unit_id", "arm": "group_id"})
        backend.create_table(
            "assigned",
            obj=units[["unit_id", "group_id"]].assign(ts=datetime(2025, 1, 1, 9)),
            overwrite=True,
        )
        backend.create_table(
            "outcome_events",
            obj=units[["unit_id", "quality", "spend"]].assign(ts=datetime(2025, 1, 2, 9)),
            overwrite=True,
        )
        experiment, reader = from_definitions(
            definitions,
            backend,
            experiment_name=f"trial-{i}",
            source_snapshot_evidence=SourceSnapshotEvidence(
                observation_cutoff_ts=datetime(2025, 1, 10, tzinfo=UTC),
                complete_through_by_feed={"outcomes": datetime(2025, 1, 10, tzinfo=UTC)},
            ),
        )
        try:
            captures.append(
                capture_joint(experiment, reader, protocol=JointProtocol(metrics=_METRICS))
            )
        finally:
            reader.close()
    result = estimate_trial_relationship(_assemble_corpus(captures), metrics=_METRICS)
    assert_support("estimate_trial_relationship", "from_definitions", result)
    expected = estimate_trial_relationship(restored_corpus, metrics=_METRICS)
    np.testing.assert_allclose(result.observed_covariance, expected.observed_covariance)
    np.testing.assert_allclose(result.sampling_covariance, expected.sampling_covariance)
    assert result.true_effect_covariance is not None
    assert expected.true_effect_covariance is not None
    np.testing.assert_allclose(result.true_effect_covariance, expected.true_effect_covariance)
    assert result.true_effect_correlation == pytest.approx(expected.true_effect_correlation)


def test_no_true_effect_covariance_when_variation_does_not_clear_sampling_noise():
    captures = []
    for i, effects in enumerate(((0, 1), (1, 0), (1, 1))):
        exp, reader = _experiment(f"noisy-{i}", {"C": (0, 0), "B": effects})
        try:
            captures.append(capture_joint(exp, reader, protocol=JointProtocol(metrics=_METRICS)))
        finally:
            reader.close()
    result = estimate_trial_relationship(_assemble_corpus(captures), metrics=_METRICS)
    assert result.observed_correlation == pytest.approx(-0.5)
    assert result.true_effect_covariance is None
    assert result.true_effect_correlation is None
    assert result.unavailable_reason == "unresolved_true_effect_covariance"


@pytest.mark.parametrize("sign", [1, -1])
def test_proportional_paired_outcomes_can_have_perfect_true_effect_correlation(sign):
    captures = []
    for i, effect in enumerate((0, 2, 4)):
        units = _trial_frame({"C": (0, 0), "B": (effect, 0)})
        units["spend"] = sign * units["quality"]
        experiment, reader = from_frame(
            units,
            shape="summary",
            unit="unit",
            group="arm",
            design=Randomized(
                control_group="C",
                allocation={"C": 1, "B": 1},
                allocation_scheme="independent",
            ),
            metrics=dict.fromkeys(_METRICS, "mean"),
            experiment_id=f"proportional-{i}",
        )
        with reader:
            captures.append(
                capture_joint(experiment, reader, protocol=JointProtocol(metrics=_METRICS))
            )
    result = estimate_trial_relationship(_assemble_corpus(captures), metrics=_METRICS)
    assert result.true_effect_correlation == pytest.approx(sign)
    assert result.true_effect_covariance is not None
    np.testing.assert_allclose(result.true_effect_covariance, [[3, 3 * sign], [3 * sign, 3]])


@pytest.mark.parametrize(("effect_power", "noise_power"), [(500, -500), (-300, 1000)])
def test_representable_covariance_is_not_erased_by_the_other_component(
    two_arm_corpus, effect_power, noise_power
):
    # The three corners give marginal sample variances of (2**effect_power)**2 / 3.
    effects = np.ldexp(np.array([[1.0, 1.0], [2.0, 1.0], [1.0, 2.0]]), effect_power)
    sampling = np.broadcast_to(np.ldexp(np.eye(2), noise_power), (3, 2, 2))
    result = _estimate_archived_effects(two_arm_corpus, effects, sampling)

    assert np.ldexp(result.observed_covariance[0][0], -2 * effect_power) == pytest.approx(1 / 3)
    assert np.ldexp(result.sampling_covariance[0][0], -noise_power) == pytest.approx(1)
    assert result.observed_correlation == pytest.approx(-0.5)


def test_correction_resolves_correlation_when_published_covariance_is_subnormal(two_arm_corpus):
    effects = np.ldexp(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), -536)
    result = _estimate_archived_effects(two_arm_corpus, effects, np.zeros((3, 2, 2)))

    assert result.true_effect_covariance is not None
    assert result.true_effect_correlation == pytest.approx(-0.5)


@pytest.mark.parametrize("large_power", [1000, 1023])
def test_signed_sampling_covariance_survives_cancellation_between_trials(
    two_arm_corpus, large_power
):
    large = np.ldexp(1.0, large_power)
    small = np.ldexp(1.0, -500)
    positive = [[large, large], [large, large]]
    negative = [[large, -large], [-large, large]]
    sampling = np.array([positive, positive, [[small, small], [small, small]], negative, negative])
    effects = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [1.0, 1.0]])
    result = _estimate_archived_effects(two_arm_corpus, effects, sampling)

    assert result.sampling_covariance[0][1] / small == pytest.approx(1 / 5)
    assert result.sampling_covariance[0][0] / large == pytest.approx(4 / 5)


def test_observed_cross_covariance_retains_small_effect_after_large_cancellation(two_arm_corpus):
    large = float(2**60)
    effects = np.array(
        [[large, large], [large, -large], [-large, large], [-large, -large], [1.0, 1.0]]
    )
    sampling = np.broadcast_to(np.eye(2), (5, 2, 2))
    result = _estimate_archived_effects(two_arm_corpus, effects, sampling)

    # sum(x*y) = sum(x) = sum(y) = 1, so sample covariance = (1 - 1/5)/4.
    assert result.observed_covariance[0][1] == pytest.approx(1 / 5)
    assert result.true_effect_covariance is not None
    assert result.true_effect_covariance[0][1] == pytest.approx(1 / 5)


def test_indefinite_correction_does_not_clip_correlation_to_one(two_arm_corpus):
    effects = np.array([[0.0, 0.0], [2.0, 2.0], [4.0, 4.0]])
    sampling = np.broadcast_to(np.eye(2), (3, 2, 2))
    result = _estimate_archived_effects(two_arm_corpus, effects, sampling)

    # Subtracting the diagonal noise leaves variances of 3 and covariance of 4.
    assert result.true_effect_covariance is None
    assert result.true_effect_correlation is None
