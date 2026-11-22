"""Across-trial associations from original paired native estimates."""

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
