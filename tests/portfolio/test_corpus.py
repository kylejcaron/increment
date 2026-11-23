"""Portable evidence from actual native experiment results."""

import json
from dataclasses import replace
from math import sqrt

import numpy as np
import pandas as pd
import pytest

from increment import AnalysisPlan, Randomized, View, from_frame, run
from increment.errors import CodedError
from increment.portfolio import JointProtocol, capture_joint
from increment.store import Run
from tests.test_result_envelope import _zero_control_conversion_run


def _trial_frame(arms, *, small=False, varied_arms=False):
    # Each individual-arm sample covariance is [[2, 1], [1, 4]].
    u = sqrt(1.5) * np.array([-1, -1, 1, 1])
    v = u / 2 + sqrt(2.625) * np.array([-1, 1, -1, 1])
    paired_rows = list(zip(u, v, strict=True))
    if small:
        paired_rows = [paired_rows[0], paired_rows[-1]]
    rows = []
    for arm, (x, y) in arms.items():
        spread = 2 if varied_arms and arm == "A" else 1
        for dx, dy in paired_rows:
            rows.append((len(rows), arm, x + spread * dx, y + spread * dy))
    return pd.DataFrame(rows, columns=["unit", "arm", "quality", "spend"])


def _experiment(eid, arms, *, small=False, varied_arms=False):
    frame = _trial_frame(arms, small=small, varied_arms=varied_arms)
    experiment, reader = from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="arm",
        design=Randomized(
            control_group="C",
            allocation=dict.fromkeys(arms, 1),
            allocation_scheme="independent",
        ),
        metrics={"quality": "mean", "spend": "mean"},
        plan=AnalysisPlan(secondaries=["quality", "spend"]),
        experiment_id=eid,
    )
    return experiment, reader


def _registration(eid, manifest, *, version="catalog-v1", treatment="B", group=None):
    from increment.portfolio import TrialRegistration

    return TrialRegistration(
        experiment_id=eid,
        definition_version=version,
        expected_manifest=manifest,
        intervention_class="checkout changes",
        population="eligible customers",
        observation_window="seven days",
        independence_group=group or eid,
        control="C",
        treatment=treatment,
    )


_FOUR_METRICS = ("quality", "spend", "latency", "traffic")
_CAPTURE_ORDER = ("latency", "quality", "traffic", "spend")


def _mixed_effects(u, v, w, t):
    return u, u + v, w - v, w + t


@pytest.fixture(scope="module")
def four_metric_corpus():
    from increment.portfolio import EvidenceCorpus, TrialEvidence

    # Centered orthogonal columns with sample variances 2, 6, 12, and 20
    # after multiplying by 2. Mixing them gives nonzero cross-covariances.
    trial_shifts = 2 * np.array(
        [[1, 1, 1, 1], [-1, 1, 1, 1], [0, -2, 1, 1], [0, 0, -3, 1], [0, 0, 0, -4]]
    )
    u = np.tile([1, -1], 4)
    v = np.tile([1, 1, -1, -1], 2)
    w = np.repeat([1, -1], 4)
    # The eight unit residuals also have centered orthogonal basis columns.
    residuals = np.array(_mixed_effects(u, v, w, u * v)).T
    trials = []
    for i, shift in enumerate(trial_shifts):
        eid = f"four-axis-{i}"
        rows = [
            (f"{arm}-{unit}", arm, *point)
            for arm, outcomes in (
                ("C", residuals),
                ("A", 2 * residuals),
                ("B", residuals + _mixed_effects(*shift)),
            )
            for unit, point in enumerate(outcomes)
        ]
        experiment, reader = from_frame(
            pd.DataFrame(rows, columns=["unit", "arm", *_FOUR_METRICS]),
            shape="summary",
            unit="unit",
            group="arm",
            design=Randomized(
                control_group="C",
                allocation=dict.fromkeys(("C", "A", "B"), 1),
                allocation_scheme="independent",
            ),
            metrics=dict.fromkeys(_FOUR_METRICS, "mean"),
            plan=AnalysisPlan(secondaries=list(_FOUR_METRICS)),
            experiment_id=eid,
        )
        order = _CAPTURE_ORDER if i % 2 == 0 else _CAPTURE_ORDER[::-1]
        with reader:
            paired = capture_joint(experiment, reader, protocol=JointProtocol(metrics=order))
        trials.append(
            TrialEvidence.capture(
                _registration(eid, paired.run.manifest_hash), paired.run, joint=paired
            )
        )
    return EvidenceCorpus(trials=tuple(trials), selection="outcome_independent")


@pytest.mark.integration
def test_corpus_round_trip_preserves_historical_catalog_link_and_unrun_trial(tmp_path):
    from increment.portfolio import EvidenceCorpus, JointCapture, TrialEvidence
    from increment.store import ParquetResultsStore

    experiment, reader = _experiment("observed", {"C": (0, 0), "A": (0, -2), "B": (-3, 0)})
    try:
        paired = capture_joint(
            experiment, reader, protocol=JointProtocol(metrics=("spend", "quality"))
        )
    finally:
        reader.close()
    store = ParquetResultsStore(tmp_path / "original-results")
    original = paired.save(store).run
    current_catalog = {"observed": "catalog-v1"}
    archived_version = current_catalog["observed"]
    archived_locator = (original.experiment_id, original.analysis_spec_hash, original.run_id)
    archived_manifest = original.manifest_hash
    current_catalog["observed"] = "catalog-v2"

    handle = store.open_run(*archived_locator)
    joint = JointCapture.replay(paired.to_payload(), run=handle)
    observed = TrialEvidence.capture(
        _registration("observed", archived_manifest, version=archived_version),
        handle.run,
        joint=joint,
    )
    missing = TrialEvidence(
        registration=_registration("missing", None, version=None),
        unavailable_reason="cancelled before readout",
    )
    encoded = EvidenceCorpus(trials=(observed, missing), selection="outcome_independent").to_json()
    payload = json.loads(encoded)
    assert payload["version"] == 1
    replayed = EvidenceCorpus.from_json(encoded)
    assert replayed.to_json() == encoded
    payload["version"] = 2
    with pytest.raises(CodedError) as refused:
        EvidenceCorpus.from_json(json.dumps(payload))
    assert refused.value.code == "portfolio.corpus.invalid_evidence"
    assert replayed.trials[0].unavailable_reason == "cancelled before readout"
    assert replayed.trials[0].registration.definition_version is None
    assert replayed.trials[0].registration.expected_manifest is None
    kept = replayed.trials[1]
    assert kept.registration.definition_version == "catalog-v1"
    assert kept.registration.expected_manifest == archived_manifest
    assert (
        kept.registration.experiment_id,
        kept.analysis_spec_hash,
        kept.run_id,
    ) == archived_locator
    effects = {(e.identity.key.group_id, e.identity.key.metric): e.estimate for e in kept.effects}
    assert effects == pytest.approx(
        {("A", "quality"): 0, ("A", "spend"): -2, ("B", "quality"): -3, ("B", "spend"): 0}
    )
    assert kept.paired_metrics == ("spend", "quality")
    assert kept.paired_arms == ("A", "B")
    assert kept.covariance is not None
    # Alternatives share the control; order is alternative then declared metric.
    np.testing.assert_allclose(
        kept.covariance,
        [[2, 0.5, 1, 0.25], [0.5, 1, 0.25, 0.5], [1, 0.25, 2, 0.5], [0.25, 0.5, 0.5, 1]],
    )


def test_four_metric_corpus_auto_versions_and_refuses_a_v1_header(four_metric_corpus):
    from increment.portfolio import EvidenceCorpus, TrialEvidence

    unrun = TrialEvidence(
        registration=_registration("unrun", None),
        unavailable_reason="cancelled before readout",
    )
    corpus = EvidenceCorpus(
        trials=(*four_metric_corpus.trials, unrun), selection="outcome_independent"
    )
    assert corpus.version == 2
    encoded = corpus.to_json()
    payload = json.loads(encoded)
    assert payload["version"] == 2
    assert EvidenceCorpus.from_json(encoded).to_json() == encoded
    payload["version"] = 1
    with pytest.raises(CodedError) as refused:
        EvidenceCorpus.from_json(json.dumps(payload))
    assert refused.value.code == "portfolio.corpus.invalid_evidence"


@pytest.mark.parametrize("damage", ["missing_coordinate", "mixed_labels", "indefinite"])
def test_four_metric_archive_checks_the_entire_captured_covariance(four_metric_corpus, damage):
    from increment.portfolio import EvidenceCorpus

    payload = json.loads(four_metric_corpus.to_json())
    first = payload["trials"][0]
    matrix = np.array(first["covariance"])
    if damage == "missing_coordinate":
        first["covariance"] = matrix[:-1, :-1].tolist()
    elif damage == "mixed_labels":
        first["paired_metrics"][-1] = "unmatched_metric"
    else:
        # Damage unselected arm A only. All its pairwise correlations are
        # admissible; three axes with correlation -3/4 have eigenvalue -1/2.
        diagonal = np.diag(matrix)
        matrix = np.diag(diagonal)
        indices = (0, 2, 3)
        for i in indices:
            for j in indices:
                if i != j:
                    matrix[i, j] = -0.75 * sqrt(diagonal[i] * diagonal[j])
        first["covariance"] = matrix.tolist()
    with pytest.raises(CodedError) as refused:
        EvidenceCorpus.from_json(json.dumps(payload))
    assert refused.value.code == "portfolio.corpus.invalid_evidence"


def test_corpus_binds_the_archived_run_not_just_the_experiment_name():
    from increment.portfolio import TrialEvidence

    experiment, reader = _experiment("observed", {"C": (0, 0), "B": (1, 0)})
    try:
        terminal = run(experiment, reader).run
    finally:
        reader.close()
    assert isinstance(terminal, Run)
    registration = _registration("observed", terminal.manifest_hash, version=None)
    evidence = TrialEvidence.capture(registration, terminal)
    assert evidence.registration.definition_version is None
    assert evidence.covariance is None
    with pytest.raises(CodedError) as wrong:
        TrialEvidence.capture(
            registration, replace(terminal, committed_at=terminal.committed_at.replace(year=2099))
        )
    assert wrong.value.code == "portfolio.corpus.run_mismatch"
    with pytest.raises(CodedError) as wrong_comparison:
        TrialEvidence.capture(registration.model_copy(update={"control": "unknown"}), terminal)
    assert wrong_comparison.value.code == "portfolio.corpus.run_mismatch"


def test_multiview_corpus_replays_available_breakout_and_daily_effects():
    from increment.portfolio import EvidenceCorpus, TrialEvidence

    _, result = _zero_control_conversion_run(View(view="breakout", grain="total"), View.daily())
    terminal = result.run
    assert isinstance(terminal, Run)
    registration = _registration(terminal.experiment_id, terminal.manifest_hash)
    registration = registration.model_copy(update={"control": "control", "treatment": "treatment"})
    archived = TrialEvidence.capture(registration, terminal)
    corpus = EvidenceCorpus.from_json(
        EvidenceCorpus(trials=(archived,), selection="outcome_independent").to_json()
    )
    recovered = corpus.trials[0]
    observed = {
        scope.view
        for effect in recovered.effects
        if (scope := effect.identity.scope) is not None and effect.estimate is not None
    }
    assert {"breakout", "daily"} <= observed
    assert dict(recovered.cell_scope_hashes) == dict(terminal.cell_scope_hashes)


def test_corpus_cannot_export_pairing_that_can_reveal_individual_units():
    from increment.portfolio import TrialEvidence

    experiment, reader = _experiment("small", {"C": (0, 0), "B": (1, 3)}, small=True)
    try:
        paired = capture_joint(
            experiment, reader, protocol=JointProtocol(metrics=("quality", "spend"))
        )
    finally:
        reader.close()
    with pytest.raises(CodedError) as error:
        TrialEvidence.capture(
            _registration("small", paired.run.manifest_hash), paired.run, joint=paired
        )
    assert error.value.code == "portfolio.joint.payload_sensitive"


def test_corpus_keeps_observed_only_population_and_sampling_advisories():
    from increment.portfolio import EvidenceCorpus, TrialEvidence
    from increment.result_envelope import ComponentStatus
    from tests.portfolio.test_frontier import _run

    result = _run((2.0, -1.0), missing_latency=("express", 0))
    terminal = result.run
    assert isinstance(terminal, Run)
    native = next(cell for cell in terminal.cells if cell.identity.key.metric == "latency")
    raw = native.retained_row()
    assert raw.population is not None
    # A saved run may qualify a valid sampling component with a diagnostic.
    status = ComponentStatus("advisory", advisories=("missing outcomes",))
    wrapped = replace(
        native,
        components={**native.components, "sampling": (status, native.components["sampling"][1])},
    )
    terminal = replace(
        terminal, cells=tuple(wrapped if cell == native else cell for cell in terminal.cells)
    )
    registration = _registration(
        terminal.experiment_id, terminal.manifest_hash, treatment="express"
    ).model_copy(update={"control": "current"})
    trial = TrialEvidence.capture(registration, terminal)
    corpus = EvidenceCorpus.from_json(
        EvidenceCorpus(trials=(trial,), selection="outcome_independent").to_json()
    )
    observed = next(
        effect for effect in corpus.trials[0].effects if effect.identity == native.identity
    )
    assert observed.estimate == pytest.approx(-0.5)
    assert observed.population == raw.population
    assert observed.advisories == ("missing outcomes",)


@pytest.mark.integration
def test_corpus_can_check_comparison_from_a_triggered_only_roster(tmp_path):
    from increment.portfolio import TrialEvidence
    from tests.test_analysis_trigger import _POPULATION_SCOPES, _analysis, _events

    experiment, reader = _analysis(tmp_path, _events(trigger_rate=0.2))
    triggered = _POPULATION_SCOPES[1]
    try:
        result = run(experiment.with_views(triggered), reader, views=(triggered,))
    finally:
        reader.close()
    terminal = result.run
    assert isinstance(terminal, Run)
    trial = TrialEvidence.capture(
        _registration("exp", terminal.manifest_hash, treatment="T"), terminal
    )
    assert {effect.identity.key.analysis_population for effect in trial.effects} == {"triggered"}


@pytest.mark.integration
def test_corpus_keeps_native_reason_for_missing_switchback_standard_error(tmp_path):
    from increment import from_switchback_frame
    from increment.portfolio import EvidenceCorpus, TrialEvidence
    from increment.store import ParquetResultsStore
    from tests.estimation.test_unit_cycle_envelope import envelope
    from tests.test_readouts_switchback import _assignment, _frame

    assignment = _assignment()
    reference = envelope(p=0.5).model_copy(update={"assignment": assignment})
    experiment, reader = from_switchback_frame(
        _frame().query("unit == 'u1' and cycle == 0"),
        unit="unit",
        cycle="cycle",
        period="period",
        step="step",
        group="group",
        metrics={"value": "mean"},
        identification=Randomized(
            control_group="control", allocation={"control": 0.5, "treatment": 0.5}
        ),
        assignment=assignment,
        contrast_references={"value": reference},
    )
    store = ParquetResultsStore(tmp_path / "switchback")
    with reader:
        terminal = run(experiment, reader, results_store=store).run
    assert isinstance(terminal, Run)
    registration = _registration(
        terminal.experiment_id, terminal.manifest_hash, treatment="treatment"
    ).model_copy(update={"control": "control"})
    trial = TrialEvidence.capture(registration, terminal)
    corpus = EvidenceCorpus.from_json(
        EvidenceCorpus(trials=(trial,), selection="outcome_independent").to_json()
    )
    (effect,) = corpus.trials[0].effects
    assert effect.estimate is not None
    assert effect.standard_error is None
    assert effect.reason == "insufficient_replicates"
